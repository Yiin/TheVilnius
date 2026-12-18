"""A versioned municipal street atlas sharing one topological graph across spatial bundles."""

from argparse import Namespace
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import osmium
from shapely import STRtree, get_parts, make_valid, prepare
from shapely.geometry import LineString, Point, Polygon, box, shape, mapping
from shapely.ops import unary_union

from .districts import read_districts_geojson
from .control_placement import place_controls, stack_signs
from .detail_owners import (apply as apply_owners, kept_outlines, merge as merge_copies, resolve as resolve_owners,
                            restore as restore_uncovered, seam_counts, summary as detail_summary, uncovered)
from .atlas_review import district_review
from .atlas_transit import journey
from .context import area, digest, write_json
from .geography_osm import OSM_SOURCE
from .street_coverage import street_class
from .street_signs import matched_faces, register_signs, way_signs
from .street_graph import direction_masks, node_mask, turn_rules
from .street_space import street_properties, StreetIndex
from .traffic_controls import municipal_signals, osm_controls, point_feature


# Closing width of the municipal boundary in degrees (about 0.5 m). The district polygons leave hairline gaps where
# two districts meet along the Neris; clipping a way to their bare union cut it at each gap (the Karaliaus Mindaugo
# bridge way 386060652 into two halves 0.002 m apart, whose lanes never met). Dilating and eroding by this width
# closes such gaps and leaves the outer boundary where it was.
BOUNDARY_CLOSING_DEG = 5e-6


def municipal_boundary(polygons):
    """The union of the district polygons with hairline gaps between neighbours closed."""
    union = unary_union([p.buffer(0) for p in polygons])
    return union.buffer(BOUNDARY_CLOSING_DEG, join_style="mitre").buffer(-BOUNDARY_CLOSING_DEG, join_style="mitre")


def store(directory, prefix, value):
    data = (
        json.dumps(
            value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
        + b"\n"
    )
    checksum = hashlib.sha256(data).hexdigest()
    filename = f"{prefix}-{checksum[:16]}.json"
    path = directory / filename
    if not path.exists() or digest(path) != checksum:
        write_json(path, value)
    return dict(file=filename, sha256=checksum)


# Every file store() writes: <prefix>-<first 16 hex digits of its SHA-256>.json (and the binary routing graph, .bin)
HASHED_NAME = re.compile(r"^[a-z0-9][a-z0-9-]*-[0-9a-f]{16}\.(json|bin)$")


def referenced(value):
    """Collect every hashed file name mentioned anywhere in a manifest."""
    if isinstance(value, dict):
        return set().union(*map(referenced, value.values()))
    if isinstance(value, list):
        return set().union(*map(referenced, value))
    if isinstance(value, str) and HASHED_NAME.match(value):
        return {value}
    return set()


def prune(directory, manifest="scene.json", dry_run=False):
    """Remove hashed files in directory that the written manifest no longer references."""
    directory = Path(directory)
    keep = referenced(json.loads((directory / manifest).read_text()))
    missing = sorted(n for n in keep if not (directory / n).is_file())
    if missing:
        raise ValueError(f"Manifest references missing files, nothing pruned: {missing[:5]}")
    stale = sorted(
        p for p in directory.iterdir()
        if HASHED_NAME.match(p.name) and p.name not in keep and p.is_file() and not p.is_symlink()
    )
    size = sum(p.stat().st_size for p in stale)
    if not dry_run:
        for path in stale:
            path.unlink()
    return dict(kept=len(keep), stale=[p.name for p in stale], bytes=size)


def lines(geometry):
    if geometry.geom_type == "LineString" and geometry.length:
        yield list(geometry.coords)
    elif hasattr(geometry, "geoms"):
        for part in geometry.geoms:
            yield from lines(part)


class Atlas:
    def __init__(self, boundary, bbox):
        self.boundary = boundary
        prepare(boundary)
        self.west, self.south, self.east, self.north = bbox
        self.tiles = defaultdict(list)
        self.ways = []
        self.index = StreetIndex(bbox)
        self.vertices = {}
        self.edges = []
        self.barriers = {}
        self.entry_signs = {}
        self.control_ways = defaultdict(set)
        self.rules = []
        self.classes = Counter()
        self.omitted = Counter()
        self.overview = []
        self.next_boundary_node = -1
        self.point_data = {}
        self.conditional = Counter()
        self.traffic_edge_tags = {}

    def add(self, feature):
        geo = shape(feature["geometry"])
        p = geo.representative_point()
        tile = math.floor((p.x - self.west) / 0.014), math.floor((p.y - self.south) / 0.009)
        self.tiles[tile].append(feature)

    def scan(self, path):
        keys = [
            "highway",
            "natural",
            "public_transport",
            "crossing",
            "crossing:signals",
            "traffic_sign",
            "traffic_sign:forward",
            "traffic_sign:backward",
            "waterway",
            "type",
            "entrance",
            "barrier",
            "access",
        ]
        processor = (
            osmium.FileProcessor(str(path))
            .with_locations("flex_mem")
            .with_filter(osmium.filter.KeyFilter(*keys))
        )
        for obj in processor:
            if obj.is_node():
                loc = obj.location
                if (
                    loc.valid()
                    and self.west <= loc.lon <= self.east
                    and self.south <= loc.lat <= self.north
                ):
                    self.node(obj, (loc.lon, loc.lat))
            elif obj.is_way() and (obj.tags.get("public_transport") == "platform" or obj.tags.get("highway") == "platform"):
                self.platform_way(obj)
                if "highway" in obj.tags and street_class(obj.tags["highway"]):
                    self.way(obj)
            elif obj.is_way() and "highway" in obj.tags:
                self.way(obj)
            elif obj.is_relation() and obj.tags.get("type") == "restriction":
                self.rules.extend(turn_rules(obj))
        observed = [f for tile in self.tiles.values() for f in tile if f["properties"]["kind"] == "sign"]
        for sign in way_signs(self.ways, observed, self.boundary):
            self.add(sign)
        controls = [
            f
            for tile in self.tiles.values()
            for f in tile
            if f["properties"]["kind"] in {"sign", "signal", "regulated"}
        ]
        signals = [f for f in controls if f["properties"]["kind"] == "signal"]
        for estimate in place_controls(self.ways, controls, signals, self.index.project, self.boundary):
            self.add(estimate)
        suppressed = matched_faces(controls, self.index.project)
        if suppressed:
            for tile, features in self.tiles.items():
                self.tiles[tile] = [f for f in features if f["id"] not in suppressed]
        stack_signs(f for f in controls if f["id"] not in suppressed)
        for way, _, _, refs in self.ways:
            for ref in refs:
                if ref in self.entry_signs:
                    self.control_ways[ref].add(way)
        for way, tags, coords, refs in self.ways:
            self.compile_way(way, tags, coords, refs)
        self.ways.clear()
        way_ids = {row[0] for row in self.edges}
        self.rules = [r for r in self.rules if all(w in way_ids for w in r["ways"])]
        self.barriers = {n: mask for n, mask in self.barriers.items() if n in self.vertices}

    def node(self, obj, xy):
        if not self.boundary.covers(Point(xy)):
            return
        tags = dict(obj.tags)
        mask = node_mask(tags)
        if mask != 7:
            self.barriers[obj.id] = mask
        for f in osm_controls(obj.id, xy, tags):
            self.add(f)
            props = f["properties"]
            if props.get("code", "").lower() in {"lt:301", "no_entry"} and props.get("direction") in {
                "forward",
                "backward",
            }:
                self.entry_signs.setdefault(obj.id, set()).add(props["direction"])
        kinds = []
        if tags.get("natural") == "tree":
            kinds.append("tree")
        if tags.get("highway") == "bus_stop" or tags.get("public_transport") == "platform":
            kinds.append("platform")
        if tags.get("highway") == "crossing":
            kinds.append("crossing")
        for kind in kinds:
            f = point_feature(
                f"osm-node-{obj.id}-{kind}-0",
                xy,
                kind,
                osmId=obj.id,
                shelter=tags.get("shelter"),
                markings=tags.get("crossing:markings"),
                crossing=tags.get("crossing"),
                layer=tags.get("layer"),
                indoor=tags.get("indoor") == "yes" or None,
            )
            self.add(f)
            if kind == "crossing":
                self.point_data[obj.id] = f["properties"]

    def platform_way(self, obj):
        tags = obj.tags
        if tags.get("railway") == "platform" and tags.get("bus") != "yes":
            return
        coords = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        if len(coords) != len(obj.nodes) or len(coords) < 2:
            return
        closed = len(coords) >= 4 and coords[0] == coords[-1] and tags.get("area") != "no"
        geom = make_valid(Polygon(coords)) if closed else LineString(coords)
        if not geom.intersects(self.boundary):
            return
        for i, part in enumerate(get_parts(geom.intersection(self.boundary))):
            if part.geom_type not in {"Polygon", "LineString"}:
                continue
            self.add(dict(id=f"osm-way-{obj.id}-platform-{i}", type="Feature", geometry=mapping(part),
                          properties=dict(kind="platform", osmId=obj.id, name=tags.get("name"),
                                          surface=tags.get("surface"))))

    def way(self, obj):
        tags = dict(obj.tags)
        coords = [(n.lon, n.lat) for n in obj.nodes if n.location.valid()]
        if len(coords) != len(obj.nodes) or len(coords) < 2:
            return
        xs, ys = zip(*coords)
        if min(xs) > self.east or max(xs) < self.west or min(ys) > self.north or max(ys) < self.south:
            return
        geo = LineString(coords)
        if not self.boundary.intersects(geo):
            return
        if not street_class(tags["highway"]) or tags.get("area") == "yes":
            self.omitted[(tags["highway"] + (" (area)" if tags.get("area") == "yes" else ""))] += 1
            return
        clipped = [coords] if self.boundary.covers(geo) else list(lines(geo.intersection(self.boundary)))
        ids = {xy: n.ref for xy, n in zip(coords, obj.nodes)}
        for part in clipped:
            if len(part) < 2 or len(set(part)) < 2:
                continue
            refs = []
            for xy in part:
                if xy not in ids:
                    ids[xy] = self.next_boundary_node
                    self.next_boundary_node -= 1
                refs.append(ids[xy])
            self.ways.append((obj.id, tags, part, refs))
            if street_class(tags["highway"]) == "path":
                self.index.add_path(part, tags, obj.id)

    def compile_way(self, way, tags, coords, refs):
        category = street_class(tags["highway"])
        props = street_properties(tags)
        if category == "road":
            from .traffic_network import traffic_edge_tags
            self.traffic_edge_tags[way] = traffic_edge_tags(tags)
            self.index.match(coords, tags, props)
        for i, ref in enumerate(refs):
            crossing = self.point_data.get(ref)
            if (
                crossing is not None
                and category == "road"
                and props["width"] > crossing.get("roadWidth", 0)
            ):
                a, b = (self.index.project(coords[k]) for k in (max(0, i - 1), min(len(coords) - 1, i + 1)))
                crossing.update(
                    roadWidth=props["width"],
                    roadBearing=math.degrees(math.atan2(b[0] - a[0], b[1] - a[1])) % 360,
                )
        props.update(
            kind=category,
            osmId=way,
            highway=tags["highway"],
            name=tags.get("name"),
            layer=tags.get("layer"),
            tunnel=tags.get("tunnel") not in {None, "no"},
            indoor=tags.get("indoor") not in {None, "no"},
            bridge=tags.get("bridge") not in {None, "no"},
        )
        for key in (
            "access",
            "maxspeed",
            "maxspeed:forward",
            "maxspeed:backward",
            "traffic_sign:forward",
            "traffic_sign:backward",
        ):
            if key in tags:
                props[key] = tags[key]
        for key in tags:
            if key.endswith(":conditional"):
                self.conditional[key] += 1
        props = {
            k: v
            for k, v in props.items()
            if v is not None
            and v is not False
            and v != []
            and not (isinstance(v, dict) and not any(v.values()))
        }
        key = f"osm-way-{way}-{category}-{self.classes[way]}"
        self.classes[way] += 1
        self.add(
            dict(
                type="Feature",
                id=key,
                geometry=dict(type="LineString", coordinates=coords),
                properties=props,
            )
        )
        if tags["highway"].split("_")[0] in {"motorway", "trunk", "primary", "secondary", "tertiary"}:
            self.overview.append(list(LineString(coords).simplify(0.00012).coords))
        self.vertices.update(zip(refs, coords))
        forward, backward = direction_masks(tags)
        start = 0
        for i, (a, b) in enumerate(zip(refs, refs[1:])):
            ban_forward = self.control_ways.get(a) == {way} and "forward" in self.entry_signs.get(a, ())
            ban_backward = self.control_ways.get(b) == {way} and "backward" in self.entry_signs.get(b, ())
            if not (ban_forward or ban_backward):
                continue
            if i > start:
                self.edges.append([way, forward, backward, refs[start : i + 1]])
            self.edges.append(
                [
                    way,
                    forward & 1 if ban_forward else forward,
                    backward & 1 if ban_backward else backward,
                    [a, b],
                ]
            )
            start = i + 1
        if start < len(refs) - 1:
            self.edges.append([way, forward, backward, refs[start:]])


@contextmanager
def atlas_writer(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".atlas-writer.lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def city_streets(context, boundary, paths):
    """The city's streets, shared nodes, signals, signs and platforms, as the atlas build and the lane network read them."""
    config = context.config
    atlas = Atlas(boundary, config["bbox"])
    signals, signal_stats = municipal_signals(context, boundary)
    sign_source = config.get("sign_register")
    if sign_source:
        for sign in register_signs(context, boundary, sign_source):
            atlas.add(sign)
    for f in signals:
        atlas.add(f)
    print("Compiling municipal streets and shared OSM nodes", flush=True)
    atlas.scan(paths["osm"])
    stops, stop_sources = None, []
    if config.get("transport_stops_file"):
        from .transport_stops import load_stops, replace_platforms
        stops, stop_sources = load_stops(context, boundary)
        if config.get("outdoor_advertising_file"):
            from .outdoor_advertising import assign_shelter_creatives, creative_catalog
            assign_shelter_creatives(stops, creative_catalog(context))
        points = [f for tile in atlas.tiles.values() for f in tile if f["properties"]["kind"] == "platform"]
        replace_platforms(points, stops)
        for key in atlas.tiles:
            atlas.tiles[key] = [f for f in atlas.tiles[key] if f["properties"]["kind"] != "platform"]
        for f in points:
            atlas.add(f)
    return atlas, stops, stop_sources, signal_stats


def rebuild_traffic_network(args):
    """`./city traffic-network <scene>`: rebuild only the lane network of a built city scene from the cache.

    For a lane rule changed after the scene was built (REPORT.md section 20: contraflow bus lanes). Reads the same
    sources as the atlas build, writes `traffic-network-<hash>.json` and the manifest reference, removes the old
    file, and derives the transit setbacks again when the scene has them (their input hash changes).
    """
    from .context import BuildContext
    from .traffic_network import atlas_network
    config = area(args.city)
    context = BuildContext(config, args.cache, args.offline)
    inventory = json.loads(context.reference(config["inventory"]).read_text())
    paths = {k: context.fetch(v["key"], v["url"]) for k, v in inventory["sources"].items()}
    districts = read_districts_geojson(paths["districts"])["features"]
    boundary = municipal_boundary(shape(f["geometry"]) for f in districts)
    atlas, _, _, _ = city_streets(context, boundary, paths)
    with osmium.io.Reader(str(paths["osm"])) as reader:
        snapshot = reader.header().get("osmosis_replication_timestamp")
    network = atlas_network(context, atlas, snapshot)
    directory = Path(args.scene).resolve()
    scene = json.loads((directory / "scene.json").read_text(encoding="utf-8"))
    if scene.get("kind") == "city-tiles":
        from .scene_tiles import scene_geography
        from .traffic_network import bind_scene_decks
        print(f"Lane decks bound to the scene: {bind_scene_decks(network, scene_geography(directory, scene))}")
    previous = scene.get("trafficNetwork", {}).get("file")
    reference = store(directory, "traffic-network", network)
    scene["trafficNetwork"] = dict(**reference, version=1, stats=network["stats"], coverage=network["coverage"])
    if previous and previous != reference["file"]:
        (directory / previous).unlink(missing_ok=True)
    if scene.get("transitSetbacks"):
        from .transit_setbacks import derive as derive_setbacks
        old = scene["transitSetbacks"]["file"]
        if setbacks := derive_setbacks(directory, scene):
            scene["transitSetbacks"] = setbacks
            if old != setbacks["file"]:
                (directory / old).unlink(missing_ok=True)
    write_json(directory / "scene.json", scene)
    print(f"{directory / reference['file']}: {network['stats']['lanes']} lanes"
          + (f" (was {previous})" if previous != reference["file"] else ", unchanged"))


def fabric_configured(context, cfg, key):
    """This district's area entry in its fabric file (zones and a default context), or None."""
    path = cfg.get("building_fabric_file")
    if not path:
        return None
    return json.loads(context.reference(path).read_text()).get("areas", {}).get(key)


def detail_seams_gate(config, summaries, rows):
    """Report and enforce the detail seams: no building id in two stored district scenes and no overlapping
    detailed buildings of different scenes, apart from the justified `detail_seams.allowed` list of the city."""
    allowed = (config.get("detail_seams") or {}).get("allowed", [])
    counts = seam_counts(summaries, allowed)
    removed = Counter(r["scene"] for r in rows)
    reasons = Counter(r["reason"].split(" of ")[0] for r in rows)
    print(f"Detail seams: {counts['ids_in_several_scenes']} ids in several scenes, {counts['overlapping_pairs']} "
          f"overlapping pairs across scenes ({len(allowed)} allowed); {len(rows)} copies left to their owner scene "
          f"in {len(removed)} scenes ({', '.join(f'{k} {v}' for k, v in sorted(reasons.items()))})", flush=True)
    if counts["ids_in_several_scenes"] or counts["overlapping_pairs"]:
        raise ValueError(f"Detail seams not closed: {json.dumps(counts['examples'], ensure_ascii=False)[:2000]}")
    return dict(ids_in_several_scenes=counts["ids_in_several_scenes"], overlapping_pairs=counts["overlapping_pairs"],
                allowed=len(allowed), removed_copies=dict(sorted(removed.items())), reasons=dict(sorted(reasons.items())))


def build_atlas(context, args):
    with atlas_writer(Path(args.output) / context.config["id"]):
        _build_atlas(context, args)


def _build_atlas(context, args):
    from .cli import build

    config = context.config
    inventory = json.loads(context.reference(config["inventory"]).read_text())
    sources = inventory["sources"]
    paths = {k: context.fetch(v["key"], v["url"]) for k, v in sources.items()}
    districts = read_districts_geojson(paths["districts"])["features"]
    regions = [(f["properties"], shape(f["geometry"]).buffer(0)) for f in districts]
    boundary = municipal_boundary(p for _, p in regions)
    if not box(*config["bbox"]).covers(boundary):
        raise ValueError("City bounds do not contain all districts")
    directory = Path(args.output) / config["id"]
    directory.mkdir(parents=True, exist_ok=True)
    atlas, stops, stop_sources, signal_stats = city_streets(context, boundary, paths)
    from .hydrography import coverage as water_coverage, municipal_water, water_layer
    hydro = water_layer(municipal_water(paths["osm"], boundary))
    water_refs = []
    if config.get("water_file"):
        from .vilnius_water import enrich
        water_refs = enrich(context, hydro, boundary)
    stop_districts = []
    if stops is not None:
        from .transport_stops import coverage
        for district, polygon in regions:
            local = [f for f in stops if polygon.covers(Point(f["geometry"]["coordinates"]))]
            stop_districts.append(dict(district=district["SENIUNIJA"], **coverage(local)))
    with osmium.io.Reader(str(paths["osm"])) as reader:
        snapshot = reader.header().get("osmosis_replication_timestamp")
    print("Packaging street districts and routes", flush=True)
    tiles = []
    counts = Counter()
    for (column, row), features in sorted(atlas.tiles.items()):
        bounds = [shape(f["geometry"]).bounds for f in features]
        ext = [
            min(b[0] for b in bounds),
            min(b[1] for b in bounds),
            max(b[2] for b in bounds),
            max(b[3] for b in bounds),
        ]
        counts.update(f["properties"]["kind"] for f in features)
        tiles.append(dict(**store(directory, f"streets-{column}-{row}", features), bbox=ext))
    graph_data = dict(
        vertices=list(atlas.vertices.items()),
        ways=atlas.edges,
        turns=atlas.rules,
        barriers=list(atlas.barriers.items()),
    )
    graph = store(directory, "graph", graph_data)
    # The routing worker reads this binary adjacency layout; the JSON stays for older viewers (PERFORMANCE.md 5.3).
    from .routing_binary import store as store_binary
    graph_binary = store_binary(directory, "graph", graph_data)
    ride = journey(paths["gtfs"], inventory["service_date"], config["journey"], config["interchange"])
    entrance = config["journey"]["entrance_node"]
    ride.update(
        entrance=atlas.vertices[entrance],
        entrance_node=entrance,
        entrance_name=config["journey"]["entrance_name"],
        board_walk_way=config["journey"]["board_walk_way"],
        alight_walk_way=config["journey"]["alight_walk_way"],
    )
    details = []
    building_conflicts = {}
    local_ads = {}
    cover_fallback = None
    cover_missing = {}
    if args.offline:
        from .context import BuildContext
        from .land_cover import _cover_polygons
        from .refresh_land_cover import cached_country_relations
        missing_relations = set()
        for key in config['details']:
            district = BuildContext(area(str(context.reference(f'{key}.json'))), args.cache, True)
            district.required_cover_ids = set()
            district.cover_fallback_eligible_ids = set()
            district.cover_preflight = True
            district.cover_fallback_relations = {}
            district.missing_cover_relations = []
            district.used_cover_fallback = set()
            list(_cover_polygons(district))
            missing_relations.update(district.missing_cover_relations)
            cover_missing[key] = district.missing_cover_relations
        cover_fallback = cached_country_relations(args.cache, missing_relations, sources['osm'])
        if missing_relations - cover_fallback[0].keys():
            raise ValueError(f'Offline country PBF lacks relation geometry: {sorted(missing_relations - cover_fallback[0].keys())}')
        print(f'Offline cover relation fallback: {len(cover_fallback[0])}/{len(missing_relations)}', flush=True)
    from .outdoor_advertising import assign_shelter_creatives, creative_catalog
    shelter_catalog = creative_catalog(context) if config.get("outdoor_advertising_file") else {}
    with TemporaryDirectory(prefix="detail-build-", dir=directory) as staging:
        configs, summaries = {}, []
        for key in config["details"]:
            config_path = context.reference(f"{key}.json")
            cfg = configs[key] = area(str(config_path))
            build(
                Namespace(config=str(config_path), cache=args.cache, offline=args.offline, output=staging,
                          cover_fallback=cover_fallback, cover_missing=cover_missing.get(key),
                          fountain_catalog=context.reference(config["fountains_file"]) if config.get("fountains_file") else None,
                          education_profile=context.reference(config["education_file"]) if config.get("education_file") else None,
                          fuel_profile=context.reference(config["fuel_stations_file"]) if config.get("fuel_stations_file") else None,
                          stage_cache=getattr(args, "stage_cache", None), no_stage_cache=getattr(args, "no_stage_cache", False),
                          stage_prune=False)
            )
            summaries.append(detail_summary(key, json.loads((Path(staging) / key / "scene.json").read_text()), cfg["bbox"],
                                            fabric_configured=fabric_configured(context, cfg, key)))
        # One owner scene per building, decided here, before any district scene is stored (detail_owners); the
        # owner keeps the best-evidenced description of each attribute group among the copies, and reviewed
        # restorations bring back the part of a removed copy that no other building covers.
        removed, ownership_rows = resolve_owners(summaries)
        from .city_massing import city_frame_of
        frame = city_frame_of(config)
        seam_config = config.get("detail_seams") or {}
        merged, merge_records = merge_copies(summaries, ownership_rows, frame.cell, seam_config.get("facade_fit"))
        restored, restore_records = restore_uncovered(summaries, removed, seam_config.get("restore_uncovered", []),
                                                      kept_outlines(summaries, removed, merged))
        open_ground = uncovered(summaries, {k: {i: r for i, r in v.items() if i not in restored.get(k, {})}
                                            for k, v in removed.items()},
                                kept_outlines(summaries, removed, merged)
                                + [shape(f["geometry"]) for v in restored.values() for f in v.values()])
        for key in config["details"]:
            cfg = configs[key]
            local = Path(staging) / key
            if (local / "stages.json").is_file():
                # Stage manifests of the districts: provenance beside the atlas, not referenced by its scene.
                (directory / "stages").mkdir(exist_ok=True)
                (local / "stages.json").replace(directory / "stages" / f"{key}.json")
            local_scene = json.loads((local / "scene.json").read_text())
            changed = key in removed or key in merged or key in restored
            if changed:
                updates = {}
                for feature in local_scene["buildings"]["features"]:
                    if feature["id"] in merged.get(key, {}):
                        props, geometry = merged[key][feature["id"]]
                        updates[feature["id"]] = dict(feature, geometry=geometry, properties=props)
                local_scene = apply_owners(local_scene, removed.get(key, {}), updates, restored.get(key))
                summaries[config["details"].index(key)] = detail_summary(key, local_scene, cfg["bbox"])
            for lamp in local_scene.get("street_lighting", {}).get("features", []):
                if lamp["properties"].get("buildingConflict"):
                    building_conflicts.setdefault(lamp["id"], lamp)
            for ad in local_scene.get("outdoor_advertising", {}).get("features", []):
                existing = local_ads.get(ad["id"])
                if existing is None or existing["properties"]["renderable"]:
                    local_ads[ad["id"]] = ad
            # Standalone cache entries need not carry the city artwork. Apply it at the
            # point of integration, independently of the order the districts were built.
            panels = assign_shelter_creatives(local_scene["geography"]["features"], shelter_catalog,
                                              missing_only=True)
            detail = store(directory, "detail-" + key, local_scene)
            manifest = json.loads((local / "sources.json").read_text())
            if changed:
                # The district build's receipt names the scene it wrote; the atlas stores it without the buildings
                # another scene owns, so the receipt records both checksums and every building left out.
                unfiltered = digest(local / "scene.json")
                if manifest["scene_sha256"] != unfiltered:
                    raise ValueError(f"Detailed scene checksum mismatch: {key}")
                manifest = dict(manifest, scene_sha256=detail["sha256"], building_ownership=dict(
                    rule="detail_owners: centroid owner scene, reviewed shells, overlapping twins",
                    district_scene_sha256=unfiltered,
                    removed=[{k: v for k, v in r.items() if k != "scene"} for r in ownership_rows
                             if r["scene"] == key and r["id"] not in restored.get(key, {})],
                    merged=[{k: v for k, v in r.items() if k != "scene"} for r in merge_records
                            if r["scene"] == key and r["id"] in merged.get(key, {})],
                    restored=[{k: v for k, v in r.items() if k != "scene"} for r in restore_records if r["scene"] == key]))
            if panels:
                if not changed and manifest["scene_sha256"] != digest(local / "scene.json"):
                    raise ValueError(f"Detailed scene checksum mismatch: {key}")
                manifest = dict(manifest, scene_sha256=detail["sha256"], shelter_creatives=dict(
                    added=panels, district_scene_sha256=digest(local / "scene.json")))
            if manifest["scene_sha256"] != detail["sha256"]:
                raise ValueError(f"Detailed scene checksum mismatch: {key}")
            receipts = store(directory, "sources-" + key, manifest)
            extra = {}
            if reference := local_scene.get("trafficNetwork"):
                from shutil import copyfile
                network_file = reference["file"]
                copyfile(local / network_file, directory / network_file)
                extra["trafficNetwork"] = reference
            details.append(
                dict(
                    id=key,
                    title=cfg["title"],
                    bbox=cfg["bbox"],
                    scene=detail["file"],
                    sha256=detail["sha256"],
                    sources=receipts,
                    **extra,
                )
            )
    seams = detail_seams_gate(config, summaries, [r for r in ownership_rows
                                                  if r["id"] not in restored.get(r["scene"], {})])
    seams.update(merged_buildings=sum(len(v) for v in merged.values()), restored=len(restore_records),
                 uncovered_m2=open_ground[0], uncovered_cases=open_ground[1][:20])
    print(f"Detail seams: {seams['merged_buildings']} kept buildings take attribute groups from another copy; "
          f"{len(restore_records)} reviewed restorations; {open_ground[0]} m2 of removed copies uncovered "
          f"({len(open_ground[1])} cases of 100 m2 and a quarter)", flush=True)
    scene = dict(
        version=2,
        kind="street-atlas",
        title=config["title"],
        bbox=config["bbox"],
        tiles=tiles,
        graph=graph,
        graph_binary=graph_binary,
        overview=store(directory, "overview", dict(roads=atlas.overview, hydrography=hydro)),
        details=details,
        journey=ride,
        access_checks=district_review(atlas, regions),
        study_sites=config.get("street_studies", []),
        sources=[
            OSM_SOURCE,
            *stop_sources,
            *water_refs,
            dict(
                name="Municipal traffic signals",
                url=config["traffic_signals"],
                license=config["signal_terms"],
            ),
            *[
                dict(name=k, url=sources[k]["url"], license=sources[k]["terms"])
                for k in ("districts", "gtfs")
            ],
        ],
        districts=[
            dict(
                id=p["NR"],
                name=p["SENIUNIJA"],
                center=list(poly.representative_point().coords[0]),
                bbox=poly.bounds,
                outline=mapping(poly.simplify(0.00018)),
            )
            for p, poly in regions
        ],
        stats=dict(
            features=dict(counts),
            signals=signal_stats,
            hydrography=dict(**water_coverage(hydro), registry=hydro.get("registryCoverage"), navigationSigns=hydro.get("navigationSignCount")),
            stop_districts=stop_districts,
            excluded_highways=dict(atlas.omitted),
            conditional_tags=dict(atlas.conditional),
            osm_snapshot=snapshot,
            graph_nodes=len(atlas.vertices),
            way_fragments=len(atlas.edges),
            turn_rules=len(atlas.rules),
            detail_seams=seams,
        ),
    )
    if config.get("street_lighting_file"):
        from .street_lighting import coverage, lighting_data
        lamps, gaps, refs, scene["clock"] = lighting_data(context)
        prepare(boundary)
        lamps = [building_conflicts.get(f["id"], f) for f in lamps if boundary.covers(Point(f["geometry"]["coordinates"]))]
        gaps = [g for g in gaps if boundary.covers(Point(g[:2]))]
        lamp_tiles = defaultdict(list)
        for f in lamps:
            x, y = f["geometry"]["coordinates"]
            lamp_tiles[math.floor((x-atlas.west)/.014), math.floor((y-atlas.south)/.009)].append(f)
        scene["lighting_tiles"] = []
        for (col, row), items in sorted(lamp_tiles.items()):
            xs, ys = zip(*(f["geometry"]["coordinates"] for f in items))
            scene["lighting_tiles"].append(dict(**store(directory, f"lighting-{col}-{row}", items),
                                                bbox=[min(xs), min(ys), max(xs), max(ys)]))
        scene["sources"].extend(refs)
        scene["stats"]["street_lighting"] = coverage(lamps, gaps)
        from shapely import points
        lamp_index = STRtree(points([f["geometry"]["coordinates"] for f in lamps]))
        gap_index = STRtree([Point(g[:2]) for g in gaps])
        scene["stats"]["lighting_districts"] = [
            dict(district=p["SENIUNIJA"], **coverage([lamps[i] for i in lamp_index.query(poly, predicate="covers")],
                                                    [gaps[i] for i in gap_index.query(poly, predicate="covers")]))
            for p, poly in regions]
    if config.get("outdoor_advertising_file"):
        from .outdoor_advertising import atlas_advertising
        streets = (f for tile in atlas.tiles.values() for f in tile)
        atlas_advertising(scene, context, streets, local_ads, paths["osm"], regions, boundary)
    if stop_sources:
        scene["platform_index"] = store(directory, "platforms", [
            [f["id"], f["properties"].get("name"), f["properties"].get("platformCode"), f["geometry"]["coordinates"]]
            for f in stops
        ])
    sign_source = config.get("sign_register")
    if sign_source:
        scene["sources"].append(
            dict(name="Road sign register", url=sign_source["url"], license=sign_source["terms"])
        )
    controls = Counter(
        (f["properties"]["kind"], f["properties"].get("evidence"))
        for tile in atlas.tiles.values()
        for f in tile
        if f["properties"]["kind"] in {"sign", "signal", "regulated"}
    )
    scene["stats"]["control_evidence"] = [
        {"kind": k, "status": s, "count": n} for (k, s), n in sorted(controls.items())
    ]
    if config.get("road_traffic_file"):
        from .road_traffic import compile_traffic
        scene["roadTraffic"] = compile_traffic(context)
        from .traffic_network import atlas_network
        network = atlas_network(context, atlas, snapshot)
        reference = store(directory, "traffic-network", network)
        scene["trafficNetwork"] = dict(**reference, version=1, stats=network["stats"],
                                       coverage=network["coverage"])
    if config.get("live_transit_inventory"):
        from .live_transit import write_service
        from .transit_match import match_timetable
        scene["liveTransit"] = match_timetable(context, args, directory, write_service(context, directory))
        from .transit_setbacks import derive as derive_setbacks
        if setbacks := derive_setbacks(directory, scene):
            scene["transitSetbacks"] = setbacks
    from .daylight import attach_daylight
    attach_daylight(context, scene)
    if config.get("fountains_file"):
        from .fountains import compile_fountains
        compile_fountains(context, scene)
    write_json(directory / "scene.json", scene)
    write_json(
        directory / "sources.json",
        dict(
            area=config["id"],
            bbox=config["bbox"],
            scene_sha256=digest(directory / "scene.json"),
            inputs=[context.records[k] for k in sorted(context.records)],
        ),
    )
    if not getattr(args, "no_stage_cache", False):
        from .stages import DEFAULT_CAP_BYTES, StageStore, default_root
        StageStore(getattr(args, "stage_cache", None) or default_root(context.cache)).prune(
            getattr(args, "stage_cache_cap", None) or DEFAULT_CAP_BYTES)
    pruned = prune(directory)
    print(
        f"{directory}/scene.json: {counts}, {len(tiles)} tiles; pruned {len(pruned['stale'])} stale files "
        f"({pruned['bytes'] / 1e6:.1f} MB), {pruned['kept']} referenced",
        flush=True,
    )
