"""Compare the street network in built scenes with a cached citywide OSM snapshot."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import osmium
from pyproj import Transformer
from shapely import transform
from shapely.geometry import LineString, Point, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .context import ROOT, BuildContext, area, digest, write_json
from .districts import read_districts_geojson
from .geography_osm import PATHS, ROADS


MATCH_TOLERANCE_M = 2
ROAD_ATTRIBUTES = ("mapped_width", "width_with_method", "mapped_lanes", "mapped_surface")


def street_class(highway):
    if highway in ROADS:
        return "road"
    if highway in PATHS:
        return "path"
    return None


class NetworkScanner(osmium.SimpleHandler):
    def __init__(self, boundary, project):
        super().__init__()
        self.boundary = boundary
        self.bounds = boundary.bounds
        self.project = project
        self.ways = []

    def way(self, feature):
        category = street_class(feature.tags.get("highway"))
        if category is None or feature.tags.get("area") == "yes":
            return
        coords = [(node.lon, node.lat) for node in feature.nodes if node.location.valid()]
        if len(coords) != len(feature.nodes) or len(coords) < 2:
            return
        west, south, east, north = self.bounds
        if (min(lon for lon, _ in coords) > east or max(lon for lon, _ in coords) < west
                or min(lat for _, lat in coords) > north or max(lat for _, lat in coords) < south):
            return
        line = LineString(coords).intersection(self.boundary)
        if line.length:
            self.ways.append((feature.id, category, transform(line, self.project, interleaved=False)))


def road_attributes(props):
    return {
        "mapped_width": props.get("widthStatus") == "observed" and bool(props.get("width")),
        "width_with_method": props.get("widthStatus") in {"observed", "derived", "estimated"}
        and bool(props.get("width")),
        "mapped_lanes": props.get("lanes") is not None,
        "mapped_surface": bool(props.get("surface")),
    }


def bundle_features(scene, directory):
    if scene.get("kind") == "street-atlas":
        for tile in scene["tiles"]:
            path = directory / tile["file"]
            if digest(path) != tile["sha256"]:
                raise ValueError(f"Street tile checksum mismatch: {path.name}")
            yield from json.loads(path.read_text())
    else:
        yield from scene["geography"]["features"]


def read_build(config, build_root, project):
    directory = build_root / config["id"]
    scene_path = directory / "scene.json"
    bounds = transform(box(*config["bbox"]), project, interleaved=False)
    configured_view_ids = [item["id"] for item in config.get("road_views", [])]
    record = {"id": config["id"], "title": config["title"], "bbox": config["bbox"],
              "build_status": "unbuilt", "configured_street_view_ids": configured_view_ids,
              "street_view_ids": [],
              "missing_street_view_ids": configured_view_ids}
    if not scene_path.is_file():
        return record, bounds, {}
    manifest_path = directory / "sources.json"
    if not manifest_path.is_file():
        raise ValueError(f"Missing source manifest for built area {config['id']}. Rebuild the scene.")
    manifest = json.loads(manifest_path.read_text())
    scene = json.loads(scene_path.read_text())
    checksum = digest(scene_path)
    if (scene["bbox"] != config["bbox"] or manifest["bbox"] != config["bbox"]
            or manifest["area"] != config["id"] or manifest["scene_sha256"] != checksum):
        raise ValueError(f"Scene, manifest or current bounds disagree for area {config['id']}. Rebuild the scene.")
    grouped = defaultdict(list)
    for feature in bundle_features(scene, directory):
        props = feature["properties"]
        osm_id = props.get("osmId")
        category = street_class(props.get("highway"))
        geometry = feature["geometry"]
        if osm_id is None or category is None or geometry["type"] not in {"LineString", "MultiLineString"}:
            continue
        band = transform(shape(geometry), project, interleaved=False).buffer(MATCH_TOLERANCE_M)
        if not bounds.covers(band):
            band = band.intersection(bounds)
        grouped[(osm_id, category, "scene_matched")].append(band)
        if category == "road":
            for attribute, present in road_attributes(props).items():
                if present:
                    grouped[(osm_id, category, attribute)].append(band)
    street_view_ids = [item["id"] for item in scene.get("road_views", [])]
    record.update(build_status="verified_bundle", scene_sha256=checksum,
                  source_manifest_sha256=digest(manifest_path),
                  street_view_ids=street_view_ids,
                  missing_street_view_ids=[view for view in configured_view_ids if view not in street_view_ids])
    if "street_lighting" in scene.get("metrics", {}):
        record["street_lighting"] = scene["metrics"]["street_lighting"]
    if "outdoor_advertising" in scene.get("metrics", {}):
        record["outdoor_advertising"] = scene["metrics"]["outdoor_advertising"]
    if traffic := scene.get("trafficNetwork"):
        path = directory / traffic["file"]
        if digest(path) != traffic["sha256"]:
            raise ValueError(f"Traffic network checksum mismatch: {path.name}")
        record["traffic_simulation"] = traffic
    if scene.get("kind") == "street-atlas":
        record["atlas_stats"] = scene["stats"]
        record["access_checks"] = scene["access_checks"]
        record["stop_districts"] = scene["stats"].get("stop_districts", [])
    return record, bounds, grouped


def new_metrics():
    return {
        "road": dict.fromkeys(("baseline", "scene_matched", "unmatched", "unmatched_ways", *ROAD_ATTRIBUTES), 0.0),
        "path": dict.fromkeys(("baseline", "scene_matched", "unmatched", "unmatched_ways"), 0.0),
    }


def add_line(metrics, category, line, bands):
    row = metrics[category]
    length = line.length
    if not length:
        return
    row["baseline"] += length
    band = bands.get("scene_matched")
    remaining = length if band is None else 0 if band.covers(line) else line.difference(band).length
    row["unmatched"] += remaining
    row["unmatched_ways"] += int(remaining > 0)
    row["scene_matched"] += length - remaining
    for field in ROAD_ATTRIBUTES if category == "road" else ():
        band = bands.get(field)
        if band is not None:
            row[field] += length if band.covers(line) else line.intersection(band).length


def summarize(metrics):
    summary = {}
    for category, values in metrics.items():
        total = values["baseline"]
        matched = values["scene_matched"]
        summary[category] = {
            **{f"{field}_km": round(length / 1000, 3) for field, length in values.items() if field not in {"unmatched","unmatched_ways"}},
            "remaining_m": values["unmatched"],
            "unmatched_ways": int(values["unmatched_ways"]),
            "remaining_km": round(values["unmatched"] / 1000, 3),
            "matched_pct": round(min(matched / total, 1) * 100, 2) if total else None,
        }
    return summary


def index_bands(area_groups):
    grouped = defaultdict(list)
    for groups in area_groups:
        for key, bands in groups.items():
            grouped[key].extend(bands)
    index = defaultdict(dict)
    for (osm_id, category, field), bands in grouped.items():
        index[osm_id, category][field] = bands[0] if len(bands) == 1 else unary_union(bands)
    return index


def measure(ways, districts, builds):
    district_tree = STRtree(districts)
    district_metrics = [new_metrics() for _ in districts]
    area_bands = [index_bands([groups]) for _, groups in builds]
    city_bands = index_bands(groups for _, groups in builds)
    area_metrics = [new_metrics() for _ in builds]
    city_metrics = new_metrics()

    for osm_id, category, line in ways:
        key = (osm_id, category)
        bands = city_bands.get(key, {})
        add_line(city_metrics, category, line, bands)
        for index in district_tree.query(line, predicate="intersects"):
            part = line.intersection(districts[index])
            add_line(district_metrics[index], category, part, bands)
        for index, (polygon, _) in enumerate(builds):
            if line.intersects(polygon):
                part = line.intersection(polygon)
                add_line(area_metrics[index], category, part, area_bands[index].get(key, {}))

    return summarize(city_metrics), district_metrics, area_metrics


def city_areas(directory, boundary):
    for path in sorted(directory.glob("*.json")):
        candidate = json.loads(path.read_text())
        if not isinstance(candidate, dict) or not {"id", "title", "bbox"} <= candidate.keys():
            continue
        config = area(str(path))
        if boundary.intersection(box(*config["bbox"])).area:
            yield config


def traffic_district_coverage(network, districts):
    tree = STRtree(districts)
    counts = [Counter() for _ in districts]
    for lane in network["lanes"]:
        point = LineString(lane["coordinates"]).interpolate(.5, normalized=True)
        for i in tree.query(point, predicate="covered_by"):
            counts[i]["lane_segments"] += 1
    for collection in ("controls", "crossings", "platforms"):
        for feature in network[collection]:
            for i in tree.query(Point(feature["xy"]), predicate="covered_by"):
                counts[i][collection] += 1
                if feature["lanes"]:
                    counts[i]["bound_" + collection] += 1
    return [dict(count) for count in counts]


def build_coverage(args):
    config_path = ROOT / "configs" / f"{args.city}-street-coverage.json"
    config = json.loads(config_path.read_text())
    inventory_path = config_path.parent / config["inventory"]
    inventory = json.loads(inventory_path.read_text())
    context = BuildContext(inventory, args.cache, args.offline)
    sources = {}
    for name in ("districts", "osm"):
        source = inventory["sources"][name]
        sources[name] = context.fetch(source["key"], source["url"])
    districts = read_districts_geojson(sources["districts"])["features"]
    districts.sort(key=lambda feature: feature["properties"]["NR"])
    polygons = [shape(feature["geometry"]).buffer(0) for feature in districts]
    boundary = unary_union(polygons)
    if not polygons or boundary.is_empty or not boundary.is_valid:
        raise ValueError("Missing or unusable municipal boundary.")
    project = Transformer.from_crs(4326, 3346, always_xy=True).transform
    configurations = list(city_areas(config_path.parent, boundary))
    builds = [read_build(item, Path(args.builds), project) for item in configurations]
    if len({record["id"] for record, _, _ in builds}) != len(builds):
        raise ValueError("Each coverage area must have a distinct ID.")
    scanner = NetworkScanner(boundary, project)
    scanner.apply_file(str(sources["osm"]), locations=True, idx="flex_mem")
    project_districts = [transform(polygon, project, interleaved=False) for polygon in polygons]
    city, district_metrics, area_metrics = measure(
        scanner.ways, project_districts, [(bounds, groups) for _, bounds, groups in builds],
    )
    checks = {row["district"]: row for record, _, _ in builds for row in record.get("access_checks", [])}
    stops = {row["district"]: row for record, _, _ in builds for row in record.pop("stop_districts", [])}
    lighting = {row["district"]: row for record, _, _ in builds for row in record.get("atlas_stats", {}).get("lighting_districts", [])}
    advertising = {row["district"]: row for record, _, _ in builds
                   for row in record.get("atlas_stats", {}).get("advertising_districts", [])}
    for row in stops.values():
        row["municipal_gtfs_match_percent"] = (
            round(100 * row["municipal_gtfs"] / row["municipal"], 1) if row["municipal"] else None
        )
    simulation = next((record["traffic_simulation"] for record, _, _ in builds
                       if record["id"] == args.city and "traffic_simulation" in record), None)
    if simulation:
        network = json.loads((Path(args.builds) / args.city / simulation["file"]).read_text())
        simulated_districts = traffic_district_coverage(network, polygons)
    else:
        simulated_districts = [{} for _ in districts]
    district_rows = []
    for feature, metrics, traffic in zip(districts, district_metrics, simulated_districts, strict=True):
        props = feature["properties"]
        status = "scene_partially_measured" if any(row["scene_matched"] for row in metrics.values()) else "baseline_only"
        if all(metrics[c]["baseline"] and not metrics[c]["unmatched_ways"] for c in metrics):
            status = "matched"
        district_rows.append({"id": props["NR"], "name": props["SENIUNIJA"], "coverage_status": status,
                              "network": summarize(metrics),
                              **({"traffic_simulation": traffic} if traffic else {}),
                              **({"street_lighting": lighting[props["SENIUNIJA"]]} if props["SENIUNIJA"] in lighting else {}),
                              **({"outdoor_advertising": advertising[props["SENIUNIJA"]]}
                                 if props["SENIUNIJA"] in advertising else {}),
                              **({"transport_stops": stops[props["SENIUNIJA"]]} if props["SENIUNIJA"] in stops else {}),
                              **({"traffic_controls": checks[props["SENIUNIJA"]]["controls"],
                                  "access_probe_node": checks[props["SENIUNIJA"]]["junction"]}
                                 if props["SENIUNIJA"] in checks else {})})
    area_rows = [dict(record, network=summarize(metrics))
                 for (record, _, _), metrics in zip(builds, area_metrics, strict=True)]
    with osmium.io.Reader(str(sources["osm"])) as reader:
        osm_snapshot = reader.header().get("osmosis_replication_timestamp") or None
    report = {
        "version": 1,
        "city": inventory["city"],
        "scope": "Union of municipal district polygons",
        "metric_crs": "EPSG:3346",
        "boundary_crs": "EPSG:4326",
        "osm_snapshot": osm_snapshot,
        "match_tolerance_m": MATCH_TOLERANCE_M,
        "status": "Derived",
        "config_sha256": digest(config_path),
        "inventory_config_sha256": digest(inventory_path),
        "sources": [dict(context.records[inventory["sources"][name]["key"]], source=name,
                         terms=inventory["sources"][name]["terms"]) for name in sources],
        "city_network": city,
        "districts": district_rows,
        "configured_areas": area_rows,
        "method": {
            "baseline": "Length of mapped OSM road and path ways with supported highway classes, split by district. "
                        "Includes links, service ways and mapped crossings on highway ways. Excludes areas, "
                        "other highway classes and ways with incomplete coordinates. Access restrictions are not evaluated.",
            "scene_matched": "Baseline length within 2 m of same-ID, same-class scene linework, "
                             "within the matching built area bounds. Overlapping builds count once at city level.",
            "traffic_simulation": "Configured simulation coverage only. Lane segments are attributed by their "
                                  "midpoint and controls, crossings and platforms by their point. Counts are "
                                  "independent of matched mapped kilometres and recognition.",
            "limits": "Separate carriageways count separately. Shared boundary stretches can occur in multiple "
                      "district rows. Scene and baseline OSM snapshots can differ. These totals describe mapped "
                      "linework and its attributes. Recognition, routing and service require separate checks.",
        },
    }
    output = Path(args.output) / args.city / "street-coverage.json"
    write_json(output, report)
    print(f"{output}\n{len(districts)} districts; {city['road']['baseline_km']:.3f} km of mapped roads, "
          f"{city['road']['scene_matched_km']:.3f} km matched to scenes")
