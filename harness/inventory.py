"""Generate a citywide building, bridge and transport candidate inventory."""

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit

from pyproj import Transformer
from shapely import transform
from shapely.geometry import Point, box, shape
from shapely.ops import unary_union
from shapely.strtree import STRtree

from .architecture_discovery import mapped_channels, read_atlas, reconcile_atlas
from .districts import read_districts_geojson
from .context import BuildContext, ROOT, digest, write_json
from .inventory_osm import bridge_groups, bridge_modes, collect, names, normalized
from .inventory_transit import transit


TRANSPORT_PLACES = {
    "station": ("rail", "mapped railway station"),
    "halt": ("rail", "mapped railway stop"),
    "train_station": ("rail", "mapped railway station building"),
    "bus_station": ("bus", "mapped bus station"),
    "ferry_terminal": ("ferry", "mapped ferry terminal"),
    "aerodrome": ("air", "mapped airfield"),
    "terminal": ("air", "mapped air terminal"),
}


def build_inventory(args):
    config_path = ROOT / "configs" / f"{args.city}-inventory.json"
    config = json.loads(config_path.read_text())
    context = BuildContext(config, args.cache, args.offline)
    print(f"Reading inventory sources from {context.cache}", flush=True)
    acquired = {name: context.fetch(source["key"], source["url"])
                for name, source in config["sources"].items()}
    district_data = read_districts_geojson(acquired["districts"])
    districts = [(f["properties"]["SENIUNIJA"], shape(f["geometry"]).buffer(0))
                 for f in district_data["features"]]
    boundary = unary_union([geometry for _, geometry in districts])
    if not districts or boundary.is_empty or not boundary.is_valid:
        raise ValueError("Missing or unusable municipal boundary.")
    project = Transformer.from_crs(4326, 3346, always_xy=True).transform
    unproject = Transformer.from_crs(3346, 4326, always_xy=True).transform
    pilot, architecture, streetscape, pilot_receipts = read_pilot(config_path.parent)
    pinned_features = {osm_id(item["map"]): item["name"] for item in streetscape["frontages"]}
    atlas_source = config["sources"].get("architecture_atlas")
    atlas = read_atlas(acquired["architecture_atlas"], atlas_source["url"]) if atlas_source else []
    atlas_links = config.get("architecture_atlas_links", {})
    atlas_features = {atlas_links[e["url"]]["feature_id"]: e["name"] for e in atlas if e["url"] in atlas_links}
    places, bridge_ways = collect(acquired["osm"], boundary, pinned_features,
                                  {normalized(entry["name"]) for entry in atlas}, atlas_features)
    service, shapes, shape_routes = transit(acquired["gtfs"], config["service_date"], boundary,
                                            set(config["peak_hours"]))
    groups = bridge_groups(bridge_ways, project, unproject)
    routes = {route["id"]: route for route in service["routes"]}
    bridge_rows = bridge_candidates(groups, shapes, shape_routes, routes, project,
                                    box(*config["pilot_bbox"]), districts)
    source_rows = place_candidates(places, project) + bridge_rows
    for hub in service["stop_groups"]:
        if hub["platform_spread_degrees"] < .006 and hub["peak_boardable_trip_visits"] >= 40:
            source_rows.append(dict(id=hub["id"], name=hub["name"], aliases=[],
                                    kind="transit_stop_group", modes=hub["modes"],
                                    role="scheduled interchange" if len(hub["route_ids"]) >= 5 else "scheduled stop",
                                    location=hub["location"], sources=["gtfs"], feature_ids=hub["platform_ids"],
                                    scheduled_peak_trip_visits=hub["peak_boardable_trip_visits"]))
    candidates = curate(source_rows, config.get("reviews", []), districts, config["pilot_bbox"], project)
    atlas_index = reconcile_atlas(atlas, candidates, atlas_links)
    by_id = {item["id"]: item for item in candidates}
    for lead in config.get("recognition_leads", []):
        by_id[lead["candidate_id"]]["recognition_lead"] = lead
    for item in candidates:
        if item.get("discovery_sources") and not item.get("review"):
            item.update(decision="candidate", identity_tier="pending", identity_status="pending",
                        reason="The architectural atlas identifies a place to review for a distinctive exterior.")
    pilot_models = attach_pilot_models(candidates, config, pilot, architecture, streetscape)
    area_models, area_receipts = attach_area_models(candidates, config, config_path.parent)
    views_by_location = {(m["area_id"], m["view_id"]): m for m in
                         [*pilot_models["landmark_views"], *area_models]}
    for candidate in candidates:
        shared = candidate.get("review", {}).get("shared_view")
        if shared:
            owner = views_by_location[(shared["area_id"], shared["view_id"])]
            if owner["candidate_id"] != shared["candidate_id"] or candidate["id"] == shared["candidate_id"]:
                raise ValueError(f"Shared view has the wrong owner for {candidate['id']}")
            targets = owner.get("scene_ids") or [owner["scene_id"]]
            candidate.update(area_id=owner["area_id"], view_id=owner["view_id"], scene_ids=targets,
                             scene_id=targets[0], work_status=owner["work_status"])
    selections = {r["selection_source_id"]: r for r in config["reviews"] if "selection_source_id" in r}
    batches = [*config.get("previous_selections", []), config["selection_review"]]
    selection_history = [
        dict(date=batch["date"], candidates=[
            dict(source_id=key, candidate_id=selections[key]["id"], decision=selections[key]["decision"],
                 reason=selections[key]["reason"], references=selections[key]["references"])
            for key in batch["source_ids"]
        ]) for batch in batches
    ]
    next_queue = build_queue(candidates, config["next_queue"], channels=config.get("discovery_channels", []),
                             fill_vacancies=True)
    osm_timestamp = pbf_timestamp(acquired["osm"])
    manifest = dict(version=1, config_sha256=digest(config_path), city=config["city"], bounds=list(boundary.bounds),
                    municipal_boundary_crs="EPSG:4326", metric_analysis_crs="EPSG:3346",
                    osm_snapshot=osm_timestamp, pilot_catalogs=pilot_receipts, area_catalogs=area_receipts, sources=[
                        dict(context.records[source["key"]], source=name, terms=source["terms"])
                        for name, source in sorted(config["sources"].items())])
    coverage = dict(candidates=len(candidates), districts=len(districts), mapped_bridge_fragments=len(bridge_ways),
                    by_kind=dict(Counter(item["kind"] for item in candidates)),
                    by_district=dict(Counter(item["district"] for item in candidates)),
                    by_decision=dict(Counter(item["decision"] for item in candidates)),
                   by_identity_tier=dict(Counter(item["identity_tier"] for item in candidates)))
    pilot_bridges = [r for r in candidates if r["kind"] == "bridge" and r["pilot"]]
    known_fragments = set(config.get("pilot_bridge_source_ids", ()))
    actual_fragments = {key for bridge in pilot_bridges for key in bridge["feature_ids"]}
    coverage["pilot_bridge_reference_fragments"] = len(known_fragments)
    coverage["pilot_bridge_reference_unmatched"] = sorted(known_fragments - actual_fragments)
    compact = dict(version=1, city=config["city"], coverage=coverage, osm_snapshot=osm_timestamp,
                   scheduled_service_date=service["service_date"], scheduled_routes=len(routes),
                   scheduled_city_platforms=service["city_platform_count"],
                   seasonal_service=config["seasonal_service"],
                   observed_demand=config["observed_demand"], reviewed=[summary_row(r) for r in candidates if r.get("review")],
                   pilot_bridges=[summary_row(r) for r in pilot_bridges], pilot_models=pilot_models,
                   area_models=area_models, selection_review=selection_history[-1],
                   selection_history=selection_history, next_queue=next_queue)
    output = Path(args.output).resolve() / args.city
    write_json(output / "inventory.json", dict(compact, candidates=candidates))
    if atlas_source:
        write_json(output / "inventory-discovery.json", dict(
            version=1, source=atlas_source["url"], atlas=atlas_index,
            channels={channel: [r["id"] for r in candidates if channel in r.get("discovery_channels", [])]
                      for channel in config["discovery_channels"]}))
    write_candidate_index(output / "inventory-candidates.tsv", candidates)
    write_json(output / "inventory-summary.json", compact)
    write_json(output / "inventory-sources.json", manifest)
    write_json(output / "inventory-transit.json", dict(service, observed_demand=config["observed_demand"],
                                                       seasonal_service=config["seasonal_service"]))
    print(f"{output / 'inventory.json'}\n{len(candidates)} candidates, {len(districts)} districts, "
          f"{len(routes)} scheduled routes; SHA-256 {digest(output / 'inventory.json')}")


def write_candidate_index(path, candidates):
    fields = ("id", "name", "kind", "identity_tier", "district", "work_status")
    with NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", newline="", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", lineterminator="\n",
                                    extrasaction="ignore")
            writer.writeheader()
            writer.writerows(sorted(candidates, key=lambda row: row["id"]))
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def read_pilot(directory):
    pilot_path = directory / "pilot.json"
    pilot = json.loads(pilot_path.read_text())
    architecture_path = directory / pilot["architecture_file"]
    streetscape_path = directory / pilot["streetscapes_file"]
    return (pilot, json.loads(architecture_path.read_text()), json.loads(streetscape_path.read_text()),
            {path.name: digest(path) for path in (pilot_path, architecture_path, streetscape_path)})


def osm_id(url):
    return urlsplit(url).path.strip("/")


def attach_pilot_models(candidates, config, pilot, architecture, streetscape):
    by_id = {item["id"]: item for item in candidates}
    by_osm = {ref: item for item in candidates if "osm" in item["sources"] for ref in item["feature_ids"]}
    recipes = {item["recipe"]: item for item in architecture}
    by_target = {item["target"]: item for item in architecture}
    for item in candidates:
        item["work_status"] = "reviewed" if item.get("review") else "candidate"
    landmark_views = []
    for view in pilot["landmarks"]:
        key = view["id"]
        spec = config["pilot_model_links"][key]
        recipe = by_target[spec["target"]] if "target" in spec else recipes[spec["recipe"]]
        candidate = by_id.get(spec["candidate_id"])
        model = dict(area_id=pilot["id"], view_id=key, name=view["name"], scene_id=recipe["target"],
                     identity_tier=(candidate or {}).get("identity_tier", "C"),
                     work_status="built_in_pilot", references=[item["url"] for item in recipe["sources"]])
        if spec.get("additional_targets"):
            group = [recipe, *(by_target[k] for k in spec["additional_targets"])]
            model["scene_ids"] = [part["target"] for part in group]
            model["references"] = sorted({source["url"] for part in group for source in part["sources"]})
        link_pilot_model(candidate, model)
        landmark_views.append(model)
    frontages = []
    for frontage in streetscape["frontages"]:
        ref = osm_id(frontage["map"])
        model = dict(name=frontage["name"], family=frontage["family"], scene_id=frontage["target"],
                     source_id=ref, identity_tier="B", work_status="built_in_pilot",
                     references=[frontage["map"], *[streetscape["sources"][key]["url"] for key in frontage["sources"]]])
        candidate = by_osm.get(ref)
        link_pilot_model(candidate, model)
        if candidate:
            candidate["decision"] = "reusable_family"
            candidate["identity_status"] = "reviewed"
            candidate["reason"] = frontage["evidence"]
        frontages.append(model)
    components = []
    for key, candidate_id in sorted(config.get("pilot_component_links", {}).items()):
        recipe = recipes[key]
        candidate = by_id.get(candidate_id)
        model = dict(name=candidate["name"] if candidate else recipe.get("name", key),
                     scene_id=recipe["target"], work_status="built_in_pilot",
                     identity_tier=candidate["identity_tier"] if candidate else "pending",
                     references=[source["url"] for source in recipe["sources"]])
        link_pilot_model(candidate, model)
        components.append(model)
    return dict(landmark_views=landmark_views, frontages=frontages, components=components,
                unresolved=[model["scene_id"] for model in [*landmark_views, *frontages, *components]
                            if not model["candidate_id"]])


def link_pilot_model(candidate, model):
    model["candidate_id"] = candidate["id"] if candidate else None
    if candidate:
        candidate["work_status"] = "built_in_pilot"
        candidate["identity_tier"] = model["identity_tier"]
        candidate["scene_id"] = model["scene_id"]
        candidate["area_id"] = "pilot"
        candidate["scene_ids"] = model.get("scene_ids", [model["scene_id"]])


def attach_area_models(candidates, config, directory):
    """Resolve accepted area views to their individual landmarks or full frontage group."""
    by_id = {candidate["id"]: candidate for candidate in candidates}
    models, receipts = [], {}
    for area_id, links in config.get("area_model_links", {}).items():
        path = directory / f"{area_id}.json"
        area = json.loads(path.read_text())
        receipts[path.name] = digest(path)
        views = {v["id"]: v for v in area.get("landmarks", []) + area.get("street_views", []) + area.get("road_views", [])}
        references = {}
        from .architecture import architecture_catalogs
        for catalog, data in architecture_catalogs(area, lambda filename: directory / filename):
            receipts[catalog.name] = digest(catalog)
            references.update({r["target"]: [s["url"] for s in r["sources"]] for r in data})
        if "streetscapes_file" in area:
            catalog = directory / area["streetscapes_file"]
            receipts[catalog.name] = digest(catalog)
            data = json.loads(catalog.read_text())
            references.update({r["target"]: [r["map"], *[data["sources"][k]["url"] for k in r["sources"]]]
                               for r in data["frontages"]})
        for way in area.get("footbridge_decks", {}):
            references.setdefault(f"osm-way-{way}-footbridge-deck-0", []).append(f"https://www.openstreetmap.org/way/{way}")
        for road_view in [*area.get("road_views", []), *area.get("context_bridges", [])]:
            if ways := road_view.get("bridge_centerlines"):
                for way in ways:
                    references[f"osm-way-{way}-bridge-0"] = [f"https://www.openstreetmap.org/way/{way}"]
            if deck := road_view.get("road_deck"):
                outline = road_view["osm_bridge_outline"]
                ways = [outline, road_view["osm_bridge_way"], *deck.get("additional_ways", []),
                        *[member["way"] for member in deck.get("parallel_carriageways", [])], *deck["walkways"]]
                target = f"osm-way-{outline}-bridge-0"
                references.setdefault(target, []).extend(f"https://www.openstreetmap.org/way/{way}" for way in ways)
        for view_id, link in links.items():
            candidate = by_id[link["candidate_id"]]
            targets = link["targets"]
            if not targets or len(set(targets)) != len(targets) or candidate["work_status"].startswith("built_in_"):
                raise ValueError(f"Invalid model assignment: {candidate['id']}")
            refs = sorted({url for target in targets for url in references[target]})
            candidate.update(work_status="built_in_area", area_id=area_id, scene_ids=targets)
            if len(targets) == 1:
                candidate["scene_id"] = targets[0]
            models.append(dict(candidate_id=candidate["id"], area_id=area_id, view_id=view_id,
                               name=views[view_id]["name"], scene_ids=targets, references=refs,
                               identity_tier=candidate["identity_tier"], work_status=candidate["work_status"]))
    return models, receipts


def build_queue(candidates, priorities, corridor_limit=3, district_limit=6, channels=(), fill_vacancies=False):
    by_id = {item["id"]: item for item in candidates}
    if len(by_id) != len(candidates):
        raise ValueError("Candidate reconciliation produced duplicate IDs.")

    queue = []
    seen = set()
    for group in priorities:
        rows = []
        for candidate_id in group["candidates"]:
            if candidate_id not in by_id:
                raise ValueError(f"Unknown inventory queue candidate: {candidate_id}")
            if candidate_id in seen:
                raise ValueError(f"Duplicate inventory queue candidate: {candidate_id}")
            seen.add(candidate_id)
            item = by_id[candidate_id]
            if not item["work_status"].startswith("built_in_"):
                item["work_status"] = "queued"
                rows.append(queue_row(item))
        if rows:
            queue.append(dict(kind="curated", reason=group["reason"], candidates=rows))

    eligible = [item for item in candidates if not item["work_status"].startswith("built_in_")
                and not item.get("review", {}).get("selection_source_id")
                and item["id"] not in seen and item["name"] != "Unnamed bridge"
                and item.get("access_status") != "closed_or_restricted"
                and queue_references(item) and (review_rank(item)[0] < 4 or item.get("discovery_channels")
                                                or item.get("recognition_lead"))]
    built = Counter(item["district"] for item in candidates
                    if item["identity_tier"] == "C" and item["work_status"].startswith("built_in_"))
    reserved = []
    districts_used = set()
    corridor = []
    # Reserve one place for a documented city landmark, even outside the central pilot.
    leads = [r for r in eligible if r.get("recognition_lead") and
             (corridor_limit if r["pilot"] else district_limit)]
    if leads:
        landmark = min(leads, key=lambda r: (r["recognition_lead"]["priority"], r["id"]))
        reserved.append(landmark)
        if landmark["pilot"]:
            corridor.append(landmark)
        else:
            districts_used.add(landmark["district"])
    for channel in channels:
        choices = [item for item in eligible if channel in item.get("discovery_channels", [])
                   and item not in reserved and (
                       (item["pilot"] and len(corridor) < corridor_limit) or
                       (not item["pilot"] and len(districts_used) < district_limit
                        and item["district"] not in districts_used))]
        if not choices:
            continue
        def priority(item):
            if channel == "architecture_atlas":
                strength = 0 if item.get("architecture_review_note") else 1
            elif channel == "church":
                strength = (0 if item.get("discovery_sources") else
                            1 if item.get("mapped_church_building") else 2)
            else:
                strength = 0
            return strength, built[item["district"]], review_rank(item)
        chosen = min(choices, key=priority)
        reserved.append(chosen)
        if chosen["pilot"]:
            corridor.append(chosen)
        else:
            districts_used.add(chosen["district"])
    corridor.extend(sorted((r for r in eligible if r["pilot"] and r not in reserved),
                           key=review_rank)[:corridor_limit - len(corridor)])
    if corridor:
        for item in corridor:
            item["work_status"] = "suggested_review"
        queue.append(dict(kind="suggested_review", reason="Mapped city anchors in the active pilot corridor.",
                          candidates=[queue_row(item, "Check the mapped site's visibility and role in the pilot corridor.")
                                      for item in corridor]))
    # When the central corridor is exhausted, keep the batch full with distinct districts.
    if fill_vacancies:
        district_limit += corridor_limit - len(corridor)
    by_district = defaultdict(list)
    for item in sorted(eligible, key=review_rank):
        if not item["pilot"] and item["district"] not in districts_used:
            by_district[item["district"]].append(item)
    district_choices = [r for r in reserved if not r["pilot"]] + sorted((items[0] for items in by_district.values()),
                              key=lambda item: (built[item["district"]], review_rank(item)))
    if district_choices and district_limit:
        for item in district_choices[:district_limit]:
            item["work_status"] = "suggested_review"
        queue.append(dict(kind="suggested_review",
                          reason="One sourced candidate per district, starting with the fewest built C-tier objects.",
                          candidates=[queue_row(item, f"Check local identity and gameplay role. "
                                                f"Built C-tier objects in this district: {built[item['district']]}.")
                                      for item in district_choices[:district_limit]]))
    for priority, group in enumerate(queue, start=1):
        group["priority"] = priority
    return queue


def review_rank(item):
    if item.get("review") and item["identity_tier"] == "C":
        rank = 0
    elif item["kind"] in {"station", "halt", "bus_station", "ferry_terminal", "aerodrome", "terminal",
                          "cathedral", "castle", "museum", "theatre", "stadium", "townhall", "marketplace"}:
        rank = 1
    elif item["kind"] in {"bridge", "district_ensemble", "gallery", "manor", "monastery", "attraction"}:
        rank = 2
    elif item["kind"] in {"place_of_worship", "church", "sports_centre"}:
        rank = 3
    else:
        rank = 4
    return rank, normalized(item["name"]), item["id"]


def queue_references(item):
    references = item.get("review", {}).get("references", [])
    mapped = [f"https://www.openstreetmap.org/{ref}" for ref in item["feature_ids"][:1]
              if ref.startswith(("node/", "way/", "relation/"))]
    return list(dict.fromkeys([*references, *item.get("recognition_lead", {}).get("references", []),
                               *item.get("discovery_sources", []), *mapped]))


def queue_row(item, review_reason=None):
    row = {field: item[field] for field in ("id", "name", "district", "identity_tier")}
    row["reason"] = review_reason or item["reason"]
    row["references"] = queue_references(item)
    if item.get("recognition_lead"):
        row["significance"] = "city"
        row["significance_reason"] = item["recognition_lead"]["reason"]
    if item.get("discovery_channels"):
        row["discovery_channels"] = item["discovery_channels"]
    if item.get("architecture_review_note"):
        row["visual_cue"] = item["architecture_review_note"]
    if item.get("review"):
        row["visual_cue"] = item["review"]["visual_cue"]
    return row


def place_candidates(places, project):
    groups = defaultdict(list)
    for record in sorted(places, key=lambda row: row[0]):
        feature, point, tags, kind = record
        group_key = (kind, normalized(tags["name"]))
        groups[group_key].append((feature, point, tags, transform(point, project, interleaved=False)))
    result = []
    for (kind, _), records in sorted(groups.items()):
        clusters = []
        for record in records:
            cluster = next((items for items in clusters if record[3].distance(items[0][3]) <= 65), None)
            if cluster is None:
                clusters.append([record])
            else:
                cluster.append(record)
        for cluster in clusters:
            feature, point, tags, _ = cluster[0]
            labels = {alias for record in cluster for alias in names(record[2])}
            item = dict(id=f"osm/{feature}", name=tags.get("name:en") or tags["name"],
                        kind=kind, aliases=sorted(labels), location=[point.x, point.y],
                        sources=["osm"], feature_ids=sorted(record[0] for record in cluster), modes=[])
            signals = sorted({channel for _, _, t, _ in cluster for channel in mapped_channels(t)})
            if any(t.get("building") in {"church", "cathedral", "chapel"} for _, _, t, _ in cluster):
                item["mapped_church_building"] = True
            if signals:
                item["discovery_channels"] = signals
            addresses = {t["addr:street"] + " " + t["addr:housenumber"] for _, _, t, _ in cluster
                         if t.get("addr:street") and t.get("addr:housenumber")}
            if addresses:
                item["mapped_addresses"] = sorted(addresses)
            if kind in TRANSPORT_PLACES:
                mode, item["role"] = TRANSPORT_PLACES[kind]
                item["modes"] = [mode]
            result.append(item)
    return result


def bridge_candidates(groups, route_shapes, shape_routes, routes, project, pilot, districts):
    shape_ids = sorted(route_shapes.keys() & shape_routes.keys())
    metric_shapes = [transform(route_shapes[k], project, interleaved=False) for k in shape_ids]
    tree = STRtree(metric_shapes)
    candidates = []
    for point, group, _ in groups:
        label_sets = [names(tags) for _, _, tags in group]
        labels = sorted({name for group_names in label_sets for name in group_names})
        structure_labels = [tags.get("bridge:name") or tags.get("name")
                            for _, _, tags in group if tags.get("bridge:name") or
                            (tags.get("man_made") == "bridge" and tags.get("name"))]
        label = next(iter(structure_labels), labels[0] if labels else "Unnamed bridge")
        features = sorted(feature for feature, _, _ in group)
        modes = bridge_modes(group)
        route_ids = set()
        for _, geometry, tags in group:
            if geometry.geom_type != "LineString" or "highway" not in tags or "road" not in modes:
                continue
            line = transform(geometry, project, interleaved=False)
            if line.length < 24 or tags.get("highway") in {"footway", "path", "steps", "cycleway", "bridleway", "pedestrian"}:
                continue
            corridor = line.buffer(14)
            start, end = Point(line.coords[0]), Point(line.coords[-1])
            for i in tree.query(corridor, predicate="intersects"):
                trace = metric_shapes[i]
                if (trace.distance(start) <= 14 and trace.distance(end) <= 14
                        and trace.intersection(corridor).length >= line.length * .65):
                    route_ids.update(shape_routes[shape_ids[i]])
        decks = [geometry for _, geometry, _ in group if geometry.geom_type == "LineString" and not geometry.is_ring]
        endpoints = []
        if decks:
            main_deck = max(decks, key=lambda geometry: transform(geometry, project, interleaved=False).length)
            for x, y in (main_deck.coords[0], main_deck.coords[-1]):
                point_at_end = Point(x, y)
                district, assignment = district_name(point_at_end, districts)
                endpoints.append(dict(location=[round(x, 6), round(y, 6)], district=district,
                                      district_assignment=assignment))
            endpoints.sort(key=lambda endpoint: (-endpoint["location"][1], endpoint["location"][0]))
        status = "closed_or_restricted" if any(tags.get("access") == "no" for _, _, tags in group) and not route_ids else "mapped"
        candidates.append(dict(id=f"osm/{features[0]}", name=label, kind="bridge", aliases=labels,
                               location=[point.x, point.y], modes=modes, access_status=status,
                               scheduled_route_ids=sorted(route_ids),
                               scheduled_modes=sorted({routes[k]["mode"] for k in route_ids}),
                               endpoints=endpoints, sources=["osm", "gtfs"], feature_ids=features,
                               _pilot=any(pilot.intersects(geometry) for _, geometry, _ in group),
                               role="scheduled road crossing" if route_ids else "mapped crossing"))
    return candidates


def default_decision(item):
    if item["kind"] == "bridge" or item["kind"] in TRANSPORT_PLACES:
        return "adapted", "Mapped transport infrastructure supports simulation and may need a selected local model."
    if item["kind"] == "transit_stop_group":
        return "reusable_family", "Shared stop assets can represent repeated platforms while retaining schedule data."
    if item.get("discovery_channels"):
        return "candidate", "Verify the mapped site's architectural form and public entrance before choosing its model."
    if item["kind"] in {"cathedral", "museum", "theatre", "stadium", "townhall", "marketplace"}:
        return "candidate", "Verify silhouette and gameplay function before choosing a custom model."
    if item["kind"] in {"place_of_worship", "church", "school", "commercial", "office", "retail", "industrial"}:
        return "reusable_family", "Repeated form and use can share a family while preserving mapped location."
    return "background", "Keep mapped context and promote after local review if gameplay or silhouette warrants it."


def district_name(point, districts):
    name = next((name for name, polygon in districts if polygon.covers(point)), None)
    if name:
        return name, "within_municipal_polygon"
    return min(districts, key=lambda row: row[1].distance(point))[0], "nearest_municipal_polygon"


def summary_row(item):
    return {key: value for key, value in item.items() if key != "scheduled_route_ids"} | (
        {"scheduled_route_count": len(item["scheduled_route_ids"])} if "scheduled_route_ids" in item else {})


def curate(items, reviews, districts, pilot_bounds, project):
    pilot = box(*pilot_bounds)
    district_lookup = sorted(districts, key=lambda row: row[0])
    pending = {item["id"]: item for item in items}
    output = []
    for review in reviews:
        feature_ids = set(review.get("feature_ids", ()))
        point = Point(review["location"])
        explicit = [item for item in pending.values() if feature_ids.intersection(item["feature_ids"])]
        matching = [item for item in explicit if item["kind"] == review["kind"]]
        if not explicit:
            target = transform(point, project, interleaved=False)
            aliases = set(map(normalized, [review["name"], *review.get("aliases", [])]))
            nearby = [(transform(Point(item["location"]), project, interleaved=False).distance(target), item)
                      for item in pending.values() if item["kind"] == review["kind"]
                      and aliases.intersection(map(normalized, [item["name"], *item["aliases"]]))]
            if nearby:
                distance, nearest = min(nearby, key=lambda pair: (pair[0], pair[1]["id"]))
                if distance <= review.get("match_radius_m", 110):
                    matching = [nearest]
        choices = matching or explicit
        if choices:
            item = choices[0]
            others = [candidate for candidate in explicit if candidate is not item]
            for candidate in [item, *others]:
                del pending[candidate["id"]]
            item["feature_ids"] = sorted({key for candidate in [item, *others] for key in candidate["feature_ids"]})
            item["aliases"] = sorted({alias for candidate in [item, *others] for alias in candidate["aliases"]})
            for field in ("mapped_addresses", "discovery_channels"):
                merged = sorted({value for candidate in [item, *others] for value in candidate.get(field, [])})
                if merged:
                    item[field] = merged
            item["kind"] = review["kind"]
        else:
            if not any(poly.covers(point) for _, poly in district_lookup):
                raise ValueError(f"Reviewed place outside municipal coverage: {review['id']}")
            item = dict(kind=review["kind"], name=review["name"], location=review["location"], modes=[],
                        aliases=[], sources=[], feature_ids=[], match_status="catalog_only")
        update_review(item, review)
        output.append(item)
    output.extend(pending.values())
    for item in output:
        point = Point(item["location"])
        item["decision"], item["reason"] = (item["review"]["decision"], item["review"]["reason"]) if item.get(
            "review") else default_decision(item)
        item["district"], item["district_assignment"] = district_name(point, district_lookup)
        item["identity_tier"] = item.get("review", {}).get("identity_tier", {
            "reusable_family": "B", "background": "A"
        }.get(item["decision"], "pending"))
        item["identity_status"] = ("reviewed" if item.get("review") else
                                   "pending" if item["identity_tier"] == "pending" else "derived")
        item["pilot"] = item.pop("_pilot", pilot.covers(point))
        item["location"] = [round(coord, 6) for coord in item["location"]]
    return sorted(output, key=lambda item: item["id"])


def update_review(item, review):
    item["id"] = review["id"]
    item["aliases"] = sorted({*item["aliases"], item["name"], *review.get("aliases", [])} - {review["name"]})
    item["name"] = review["name"]
    item["review"] = {key: review[key] for key in ("decision", "reason", "references", "identity_tier", "visual_cue")}
    for key in ("selection_source_id", "shared_view", "significance", "significance_reason", "recognition_cues"):
        if key in review:
            item["review"][key] = review[key]
    for key in ("role", "related_places"):
        if key in review:
            item[key] = review[key]
    if "bank_labels_north_to_south" in review:
        for endpoint, label in zip(item.get("endpoints", ()), review["bank_labels_north_to_south"]):
            endpoint["bank"] = label
    item["sources"].append("local_review")
    if item["feature_ids"]:
        item["match_status"] = "source_match"


def pbf_timestamp(path):
    from osmium.io import Reader

    with Reader(str(path)) as reader:
        return reader.header().get("osmosis_replication_timestamp") or None
