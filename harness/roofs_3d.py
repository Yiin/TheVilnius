"""Vilnius municipal 3D roofs (Pastatai_3D, I3S 1.10) as VT36 roof meshes matched to Tyaicoon building ids.

Run on its own: `python -m harness.roofs_3d --district senamiestis [--out DIR] [--offline] [--cache DIR]`.
`render_assets.py` calls `build_roofs(...)` or `main(argv)`.

Every download (layer, node pages, raw geometry buffer, attribute columns, massing outlines, district borders) goes
through BuildContext.fetch under CITY_CACHE/roofs-3d/, so each file has a receipt with its SHA-256 and --offline
replays them without network. Only the 815 leaf nodes are read: a leaf holds every building once at full detail.

Pipeline: decode leaf -> per building roof triangles, footprint (EPSG:3346) and finish columns -> match footprints
to the Tyaicoon massing outlines in EPSG:3346 -> check the vertical reference -> pack one VT36 file per leaf.

Leaf file (little endian), sections 4-byte aligned:
  header  `<4sHHIIIIIdddI` (56 B): "VRFS", version, vertex stride (36), vertices, indices, buildings, I3S leaf node,
          reserved, origin x, y, z (float64 city metres, x east, y up from the massing datum, z south), reserved.
  buildings `<IIIHHBBHHH` (24 B each): featureKey (CRC-32 of the Tyaicoon id), first index, index count, wall slot
          (0xFFFF = no override), roof slot, roof class, flags, roof rise dm, overlap permille, reserved.
  vertices VT36 (contract.js VT36_LAYOUT), positions relative to the origin; then uint32 indices.
Building flags: 1 roof slot taken from the roof class (cover unknown), 2 wall finish unmapped, 4 eave-to-ridge rise
differs from the source column, 8 heights anchored to the massing eave (vertical reference failed).
The JSON beside each leaf lists id, source ids, finishes, slots and the massing chunk reference per building.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import sys
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urljoin

import numpy as np

from .context import DEFAULT_CACHE, ROOT, BuildContext, write_json
from .districts import normalize_name, read_districts_geojson
from .tree_crowns import Frame

CONFIG = ROOT / "configs" / "vilnius-roofs-3d.json"
MAGIC = b"VRFS"
VERSION = 1
HEADER = struct.Struct("<4sHHIIIIIdddI")
BUILDING = struct.Struct("<IIIHHBBHHH")
assert HEADER.size == 56 and BUILDING.size == 24
VT36 = np.dtype({"names": ["pos", "nrm", "uv", "slot", "flags", "tint", "key"],
                 "formats": ["<3f4", "<2i2", "<2f4", "<u2", "<u2", "4u1", "<u4"],
                 "offsets": [0, 12, 16, 24, 26, 28, 32], "itemsize": 36})
NO_OVERRIDE = 0xFFFF
ROOF_DEFAULT, WALL_UNMAPPED, RISE_MISMATCH, LOCAL_HEIGHT = 1, 2, 4, 8
ATTRIBUTE_TYPES = {"Int16": "<i2", "UInt16": "<u2", "Int32": "<i4", "UInt32": "<u4", "Float32": "<f4",
                   "Float64": "<f8"}


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------------------------------------------ finishes

def slot_table(config, which):
    """Normalised finish text -> slot. A text listed for two slots, or as mapped and unmapped, is a config error."""
    table = {}
    for slot, names in config["slots"][which].items():
        for name in names:
            key = normalize_name(name)
            if key in table:
                raise ValueError(f"Finish {name!r} is listed twice for {which}.")
            table[key] = int(slot)
    for name in config["unmapped_values"]:
        if normalize_name(name) in table:
            raise ValueError(f"Finish {name!r} is both mapped and unmapped.")
    return table


def finish_slot(text, table):
    """Slot for a source finish, or None when the finish is blank, unknown or has no material."""
    return table.get(normalize_name(text or ""))


# ------------------------------------------------------------------------------------------------ I3S decoding

def decode_attribute(data, info):
    """One I3S binary attribute column (attributeStorageInfo entry `info`) -> list. Strings carry a byte-count array."""
    (count,) = struct.unpack_from("<I", data, 0)
    if "objectIds" in info:
        return np.frombuffer(data, "<u4", count, 4).tolist()
    values = info["attributeValues"]
    if values["valueType"] == "String":
        counts = np.frombuffer(data, "<u4", count, 8)
        offset, out = 8 + 4 * count, []
        for size in counts.tolist():
            out.append(data[offset:offset + size].split(b"\0", 1)[0].decode("utf-8"))
            offset += size
        if offset > len(data):
            raise ValueError("String attribute column is shorter than its byte counts.")
        return out
    dtype = np.dtype(ATTRIBUTE_TYPES[values["valueType"]])
    start = -(-4 // dtype.itemsize) * dtype.itemsize  # values align to their own size after the 4-byte count
    if len(data) < start + count * dtype.itemsize:
        raise ValueError("Numeric attribute column is shorter than its count.")
    return np.frombuffer(data, dtype, count, start).tolist()


def decode_geometry(data):
    """Raw I3S buffer (position, normal, uv0, color, then per-feature id and face range) -> positions, ids, ranges.

    Positions are float32 (lon offset deg, lat offset deg, z offset m) from the node centre; triangles are consecutive
    vertex triples; a face range is the inclusive first and last triangle of a feature.
    """
    vertices, features = struct.unpack_from("<II", data, 0)
    size = 8 + vertices * (12 + 12 + 8 + 4) + features * 16
    if vertices % 3 or len(data) != size:
        raise ValueError(f"Geometry buffer length {len(data)} does not match {vertices} vertices and {features} features.")
    position = np.frombuffer(data, "<f4", vertices * 3, 8).reshape(vertices, 3)
    at = 8 + vertices * 36
    ids = np.frombuffer(data, "<u8", features, at)
    ranges = np.frombuffer(data, "<u4", features * 2, at + features * 8).reshape(features, 2)
    return position, ids, ranges


def check_layer(layer, config):
    """Fail loudly when the live layer no longer matches the geometry layout this decoder reads."""
    store, source = layer["store"], config["source"]
    schema = store["defaultGeometrySchema"]
    if store.get("version") != source["i3s_version"] or layer.get("layerType") != "3DObject":
        raise ValueError(f"Pastatai_3D is not I3S {source['i3s_version']} 3DObject: {store.get('version')}.")
    if not str(store.get("vertexCRS", "")).endswith("/4326"):
        raise ValueError("Pastatai_3D vertices are no longer EPSG:4326 offsets.")
    if schema["ordering"] != ["position", "normal", "uv0", "color"] or schema["geometryType"] != "triangles" \
            or schema["topology"] != "PerAttributeArray" or schema["featureAttributeOrder"] != ["id", "faceRange"]:
        raise ValueError("Pastatai_3D geometry layout changed; the raw buffer decoder needs an update.")
    names = {a["name"]: a for a in layer["attributeStorageInfo"]}
    missing = [n for n in source["fields"].values() if n not in names]
    if missing:
        raise ValueError(f"Pastatai_3D lost attribute columns: {missing}")
    return {role: names[name] for role, name in source["fields"].items()}


# ------------------------------------------------------------------------------------------------ fetching

def fetch_json(context, key, url):
    return json.loads(context.fetch(key, url).read_text(encoding="utf-8"))


def read_leaves(context, config, layer):
    """Leaf nodes (no children, with a mesh): node index, resource id, centre and a bounding radius in metres."""
    base, size = config["source"]["layer_url"], layer["nodePages"]["nodesPerPage"]
    leaves, page, need = [], 0, 1
    while page * size < need:
        data = fetch_json(context, f"roofs-3d/nodepages/{page}.json", f"{base}/nodepages/{page}?f=json")
        for node in data["nodes"]:
            need = max([need, node["index"] + 1, *[c + 1 for c in node.get("children", [])]])
            mesh = node.get("mesh")
            if mesh and not node.get("children"):
                obb = node["obb"]
                leaves.append(dict(node=node["index"], resource=mesh["geometry"]["resource"],
                                   attribute=mesh["attribute"]["resource"], centre=obb["center"],
                                   radius_m=math.sqrt(sum(h * h for h in obb["halfSize"])),
                                   vertices=mesh["geometry"]["vertexCount"], features=mesh["geometry"]["featureCount"]))
        page += 1
    return leaves


def leaf_touches(leaf, bbox):
    """True when the leaf's bounding sphere meets the lon/lat bbox [w, s, e, n]."""
    lon, lat = leaf["centre"][:2]
    pad_lat = leaf["radius_m"] / 111132
    pad_lon = leaf["radius_m"] / (111320 * math.cos(math.radians(lat)))
    return bbox[0] - pad_lon <= lon <= bbox[2] + pad_lon and bbox[1] - pad_lat <= lat <= bbox[3] + pad_lat


def fetch_leaf(context, config, columns, leaf):
    """Fetch (or replay) one leaf's geometry and the attribute columns it needs; returns decoded arrays and columns."""
    base, buffer = config["source"]["layer_url"], config["source"]["geometry_buffer"]
    geometry = context.fetch(f"roofs-3d/nodes/{leaf['resource']}/geometries/{buffer}.bin",
                             f"{base}/nodes/{leaf['resource']}/geometries/{buffer}").read_bytes()
    values = {}
    for role, info in columns.items():
        path = context.fetch(f"roofs-3d/nodes/{leaf['attribute']}/attributes/{info['key']}.bin",
                             f"{base}/nodes/{leaf['attribute']}/attributes/{info['key']}/0")
        values[role] = decode_attribute(path.read_bytes(), info)
    position, ids, ranges = decode_geometry(geometry)
    if any(len(v) != len(ids) for v in values.values()):
        raise ValueError(f"Leaf {leaf['node']}: attribute columns do not match its {len(ids)} features.")
    return position, ranges, values


# ------------------------------------------------------------------------------------------------ footprints

def decode_massing(data, chunk_bbox):
    """m1 chunk -> per object outer ring (city metres x, z), base and eave in metres. Layout: docs/MASSING-FORMAT.md."""
    magic, _version, _layer, _r, _col, _row, n, nv, _nt, nr = struct.unpack_from("<4sHBBiiIIII", data)
    if magic != b"VTMS":
        raise ValueError("Not a massing chunk.")
    record = struct.Struct("<HHBBBBh3B3BHhhBBI")
    objects = [record.unpack_from(data, 32 + i * record.size) for i in range(n)]
    offset = 32 + n * record.size
    rings = np.frombuffer(data, "<u2", nr, offset).tolist()
    offset += 2 * nr + (-(offset + 2 * nr) % 4)
    verts = np.frombuffer(data, "<i2", nv * 3, offset).reshape(nv, 3)
    cx, cz = (chunk_bbox[0] + chunk_bbox[2]) / 2, (chunk_bbox[1] + chunk_bbox[3]) / 2
    out, ring_at, vert_at = [], 0, 0
    for obj in objects:
        vcount, ring_count, roof_class, base, eave = obj[0], obj[2], obj[3], obj[6], obj[13]
        first = rings[ring_at]
        ring = verts[vert_at:vert_at + first]
        out.append(dict(ring=[(cx + x / 10, cz + z / 10) for x, z, _y in ring.tolist()], base_m=base / 10,
                        eave_m=eave / 10, roof_class=roof_class))
        ring_at += ring_count
        vert_at += vcount
    return out


def load_footprints(context, config, city_bbox):
    """Tyaicoon building outlines (id, ring, base, eave) from the massing m1 chunks that meet the city-metre bbox."""
    spec = config["footprints"]
    index = fetch_json(context, "roofs-3d/massing/index.json", spec["index_url"])
    found = []
    for chunk in index["chunks"]:
        b, entry = chunk["bbox"], chunk.get(spec["layer"])
        if not entry or b[2] < city_bbox[0] or b[0] > city_bbox[2] or b[3] < city_bbox[1] or b[1] > city_bbox[3]:
            continue
        data = context.fetch(f"roofs-3d/massing/{entry['file']}", urljoin(spec["index_url"], entry["file"])).read_bytes()
        props = fetch_json(context, f"roofs-3d/massing/{chunk['props']['file']}",
                           urljoin(spec["index_url"], chunk["props"]["file"]))
        objects = decode_massing(data, b)
        if len(props["ids"]) != len(objects):
            raise ValueError(f"Massing chunk {chunk['key']}: {len(props['ids'])} ids for {len(objects)} objects.")
        for i, (obj, fid) in enumerate(zip(objects, props["ids"])):
            found.append(dict(obj, id=fid, chunk=(chunk["column"], chunk["row"]), index=i))
    return found, index


def district_polygon(context, config, name):
    from shapely import union_all
    from shapely.geometry import shape
    data = read_districts_geojson(context.fetch("roofs-3d/districts.geojson", config["districts_url"]))
    want = normalize_name(name)
    parts = [shape(f["geometry"]) for f in data["features"] if normalize_name(f["properties"]["SENIUNIJA"]) == want]
    if not parts:
        raise ValueError(f"Unknown district: {name}")
    return union_all(parts)


# ------------------------------------------------------------------------------------------------ geometry

def classify_roof(nz, azimuth_deg, area, config):
    """Roof class from triangle slopes. shortcut: pyramid and dome are never produced (hip and mixed stand in), upgrade
    when the loader needs the difference."""
    cfg = config["roof"]
    classes = config["roof_class"]
    slope = np.degrees(np.arccos(np.clip(nz, -1, 1)))
    sloped = slope > cfg["flat_slope_deg"]
    total, sloped_area = area.sum(), area[sloped].sum()
    if total <= 0 or sloped_area <= 0:
        return classes["flat"]
    if (total - sloped_area) / total > 0.3:
        return classes["mixed"]
    bins = int(round(360 / cfg["azimuth_bin_deg"]))
    weight = np.zeros(bins)
    np.add.at(weight, (azimuth_deg[sloped] // cfg["azimuth_bin_deg"]).astype(int) % bins, area[sloped])
    big = weight / sloped_area >= cfg["min_cluster_share"]
    runs = int(sum(big[i] and not big[i - 1] for i in range(bins))) if not big.all() else 1
    return {1: classes["shed"], 2: classes["gable"]}.get(runs, classes["hip"])


def analyse_leaf(position, ranges, values, leaf, config, to_3346):
    """Decode one leaf into per-building dicts: footprint polygon in EPSG:3346 plus roof triangles in lon/lat/z."""
    import shapely
    cfg = config["roof"]
    lon = leaf["centre"][0] + position[:, 0].astype(np.float64)
    lat = leaf["centre"][1] + position[:, 1].astype(np.float64)
    z = leaf["centre"][2] + position[:, 2].astype(np.float64)
    east, north = to_3346(lon, lat)
    xyz = np.stack([east, north, z], axis=1).reshape(-1, 3, 3)
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    length = np.linalg.norm(cross, axis=1)
    normal = cross / np.where(length > 1e-12, length, 1)[:, None]
    lonlatz = np.stack([lon, lat, z], axis=1).reshape(-1, 3, 3)
    out = []
    for i, (a, b) in enumerate(ranges.tolist()):
        sl = slice(a, b + 1)
        n, up, area = normal[sl], normal[sl][:, 2], length[sl] / 2
        roof = (up >= cfg["min_normal_up"]) & (area > 1e-6)
        flat_or_floor = (np.abs(up) >= cfg["min_normal_up"]) & (area > 1e-6)
        row = {role: col[i] for role, col in values.items()}
        row.update(feature=i, tri=np.nonzero(roof)[0] + a,
                   centre=(float(lon[3 * a:3 * b + 3].mean()), float(lat[3 * a:3 * b + 3].mean())))
        if not roof.any():
            out.append(dict(row, skip="no-roof"))
            continue
        footprint = shapely.union_all(shapely.polygons(
            np.concatenate([xyz[sl][flat_or_floor][:, :, :2], xyz[sl][flat_or_floor][:, :1, :2]], axis=1)))
        footprint = shapely.make_valid(footprint)
        if footprint.is_empty or footprint.area < config["match"]["min_footprint_area_m2"]:
            out.append(dict(row, skip="no-footprint"))
            continue
        azimuth = np.degrees(np.arctan2(n[roof][:, 0], n[roof][:, 1])) % 360
        roof_z = lonlatz[sl][roof][:, :, 2]
        row.update(polygon=footprint, roof_class=classify_roof(up[roof], azimuth, area[roof], config),
                   ground_z=float(lonlatz[sl][:, :, 2].min()), roof_min=float(roof_z.min()), rise=float(roof_z.max() - roof_z.min()))
        out.append(row)
    return out, lonlatz, normal


def match_buildings(buildings, footprints, config):
    """Pair each source building with the Tyaicoon outline that holds most of it (area share >= threshold)."""
    import shapely
    spec = config["match"]
    tree = shapely.STRtree([f["polygon"] for f in footprints])
    seen, matched = {}, 0
    for b in buildings:
        if b.get("skip"):
            continue
        poly = b["polygon"]
        near = tree.query(poly, predicate="intersects")
        best, share = None, 0.0
        for j in near.tolist():
            inter = shapely.intersection(poly, footprints[j]["polygon"]).area
            if inter > share:
                best, share = j, inter
        overlap = share / poly.area if poly.area else 0.0
        if best is None or overlap < spec["min_feature_overlap"]:
            b["skip"] = "unmatched"
            continue
        key = b.get("global_id") or b.get("gml_id")
        twin = next((o for o in seen.get(key, []) if shapely.intersection(poly, o["polygon"]).area
                     / max(shapely.union(poly, o["polygon"]).area, 1e-9) >= spec["duplicate_iou"]), None) if key else None
        if twin:
            b["skip"] = "duplicate"
            continue
        seen.setdefault(key, []).append(b)
        b.update(footprint=best, overlap=overlap)
        matched += 1
    return matched


def elevation_mode(buildings, footprints, datum_m, config):
    """Decide how roof heights are placed. Compare the source ground with the massing base at every matched building.
    When the gaps agree (tight spread, plausible median), source elevations are used with the median gap removed, so
    roofs sit on the massing ground. Otherwise each roof eave is anchored to the massing eave and only eave-to-ridge
    differences are trusted. Returns (mode, statistics, offset in metres)."""
    cfg = config["elevation"]
    gaps = [(b["ground_z"] - datum_m) - footprints[b["footprint"]]["base_m"] for b in buildings if "footprint" in b]
    if len(gaps) < cfg["min_samples"]:
        return "local", dict(samples=len(gaps), median_m=None, spread_m=None), 0.0
    median = float(np.median(gaps))
    spread = float(np.median(np.abs(np.asarray(gaps) - median)))
    ok = abs(median) <= cfg["absolute_tolerance_m"] and spread <= cfg["max_spread_m"]
    return ("absolute" if ok else "local"), dict(samples=len(gaps), median_m=round(median, 2),
                                                 spread_m=round(spread, 2)), median if ok else 0.0


# ------------------------------------------------------------------------------------------------ packing

def oct_encode(n):
    """Unit vectors (k, 3) -> octahedral snorm16 (k, 2)."""
    n = n / np.abs(n).sum(axis=1, keepdims=True)
    xy = n[:, :2].copy()
    low = n[:, 2] < 0
    xy[low] = (1 - np.abs(xy[low][:, ::-1])) * np.where(xy[low] >= 0, 1.0, -1.0)
    return np.round(np.clip(xy, -1, 1) * 32767).astype("<i2")


def pack_leaf(items, frame, datum_m, leaf_node, mode, offset=0.0):
    """Pack matched buildings of one leaf: VT36 vertices (deduplicated), uint32 indices, building table.

    `items` hold `tri` triangle vertex arrays in lon/lat/z (k, 3, 3), their `normal` (k, 3) in the E, N, up frame, and
    the finish decisions. Returns (file bytes, building rows for the JSON, triangle count, origin xyz float64, bounding radius in metres).
    """
    tris, rows, specs = [], [], []
    for it in items:
        lon, lat, z = it["tri"][..., 0], it["tri"][..., 1], it["tri"][..., 2]
        x, zz = (lon - frame.lon0) * frame.metres_lon, (frame.lat0 - lat) * 111132
        if mode == "absolute":
            y = z - datum_m - offset
        else:
            y = it["eave_y"] + (z - it["roof_min"])
        tris.append(np.stack([x, y, zz], axis=2))
        n = it["normal"]
        specs.append(np.stack([n[:, 0], n[:, 2], -n[:, 1]], axis=1))
    if not items:
        return b"", [], 0, None, 0.0
    allv = np.concatenate([t.reshape(-1, 3) for t in tris])
    origin = (allv.min(axis=0) + allv.max(axis=0)) / 2
    count = sum(len(t) for t in tris)
    records = np.zeros(count * 3, VT36)
    at, table = 0, []
    for it, tri, nrm in zip(items, tris, specs):
        k = len(tri)
        local = tri - origin
        n3 = np.repeat(nrm, 3, axis=0)
        up = np.array([0.0, 1.0, 0.0])
        t = np.cross(up, n3)
        flat = np.linalg.norm(t, axis=1) < 1e-6
        t[flat] = (1.0, 0.0, 0.0)
        t /= np.linalg.norm(t, axis=1, keepdims=True)
        b = np.cross(n3, t)
        p = local.reshape(-1, 3)
        part = records[at * 3:(at + k) * 3]
        part["pos"] = p
        part["nrm"] = oct_encode(n3)
        part["uv"] = np.stack([(p * t).sum(axis=1), (p * b).sum(axis=1)], axis=1)
        part["slot"] = it["roof_slot"]
        part["flags"] = (it["roof_class"] << 2) | (0x20 if it["flags"] & ROOF_DEFAULT else 0)
        part["tint"] = 255
        part["key"] = it["key"]
        table.append((it["key"], at * 3, k * 3, it))
        at += k
    unique, inverse = np.unique(records.view("V36"), return_inverse=True)
    vertices = unique.view(VT36)
    indices = inverse.astype("<u4").reshape(-1)
    building_bytes = b"".join(BUILDING.pack(
        key, first, size, it["wall_slot"], it["roof_slot"], it["roof_class"], it["flags"],
        min(int(round(it["rise"] * 10)), 65535), min(int(round(it["overlap"] * 1000)), 1000), 0)
        for key, first, size, it in table)
    header = HEADER.pack(MAGIC, VERSION, VT36.itemsize, len(vertices), len(indices), len(table), leaf_node, 0,
                         float(origin[0]), float(origin[1]), float(origin[2]), 0)
    pos = vertices["pos"].astype(np.float64)
    radius = float(np.sqrt((pos * pos).sum(axis=1).max())) if len(pos) else 0.0
    return header + building_bytes + vertices.tobytes() + indices.tobytes(), table, count, origin, radius


def unpack_leaf(data):
    """Inverse of pack_leaf for tests and tooling: header dict, building rows, vertex array, index array."""
    (magic, version, stride, nv, ni, nb, node, _r, ox, oy, oz, _r2) = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or stride != VT36.itemsize:
        raise ValueError("Not a roof leaf of this format version.")
    at = HEADER.size
    rows = [BUILDING.unpack_from(data, at + i * BUILDING.size) for i in range(nb)]
    at += nb * BUILDING.size
    if len(data) != at + nv * VT36.itemsize + ni * 4:
        raise ValueError("Roof leaf length does not match its counts.")
    vertices = np.frombuffer(data, VT36, nv, at)
    indices = np.frombuffer(data, "<u4", ni, at + nv * VT36.itemsize)
    return dict(node=node, origin=(ox, oy, oz)), rows, vertices, indices


# ------------------------------------------------------------------------------------------------ build

def build_roofs(cache, out=None, *, config=None, district=None, bbox=None, offline=False, roots=None):
    """Fetch, match and pack roofs for a district or lon/lat bbox [w, s, e, n]; return the summary dict."""
    import shapely
    import shapely.prepared
    from pyproj import Transformer
    config = config or load_config()
    context = BuildContext({"id": "roofs-3d"}, cache, offline=offline, roots=roots)
    out = Path(out) if out else context.cache / config["cache"]["out_dir"]
    out = out.expanduser().resolve()
    (out / "roofs").mkdir(parents=True, exist_ok=True)
    wall_table, cover_table = slot_table(config, "wall"), slot_table(config, "roof_cover")
    polygon = district_polygon(context, config, district) if district else None
    if polygon is not None:
        bbox = list(polygon.bounds)
    layer = fetch_json(context, "roofs-3d/layer.json", config["source"]["layer_url"] + "?f=json")
    columns = check_layer(layer, config)
    if not bbox:
        extent = layer["fullExtent"]
        bbox = [extent["xmin"], extent["ymin"], extent["xmax"], extent["ymax"]]
    transformer = Transformer.from_crs(config["crs"]["source"], config["crs"]["match"], always_xy=True)
    to_3346 = transformer.transform

    index_doc = fetch_json(context, "roofs-3d/massing/index.json", config["footprints"]["index_url"])
    frame = Frame(index_doc["origin"], index_doc["chunk_size_m"])
    pad = config["match"]["search_pad_m"]
    x0, z0, x1, z1 = frame.metric(bbox)
    footprints, _ = load_footprints(context, config, [x0 - pad, z0 - pad, x1 + pad, z1 + pad])
    for f in footprints:
        lon, lat = frame.unproject(np.array([p[0] for p in f["ring"]]), np.array([p[1] for p in f["ring"]]))
        f["polygon"] = shapely.make_valid(shapely.Polygon(np.stack(to_3346(lon, lat), axis=1)))

    leaves = [lf for lf in read_leaves(context, config, layer) if leaf_touches(lf, bbox)]
    with ThreadPoolExecutor(config["source"]["concurrency"]) as pool:
        futures = [(lf, pool.submit(fetch_leaf, context, config, columns, lf)) for lf in leaves]
        fetched, failed = [], []
        for lf, future in futures:
            try:
                fetched.append((lf, future.result()))
            except Exception as error:  # a damaged leaf is reported, never silently skipped
                failed.append(dict(node=lf["node"], error=str(error)))

    dropped, analysed, source_total = {}, [], 0
    prepared = shapely.prepared.prep(polygon) if polygon is not None else None
    for lf, (position, ranges, values) in fetched:
        buildings, lonlatz, normal = analyse_leaf(position, ranges, values, lf, config, to_3346)
        for b in buildings:
            lon, lat = b["centre"]
            inside = prepared.contains(shapely.Point(lon, lat)) if prepared else bbox[0] <= lon <= bbox[2] and bbox[1] <= lat <= bbox[3]
            if not inside:
                b["skip"] = "outside-area"
            else:
                source_total += 1
        analysed.append((lf, buildings, lonlatz, normal))
    flat = [b for _, bs, _, _ in analysed for b in bs if b.get("skip") != "outside-area"]
    matched = match_buildings(flat, footprints, config) if footprints else 0
    for b in flat:
        if b.get("skip"):
            dropped[b["skip"]] = dropped.get(b["skip"], 0) + 1
    datum = index_doc["datum_m"]
    mode, elevation, offset = elevation_mode(flat, footprints, datum, config)

    items, roof_tris, total_bytes, covered = [], 0, 0, set()
    for lf, buildings, lonlatz, normal in analysed:
        packed, meta = [], []
        for b in buildings:
            if b.get("skip"):
                continue
            fp = footprints[b["footprint"]]
            roof_slot = finish_slot(b["roof_cover"], cover_table)
            wall_slot = finish_slot(b["wall"], wall_table)
            flags = (ROOF_DEFAULT if roof_slot is None else 0) | (WALL_UNMAPPED if wall_slot is None else 0)
            if abs(b["rise"] - (b["roof_max_z"] - b["roof_min_z"])) > config["roof"]["rise_tolerance_m"]:
                flags |= RISE_MISMATCH
            if mode == "local":
                flags |= LOCAL_HEIGHT
            if roof_slot is None:
                roof_slot = config["class_default_slot"]["flat" if b["roof_class"] == config["roof_class"]["flat"] else "pitched"]
            tri = b["tri"]
            key = zlib.crc32(fp["id"].encode()) & 0xFFFFFFFF
            packed.append(dict(tri=lonlatz[tri], normal=normal[tri], key=key, roof_slot=roof_slot,
                               wall_slot=NO_OVERRIDE if wall_slot is None else wall_slot, roof_class=b["roof_class"],
                               flags=flags, rise=b["rise"], overlap=b["overlap"], roof_min=b["roof_min"],
                               eave_y=fp["base_m"] + fp["eave_m"]))
            meta.append(dict(id=fp["id"], featureKey=key, objectId=b["object_id"], gmlId=b["gml_id"],
                             globalId=b["global_id"], wall=b["wall"], roofCover=b["roof_cover"],
                             roofStructure=b["roof_structure"], wallSlot=packed[-1]["wall_slot"], roofSlot=roof_slot,
                             roofClass=b["roof_class"], flags=flags, triangles=len(tri),
                             overlap=round(b["overlap"], 4), massing=dict(column=fp["chunk"][0], row=fp["chunk"][1],
                                                                          index=fp["index"])))
            covered.add(fp["id"])
        if not packed:
            continue
        data, _, count, origin, radius = pack_leaf(packed, frame, datum, lf["node"], mode, offset)
        sha = hashlib.sha256(data).hexdigest()
        stem = f"roofs/leaf-{lf['node']:04d}-{sha[:16]}"
        (out / f"{stem}.bin").write_bytes(data)
        meta_doc = dict(version=VERSION, leaf=lf["node"], bin=f"{stem}.bin", sha256=sha, yMode=mode, datumM=datum, yOffsetM=round(offset, 3),
                        buildings=meta)
        meta_bytes = (json.dumps(meta_doc, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
        (out / f"{stem}.json").write_bytes(meta_bytes)
        for suffix, blob, kind in ((".bin", data, "roof-mesh"), (".json", meta_bytes, "roof-meta")):
            item = dict(key=f"{stem}{suffix}", kind=kind, bytes=len(blob),
                        sha256=hashlib.sha256(blob).hexdigest(), leaf=lf["node"], buildings=len(packed),
                        triangles=count)
            if kind == "roof-mesh":   # render-assets.js places the leaf from these without a header Range request
                item.update(origin=[float(v) for v in origin], radius=round(radius, 3))
            items.append(item)
        roof_tris, total_bytes = roof_tris + count, total_bytes + len(data)
    receipts = sorted((k, v["sha256"]) for k, v in context.records.items())
    summary = dict(
        version=VERSION, kind="roofs-3d", district=district, bbox=[round(v, 7) for v in bbox], source=config["source"]["layer_url"],
        leaves=len(leaves), leaves_failed=failed, buildings=source_total, matched=matched,
        match_rate=round(matched / source_total, 4) if source_total else 0.0, dropped=dict(sorted(dropped.items())),
        footprints=len(footprints), footprints_with_roof=len(covered), roof_triangles=roof_tris, bytes=total_bytes,
        y_mode=mode, elevation=elevation, datum_m=datum, vertex_stride=VT36.itemsize, receipts=len(receipts),
        receipts_sha256=hashlib.sha256(json.dumps(receipts).encode()).hexdigest())
    write_json(out / "roofs-index.json", dict(summary, items=items))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="roofs_3d", description=__doc__.split("\n")[0])
    parser.add_argument("--cache", default=os.environ.get("CITY_CACHE", DEFAULT_CACHE))
    parser.add_argument("--out", help="Output folder (outside git). Default: CITY_CACHE/roofs-3d/render-assets.")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--district", help="Municipal district name, e.g. senamiestis.")
    parser.add_argument("--bbox", help="West,south,east,north in lon/lat. Default: the whole layer.")
    parser.add_argument("--offline", action="store_true", help="Replay cached files only.")
    args = parser.parse_args(argv)
    bbox = [float(v) for v in args.bbox.split(",")] if args.bbox else None
    if bbox is not None and len(bbox) != 4:
        parser.error("--bbox needs four numbers.")
    summary = build_roofs(args.cache, args.out, config=load_config(args.config), district=args.district, bbox=bbox,
                          offline=args.offline)
    print(f"leaves={summary['leaves']} buildings={summary['buildings']} matched={summary['matched']} "
          f"match_rate={summary['match_rate'] * 100:.1f}% roof_triangles={summary['roof_triangles']} "
          f"bytes={summary['bytes']} y_mode={summary['y_mode']} elevation={summary['elevation']} "
          f"dropped={summary['dropped']} failed_leaves={len(summary['leaves_failed'])}")
    return 1 if summary["leaves_failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
