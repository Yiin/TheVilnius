"""Vilnius municipal tree crowns (Medziu_lajos, layer 1) as 16-byte CrownRecord chunks on the 2,000 m massing grid.

Run on its own: `python -m harness.tree_crowns --district senamiestis --out DIR [--offline] [--cache DIR]`.
`render_assets.py` calls `build_crowns(...)` or `main(argv)`.

Pages are cached under CITY_CACHE/tree-crowns/ through BuildContext.fetch, so every page has a receipt with its
SHA-256 and --offline replays them without network. Each massing chunk is queried by its own lon/lat envelope.
A crown belongs to the chunk that holds its centroid, so a crown on a border is kept once.

Chunks are fetched and encoded by --workers threads (default 8). Each chunk's pages stay sequential, because a page
offset depends on the page before it. Results merge in sorted chunk order, so output bytes do not depend on --workers.

Chunk file: 16-byte header, then `count` records of 16 bytes, sorted by (125 m cull cell row, column, OBJECTID).
Header   `<4sHHhhI`: magic "VCRN", version, record size (16), chunk column, chunk row, count.
Record   `<HHHBBBBHHH`: x, z as u16 decimetres from the chunk centre + 32768 (x east, z south), y base u16 dm
         (0 when the source has no ground height, flag 1), height u8 (0.25 m), radius u8 (0.1 m), archetype u8,
         condition u8 (source BUKLE), seed u16 (CRC-32 of OBJECTID), flags u16, reserved u16 (0, pads to 16 B).
Flags:   1 ground unresolved, 2 protected, 4 inventory-linked, 8 height defaulted, 16 species fell back.
"""

import argparse
import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode

from .context import DEFAULT_CACHE, ROOT, BuildContext, write_json

CONFIG = ROOT / "configs" / "vilnius-tree-crowns.json"
MAGIC = b"VCRN"
VERSION = 1
HEADER = struct.Struct("<4sHHhhI")
RECORD = struct.Struct("<HHHBBBBHHH")
BIAS = 32768
GROUND_UNRESOLVED, PROTECTED, LINKED, HEIGHT_DEFAULTED, SPECIES_FALLBACK = 1, 2, 4, 8, 16

DEFAULT_WORKERS = 8
RETRIES, BACKOFF_S = 4, 2.0

assert RECORD.size == 16 and HEADER.size == 16


def load_config(path=CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def species_table(config):
    """Source RUSIS code -> archetype ID. A code listed twice is a config error."""
    table = {}
    for archetype, codes in config["species"].items():
        for code in codes:
            if code in table:
                raise ValueError(f"Species code {code} is listed for two archetypes.")
            table[code] = int(archetype)
    return table


def archetype_of(code, config, table=None):
    """(archetype, fell_back). Unknown or missing codes take the fallback archetype."""
    table = table or species_table(config)
    if code in table:
        return table[code], False
    return config["fallback_archetype"], True


class Frame:
    """The city metric frame, the same equirectangular formula as scene_tiles.Frame (x east, z south).

    Copied because scene_tiles pulls in the whole atlas stack, which this adapter must run without.
    A test checks both agree whenever scene_tiles imports.
    """

    def __init__(self, origin, size):
        self.lon0, self.lat0, self.size = origin[0], origin[1], size
        self.metres_lon = 111320 * math.cos(self.lat0 * math.pi / 180)

    def project(self, lon, lat):
        return (lon - self.lon0) * self.metres_lon, (self.lat0 - lat) * 111132

    def unproject(self, x, z):
        return self.lon0 + x / self.metres_lon, self.lat0 - z / 111132

    def metric(self, bounds):
        x0, z1 = self.project(bounds[0], bounds[1])
        x1, z0 = self.project(bounds[2], bounds[3])
        return [x0, z0, x1, z1]


def frame_of(config):
    return Frame(config["grid"]["origin"], config["grid"]["chunk_size_m"])


def chunk_centre(column, row, size):
    return (column + 0.5) * size, (row + 0.5) * size


def chunk_bounds_lonlat(frame, column, row):
    """[west, south, east, north] of a chunk. The frame is equirectangular, so the chunk is a lon/lat rectangle."""
    s = frame.size
    west, north = frame.unproject(column * s, row * s)
    east, south = frame.unproject((column + 1) * s, (row + 1) * s)
    return [round(west, 7), round(south, 7), round(east, 7), round(north, 7)]


def chunks_for_bbox(frame, bbox):
    """Sorted (column, row) of every chunk the lon/lat bbox touches."""
    x0, z0, x1, z1 = frame.metric(bbox)
    s = frame.size
    return [(c, r) for r in range(math.floor(z0 / s), math.floor(z1 / s) + 1)
            for c in range(math.floor(x0 / s), math.floor(x1 / s) + 1)]


def ring_centroid(points):
    """Area centroid and absolute area of a metric ring; a degenerate ring falls back to its vertex mean."""
    a = cx = cz = 0.0
    for (x0, z0), (x1, z1) in zip(points, points[1:] + points[:1]):
        cross = x0 * z1 - x1 * z0
        a += cross
        cx += (x0 + x1) * cross
        cz += (z0 + z1) * cross
    if abs(a) < 1e-9:
        return sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points), 0.0
    return cx / (3 * a), cz / (3 * a), abs(a) / 2


def _owned(centre, size):
    return math.floor(centre[0] / size), math.floor(centre[1] / size)


def parse_feature(feature, frame, config, table):
    """One ArcGIS crown feature -> dict with metric centroid and decoded values, or (None, reason) when dropped."""
    attrs, rings = feature.get("attributes") or {}, (feature.get("geometry") or {}).get("rings")
    oid = attrs.get("OBJECTID")
    if oid is None or not rings or not rings[0] or len(rings[0]) < 3:
        return None, "no-geometry"
    if attrs.get("YRA") == 0:
        return None, "absent"
    code = attrs.get("RUSIS")
    if code in config["skip_species"] or attrs.get("BUKLE") in config["skip_condition"]:
        return None, "dead"
    ring = [frame.project(lon, lat) for lon, lat in rings[0]]
    x, z, shoelace = ring_centroid(ring)
    area = attrs.get("SHAPE_Area") or shoelace
    archetype, fell_back = archetype_of(code, config, table)
    height = attrs.get("Lajos_aukstis")
    flags = SPECIES_FALLBACK if fell_back else 0
    if not height or height <= 0:
        height, flags = config["limits"]["default_height_m"], flags | HEIGHT_DEFAULTED
    ground = attrs.get("Pagrindo_altitude")
    if not ground or ground <= 0:
        flags |= GROUND_UNRESOLVED
        ground = 0
    if attrs.get("SVARBUS") in config["protected_svarbus"]:
        flags |= PROTECTED
    if attrs.get("INV_globalid"):
        flags |= LINKED
    return dict(oid=oid, x=x, z=z, ground_m=ground, height_m=height, radius_m=math.sqrt(max(area, 0) / math.pi),
                archetype=archetype, condition=attrs.get("BUKLE") or 0, flags=flags), None


def _clamp(value, low, high):
    return max(low, min(high, value))


def pack_record(crown, column, row, config):
    size = config["grid"]["chunk_size_m"]
    cx, cz = chunk_centre(column, row, size)
    lim = config["limits"]
    return RECORD.pack(
        _clamp(round((crown["x"] - cx) * 10) + BIAS, 0, 65535), _clamp(round((crown["z"] - cz) * 10) + BIAS, 0, 65535),
        _clamp(round(crown["ground_m"] * 10), 0, 65535),
        _clamp(round(crown["height_m"] / lim["height_step_m"]), 0, 255),
        _clamp(round(crown["radius_m"] / lim["radius_step_m"]), 1, 255),
        crown["archetype"], _clamp(crown["condition"], 0, 255),
        zlib.crc32(str(crown["oid"]).encode()) & 0xFFFF, crown["flags"], 0)


def unpack_record(blob, column, row, config):
    """Inverse of pack_record, in metres from the city frame origin (x east, z south)."""
    x, z, y, h, r, arch, cond, seed, flags, _ = RECORD.unpack(blob)
    size, lim = config["grid"]["chunk_size_m"], config["limits"]
    cx, cz = chunk_centre(column, row, size)
    return dict(x=cx + (x - BIAS) / 10, z=cz + (z - BIAS) / 10, ground_m=y / 10, height_m=h * lim["height_step_m"],
                radius_m=r * lim["radius_step_m"], archetype=arch, condition=cond, seed=seed, flags=flags)


def encode_chunk(crowns, column, row, config):
    """Chunk bytes from parsed crowns (all owned by this chunk): sorted by 125 m cull cell, then OBJECTID."""
    size, cell = config["grid"]["chunk_size_m"], config["grid"]["cull_cell_m"]
    x0, z0 = column * size, row * size

    def order(c):
        return (math.floor((c["z"] - z0) / cell), math.floor((c["x"] - x0) / cell), c["oid"])
    ordered = sorted(crowns, key=order)
    return HEADER.pack(MAGIC, VERSION, RECORD.size, column, row, len(ordered)) + b"".join(
        pack_record(c, column, row, config) for c in ordered)


def decode_chunk(data):
    """(column, row, [raw 16-byte records]); raises ValueError on a damaged chunk."""
    if len(data) < HEADER.size:
        raise ValueError("Crown chunk is shorter than its header.")
    magic, version, size, column, row, count = HEADER.unpack_from(data)
    if magic != MAGIC or version != VERSION or size != RECORD.size:
        raise ValueError("Not a crown chunk of this format version.")
    if len(data) != HEADER.size + count * size:
        raise ValueError(f"Crown chunk length {len(data)} does not match its count {count}.")
    return column, row, [data[HEADER.size + i * size:HEADER.size + (i + 1) * size] for i in range(count)]


# ------------------------------------------------------------------------------------------------ fetching

def page_url(config, bounds, offset):
    source = config["source"]
    query = dict(where="1=1", geometry=",".join(f"{v:.7f}" for v in bounds), geometryType="esriGeometryEnvelope",
                 inSR=4326, spatialRel="esriSpatialRelIntersects", outFields=",".join(source["fields"]), outSR=4326,
                 returnGeometry="true", geometryPrecision=source["geometry_precision"], orderByFields="OBJECTID",
                 resultOffset=offset, resultRecordCount=source["page_size"], f="json")
    return f"{source['url']}/query?{urlencode(query)}"


def fetch_with_retry(context, key, url, sleep=time.sleep):
    """context.fetch with exponential backoff on network failures. Offline misses and bad content do not retry."""
    for attempt in range(RETRIES + 1):
        try:
            return context.fetch(key, url)
        except (subprocess.CalledProcessError, ConnectionError, TimeoutError) as error:
            if attempt == RETRIES:
                raise
            sleep(BACKOFF_S * 2 ** attempt)


def fetch_chunk_features(context, config, column, row):
    """All cached-or-fetched features whose envelope meets the chunk, deduplicated by OBJECTID."""
    bounds = chunk_bounds_lonlat(frame_of(config), column, row)
    seen, features, offset = set(), [], 0
    while True:
        key = f"tree-crowns/pages/c{column}_r{row}/o{offset}.json"
        page = json.loads(fetch_with_retry(context, key, page_url(config, bounds, offset)).read_text(encoding="utf-8"))
        if "error" in page:
            raise ValueError(f"Medziu_lajos error on chunk {column},{row}: {page['error']}")
        if "features" not in page:
            raise ValueError(f"Medziu_lajos page for chunk {column},{row} has no features list.")
        for feature in page["features"]:
            oid = (feature.get("attributes") or {}).get("OBJECTID")
            if oid in seen:
                continue
            seen.add(oid)
            features.append(feature)
        if not page.get("exceededTransferLimit") or not page["features"]:
            return features
        offset += len(page["features"])


def district_polygon(context, config, name):
    from shapely.geometry import shape
    from shapely import union_all
    from .districts import normalize_name, read_districts_geojson
    path = context.fetch("tree-crowns/districts.geojson", config["districts_url"])
    data = read_districts_geojson(path)
    want = normalize_name(name)
    parts = [shape(f["geometry"]) for f in data["features"] if normalize_name(f["properties"]["SENIUNIJA"]) == want]
    if not parts:
        raise ValueError(f"Unknown district: {name}")
    return union_all(parts)


# ------------------------------------------------------------------------------------------------ build

def write_bytes_atomic(path, data):
    """Write through a temp file in the same directory, then rename, so a reader never sees half a file."""
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def build_crowns(cache, out, *, config=None, district=None, bbox=None, offline=False, roots=None, workers=DEFAULT_WORKERS):
    """Page, filter and write chunks; return the manifest dict. `bbox` is lon/lat [w, s, e, n]."""
    config = config or load_config()
    context = BuildContext({"id": "tree-crowns"}, cache, offline=offline, roots=roots)
    frame, table, size = frame_of(config), species_table(config), config["grid"]["chunk_size_m"]
    polygon = None
    if district:
        polygon = district_polygon(context, config, district)
        bbox = list(polygon.bounds)
    chunks = chunks_for_bbox(frame, bbox or config["grid"]["bbox"])
    out = Path(out).expanduser().resolve()
    (out / "chunks").mkdir(parents=True, exist_ok=True)
    prepared = None
    if polygon is not None:
        from shapely import prepared as prep
        prepared = prep.prep(polygon)
    def build_chunk(cell):
        """Fetch, filter and write one chunk; return (row or None, species counts, dropped counts)."""
        column, row = cell
        owned, seen_at, species, dropped = [], set(), {}, {}
        for feature in fetch_chunk_features(context, config, column, row):
            crown, reason = parse_feature(feature, frame, config, table)
            if crown is None:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            if _owned((crown["x"], crown["z"]), size) != (column, row):
                continue
            if prepared is not None:
                from shapely.geometry import Point
                if not prepared.contains(Point(*frame.unproject(crown["x"], crown["z"]))):
                    dropped["outside-district"] = dropped.get("outside-district", 0) + 1
                    continue
            twin = (round(crown["x"], 1), round(crown["z"], 1), crown["archetype"])
            if twin in seen_at:
                dropped["duplicate-position"] = dropped.get("duplicate-position", 0) + 1
                continue
            seen_at.add(twin)
            owned.append(crown)
            species[crown["archetype"]] = species.get(crown["archetype"], 0) + 1
        if not owned:
            return None, species, dropped
        data = encode_chunk(owned, column, row, config)
        name = f"crowns_{column}_{row}.bin"
        write_bytes_atomic(out / "chunks" / name, data)
        return dict(column=column, row=row, file=f"chunks/{name}", count=len(owned), bytes=len(data),
                    sha256=hashlib.sha256(data).hexdigest()), species, dropped

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        results = list(pool.map(build_chunk, chunks))  # map keeps the sorted chunk order whatever finishes first
    rows, species, dropped, total, total_bytes = [], {}, {}, 0, 0
    for row, chunk_species, chunk_dropped in results:
        for key, n in chunk_species.items():
            species[key] = species.get(key, 0) + n
        for key, n in chunk_dropped.items():
            dropped[key] = dropped.get(key, 0) + n
        if row:
            rows.append(row)
            total, total_bytes = total + row["count"], total_bytes + row["bytes"]
    receipts = sorted((k, v["sha256"]) for k, v in context.records.items() if k.startswith("tree-crowns/pages/"))
    manifest = dict(
        version=VERSION, kind="tree-crowns", record_bytes=RECORD.size, header_bytes=HEADER.size,
        chunk_size_m=size, cull_cell_m=config["grid"]["cull_cell_m"], origin=config["grid"]["origin"],
        district=district, source=config["source"]["url"], crowns=total, chunks=rows, bytes=total_bytes,
        archetype_counts={config["archetypes"][str(k)]: species[k] for k in sorted(species)},
        dropped=dict(sorted(dropped.items())), pages=len(receipts),
        pages_sha256=hashlib.sha256(json.dumps(receipts).encode()).hexdigest())
    write_json(out / "manifest.json", manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(prog="tree_crowns", description=__doc__.split("\n")[0])
    parser.add_argument("--cache", default=os.environ.get("CITY_CACHE", DEFAULT_CACHE))
    parser.add_argument("--out", required=True, help="Directory for chunks/ and manifest.json (outside git).")
    parser.add_argument("--config", default=str(CONFIG))
    parser.add_argument("--district", help="Municipal district name, e.g. senamiestis. Default: the whole city.")
    parser.add_argument("--bbox", help="West,south,east,north in lon/lat. Default: the config bbox.")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="Chunks fetched at once (default 8).")
    parser.add_argument("--offline", action="store_true", help="Replay cached pages only.")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers needs 1 or more.")
    bbox = [float(v) for v in args.bbox.split(",")] if args.bbox else None
    if bbox is not None and len(bbox) != 4:
        parser.error("--bbox needs four numbers.")
    manifest = build_crowns(args.cache, args.out, config=load_config(args.config), district=args.district,
                            bbox=bbox, offline=args.offline, workers=args.workers)
    print(f"crowns={manifest['crowns']} chunks={len(manifest['chunks'])} bytes={manifest['bytes']} "
          f"pages={manifest['pages']} dropped={manifest['dropped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
