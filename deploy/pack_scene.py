"""Package only the files reachable from one version 3 scene manifest, or from one render-assets index."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile, ZipInfo

from scene_assets import render_asset_items

LIMIT = 25 * 1024**2  # Cloudflare asset size limit


def scene_manifest(source, *, transit_crossings=None, transit_bays=None, transit_joins=None):
    manifest = (source / "scene.json").read_bytes()
    scene = json.loads(manifest)
    if scene["version"] != 3 or scene["kind"] != "city-tiles" or not scene["tiles"]:
        raise ValueError("Expected a version 3 tiled city")
    if (transit_bays or transit_joins) and not transit_crossings:
        raise ValueError("Transit additions require a crossing file bound to this scene")
    if transit_crossings is not None:
        rules = json.loads(Path(transit_crossings).read_bytes())
        if rules.get("version") != 1 or not isinstance(rules.get("crossingYields"), list):
            raise ValueError("Invalid transit crossing rules")
        for key in ("liveTransit", "trafficNetwork"):
            if not scene.get(key) or rules.get("inputs", {}).get(key) != scene[key].get("sha256") or not scene[key].get("sha256"):
                raise ValueError(f"Stale transit crossing rules for {key}")
            name = scene[key]["file"]
            if not re.fullmatch(r"[a-z0-9-]+-[a-f0-9]{16}\.json", name) or hashlib.sha256(
                    (source / name).read_bytes()).hexdigest() != scene[key]["sha256"]:
                raise ValueError(f"Stale transit data for {key}")
        for key, path in (("terminalBays", transit_bays), ("joins", transit_joins)):
            if path is None:
                continue
            extra = json.loads(Path(path).read_bytes())
            if extra.get("transitSha256") != scene["liveTransit"]["sha256"] or not isinstance(extra.get(key), dict):
                raise ValueError(f"Stale or invalid transit {key}")
            rules[key] = extra[key]
            if key == "terminalBays":
                if "terminalSpaces" in extra and (extra.get("sceneSha256") != hashlib.sha256(manifest).hexdigest()
                        or not isinstance(extra["terminalSpaces"], dict)
                        or not isinstance(extra["terminalSpaces"].get("approaches"), dict)):
                    raise ValueError("Stale or invalid terminal spaces for this scene")
                for field in ("laneOffsets", "terminalSpaces"):
                    if field in extra:
                        rules[field] = extra[field]
        scene["liveTransit"]["crossings"] = rules
        manifest = (json.dumps(scene, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
                    + "\n").encode()
    return scene, manifest


def pack_scene(source, target, *, transit_crossings=None, transit_bays=None, transit_joins=None):
    scene, manifest = scene_manifest(source, transit_crossings=transit_crossings,
                                     transit_bays=transit_bays, transit_joins=transit_joins)
    names = {tile[key] for tile in scene["tiles"] for key in ("file", "props")}
    for key in ("trafficNetwork", "liveTransit", "transitSetbacks", "transitJunctions", "unplaced", "base"):
        if scene.get(key):
            names.add(scene[key]["file"])
    traffic = {}
    if layer := scene.get("farTraffic"):
        for key, prefix in (("table", "far-traffic"), ("lines", "far-traffic-lines")):
            item = layer.get(key, {})
            digest = item.get("sha256", "")
            if not re.fullmatch(r"[a-f0-9]{64}", digest) or item.get("file") != f"{prefix}-{digest[:16]}.bin":
                raise ValueError(f"Unexpected far-traffic {key} reference")
            traffic[item["file"]] = (digest, item.get("bytes"))
        names.update(traffic)
    imagery = scene.get("base", {}).get("ground_imagery")
    images = {}
    if imagery:
        for entry in [imagery["overview"], *imagery["tiles"]]:
            checksum = entry["sha256"]
            allowed = {f"ground-{checksum[:16]}.{ext}" for ext in ("jpg", "png", "webp")}
            if not re.fullmatch(r"[a-f0-9]{64}", checksum) or entry["file"] not in allowed:
                raise ValueError(f"Unexpected ground image reference: {entry['file']}")
            images[entry["file"]] = checksum
        names.update(images)
    # Baked HLOD parents (docs/PERFORMANCE.md 2.7), named by their inputs and checked against the manifest's
    # sha256. One over the asset limit is left out of the packaged manifest: the viewer builds it at runtime.
    baked = {}
    if scene.get("hlod"):
        parents = scene["hlod"]["parents"]
        for key, entry in list(parents.items()):
            if entry["bytes"] > LIMIT:
                del parents[key]
            else:
                baked[entry["file"]] = entry["sha256"]
        dropped = len(json.loads(manifest)["hlod"]["parents"]) - len(parents)
        if dropped:
            manifest = (json.dumps(scene, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
                        + "\n").encode()
            print(f"Left out {dropped} baked HLOD parents over the asset limit; the viewer builds them at runtime")
        names |= set(baked)

    # The facts bundle (docs/CITY-FACTS.md) lives beside the tiles in generated/; the deploy unpacks the zip into
    # generated/<id>-tiles/, so it travels inside as facts/ and the packaged pointer is rewritten to match.
    facts = {}
    if pointer := scene.get("facts"):
        directory = (source / pointer["file"]).resolve().parent
        facts_manifest = (directory / "manifest.json").read_bytes()
        if hashlib.sha256(facts_manifest).hexdigest() != pointer["sha256"]:
            raise ValueError("The scene's facts pointer is stale: rebuild the facts (./city facts) before packing")
        listed = json.loads(facts_manifest)
        entries = [*listed["tiles"].values(), *(listed[k] for k in ("city", "routes", "sources"))]
        facts = {f"facts/{e['file']}": (directory / e["file"], e["sha256"]) for e in entries}
        facts["facts/manifest.json"] = (directory / "manifest.json", pointer["sha256"])
        scene["facts"] = dict(pointer, file="facts/manifest.json")
        manifest = (json.dumps(scene, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
                    + "\n").encode()
        names |= set(facts)

    # Near-ground class maps (docs/NEAR-GROUND.md) are not named by the manifest: the game reads
    # near-ground/index.json beside it. They travel when the index was built from this scene's base and tiles; the
    # packaged index keeps only what the game reads per tile (file, sha256, bytes), not the build statistics.
    near = {}
    if (index_path := source / "near-ground" / "index.json").exists():
        index = json.loads(index_path.read_bytes())
        tile_files = {tile["file"] for tile in scene["tiles"]}
        if index.get("built_from", {}).get("manifest_base") != scene.get("base", {}).get("file"):
            raise ValueError("The near-ground maps were built from another base layer: rebuild them before packing")
        slim = {}
        for key, entry in sorted(index["tiles"].items()):
            if entry["tile"] not in tile_files:
                raise ValueError(f"The near-ground map of {key} names a tile the scene does not have: {entry['tile']}")
            checksum = entry["sha256"]
            if not re.fullmatch(r"[a-f0-9]{64}", checksum) or not re.fullmatch(rf"ng-[0-9_-]+-{checksum[:16]}\.bin", entry["file"]):
                raise ValueError(f"Unexpected near-ground filename: {entry['file']}")
            near[f"near-ground/{entry['file']}"] = (source / "near-ground" / entry["file"], checksum)
            slim[key] = {k: entry[k] for k in ("file", "sha256", "bytes", "tile")}
        packed_index = {k: v for k, v in index.items() if k not in ("tiles", "command")}
        packed_index["tiles"] = slim
        near_index = (json.dumps(packed_index, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"))
                      + "\n").encode()
        names |= set(near) | {"near-ground/index.json"}

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        candidate = Path(temp) / "scene.zip"
        with ZipFile(candidate, "w") as archive:
            for name in ["scene.json", *sorted(names)]:
                if name == "scene.json":
                    data = manifest
                elif name == "near-ground/index.json":
                    data = near_index
                elif name in facts or name in near:
                    path, checksum = facts.get(name) or near[name]
                    data = path.read_bytes()
                    if hashlib.sha256(data).hexdigest() != checksum:
                        raise ValueError(f"Content hash mismatch: {name}")
                elif name in traffic:
                    data = (source / name).read_bytes()
                    digest, size = traffic[name]
                    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
                        raise ValueError(f"Far-traffic size or hash mismatch: {name}")
                elif name in baked or name in images:
                    data = (source / name).read_bytes()
                    if hashlib.sha256(data).hexdigest() != (images.get(name) or baked[name]):
                        raise ValueError(f"Content hash mismatch: {name}")
                else:
                    match = re.fullmatch(r"[a-z0-9-]+-([a-f0-9]{16})\.json", name)
                    if not match:
                        raise ValueError(f"Unexpected scene filename: {name}")
                    data = (source / name).read_bytes()
                    if not hashlib.sha256(data).hexdigest().startswith(match[1]):
                        raise ValueError(f"Content hash mismatch: {name}")
                if len(data) > LIMIT:
                    raise ValueError(f"Asset exceeds the Cloudflare 25 MiB limit: {name}")
                entry = ZipInfo(name)
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, data, compress_type=ZIP_DEFLATED, compresslevel=6)
        candidate.replace(target)
    print(f"Packaged {len(names) + 1} scene files into {target}")


def pack_render_assets(source, target, limit=LIMIT):
    """Package exactly the files source/index.json names (harness/render_assets.py), each checked for byte count and
    SHA-256 as it is read. Deterministic: sorted names, fixed times and modes, JSON deflated, binaries stored so the
    unpacked files keep byte ranges. Any missing, damaged or oversize item stops the pack and leaves `target` alone.
    `limit=None` drops the per-file cap for hosts without Cloudflare's (vilnius.yiin.dev). Returns the index."""
    source, target = Path(source), Path(target)
    index, raw = render_asset_items(source)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as temp:
        candidate = Path(temp) / "render-assets.zip"
        with ZipFile(candidate, "w") as archive:
            for item in [{"key": "index.json"}, *sorted(index["items"], key=lambda i: i["key"])]:
                path = source / item["key"]
                if item["key"] == "index.json":
                    data = raw
                elif not path.is_file():
                    raise ValueError(f"Render-assets item missing: {item['key']}")
                else:
                    data = path.read_bytes()
                    if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                        raise ValueError(f"Render-assets size or hash mismatch: {item['key']}")
                if limit is not None and len(data) > limit:
                    raise ValueError(f"Asset exceeds the Cloudflare 25 MiB limit: {item['key']}")
                entry = ZipInfo(item["key"])
                entry.external_attr = 0o100644 << 16
                text = item["key"].endswith(".json")
                archive.writestr(entry, data, compress_type=ZIP_DEFLATED if text else ZIP_STORED,
                                 compresslevel=6 if text else None)
        candidate.replace(target)
    print(f"Packaged {len(index['items']) + 1} render-assets files ({index['totals']['bytes']} bytes) into {target}")
    return index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--lock", type=Path, help="record the archive in this scene lock (deploy/scene.lock.json)")
    parser.add_argument("--lock-target", help="folder of game/dist it unpacks into (default generated/vilnius-tiles, "
                        "or generated/render-assets with --render-assets)")
    parser.add_argument("--render-assets", action="store_true", help="source is a render-assets folder with index.json")
    parser.add_argument("--no-asset-limit", action="store_true",
                        help="render-assets only: allow files over 25 MiB, for a host without the Cloudflare limit")
    parser.add_argument("--release", help="release that will carry the archive")
    parser.add_argument("--transit-crossings", type=Path, help="derived at-grade transit conflicts for this network and timetable")
    parser.add_argument("--transit-bays", type=Path, help="certified side stands derived from road widths")
    parser.add_argument("--transit-joins", type=Path, help="estimated routes between consecutive trips")
    args = parser.parse_args()
    if args.render_assets:
        pack_render_assets(args.source, args.target, limit=None if args.no_asset_limit else LIMIT)
    else:
        pack_scene(args.source, args.target, transit_crossings=args.transit_crossings,
                   transit_bays=args.transit_bays, transit_joins=args.transit_joins)
    if args.lock:
        from scene_assets import lock_archive
        target = args.lock_target or ("generated/render-assets" if args.render_assets else "generated/vilnius-tiles")
        entry, named = lock_archive(args.target, target, args.release, args.lock)
        print(f"Locked {named.name} ({entry['bytes']} bytes, sha256 {entry['sha256'][:16]}…) for {entry['target']}")
