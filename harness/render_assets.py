"""Dispatcher for the optional render-assets pack (`./city render-assets <kind>`).

Each kind builds one family of binary assets into <out>/<kind>/ (default out: CITY_CACHE/render-assets; docs: ARCH1
sections 3.3, 3.8 and 5.7). `materials` lives in `material_pack`. The other kinds run as their own program, and this
module reports a missing program plainly. `all` builds every kind in turn.

After each kind, <out>/index.json lists every file the kind manifests name, content-addressed by key, bytes and SHA-256.
The index is the asset closure: deploy/pack_scene.py packs exactly these files and the engine loads only these.
"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

from .context import DEFAULT_CACHE, ROOT

# kind -> (owning bead, program, how to run it)
EXTERNAL = {
    "crowns": ("P2-06 vilnius-yxl.16", "harness/tree_crowns.py", "python"),
    "trees": ("P4-03 vilnius-yxl.30", "harness/trees/bake-trees.mjs", "node"),
    "roofs": ("P4-07 vilnius-yxl.34", "harness/roofs_3d.py", "python"),
    "skyvis": ("P4-09 vilnius-yxl.36", "harness/sky_visibility.py", "python"),
}
KINDS = ("materials",) + tuple(EXTERNAL)
# kind -> the manifest file each producer writes into its folder
MANIFESTS = {"materials": "pack.json", "crowns": "manifest.json", "trees": "manifest.json",
             "roofs": "roofs-index.json", "skyvis": "index.json"}
# manifest fields copied into the pack index, so coverage is readable without opening each manifest
SUMMARY = {"materials": ("ktx",), "crowns": ("district", "crowns", "dropped"), "trees": ("config_sha256",),
           "roofs": ("district", "leaves", "buildings", "matched", "match_rate", "footprints_with_roof", "y_mode"),
           "skyvis": ("width", "height", "leaf_size_m")}


class RenderAssetsError(Exception):
    pass


def add_parser(commands):
    parser = commands.add_parser(
        "render-assets",
        help="Build one family of render-assets binaries (materials, crowns, trees, roofs, skyvis) or all of them.")
    parser.add_argument("kind", choices=KINDS + ("all",))
    parser.add_argument("--cache", default=os.environ.get("CITY_CACHE", DEFAULT_CACHE))
    parser.add_argument("--out", help="Pack folder that gets <kind>/ and index.json. Default: <cache>/render-assets.")
    parser.add_argument("--offline", action="store_true", help="Use only files already in the cache.")
    parser.add_argument("--force", action="store_true", help="Re-encode even when the receipts match.")
    parser.add_argument("--lock", action="store_true",
                        help="materials only: download the sources and write their SHA-256 into the manifest.")
    parser.add_argument("--district", help="crowns and roofs: one municipal district. Default: the whole city.")
    parser.add_argument("--massing", help="skyvis: massing index JSON, or the folder that holds it.")
    parser.add_argument("--scene", help="skyvis: scene.json whose tiles name the leaves to bake.")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1, help="skyvis: parallel bake processes.")
    parser.add_argument("passthrough", nargs="*", help="Extra arguments handed to a kind that runs as its own program.")
    return parser


def out_root(args):
    return Path(args.out if getattr(args, "out", None) else Path(args.cache) / "render-assets").expanduser().resolve()


def external_command(kind, args, out, root=ROOT):
    """The argv that builds `kind` into out/<kind>, or None when its program has not landed."""
    bead, program, runner = EXTERNAL[kind]
    path = Path(root) / program
    if not path.is_file():
        print(f"render-assets {kind}: not built yet. {program} arrives with {bead}.", file=sys.stderr)
        return None
    command = ["node", str(path)] if runner == "node" else [sys.executable, "-m", "harness." + path.stem]
    command += ["--out", str(out / kind)]
    if kind in ("crowns", "roofs") and getattr(args, "district", None):
        command += ["--district", args.district]
    if kind == "skyvis" and getattr(args, "massing", None):
        command += ["--massing", str(args.massing)]
    command += ["--cache", str(args.cache)] if runner == "python" else []
    return command + (["--offline"] if args.offline else [])


def run_external(kind, args, root=ROOT):
    command = external_command(kind, args, out_root(args), root)
    if command is None:
        return 2
    return subprocess.call(command + list(args.passthrough), cwd=root)


def scene_leaves(scene):
    """(column, row) of every tile of a version 3 scene."""
    return sorted({(t["column"], t["row"]) for t in json.loads(Path(scene).read_text())["tiles"]})


def run_skyvis(args, root=ROOT):
    """Bake the scene's leaves in `jobs` column strips at once, then merge the strip indexes into one."""
    if not args.scene:
        return run_external("skyvis", args, root)
    if not args.massing:
        print("render-assets skyvis: --scene needs --massing.", file=sys.stderr)
        return 2
    out = out_root(args) / "skyvis"
    base = external_command("skyvis", args, out.parent, root)
    if base is None:
        return 2
    leaves = scene_leaves(args.scene)
    jobs = max(1, min(args.jobs, len(leaves)))
    work = out / ".strips"
    shutil.rmtree(work, ignore_errors=True)
    strips = [leaves[len(leaves) * k // jobs:len(leaves) * (k + 1) // jobs] for k in range(jobs)]
    procs = []
    for k, strip in enumerate(strips):
        command = [a if a != str(out) else str(work / str(k)) for a in base]  # each strip bakes into its own folder
        procs.append(subprocess.Popen(command + [f"--leaf={c},{r}" for c, r in strip], cwd=root))
    if any(p.wait() for p in procs):
        print("render-assets skyvis: a strip failed; the previous index stays.", file=sys.stderr)
        return 1
    indexes = [json.loads((work / str(k) / "index.json").read_text()) for k in range(jobs)]
    items = []
    for k, index in enumerate(indexes):
        for item in index["items"]:
            os.replace(work / str(k) / item["file"], out / item["file"])
            items.append(item)
    items.sort(key=lambda i: tuple(int(v) for v in i["key"].split(",")))
    merged = dict(indexes[0], items=items, totals=dict(files=len(items), bytes=sum(i["bytes"] for i in items)))
    write_json(out / "index.json", merged)
    shutil.rmtree(work, ignore_errors=True)
    print(f"skyvis leaves={len(items)} strips={jobs} bytes={merged['totals']['bytes']} out={out}")
    return 0


def run_materials(args):
    from .material_pack import command as materials_command
    status = materials_command(args)
    if status or args.lock:
        return status
    source, out = Path(args.cache) / "materials", out_root(args) / "materials"
    out.mkdir(parents=True, exist_ok=True)
    pack = json.loads((source / "pack.json").read_text())
    for name in [f"{n}.ktx2" for n in pack["arrays"]] + ["pack.json"]:
        link(source / name, out / name)
    return 0


def link(source, target):
    """Hard-link `source` to `target` (a copy across file systems), replacing what was there."""
    target.unlink(missing_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def listed_files(kind, manifest):
    """(relative path, bytes, sha256) of every file a kind manifest names."""
    if kind == "materials":
        return [(f"{name}.ktx2", a["bytes"], a["sha256"]) for name, a in manifest["arrays"].items()]
    if kind == "crowns":
        return [(c["file"], c["bytes"], c["sha256"]) for c in manifest["chunks"]]
    if kind == "roofs":
        return [(i["key"], i["bytes"], i["sha256"]) for i in manifest["items"]]
    if kind == "skyvis":
        return [(i["file"], i["bytes"], i["sha256"]) for i in manifest["items"]]
    found = []  # trees: every {path, bytes, sha256} record anywhere in the manifest

    def walk(node):
        if isinstance(node, dict):
            if {"path", "bytes", "sha256"} <= node.keys():
                found.append((node["path"], node["bytes"], node["sha256"]))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)
    walk(manifest)
    return found


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_index(out):
    """Check every file the kind manifests in `out` name and write out/index.json. Returns the index."""
    out = Path(out)
    items, kinds = {}, {}
    for kind in KINDS:
        manifest_path = out / kind / MANIFESTS[kind]
        if not manifest_path.is_file():
            continue
        raw = manifest_path.read_bytes()
        manifest = json.loads(raw)
        entries = [(MANIFESTS[kind], len(raw), hashlib.sha256(raw).hexdigest())]
        for rel, size, checksum in listed_files(kind, manifest):
            path = out / kind / rel
            if not path.is_file():
                raise RenderAssetsError(f"{kind}/{rel} is named by {kind}/{MANIFESTS[kind]} but missing")
            if path.stat().st_size != size or sha256_file(path) != checksum:
                raise RenderAssetsError(f"{kind}/{rel} does not match the size or SHA-256 in {kind}/{MANIFESTS[kind]}")
            entries.append((rel, size, checksum))
        for rel, size, checksum in entries:
            items[f"{kind}/{rel}"] = dict(key=f"{kind}/{rel}", kind=kind, bytes=size, sha256=checksum)
        kinds[kind] = dict({k: manifest[k] for k in SUMMARY[kind] if k in manifest}, manifest=f"{kind}/{MANIFESTS[kind]}",
                           files=len(entries), bytes=sum(e[1] for e in entries))
    rows = [items[k] for k in sorted(items)]
    index = dict(version=1, kind="render-assets", kinds=kinds, items=rows,
                 totals=dict(files=len(rows), bytes=sum(r["bytes"] for r in rows)))
    write_json(out / "index.json", index)
    return index


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    os.replace(part, path)


def run_kind(kind, args):
    if kind == "materials":
        return run_materials(args)
    if kind == "skyvis":
        return run_skyvis(args)
    return run_external(kind, args)


def command(args):
    """Run the chosen kind (or all kinds), refresh the pack index and return a process exit status (0 on success)."""
    if args.kind == "all" and args.passthrough:
        print("render-assets all: extra arguments would reach every kind; run that kind on its own.", file=sys.stderr)
        return 2
    if args.lock:
        return run_materials(args) if args.kind == "materials" else 2
    statuses = {}
    for kind in KINDS if args.kind == "all" else (args.kind,):
        statuses[kind] = run_kind(kind, args)
        if statuses[kind]:
            print(f"render-assets {kind}: failed with status {statuses[kind]}", file=sys.stderr)
    try:
        index = write_index(out_root(args))
    except (RenderAssetsError, OSError, ValueError, KeyError) as error:
        print(f"render-assets index: {error}", file=sys.stderr)
        return 1
    print(f"render-assets index: {index['totals']['files']} files, {index['totals']['bytes']} bytes, "
          f"kinds {', '.join(index['kinds']) or 'none'} -> {out_root(args) / 'index.json'}")
    return max(statuses.values())
