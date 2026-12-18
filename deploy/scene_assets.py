"""Scene archives kept outside git, pinned by deploy/scene.lock.json.

The lock names each archive the site serves (the tiled scene today; massing and far-traffic as their own archives
later), with its size, SHA-256 and the folder of game/dist it unpacks into. The deploy fetches every archive, checks
size and hash, and unpacks it; any mismatch or missing archive stops the deploy before anything is published.

  python3 deploy/scene_assets.py lock <archive.zip> --target generated/vilnius-tiles [--release scene-2026-12-12]
      record (or replace) the entry for that target; the archive is renamed <stem>-<sha16>.zip beside itself
  python3 deploy/scene_assets.py fetch [--source <base>] [--dest game/dist] [--cache <dir>]
      fetch, verify and unpack every entry. <base> is the lock's source unless given (or SCENE_ASSET_SOURCE):
      gh-release:<owner>/<repo>  `gh release download <release> -p <name>` (the workflow's token, private repos too)
      http(s)://..., file://...  <base>/<name>
      a local directory          <dir>/<name>
  python3 deploy/scene_assets.py verify <archive.zip> [--name <name>]   check one archive against its lock entry
  python3 deploy/scene_assets.py pack-folder <folder> <archive.zip>      a deterministic archive of a folder (massing)
  python3 deploy/scene_assets.py check-render-assets <folder>            check every file render-assets/index.json names

A render-assets folder (harness/render_assets.py) carries index.json: every item with its key, bytes and SHA-256.
fetch checks that closure after unpacking, so a missing or damaged item stops the deploy too.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import Request, urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "deploy" / "scene.lock.json"


def sha256_of(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_lock(path=LOCK):
    lock = json.loads(Path(path).read_text())
    if lock.get("version") != 1 or not isinstance(lock.get("assets"), list):
        raise ValueError(f"Not a version 1 scene lock: {path}")
    targets = [entry["target"] for entry in lock["assets"]]
    if len(targets) != len(set(targets)):
        raise ValueError("Two lock entries unpack into the same folder")
    for entry in lock["assets"]:
        target = PurePosixPath(entry["target"])
        if target.is_absolute() or ".." in target.parts or not str(target).startswith("generated/"):
            raise ValueError(f"Unexpected target folder: {entry['target']}")
        if len(entry["sha256"]) != 64 or entry["name"] != f"{Path(entry['name']).stem.rsplit('-', 1)[0]}-{entry['sha256'][:16]}.zip":
            raise ValueError(f"Archive name does not carry its hash: {entry['name']}")
    return lock


def render_asset_items(folder):
    """Read folder/index.json of a render-assets pack and check its shape. Returns (index, raw bytes).

    Each item key must be a plain relative path under one of the index's kinds, listed once, with a byte count and a
    lowercase SHA-256. Files themselves are not read here."""
    raw = (Path(folder) / "index.json").read_bytes()
    index = json.loads(raw)
    if index.get("version") != 1 or index.get("kind") != "render-assets" or not isinstance(index.get("items"), list):
        raise ValueError(f"Not a version 1 render-assets index: {Path(folder) / 'index.json'}")
    kinds, seen = index.get("kinds") or {}, set()
    for item in index["items"]:
        key = item.get("key", "")
        parts = PurePosixPath(key).parts
        if (not re.fullmatch(r"[A-Za-z0-9._/-]+", key) or key.startswith("/") or ".." in parts or len(parts) < 2
                or parts[0] not in kinds or key == "index.json"):
            raise ValueError(f"Unexpected render-assets key: {key!r}")
        if key in seen:
            raise ValueError(f"Render-assets key listed twice: {key}")
        seen.add(key)
        if not isinstance(item.get("bytes"), int) or item["bytes"] < 0 or not re.fullmatch(r"[a-f0-9]{64}", item.get("sha256", "")):
            raise ValueError(f"Render-assets item without a byte count or SHA-256: {key}")
    for kind, summary in kinds.items():
        if summary.get("manifest") not in seen:
            raise ValueError(f"The render-assets index does not list the {kind} manifest")
    totals = index.get("totals", {})
    if totals.get("files") != len(seen) or totals.get("bytes") != sum(i["bytes"] for i in index["items"]):
        raise ValueError("The render-assets index totals do not match its items")
    return index, raw


def check_render_assets(folder):
    """Check every file the render-assets index in `folder` names: present, byte count and SHA-256. Returns the index."""
    index, _ = render_asset_items(folder)
    for item in index["items"]:
        path = Path(folder) / item["key"]
        if not path.is_file():
            raise FileNotFoundError(f"Render-assets item missing: {item['key']}")
        if path.stat().st_size != item["bytes"]:
            raise ValueError(f"Render-assets item {item['key']}: {path.stat().st_size} bytes, the index says {item['bytes']}")
        if sha256_of(path) != item["sha256"]:
            raise ValueError(f"Render-assets item {item['key']}: SHA-256 does not match the index")
    return index


def write_lock(lock, path=LOCK):
    lock["assets"].sort(key=lambda entry: entry["target"])
    Path(path).write_text(json.dumps(lock, indent=2, sort_keys=True) + "\n")


def lock_archive(archive, target, release=None, path=LOCK):
    """Rename the archive to <stem>-<sha16>.zip and record it for `target` in the lock. Returns the entry."""
    archive = Path(archive)
    checksum = sha256_of(archive)
    stem = archive.stem
    if len(stem) > 17 and stem[-17] == "-" and all(c in "0123456789abcdef" for c in stem[-16:]):
        stem = stem[:-17]
    named = archive.with_name(f"{stem}-{checksum[:16]}.zip")
    if named != archive:
        archive.replace(named)
    lock = read_lock(path) if Path(path).exists() else {"version": 1, "release": release, "source": None, "assets": []}
    if release:
        lock["release"] = release
    lock["assets"] = [entry for entry in lock["assets"] if entry["target"] != target]
    entry = {"name": named.name, "target": target, "bytes": named.stat().st_size, "sha256": checksum}
    lock["assets"].append(entry)
    write_lock(lock, path)
    return entry, named


def verify(archive, entry):
    size = Path(archive).stat().st_size
    if size != entry["bytes"]:
        raise ValueError(f"{entry['name']}: {size} bytes, the lock says {entry['bytes']}")
    checksum = sha256_of(archive)
    if checksum != entry["sha256"]:
        raise ValueError(f"{entry['name']}: SHA-256 {checksum[:16]}…, the lock says {entry['sha256'][:16]}…")


def download(source, release, name, into):
    """Put the archive `name` at `into` (a file path) from `source`."""
    if source.startswith("gh-release:"):
        repo = source.split(":", 1)[1]
        if not release:
            raise ValueError("The lock names no release for a gh-release source")
        subprocess.run(["gh", "release", "download", release, "--repo", repo, "--pattern", name,
                        "--dir", str(into.parent), "--clobber"], check=True)
        if not into.exists():
            raise FileNotFoundError(f"{name} is not an asset of release {release}")
        return
    if source.startswith(("http://", "https://", "file://")):
        request = Request(source.rstrip("/") + "/" + name, headers={"User-Agent": "VilniusTycoon-SceneFetch/1.0"})
        with urlopen(request, timeout=120) as response, open(into, "wb") as handle:
            shutil.copyfileobj(response, handle)
        return
    path = Path(source) / name
    if not path.is_file():
        raise FileNotFoundError(f"{name} is not in {source}")
    shutil.copyfile(path, into)


def unpack(archive, folder):
    folder.mkdir(parents=True, exist_ok=True)
    root = folder.resolve()
    with ZipFile(archive) as zip_file:
        for info in zip_file.infolist():
            destination = (folder / info.filename).resolve()
            if not str(destination).startswith(str(root) + os.sep):
                raise ValueError(f"Archive entry escapes its folder: {info.filename}")
        zip_file.extractall(folder)


def fetch(source=None, dest=ROOT / "game" / "dist", cache=None, lock_path=LOCK):
    lock = read_lock(lock_path)
    source = source or os.environ.get("SCENE_ASSET_SOURCE") or lock.get("source")
    if not source:
        raise ValueError("No archive source: set it in the lock, SCENE_ASSET_SOURCE or --source")
    with tempfile.TemporaryDirectory() as temp:
        for entry in lock["assets"]:
            cached = Path(cache) / entry["name"] if cache else None
            archive = Path(temp) / entry["name"]
            if cached and cached.is_file():
                shutil.copyfile(cached, archive)
            else:
                download(source, lock.get("release"), entry["name"], archive)
            verify(archive, entry)
            if cache:
                Path(cache).mkdir(parents=True, exist_ok=True)
                shutil.copyfile(archive, Path(cache) / entry["name"])
            folder = Path(dest) / entry["target"]
            unpack(archive, folder)
            closure = ""
            if PurePosixPath(entry["target"]).name == "render-assets":
                closure = f", {len(check_render_assets(folder)['items'])} render-assets items verified"
            print(f"{entry['name']}: {entry['bytes']} bytes, SHA-256 verified{closure}, unpacked into {entry['target']}")


def pack_folder(folder, archive):
    """A folder (the massing bundle, for one) as a deterministic archive: sorted names, fixed times and modes."""
    from zipfile import ZIP_DEFLATED, ZipInfo
    folder, archive = Path(folder), Path(archive)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive, "w") as zip_file:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            info = ZipInfo(path.relative_to(folder).as_posix())
            info.external_attr = 0o100644 << 16
            zip_file.writestr(info, path.read_bytes(), compress_type=ZIP_DEFLATED, compresslevel=6)
    return archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("lock")
    lock.add_argument("archive", type=Path)
    lock.add_argument("--target", required=True)
    lock.add_argument("--release")
    lock.add_argument("--lock", type=Path, default=LOCK)
    get = commands.add_parser("fetch")
    get.add_argument("--source")
    get.add_argument("--dest", type=Path, default=ROOT / "game" / "dist")
    get.add_argument("--cache", type=Path)
    get.add_argument("--lock", type=Path, default=LOCK)
    folder = commands.add_parser("pack-folder")
    folder.add_argument("folder", type=Path)
    folder.add_argument("archive", type=Path)
    closure = commands.add_parser("check-render-assets")
    closure.add_argument("folder", type=Path)
    check = commands.add_parser("verify")
    check.add_argument("archive", type=Path)
    check.add_argument("--name")
    check.add_argument("--lock", type=Path, default=LOCK)
    args = parser.parse_args(argv)
    try:
        if args.command == "lock":
            entry, named = lock_archive(args.archive, args.target, args.release, args.lock)
            print(f"Locked {named.name} ({entry['bytes']} bytes) for {entry['target']}")
        elif args.command == "pack-folder":
            print(f"Packed {pack_folder(args.folder, args.archive)}")
        elif args.command == "check-render-assets":
            index = check_render_assets(args.folder)
            print(f"{args.folder}: {index['totals']['files']} render-assets items, {index['totals']['bytes']} bytes, "
                  f"all match index.json (sha256 {sha256_of(args.folder / 'index.json')})")
        elif args.command == "fetch":
            fetch(args.source, args.dest, args.cache, args.lock)
        else:
            name = args.name or args.archive.name
            entry = next((e for e in read_lock(args.lock)["assets"] if e["name"] == name), None)
            if not entry:
                raise ValueError(f"{name} is not in the lock")
            verify(args.archive, entry)
            print(f"{name}: matches the lock")
    except (ValueError, FileNotFoundError, subprocess.CalledProcessError, OSError) as error:
        print(f"Scene archive check failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
