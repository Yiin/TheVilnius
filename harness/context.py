"""Area configuration and an external, content-checked acquisition cache."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from urllib.parse import urlsplit

from .districts import reject_non_json


ROOT = Path(__file__).resolve().parents[1]
# A frozen file from a retired service request keeps serving builds that already hold it.
FROZEN_SOURCES = {
    "inventory-vilnius/districts-seniunijos.geojson": (
        "inventory-vilnius/districts.geojson",
        "https://zemelapiai.vplanas.lt/arcgis/rest/services/Open_Data/Vilniaus_miesto_ribos/MapServer/1/query"
        "?where=1%3D1&outFields=SENIUNIJA%2CNR&outSR=4326&f=geojson"),
}
if sys.platform == "darwin":
    DEFAULT_CACHE = Path.home() / "Library/Application Support/Vilnius Tycoon/sources"
else:
    DEFAULT_CACHE = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "vilnius-tycoon/sources"


def source_roots():
    """Read-only source roots from CITY_SOURCE_ROOTS (os.pathsep-separated; `--source-root` on the CLI sets it)."""
    return [Path(p).expanduser().resolve() for p in os.environ.get("CITY_SOURCE_ROOTS", "").split(os.pathsep) if p]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as stream:
        temp = Path(stream.name)
    try:
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, ensure_ascii=False, allow_nan=False, sort_keys=True,
                      separators=(",", ":"))
            stream.write("\n")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def area(value):
    path = Path(value)
    if not path.is_file():
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", value):
            raise ValueError(f"Unknown configuration: {value}")
        path = ROOT / "configs" / f"{value}.json"
    config = json.loads(path.read_text())
    config["_directory"] = str(path.resolve().parent)
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", config["id"]):
        raise ValueError("Area ID must be a lowercase slug.")
    w, s, e, n = config["bbox"]
    if not (-180 <= w < e <= 180 and -90 <= s < n <= 90):
        raise ValueError("Invalid WGS84 bounds (west, south, east, north).")
    if not config["title"].strip():
        raise ValueError("The area needs a display title.")
    if "monuments_file" in config:
        config["monuments"] = json.loads((path.parent / config["monuments_file"]).read_text())
    if "road_views_file" in config:
        config["road_views"] = json.loads((path.parent / config["road_views_file"]).read_text())
    for point in [*config.get("landmarks", []), *config.get("water_views", []), *config.get("street_views", []), *config.get("road_views", [])]:
        if not (w <= point["lon"] <= e and s <= point["lat"] <= n):
            raise ValueError(f"View outside the configured bounds: {point['id']}")
    return config


class BuildContext:
    def __init__(self, config, cache, offline=False, roots=None):
        self.config = config
        self.offline = offline
        self.cache = Path(cache).expanduser().resolve()
        if self.cache.is_relative_to(ROOT):
            raise ValueError("Choose a raw source cache outside the project.")
        self.cache.mkdir(parents=True, exist_ok=True)
        # Another builder's cache, read but never written: a source missing here is taken from a root when the root
        # holds it with its receipt, checked exactly as a cached file (docs/DISTRICT-QUEUE.md, shared caches).
        self.roots = [r for r in (source_roots() if roots is None else [Path(r).expanduser().resolve() for r in roots])
                      if r != self.cache]
        self.records = {}

    @property
    def bbox(self):
        # Stages track config reads at execution time. An eager copy hides
        # bounds changes from cached stages that only read context.bbox.
        return tuple(self.config["bbox"])

    def reference(self, name):
        return Path(self.config["_directory"]) / name

    def fetch(self, key, url, *, data=None, headers=None):
        frozen = FROZEN_SOURCES.get(key)
        if frozen and any((base / ".receipts" / (frozen[0] + ".json")).is_file() and (base / frozen[0]).is_file()
                          for base in [self.cache, *self.roots]):
            return self.fetch(*frozen)
        path = (self.cache / key).resolve()
        request = {"url": url, "request_body_sha256": hashlib.sha256(data).hexdigest() if data is not None else None}
        plain = not Path(key).is_absolute() and ".." not in Path(key).parts
        if not path.is_relative_to(self.cache) or path == self.cache:
            # A link out of the cache is followed only into a declared read-only root, and only to be read.
            root = next((r for r in self.roots if path.is_relative_to(r) and path != r), None)
            if root is None or not plain or urlsplit(url).scheme not in {"https", "http"}:
                raise ValueError("The cache key must identify a file inside the source cache"
                                 " (a link must lead into a declared --source-root).")
            return self._read_only(key, root, path.relative_to(root).as_posix(), request)
        if urlsplit(url).scheme not in {"https", "http"}:
            raise ValueError("Expected a web source URL.")
        if plain and not path.is_file():
            for root in self.roots:
                candidate = (root / key).resolve()
                if (candidate.is_relative_to(root) and candidate.is_file()
                        and (root / ".receipts" / (key + ".json")).is_file()):
                    return self._read_only(key, root, key, request)
        control = self.cache / ".receipts" / key
        control.parent.mkdir(parents=True, exist_ok=True)
        receipt = control.with_name(control.name + ".json")
        lock = control.with_name(control.name + ".lock")
        if self.offline and path.is_file() and receipt.is_file():
            saved = json.loads(receipt.read_text())
            self._verify(key, path, request, saved)
            self.records[key] = saved
            return path
        with lock.open("a+b") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            old = json.loads(receipt.read_text()) if receipt.exists() else None
            if old and any(old[k] != v for k, v in request.items()):
                raise ValueError(f"Cache key reused for a different request: {key}")
            if not path.is_file():
                if self.offline:
                    raise FileNotFoundError(f"Missing offline source: {key}")
                path.parent.mkdir(parents=True, exist_ok=True)
                self._download(path, url, data, headers or {})
            if old:
                self._verify(key, path, request, old)
            else:
                old = dict(request, key=key, bytes=path.stat().st_size, sha256=digest(path),
                           cached_at_utc=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
                write_json(receipt, old)
            self.records[key] = old
        return path

    def holds(self, key):
        """Whether the cache or a read-only root has this source with its receipt (what an offline fetch needs)."""
        return any((base / key).is_file() and (base / ".receipts" / (key + ".json")).is_file()
                   for base in [self.cache, *self.roots])

    def _read_only(self, key, root, root_key, request):
        """A source from a read-only root: its own receipt, the same request and checksum checks, no write."""
        path = (root / root_key).resolve()
        receipt = root / ".receipts" / (root_key + ".json")
        if not path.is_file() or not receipt.is_file():
            raise FileNotFoundError(f"Missing read-only source or its receipt: {root_key} in {root}")
        saved = json.loads(receipt.read_text())
        self._verify(key, path, request, saved)
        self.records[key] = saved
        return path

    @staticmethod
    def _verify(key, path, request, receipt):
        if any(receipt[k] != v for k, v in request.items()):
            raise ValueError(f"Cache key reused for a different request: {key}")
        if receipt["sha256"] != digest(path):
            raise ValueError(f"Checksum differs from the original receipt: {key}. Use a fresh cache to acquire another snapshot.")

    @staticmethod
    def _download(path, url, data, headers):
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
        try:
            args = ["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "2",
                    "--connect-timeout", "18", "--max-time", "300", "--output", str(temp)]
            for name, value in headers.items():
                args.extend(["--header", f"{name}: {value}"])
            if data is not None:
                args.extend(["--data-binary", "@-"])
            args[1:1] = ["--write-out", "%{content_type}"]
            sent = subprocess.run([*args, "--", url], input=data, check=True, stdout=subprocess.PIPE, text=True)
            if temp.stat().st_size == 0:
                raise ValueError(f"Empty download from {url}")
            if path.suffix in {".json", ".geojson"}:
                reject_non_json(temp, sent.stdout, url)
            temp.replace(path)
        finally:
            temp.unlink(missing_ok=True)
