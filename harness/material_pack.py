"""Vilnius PBR material pack: fetch CC0 scans, pack them and encode four KTX2 texture arrays.

Source of truth is configs/vilnius-materials.json (ARCH1 section 3.3). Everything binary lands in
CITY_CACHE/materials and never in git:

    src/<source>/<id>/...        downloaded source files, checked against the manifest SHA-256
    work/<array>/layer_NN.png    packed layer images fed to the encoder
    <array>.ktx2                 surf2k_albedo, surf2k_nra, surf1k_albedo, surf1k_nra
    pack.json                    receipts: input and output SHA-256 per array (no timestamps)

`--offline` uses only files already in the cache.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import urllib.request
import zipfile

from .context import ROOT, write_json

MANIFEST = ROOT / "configs" / "vilnius-materials.json"
SOURCES = ("polyhaven", "ambientcg")
PACKS = ("albedo", "nra")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
USER_AGENT = "vilnius-material-pack/1"
FILE_CAP = 25 * 1024 * 1024  # Cloudflare Pages per-file limit; every encoded .ktx2 must stay below it


class MaterialError(RuntimeError):
    pass


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------- manifest

def load_manifest(path=MANIFEST):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def source_files(surface):
    """Source files of one surface as {key: (url, filename)}. Poly Haven: three JPGs. ambientCG: one zip."""
    ident, res = surface["id"], surface["resolution"]
    if surface["source"] == "polyhaven":
        base = f"https://dl.polyhaven.org/file/ph-assets/Textures/jpg/{res}/{ident}/{ident}_"
        names = surface.get("maps", {})  # a few Poly Haven assets name the diffuse map "diffuse"
        return {key: (f"{base}{names.get(key, key)}_{res}.jpg", f"{ident}_{names.get(key, key)}_{res}.jpg")
                for key in ("diff", "nor_gl", "arm")}
    name = f"{ident}_{res.upper()}-JPG.zip"
    return {"zip": (f"https://ambientcg.com/get?file={name}", name)}


def validate_manifest(manifest, require_hashes=True):
    """Raise MaterialError on any schema, layer or hash problem. Returns the manifest."""
    def need(ok, message):
        if not ok:
            raise MaterialError(f"materials manifest: {message}")

    need(manifest.get("version") == 1, "version must be 1")
    need(re.match(r"^\d+\.\d+\.\d+$", str(manifest.get("ktx", {}).get("version", ""))), "ktx.version missing")
    tiers, arrays = manifest.get("tiers", {}), manifest.get("arrays", {})
    need(tiers, "tiers missing")
    need(sorted(arrays) == sorted(f"{t}_{p}" for t in tiers for p in PACKS), "arrays must be <tier>_albedo and <tier>_nra")
    for name, spec in arrays.items():
        need(spec.get("pack") in PACKS and name == f"{spec.get('tier')}_{spec['pack']}", f"array {name} is inconsistent")
        need(spec.get("format") and isinstance(spec.get("ktx_args"), list), f"array {name} needs format and ktx_args")
        layers, parts = tiers.get(spec.get("tier"), {}).get("layers"), spec.get("parts", 1)
        need(isinstance(parts, int) and parts >= 1 and layers and layers % parts == 0,
             f"array {name}: parts must divide the {layers} layers")
    seen_ids = set()
    for tier, tspec in tiers.items():
        size = tspec.get("size")
        need(isinstance(size, int) and size > 0 and size & (size - 1) == 0, f"tier {tier} size must be a power of two")
        layers = [s for s in manifest.get("surfaces", []) if s.get("tier") == tier]
        numbers = sorted(s.get("layer") for s in layers)
        need(numbers == list(range(tspec.get("layers", -1))), f"tier {tier} layers must be 0..{tspec.get('layers')} exactly once")
        for s in layers:
            tag = f"{tier}[{s['layer']}] {s.get('id')}"
            need(s.get("source") in SOURCES, f"{tag}: unknown source")
            need(re.match(r"^[A-Za-z0-9_]+$", s.get("id", "")), f"{tag}: bad asset id")
            need(s.get("resolution") == tspec.get("source_resolution"), f"{tag}: resolution must be {tspec.get('source_resolution')}")
            need(isinstance(s.get("tile_metres"), (int, float)) and s["tile_metres"] > 0, f"{tag}: tile_metres must be > 0")
            need(s.get("name"), f"{tag}: name missing")
            key = (s["source"], s["id"], s["resolution"])
            need(key not in seen_ids, f"{tag}: asset used twice")
            seen_ids.add(key)
            hashes = s.get("sha256") or {}
            need(sorted(hashes) == sorted(source_files(s)) or not require_hashes, f"{tag}: sha256 keys must be {sorted(source_files(s))}")
            need(not require_hashes or all(HEX64.match(h or "") for h in hashes.values()), f"{tag}: sha256 must be 64 hex digits")
    return manifest


def surfaces_of(manifest, tier):
    return sorted((s for s in manifest["surfaces"] if s["tier"] == tier), key=lambda s: s["layer"])


# ---------------------------------------------------------------- fetch

def download(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()
    except OSError as error:
        raise MaterialError(f"download failed: {url}: {error}") from error


def fetch_surface(surface, cache, offline=False, fetch=download, lock=False):
    """Make every source file of a surface present in the cache and verified. Returns {key: Path}.

    With lock=True the SHA-256 of what was fetched replaces the manifest value instead of being checked.
    """
    folder = Path(cache) / "src" / surface["source"] / surface["id"]
    paths = {}
    for key, (url, filename) in source_files(surface).items():
        path = folder / filename
        want = (surface.get("sha256") or {}).get(key)
        if not path.is_file():
            if offline:
                raise MaterialError(f"--offline: {path} is not in the cache")
            data = fetch(url)
            folder.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            part.write_bytes(data)
            os.replace(part, path)
        got = sha256_file(path)
        if lock:
            surface.setdefault("sha256", {})[key] = got
        elif got != want:
            raise MaterialError(f"{path}: SHA-256 {got} does not match the manifest ({want}). Delete the file to refetch.")
        paths[key] = path
    return paths


# ---------------------------------------------------------------- pack

def _pil():
    try:
        import numpy
        from PIL import Image
    except ImportError as error:
        raise MaterialError(f"Pillow and numpy are required to pack textures: {error}") from error
    return numpy, Image


def _read_maps(surface, paths):
    """Return (albedo, normal, roughness, ao) as PIL images. ao is None when the source has none."""
    _, Image = _pil()
    if surface["source"] == "polyhaven":
        arm = Image.open(paths["arm"]).convert("RGB")
        return (Image.open(paths["diff"]).convert("RGB"), Image.open(paths["nor_gl"]).convert("RGB"),
                arm.getchannel("G"), arm.getchannel("R"))
    with zipfile.ZipFile(paths["zip"]) as archive:
        stem = paths["zip"].stem
        members = {m.rsplit("_", 1)[-1].lower(): m for m in archive.namelist() if m.lower().endswith(".jpg")}

        def get(suffix, required=True):
            member = members.get(suffix)
            if member is None:
                if required:
                    raise MaterialError(f"{stem}: zip has no *_{suffix}")
                return None
            return Image.open(io.BytesIO(archive.read(member))).convert("RGB")
        ao = get("ambientocclusion.jpg", required=False)
        return (get("color.jpg"), get("normalgl.jpg"), get("roughness.jpg").getchannel("R"),
                ao.getchannel("R") if ao else None)


def pack_surface(surface, paths, size):
    """Return (albedo RGB image, NRA RGBA image) at size x size. NRA = normal X, normal Y, roughness, AO."""
    numpy, Image = _pil()
    albedo, normal, rough, ao = _read_maps(surface, paths)
    fit = lambda image: image if image.size == (size, size) else image.resize((size, size), Image.LANCZOS)
    albedo, normal, rough = fit(albedo), fit(normal), fit(rough)
    ao = fit(ao) if ao is not None else Image.new("L", (size, size), 255)
    nra = Image.merge("RGBA", (normal.getchannel("R"), normal.getchannel("G"), rough, ao))
    return albedo, nra


# ---------------------------------------------------------------- encode

def find_ktx(explicit=None):
    return explicit or os.environ.get("KTX") or shutil.which("ktx")


def ktx_version(ktx):
    out = subprocess.run([ktx, "--version"], capture_output=True, text=True, check=False)
    match = re.search(r"v(\d+\.\d+\.\d+)", out.stdout + out.stderr)
    return match.group(1) if match else None


def encode_array(ktx, spec, layers, out):
    """Encode layer PNGs (in layer order) to one KTX2 array texture with `ktx create`."""
    out.parent.mkdir(parents=True, exist_ok=True)
    part = out.with_name(out.name + ".part")
    command = [ktx, "create", "--format", spec["format"], *spec["ktx_args"], "--layers", str(len(layers)),
               "--generate-mipmap", *map(str, layers), str(part)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        part.unlink(missing_ok=True)
        lines = [l for l in (result.stderr + result.stdout).splitlines() if l.strip() and "warning" not in l]
        raise MaterialError(f"ktx create failed for {out.name}: {' | '.join(lines)[:400]}")
    size = part.stat().st_size
    if size >= FILE_CAP:
        part.unlink(missing_ok=True)
        raise MaterialError(f"{out.name} is {size} bytes, over the {FILE_CAP} byte Cloudflare file cap. "
                            f'Raise "parts" for this array in the manifest.')
    os.replace(part, out)


def array_files(name, parts):
    """File stems of one array: the name itself, or name_0..name_{parts-1} when the array is split."""
    return [name] if parts == 1 else [f"{name}_{i}" for i in range(parts)]


def build(manifest, cache, offline=False, ktx=None, force=False, fetch=download, log=print):
    """Fetch, pack and encode all arrays. Returns the receipts written to CITY_CACHE/materials/pack.json."""
    validate_manifest(manifest)
    root = Path(cache) / "materials"
    ktx = find_ktx(ktx)
    if not ktx:
        raise MaterialError(f"ktx not found. Install KTX-Software {manifest['ktx']['version']} or set KTX=/path/to/ktx.")
    found = ktx_version(ktx)
    if found != manifest["ktx"]["version"]:
        raise MaterialError(f"ktx {found} found, manifest pins {manifest['ktx']['version']}")
    receipt_path = root / "pack.json"
    old = json.loads(receipt_path.read_text()) if receipt_path.is_file() else {}
    receipts = {"version": 1, "ktx": found, "arrays": {}}
    packed = {}
    for tier, tspec in sorted(manifest["tiers"].items()):
        surfaces = surfaces_of(manifest, tier)
        inputs = {s["layer"]: fetch_surface(s, root, offline, fetch) for s in surfaces}
        for pack in PACKS:
            name = f"{tier}_{pack}"
            spec = manifest["arrays"][name]
            parts = spec.get("parts", 1)
            stems = array_files(name, parts)
            key = sha256_bytes(json.dumps([spec, tspec, [(s["layer"], s["sha256"]) for s in surfaces], found],
                                          sort_keys=True).encode())
            outs = [root / f"{stem}.ktx2" for stem in stems]
            priors = [old.get("arrays", {}).get(stem, {}) for stem in stems]
            if not force and all(p.get("input_key") == key and o.is_file() and sha256_file(o) == p.get("sha256")
                                 for o, p in zip(outs, priors)):
                log(f"{name}: up to date")
                receipts["arrays"].update(zip(stems, priors))
                continue
            if tier not in packed:
                packed[tier] = {s["layer"]: pack_surface(s, inputs[s["layer"]], tspec["size"]) for s in surfaces}
            per_part = len(surfaces) // parts
            for index, (stem, out) in enumerate(zip(stems, outs)):
                chunk = surfaces[index * per_part:(index + 1) * per_part]
                work = root / "work" / stem
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir(parents=True)
                files = []
                for s in chunk:
                    image = packed[tier][s["layer"]][PACKS.index(pack)]
                    files.append(work / f"layer_{s['layer']:02d}.png")
                    image.save(files[-1], optimize=False)
                log(f"{stem}: encoding {len(files)} layers at {tspec['size']}px")
                encode_array(ktx, spec, files, out)
                shutil.rmtree(work, ignore_errors=True)
                receipts["arrays"][stem] = {
                    "input_key": key, "array": name, "first_layer": chunk[0]["layer"],
                    "layers": [s["id"] for s in chunk],
                    "bytes": out.stat().st_size, "sha256": sha256_file(out)}
    write_json(receipt_path, receipts)
    return receipts


def lock_manifest(path, cache, fetch=download, log=print):
    """Download every source and write its SHA-256 into the manifest file (maintainer step)."""
    manifest = load_manifest(path)
    validate_manifest(manifest, require_hashes=False)
    for surface in manifest["surfaces"]:
        fetch_surface(surface, Path(cache) / "materials", fetch=fetch, lock=True)
        log(f"locked {surface['tier']}[{surface['layer']}] {surface['id']}")
    validate_manifest(manifest)
    Path(path).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def command(args):
    try:
        if args.lock:
            lock_manifest(MANIFEST, args.cache)
            return 0
        receipts = build(load_manifest(), args.cache, offline=args.offline, force=args.force)
    except MaterialError as error:
        print(f"render-assets materials: {error}")
        return 1
    for name, item in receipts["arrays"].items():
        print(f"{name}.ktx2  {item['bytes'] / 1048576:.1f} MiB  sha256 {item['sha256'][:16]}")
    return 0
