"""Bake per-leaf sky visibility, bent normal and contact AO pages (ARCH1 section 5, P4-09).

Each 500 m leaf gets one RGBA8 page of (N x N) texels. The texel grid is vertex-aligned: texel i sits at
leaf_x0 + i * leaf / (N - 1), so the last texel row and column of one leaf are the same world points as the first
row and column of its neighbour. Every texel is a pure function of the occluder heights around its world point,
so adjacent leaves agree on the seam bit for bit.

Channels (unorm8, row-major, row 0 at the leaf's north edge z0, column 0 at its west edge x0):
  R  sky_vis     cosine-weighted share of the sky hemisphere that is open, 0..1
  G  contact_ao  openness within CONTACT_RANGE_M (1 = no nearby wall), multiply with sky_vis at runtime
  B  bent_dir.x  octahedral encoding of the mean open direction (x east, y up, z south), u = x * 0.5 + 0.5
  A  bent_dir.y  octahedral v, same encoding

Occluders come from the massing chunks (docs/MASSING-FORMAT.md). Each building is a prism: its outline minus the
holes (courtyards), as tall as its highest roof vertex above its own base.
shortcut: flat ground, so slopes between buildings are ignored. Upgrade when a terrain-aware bake is needed.
shortcut: a 2.5D heightfield has no overhangs, so eaves and bridge undersides get no extra occlusion beyond their
prism. Upgrade by adding an under-surface layer to the march.

Run it as `python -m harness.sky_visibility` or through `./city render-assets skyvis`.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

import numpy as np
from PIL import Image, ImageDraw

from .context import DEFAULT_CACHE, write_json

LEAF_SIZE_M = 500
PAGE_SIZE = 257
RANGE_M = 64.0  # sky march reach, also the shared border width
CONTACT_RANGE_M = 6.0
AZIMUTHS = 16
STEPS = 24
MIN_STEP_M = 1.5
EYE_M = 0.3
FORMAT = "RGBA8unorm"
CHUNK_REACH_M = 160.0  # objects belong to the chunk of their representative point and may extend past its edge


def prism_from_object(outer, holes, height):
    return dict(outer=outer, holes=holes, height=float(height))


def rasterize(prisms, x0, z0, width, depth):
    """Height grid (1 m cells, cell (i, j) covers [x0 + j, x0 + j + 1) x [z0 + i, z0 + i + 1)) of the highest prism."""
    grid = np.zeros((depth, width), dtype=np.float32)
    for prism in prisms:
        points = np.asarray(prism["outer"], dtype=np.float64)
        # Cell centres are at +0.5, so shift the world outline by -0.5 to land on pixel centres.
        jx, iz = points[:, 0] - x0 - 0.5, points[:, 1] - z0 - 0.5
        lo_j, hi_j = max(int(math.floor(jx.min())) - 1, 0), min(int(math.ceil(jx.max())) + 2, width)
        lo_i, hi_i = max(int(math.floor(iz.min())) - 1, 0), min(int(math.ceil(iz.max())) + 2, depth)
        if lo_j >= hi_j or lo_i >= hi_i:
            continue
        mask = Image.new("L", (hi_j - lo_j, hi_i - lo_i), 0)
        draw = ImageDraw.Draw(mask)
        draw.polygon([(float(a - lo_j), float(b - lo_i)) for a, b in zip(jx, iz)], fill=255)
        for hole in prism["holes"]:
            hp = np.asarray(hole, dtype=np.float64)
            draw.polygon([(float(a - x0 - 0.5 - lo_j), float(b - z0 - 0.5 - lo_i)) for a, b in hp], fill=0)
        inside = np.asarray(mask) > 0
        view = grid[lo_i:hi_i, lo_j:hi_j]
        np.maximum(view, np.where(inside, np.float32(prism["height"]), np.float32(0)), out=view)
    return grid


def _directions(count):
    angles = (np.arange(count) + 0.5) * (2 * math.pi / count)
    return np.cos(angles), np.sin(angles)


def _distances(steps, reach):
    return MIN_STEP_M * (reach / MIN_STEP_M) ** (np.arange(steps) / (steps - 1))


def octahedral(vectors):
    """Unit vectors (n, 3) to octahedral (u, v) in [-1, 1]."""
    v = vectors / np.abs(vectors).sum(axis=1, keepdims=True)
    folded = (1 - np.abs(v[:, [2, 0]])) * np.where(v[:, [0, 2]] >= 0, 1.0, -1.0)
    low = v[:, 1] < 0
    u, w = v[:, 0].copy(), v[:, 2].copy()
    u[low], w[low] = folded[low, 0], folded[low, 1]
    return np.stack([u, w], axis=1)


def octahedral_decode(uv):
    u, w = uv[:, 0], uv[:, 1]
    y = 1 - np.abs(u) - np.abs(w)
    x, z = u.copy(), w.copy()
    low = y < 0
    x[low] = (1 - np.abs(w[low])) * np.where(u[low] >= 0, 1.0, -1.0)
    z[low] = (1 - np.abs(u[low])) * np.where(w[low] >= 0, 1.0, -1.0)
    out = np.stack([x, y, z], axis=1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def bake_page(heights, grid_x, grid_z, page_x, page_z, leaf_size=LEAF_SIZE_M, size=PAGE_SIZE, reach=RANGE_M):
    """Bake one page. `heights` cell (0, 0) starts at world (grid_x, grid_z). The page's texel (0, 0) is at
    (page_x, page_z). Returns (rgba uint8 (size, size, 4), dict of float sky_vis, contact_ao, bent)."""
    depth, width = heights.shape
    idx = np.arange(size, dtype=np.int64)
    wx = page_x + idx * leaf_size / (size - 1) - grid_x
    wz = page_z + idx * leaf_size / (size - 1) - grid_z
    gx, gz = (a.ravel() for a in np.meshgrid(wx, wz))

    def cell(x, z):
        j = np.floor(x).astype(np.int64)
        i = np.floor(z).astype(np.int64)
        ok = (j >= 0) & (j < width) & (i >= 0) & (i < depth)
        return np.where(ok, heights[np.clip(i, 0, depth - 1), np.clip(j, 0, width - 1)], 0.0).astype(np.float64)

    eye = cell(gx, gz) + EYE_M
    dirs_x, dirs_z = _directions(AZIMUTHS)
    dists = _distances(STEPS, reach)
    sky_sum = np.zeros(gx.shape)
    contact_sum = np.zeros(gx.shape)
    bent = np.zeros(gx.shape + (3,))
    for k in range(AZIMUTHS):
        tan_all = np.zeros(gx.shape)
        tan_near = np.zeros(gx.shape)
        for d in dists:
            t = np.maximum((cell(gx + dirs_x[k] * d, gz + dirs_z[k] * d) - eye) / d, 0.0)
            np.maximum(tan_all, t, out=tan_all)
            if d <= CONTACT_RANGE_M:
                np.maximum(tan_near, t, out=tan_near)
        sky_sum += 1.0 / (1.0 + tan_all ** 2)  # cos^2 of the horizon elevation
        contact_sum += 1.0 / (1.0 + tan_near ** 2)
        sin_h = tan_all / np.sqrt(1.0 + tan_all ** 2)
        bent[:, 0] += dirs_x[k] * (1.0 - sin_h ** 2) ** 1.5 / 3.0
        bent[:, 2] += dirs_z[k] * (1.0 - sin_h ** 2) ** 1.5 / 3.0
        bent[:, 1] += (1.0 - sin_h ** 3) / 3.0
    sky, contact = sky_sum / AZIMUTHS, contact_sum / AZIMUTHS
    bent /= np.linalg.norm(bent, axis=1, keepdims=True)
    rgba = np.empty((size * size, 4), dtype=np.uint8)
    rgba[:, 0] = np.rint(np.clip(sky, 0, 1) * 255)
    rgba[:, 1] = np.rint(np.clip(contact, 0, 1) * 255)
    rgba[:, 2:] = np.rint((octahedral(bent) * 0.5 + 0.5) * 255)
    return rgba.reshape(size, size, 4), dict(sky_vis=sky, contact_ao=contact, bent=bent)


def bake_leaf(prisms, column, row, leaf_size=LEAF_SIZE_M, size=PAGE_SIZE, reach=RANGE_M):
    """Bake leaf (column, row) from the prisms in range. The occluder grid spans the leaf plus a `reach` border."""
    border = int(math.ceil(reach)) + 2
    x0, z0 = column * leaf_size - border, row * leaf_size - border
    span = leaf_size + 2 * border
    heights = rasterize(prisms, x0, z0, span, span)
    return bake_page(heights, x0, z0, column * leaf_size, row * leaf_size, leaf_size, size, reach)


def decode_page(rgba):
    """Back to floats: sky_vis, contact_ao, bent (unit vectors). Used by tests and the preview."""
    flat = rgba.reshape(-1, 4).astype(np.float64) / 255.0
    return flat[:, 0], flat[:, 1], octahedral_decode(flat[:, 2:] * 2 - 1)


# --- massing input ---------------------------------------------------------------------------------------------

def decode_chunk(data, bbox):
    """Prisms of one massing .bin chunk (docs/MASSING-FORMAT.md). bbox is the chunk's [x0, z0, x1, z1] in metres."""
    magic, _version, _layer, _r, _col, _row, n, nv, nt, nr = struct.unpack_from("<4sHBBiiIIII", data)
    if magic != b"VTMS":
        raise ValueError("Not a massing chunk")
    record = struct.Struct("<HHBBBBh3B3BHhhBBI")
    offset, objects = 32, []
    for _ in range(n):
        f = record.unpack_from(data, offset)
        objects.append((f[0], f[2]))  # vertex count, ring count
        offset += record.size
    rings = struct.unpack_from(f"<{nr}H", data, offset)
    offset += 2 * nr
    offset += -offset % 4
    verts = np.frombuffer(data, dtype="<i2", count=3 * nv, offset=offset).reshape(nv, 3)
    cx, cz = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    prisms, v, r = [], 0, 0
    for count, ring_count in objects:
        mine = verts[v:v + count]
        counts = rings[r:r + ring_count]
        pieces, at = [], 0
        for c in counts:
            pieces.append(mine[at:at + c])
            at += c
        v, r = v + count, r + ring_count
        if not pieces or len(pieces[0]) < 3:
            continue
        top = float(mine[:, 2].max()) / 10.0
        to_m = lambda p: np.stack([cx + p[:, 0] / 10.0, cz + p[:, 1] / 10.0], axis=1)
        prisms.append(prism_from_object(to_m(pieces[0]), [to_m(p) for p in pieces[1:] if len(p) >= 3], top))
    return prisms


def load_prisms(massing_index, bounds, layers=("m1",)):
    """Prisms from every chunk file whose bbox, grown by CHUNK_REACH_M, meets bounds = (x0, z0, x1, z1)."""
    index_path = Path(massing_index)
    if index_path.is_dir():
        index_path = next(iter(sorted(index_path.glob("massing-*.json"))))
    index = json.loads(index_path.read_text())
    x0, z0, x1, z1 = bounds
    prisms = []
    for chunk in index["chunks"]:
        b = chunk["bbox"]
        if b[2] + CHUNK_REACH_M < x0 or b[0] - CHUNK_REACH_M > x1 or b[3] + CHUNK_REACH_M < z0 or b[1] - CHUNK_REACH_M > z1:
            continue
        for layer in layers:
            entry = chunk.get(layer)
            if entry:
                prisms += decode_chunk((index_path.parent / entry["file"]).read_bytes(), b)
    return prisms


# --- output ----------------------------------------------------------------------------------------------------

def build_skyvis(prisms, leaves, out, *, leaf_size=LEAF_SIZE_M, size=PAGE_SIZE, reach=RANGE_M, stats=None):
    """Bake the (column, row) leaves into `out`/skyvis-<c>-<r>-<hash>.bin and write `out`/index.json.

    Pure function of its inputs: same prisms and leaves give the same bytes and the same index. Returns the index.
    `stats`, if a list, receives one dict of float statistics per leaf."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    items = []
    for column, row in sorted(set(map(tuple, leaves))):
        rgba, floats = bake_leaf(prisms, column, row, leaf_size, size, reach)
        data = rgba.tobytes()
        digest = hashlib.sha256(data).hexdigest()
        name = f"skyvis-{column}-{row}-{digest[:16]}.bin"
        (out / name).write_bytes(data)
        items.append(dict(key=f"{column},{row}", file=name, bytes=len(data), sha256=digest))
        if stats is not None:
            stats.append(dict(key=f"{column},{row}", sky_min=float(floats["sky_vis"].min()),
                              sky_median=float(np.median(floats["sky_vis"])), sky_max=float(floats["sky_vis"].max())))
    index = dict(version=1, kind="skyvis", format=FORMAT, width=size, height=size, leaf_size_m=leaf_size,
                 border_m=reach, contact_range_m=CONTACT_RANGE_M, vertex_aligned=True,
                 channels=["sky_vis", "contact_ao", "bent_oct_u", "bent_oct_v"], items=items,
                 totals=dict(files=len(items), bytes=sum(i["bytes"] for i in items)))
    write_json(out / "index.json", index)
    return index


def parse_leaf(text):
    column, row = text.split(",")
    return int(column), int(row)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="sky_visibility", description=__doc__.split("\n")[0])
    parser.add_argument("--cache", default=os.environ.get("CITY_CACHE", DEFAULT_CACHE))
    parser.add_argument("--massing", required=True, help="Massing index JSON, or the directory that holds it.")
    parser.add_argument("--out", help="Output directory. Default: <cache>/render-assets/skyvis.")
    parser.add_argument("--leaf", action="append", type=parse_leaf, default=[], help="Leaf as column,row. Repeatable.")
    parser.add_argument("--rect", help="Leaf range column0,row0,column1,row1 (inclusive).")
    parser.add_argument("--canopy", action="store_true", help="Let tree canopy blocks occlude too.")
    parser.add_argument("--offline", action="store_true", help="Accepted for the dispatcher. This bake reads no network.")
    args = parser.parse_args(argv)
    leaves = list(args.leaf)
    if args.rect:
        c0, r0, c1, r1 = (int(v) for v in args.rect.split(","))
        leaves += [(c, r) for c in range(c0, c1 + 1) for r in range(r0, r1 + 1)]
    if not leaves:
        parser.error("Give --leaf or --rect.")
    out = Path(args.out) if args.out else Path(args.cache) / "render-assets" / "skyvis"
    started = time.perf_counter()
    cs = [c for c, _ in leaves], [r for _, r in leaves]
    bounds = (min(cs[0]) * LEAF_SIZE_M - RANGE_M, min(cs[1]) * LEAF_SIZE_M - RANGE_M,
              (max(cs[0]) + 1) * LEAF_SIZE_M + RANGE_M, (max(cs[1]) + 1) * LEAF_SIZE_M + RANGE_M)
    prisms = load_prisms(args.massing, bounds, ("m1", "canopy") if args.canopy else ("m1",))
    stats = []
    index = build_skyvis(prisms, leaves, out, stats=stats)
    sky = [s[k] for s in stats for k in ("sky_min",)]
    print(f"skyvis leaves={len(stats)} prisms={len(prisms)} bytes={index['totals']['bytes']} "
          f"seconds={time.perf_counter() - started:.1f} sky_min={min(sky):.3f} "
          f"sky_median={float(np.median([s['sky_median'] for s in stats])):.3f} "
          f"sky_max={max(s['sky_max'] for s in stats):.3f} out={out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
