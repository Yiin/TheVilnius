// Pass "crowns" (ARCH1 3.8, 3.9, 4 row 8; bead P4-04): GPU runtime for 6,517,922 Medziu_lajos measured
// Vilnius tree crowns. Budget: 1.20 (with foliage) ms on RTX 4080 Laptop, 0.45 (with foliage) ms on RTX 5090
// (strict P4-04 target: forest-edge view <= 0.30 ms on RTX 5090).
//
// Consumes renderAssets.crowns.getResidentChunks() directly on the GPU without CPU re-parsing (re-synced only
// when renderAssets.crowns.version changes) and streams the 8 Lithuanian species x 2 variants from
// renderAssets.trees asynchronously. Stays safely dormant (0 GPU work) when renderAssets.crowns is absent/empty.
//
// Terrain elevation: in Vilnius Medziu_lajos, Pagrindo_altitude == 0 (flag bit 0 = GROUND_UNRESOLVED).
// Call pass.setTerrainHeight(gridOrTexture) or expose scene.terrainHeight / pools.ground.terrainHeight
// (e.g. Tyaicoon's terrain.city_lattice) so crowns sample real Vilnius topography (Gediminas Hill, Vingis Park,
// Belmontas, Neris riverbanks) on the GPU.

import {DEPTH, VT36_LAYOUT} from '../engine/contract.js';
import {track, untrack} from '../engine/device.js';
import {frustumPlanes} from './cull.js';
import {SHADOW} from './shadows.js';

// WebGPU flag constants (browser globals are absent under Node tests).
const BUF = Object.freeze({
  MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, INDEX: 0x10, VERTEX: 0x20,
  UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100,
});
const TEX = Object.freeze({
  COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4, RENDER_ATTACHMENT: 0x10,
});
const STAGE = Object.freeze({VERTEX: 1, FRAGMENT: 2, COMPUTE: 4});
const MAP_READ = 0x1;

// Binary & GPU layout constants (mirrored in shaders/crowns.wgsl).
export const VT36_ARCHETYPE_HEADER_BYTES = 128;
export const VT36_STRIDE = 36;
export const CROWN_RECORD_BYTES = 16;
export const CROWN_BIAS = 32768;
export const CROWN_HEIGHT_STEP = 0.25;
export const CROWN_RADIUS_STEP = 0.1;
export const CROWN_FLAG_GROUND_UNRESOLVED = 1;

export const SPECIES_COUNT = 8;
export const VARIANT_COUNT = 16;
export const SPECIES_NAMES = Object.freeze(['pine', 'spruce', 'birch', 'linden', 'oak', 'maple', 'willow', 'poplar']);
export const CONIFER_SPECIES = Object.freeze(new Set([0, 1])); // pine, spruce

export const LOD0_PER_VARIANT = 1024;
export const LOD1_PER_VARIANT = 4096;
export const IMPOSTOR_CAP = 131072;
export const SHADOW_PER_VARIANT = 2048;

export const LOD0_BASE = 0;
export const LOD1_BASE = VARIANT_COUNT * LOD0_PER_VARIANT;                    // 16384
export const IMPOSTOR_BASE = LOD1_BASE + VARIANT_COUNT * LOD1_PER_VARIANT;    // 81920
export const SHADOW_BASE = IMPOSTOR_BASE + IMPOSTOR_CAP;                      // 212992
export const TOTAL_INSTANCE_SLOTS = SHADOW_BASE + VARIANT_COUNT * SHADOW_PER_VARIANT; // 245760

export const CROWN_PARAMS_BYTES = 464;
export const ARCHETYPE_INFO_BYTES = 96;
export const ARCHETYPE_TABLE_BYTES = VARIANT_COUNT * ARCHETYPE_INFO_BYTES;    // 1536
export const CHUNK_PARAMS_BYTES = 64;
export const CHUNK_PARAMS_STRIDE = 256;
export const CROWN_INSTANCE_BYTES = 32;
export const DRAW_SLOT_STRIDE = 256;
export const VIEW_OVERRIDE_BYTES = 112;
export const VIEW_OVERRIDE_STRIDE = 256;
export const INDIRECT_SLOT_COUNT = 97; // 0..15 LOD0 wood, 16..31 LOD0 leaf, 32..47 LOD1 wood, 48..63 LOD1 leaf, 64..79 ShW, 80..95 ShL, 96 Imp
export const INDIRECT_BYTES = 2048;
export const ZERO_DRAW_SLOT_OFF = 48 * DRAW_SLOT_STRIDE;
export const COUNTER_WORDS = 64;
export const MAX_ACTIVE_CHUNKS = 32;
export const MAX_TILES = 8192;
export const READBACK_RING = 3;
export const LEAF_ATLAS_SIZE = 1024;
export const IMPOSTOR_ATLAS_SIZE = 1024; // 128x128 per octahedral cell (matches >91 px at 220 m, 4x less VRAM)
export const ATLAS_MIPS = 6;             // stops before cross-cell bleed on 8x8 and 4x4 grids

export const CULL_FLAG_HIZ = 1;
export const CULL_FLAG_SHADOW = 2;
export const CULL_FLAG_FIRST_INSTANCE = 4;

export const CROWN_LOD = Object.freeze({
  lod0End: 18,           // near full trunk/branch/leaf mesh cutoff (m, scaled by tree height/18)
  lod0Fade: 3,           // half-width of dithered LOD0 <-> LOD1 cross-fade (m)
  lod1End: 52,           // mid crown-card mesh cutoff (m, scaled by tree height/18)
  lod1Fade: 8,           // half-width of dithered LOD1 <-> Impostor cross-fade (m)
  maxDist: 2200,         // far octahedral impostor horizon (m)
  shadowMaxDist: 85,     // shadow caster distance cutoff (m, cascade 0)
  maxLod0Total: 6,       // total LOD0 tree cap protecting triangle/ms budget in dense thickets
  windStrength: 1.0,
  alphaCutoff: 0.45,
});

export const VRAM = Object.freeze({
  geometry: 'geometry/crowns-archetypes',
  textures: 'materials/crowns-atlases',
  buffers: 'drawlists/crowns',
  cells: 'ground/crowns-cells',
  terrain: 'ground/crowns-terrain',
});

// Tiny render-pass mipmap generator (supports rgba8unorm-srgb and rgba8unorm; alpha-weighted RGB, optional coverage boost).
const MIPGEN_WGSL = `
@group(0) @binding(0) var srcTex : texture_2d<f32>;
struct MipCfg { params : vec4f } // x = alphaBoost, y = isNormalDepth (0 or 1), zw = unused
@group(0) @binding(1) var<uniform> cfg : MipCfg;

struct V { @builtin(position) pos : vec4f, @location(0) uv : vec2f }
@vertex fn vs(@builtin(vertex_index) i : u32) -> V {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

@fragment fn fs(v : V) -> @location(0) vec4f {
  let srcDim = vec2i(textureDimensions(srcTex, 0));
  let base = clamp(vec2i(floor(v.pos.xy)) * 2, vec2i(0), max(srcDim - vec2i(2), vec2i(0)));
  let p00 = textureLoad(srcTex, base, 0);
  let p10 = textureLoad(srcTex, min(base + vec2i(1, 0), srcDim - vec2i(1)), 0);
  let p01 = textureLoad(srcTex, min(base + vec2i(0, 1), srcDim - vec2i(1)), 0);
  let p11 = textureLoad(srcTex, min(base + vec2i(1, 1), srcDim - vec2i(1)), 0);
  if (cfg.params.y > 0.5) {
    let n = (p00.xyz + p10.xyz + p01.xyz + p11.xyz) * 0.5 - 2.0;
    let l = length(n);
    let nn = select(vec3f(0.0, 1.0, 0.0), n / l, l > 1e-4);
    let d = (p00.a + p10.a + p01.a + p11.a) * 0.25;
    return vec4f(nn * 0.5 + 0.5, d);
  }
  let w00 = max(p00.a, 0.001);
  let w10 = max(p10.a, 0.001);
  let w01 = max(p01.a, 0.001);
  let w11 = max(p11.a, 0.001);
  let rgb = (p00.rgb * w00 + p10.rgb * w10 + p01.rgb * w01 + p11.rgb * w11) / (w00 + w10 + w01 + w11);
  let avgA = (p00.a + p10.a + p01.a + p11.a) * 0.25;
  return vec4f(rgb, clamp(avgA * cfg.params.x, 0.0, 1.0));
}`;

// ---------------------------------------------------------------------------------------------------------------
// Pure parsers, math mirrors and struct packers (tested directly under Node in tests/webgpu-crowns.test.js)

/**
 * Parse a 128-byte-header VT36 tree archetype file (harness/trees/bake-trees.mjs).
 * Promotes uint16 indices to uint32 so all 16 variants share one uint32 mega-index buffer.
 */
export function parseArchetypeVt36(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < VT36_ARCHETYPE_HEADER_BYTES) {
    throw new Error(`vt36 archetype too short: ${bytes.byteLength} B`);
  }
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== 'VT36') throw new Error(`vt36 archetype: bad magic "${magic}"`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const version = dv.getUint32(4, true);
  const vertexCount = dv.getUint32(8, true);
  const indexCount = dv.getUint32(12, true);
  const stride = dv.getUint32(16, true);
  const indexBits = dv.getUint32(20, true);
  if (version !== 1 || stride !== VT36_STRIDE || (indexBits !== 16 && indexBits !== 32)) {
    throw new Error(`vt36 archetype: unsupported version=${version} stride=${stride} indexBits=${indexBits}`);
  }
  const bounds = {
    min: [dv.getFloat32(24, true), dv.getFloat32(28, true), dv.getFloat32(32, true)],
    max: [dv.getFloat32(36, true), dv.getFloat32(40, true), dv.getFloat32(44, true)],
  };
  const submeshCount = dv.getUint32(48, true);
  if (submeshCount > 6) throw new Error(`vt36 archetype: too many submeshes (${submeshCount})`);
  const submeshes = [];
  let covered = 0;
  for (let i = 0; i < submeshCount; i++) {
    const off = 52 + i * 12;
    const sub = {slot: dv.getUint32(off, true), firstIndex: dv.getUint32(off + 4, true), indexCount: dv.getUint32(off + 8, true)};
    submeshes.push(sub);
    covered += sub.indexCount;
  }
  if (submeshCount > 0 && covered !== indexCount) {
    throw new Error(`vt36 archetype: submesh coverage ${covered} != indexCount ${indexCount}`);
  }
  const vBytes = vertexCount * VT36_STRIDE;
  const iOffset = VT36_ARCHETYPE_HEADER_BYTES + vBytes;
  const iBytes = indexCount * (indexBits / 8);
  if (bytes.byteLength < iOffset + iBytes) {
    throw new Error(`vt36 archetype: truncated payload (${bytes.byteLength} < ${iOffset + iBytes})`);
  }
  const vertices = bytes.subarray(VT36_ARCHETYPE_HEADER_BYTES, iOffset);
  let indices;
  if (indexBits === 32) {
    indices = new Uint32Array(indexCount);
    for (let i = 0; i < indexCount; i++) indices[i] = dv.getUint32(iOffset + i * 4, true);
  } else {
    indices = new Uint32Array(indexCount);
    for (let i = 0; i < indexCount; i++) indices[i] = dv.getUint16(iOffset + i * 2, true);
  }
  return {version, vertexCount, indexCount, stride, indexBits, bounds, submeshes, vertices, indices};
}

/** Map Medziu_lajos archetype ID (0..11) to one of the 8 baked Lithuanian species (0..7). Mirrors crownMapSpecies. */
export function mapCrownSpecies(rawArchetype, seed = 0) {
  if (rawArchetype >= 1 && rawArchetype <= 8) return rawArchetype - 1;
  if (rawArchetype === 10) return (seed >>> 1) & 1;                 // conifer-other -> pine / spruce
  if (rawArchetype === 11) return ((seed >>> 1) & 1) ? 6 : 3;       // shrub -> linden / willow
  if (rawArchetype === 9) {
    const pick = (seed >>> 1) % 3;
    return pick === 0 ? 3 : pick === 1 ? 5 : 2;                     // fruit -> linden / maple / birch
  }
  const pick = (seed >>> 1) & 3;
  return pick === 0 ? 3 : pick === 1 ? 5 : pick === 2 ? 2 : 4;      // broadleaf-other -> linden / maple / birch / oak
}

/** Decode one 16-byte CrownRecord (mirrors crownCullCrowns unpacking). */
export function decodeCrownRecord(records, index, {column, row, chunkSizeM = 2000} = {}) {
  const bytes = records instanceof Uint8Array ? records : new Uint8Array(records);
  const dv = new DataView(bytes.buffer, bytes.byteOffset + index * CROWN_RECORD_BYTES, CROWN_RECORD_BYTES);
  const cx = (column + 0.5) * chunkSizeM;
  const cz = (row + 0.5) * chunkSizeM;
  const dx = (dv.getUint16(0, true) - CROWN_BIAS) * 0.1;
  const dz = (dv.getUint16(2, true) - CROWN_BIAS) * 0.1;
  const groundM = dv.getUint16(4, true) * 0.1;
  const heightM = Math.max(dv.getUint8(6) * CROWN_HEIGHT_STEP, 1.5);
  const radiusM = Math.max(dv.getUint8(7) * CROWN_RADIUS_STEP, 0.5);
  const rawArchetype = dv.getUint8(8);
  const condition = dv.getUint8(9);
  const seed = dv.getUint16(10, true);
  const flags = dv.getUint16(12, true);
  const species = mapCrownSpecies(rawArchetype, seed);
  const variant = species * 2 + (seed & 1);
  const groundUnresolved = (flags & CROWN_FLAG_GROUND_UNRESOLVED) !== 0 || groundM <= 0.01;
  return {
    x: cx + dx, z: cz + dz, dx, dz, groundM, groundUnresolved, heightM, radiusM,
    rawArchetype, species, variant, condition, seed, flags,
    yawRad: seed * (Math.PI * 2 / 65536),
  };
}

/** World AABB [minX, minY, minZ, maxX, maxY, maxZ] of 125 m cull cell `cellIdx` inside chunk (column, row). */
export function cellWorldBounds(column, row, cellIdx, {chunkSizeM = 2000, cullCellM = 125, minY = 0, maxY = 200} = {}) {
  const side = Math.round(chunkSizeM / cullCellM);
  const cx = cellIdx % side;
  const cz = Math.floor(cellIdx / side);
  const x0 = column * chunkSizeM + cx * cullCellM - 16;
  const z0 = row * chunkSizeM + cz * cullCellM - 16;
  return {min: [x0, minY - 2, z0], max: [x0 + cullCellM + 32, maxY + 48, z0 + cullCellM + 32]};
}

/** True when an AABB is not completely outside any of the 6 inward frustum planes. Mirrors crownAabbInPlanes. */
export function aabbInPlanes(min, max, planes) {
  for (let i = 0; i < 24; i += 4) {
    const px = planes[i] >= 0 ? max[0] : min[0];
    const py = planes[i + 1] >= 0 ? max[1] : min[1];
    const pz = planes[i + 2] >= 0 ? max[2] : min[2];
    if (planes[i] * px + planes[i + 1] * py + planes[i + 2] * pz + planes[i + 3] < 0) return false;
  }
  return true;
}

const clamp = (x, lo, hi) => (x < lo ? lo : x > hi ? hi : x);
const smoothstep = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

function hash11U32(p) {
  let h = (Math.imul(p >>> 0, 747796405) + 2891336453) >>> 0;
  h = Math.imul(((h >>> ((h >>> 28) + 4)) ^ h) >>> 0, 277803737) >>> 0;
  return (((h >>> 22) ^ h) >>> 0) / 4294967296;
}

/** CPU mirror of crownCullCrowns distance-band LOD classification (for unit tests). */
export function classifyCrownLod(dist, heightM, seed = 0, cfg = CROWN_LOD) {
  if (dist > cfg.maxDist) return {lod0: 0, lod1: 0, impostor: 0};
  const sizeFactor = clamp(heightM / 18, 0.55, 1.55);
  const effDist = dist / sizeFactor;
  const jitter = (hash11U32(seed >>> 0) - 0.5) * 0.16;
  const d0 = cfg.lod0End * (1 + jitter);
  const d1 = cfg.lod1End * (1 + jitter);
  const lod0 = effDist < d0 + cfg.lod0Fade ? 1 - smoothstep(d0 - cfg.lod0Fade, d0 + cfg.lod0Fade, effDist) : 0;
  const lod1 = effDist >= d0 - cfg.lod0Fade && effDist < d1 + cfg.lod1Fade
    ? Math.min(smoothstep(d0 - cfg.lod0Fade, d0 + cfg.lod0Fade, effDist), 1 - smoothstep(d1 - cfg.lod1Fade, d1 + cfg.lod1Fade, effDist))
    : 0;
  const impostor = effDist >= d1 - cfg.lod1Fade
    ? Math.min(smoothstep(d1 - cfg.lod1Fade, d1 + cfg.lod1Fade, effDist), 1 - smoothstep(cfg.maxDist * 0.88, cfg.maxDist, dist))
    : 0;
  return {lod0, lod1, impostor};
}

/** Octahedral +Y pole encode (exact inverse of harness/trees/bake-trees.mjs octDecodeY). */
export function octEncodeY(n) {
  const l = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1;
  let x = n[0] / l, z = n[2] / l;
  if (n[1] < 0) {
    const ox = (1 - Math.abs(z)) * (x >= 0 ? 1 : -1);
    const oz = (1 - Math.abs(x)) * (z >= 0 ? 1 : -1);
    x = ox; z = oz;
  }
  return [x, z];
}

/** Octahedral +Y pole decode (matches harness/trees/bake-trees.mjs octDecodeY). */
export function octDecodeY(u, v) {
  let x = u, z = v;
  const y = 1 - Math.abs(u) - Math.abs(v);
  if (y < 0) {
    x = (1 - Math.abs(v)) * (u >= 0 ? 1 : -1);
    z = (1 - Math.abs(u)) * (v >= 0 ? 1 : -1);
  }
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

/** 3-nearest-view 8x8 octahedral cell indices and barycentric weights. Mirrors crownImpostorVs. */
export function impostorTriBlend(dir, grid = 8) {
  const [ou, ov] = octEncodeY(dir);
  const gx = clamp((ou * 0.5 + 0.5) * grid - 0.5, 0, grid - 1);
  const gy = clamp((ov * 0.5 + 0.5) * grid - 0.5, 0, grid - 1);
  const c0x = Math.floor(gx), c0y = Math.floor(gy);
  const fx = gx - c0x, fy = gy - c0y;
  const upper = fx > fy;
  const cellA = [c0x, c0y];
  const cellB = [Math.min(c0x + 1, grid - 1), Math.min(c0y + 1, grid - 1)];
  const cellC = upper ? [Math.min(c0x + 1, grid - 1), c0y] : [c0x, Math.min(c0y + 1, grid - 1)];
  const wA = upper ? 1 - fx : 1 - fy;
  const wC = upper ? fx - fy : fy - fx;
  const wB = upper ? fy : fx;
  return {cells: [cellA, cellB, cellC], weights: [wA, wB, wC]};
}

/** Bilinear sample of a CPU terrain heightfield grid (mirrors crownSampleTerrain in WGSL). */
export function sampleTerrainGrid(grid, worldX, worldZ) {
  if (!grid || !grid.data || !(grid.width > 0) || !(grid.height > 0)) return grid?.defaultGroundM ?? 0;
  const [minX, minZ, maxX, maxZ] = grid.bounds;
  const spanX = maxX - minX, spanZ = maxZ - minZ;
  if (!(spanX > 0) || !(spanZ > 0)) return grid.defaultGroundM ?? 0;
  const u = clamp((worldX - minX) / spanX, 0, 1);
  const v = clamp((worldZ - minZ) / spanZ, 0, 1);
  const fx = u * Math.max(grid.width - 1, 0);
  const fy = v * Math.max(grid.height - 1, 0);
  const x0 = Math.floor(fx), y0 = Math.floor(fy);
  const x1 = Math.min(x0 + 1, grid.width - 1), y1 = Math.min(y0 + 1, grid.height - 1);
  const tx = fx - x0, ty = fy - y0;
  const at = (x, y) => grid.data[y * grid.width + x];
  const h = (at(x0, y0) * (1 - tx) + at(x1, y0) * tx) * (1 - ty) + (at(x0, y1) * (1 - tx) + at(x1, y1) * tx) * ty;
  return h * (grid.scaleY ?? 1) + (grid.offsetY ?? 0);
}

/** Pack CrownParams uniform (464 B, shaders/crowns.wgsl struct CrownParams). */
export function packCrownParams({
  cam, shadowPlanes, anchorWorld, defaultGroundM = 0, currTime = 0, prevTime = 0,
  lod = CROWN_LOD, season = {autumn: 0, winter: 0, snow: 0}, terrain = null,
  screen = [1920, 1080], hiz = false, hizMips = 0, shadowsActive = false, firstInstance = false,
}, out = new ArrayBuffer(CROWN_PARAMS_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  f32.fill(0);
  if (cam?.viewProjNoJitter) f32.set(cam.viewProjNoJitter, 0);
  if (cam?.prevViewProj || cam?.viewProjNoJitter) f32.set(cam.prevViewProj ?? cam.viewProjNoJitter, 16);
  if (cam?.viewProjNoJitter) frustumPlanes(cam.viewProjNoJitter, f32.subarray(32, 56));
  if (shadowPlanes) f32.set(shadowPlanes, 56);
  const pos = cam?.position ?? [0, 0, 0];
  const prev = cam?.prevPosition ?? pos;
  const anchor = anchorWorld ?? [0, 0, 0];
  f32.set([anchor[0] - pos[0], anchor[1] - pos[1], anchor[2] - pos[2], defaultGroundM], 80);
  f32.set([pos[0] - prev[0], pos[1] - prev[1], pos[2] - prev[2], prevTime], 84);
  f32.set([lod.lod0End, lod.lod0Fade, lod.lod1End, lod.lod1Fade], 88);
  f32.set([lod.maxDist, lod.shadowMaxDist, lod.windStrength, currTime], 92);
  f32.set([season.autumn ?? 0, season.winter ?? 0, season.snow ?? 0, lod.alphaCutoff ?? 0.45], 96);
  if (terrain?.bounds) {
    const [minX, minZ, maxX, maxZ] = terrain.bounds;
    const invX = maxX > minX ? 1 / (maxX - minX) : 0;
    const invZ = maxZ > minZ ? 1 / (maxZ - minZ) : 0;
    f32.set([minX, minZ, invX, invZ], 100);
    f32.set([terrain.scaleY ?? 1, terrain.offsetY ?? 0, terrain.minY ?? -20, terrain.maxY ?? 260], 104);
  } else {
    f32.set([0, 0, 0, 0], 100);
    f32.set([1, 0, defaultGroundM - 10, defaultGroundM + 200], 104);
  }
  const w = Math.max(1, screen[0] ?? 1920), h = Math.max(1, screen[1] ?? 1080);
  f32.set([w, h, 1 / w, 1 / h], 108);
  const pxPerM = cam?.proj ? (cam.proj[5] * h * 0.5) : h;
  const flagBits = (hiz ? CULL_FLAG_HIZ : 0) | (shadowsActive ? CULL_FLAG_SHADOW : 0) | (firstInstance ? CULL_FLAG_FIRST_INSTANCE : 0);
  u32.set([flagBits, hizMips >>> 0, lod.maxLod0Total >>> 0, 0], 112);
  f32[115] = pxPerM;
  return out;
}

/** Pack ArchetypeTable uniform (16 variants x 96 B = 1536 B). */
export function packArchetypeTable(variants, out = new ArrayBuffer(ARCHETYPE_TABLE_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  f32.fill(0);
  for (let i = 0; i < VARIANT_COUNT; i++) {
    const v = variants?.[i];
    const base = i * (ARCHETYPE_INFO_BYTES / 4);
    const species = Math.floor(i / 2);
    f32.set([v?.refHeightM ?? 20, v?.refRadiusM ?? 4, v?.impRadius ?? 12, CONIFER_SPECIES.has(species) ? 1 : 0], base);
    f32.set([...(v?.impCenter ?? [0, 10, 0]), species], base + 4);
    u32.set([v?.lod0Wood?.indexCount ?? 0, v?.lod0Wood?.firstIndex ?? 0, v?.lod0Wood?.baseVertex ?? 0, v?.lod0Loaded ? 1 : 0], base + 8);
    u32.set([v?.lod0Leaf?.indexCount ?? 0, v?.lod0Leaf?.firstIndex ?? 0, v?.lod0Leaf?.baseVertex ?? 0, 0], base + 12);
    u32.set([v?.lod1Wood?.indexCount ?? 0, v?.lod1Wood?.firstIndex ?? 0, v?.lod1Wood?.baseVertex ?? 0, v?.lod1Loaded ? 1 : 0], base + 16);
    u32.set([v?.lod1Leaf?.indexCount ?? 0, v?.lod1Leaf?.firstIndex ?? 0, v?.lod1Leaf?.baseVertex ?? 0, 0], base + 20);
  }
  return out;
}

/** Pack ChunkParams uniform (64 B at dynamic offset slot * 256). */
export function packChunkParams(chunk, {camPos, anchorWorld, chunkSizeM = 2000, cullCellM = 125, slot = 0}, out = new ArrayBuffer(CHUNK_PARAMS_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  const cx = (chunk.column + 0.5) * chunkSizeM;
  const cz = (chunk.row + 0.5) * chunkSizeM;
  const side = chunk.cellsPerSide ?? Math.round(chunkSizeM / cullCellM);
  f32.set([cx - camPos[0], -camPos[1], cz - camPos[2], chunkSizeM], 0);
  f32.set([cx, cz, cullCellM, anchorWorld[1]], 4);
  f32.set([cx - anchorWorld[0], -anchorWorld[1], cz - anchorWorld[2], 0], 8);
  u32.set([chunk.count >>> 0, side >>> 0, slot >>> 0, (side * side) >>> 0], 12);
  return out;
}

/** Pack ViewOverrideUniform (112 B) for shadow cascade or river reflection mirror. */
export function packViewOverride({viewProj, sunDir = [0, 1, 0], extraW = 0, biasX = 0, mode = 0, anchorRel = [0, 0, 0]}, out = new ArrayBuffer(VIEW_OVERRIDE_BYTES)) {
  const f32 = new Float32Array(out);
  f32.fill(0);
  if (viewProj) f32.set(viewProj, 0);
  f32.set([sunDir[0], sunDir[1], sunDir[2], extraW], 16);
  f32.set([biasX, mode, 0, 0], 20);
  f32.set([anchorRel[0], anchorRel[1], anchorRel[2], 0], 24);
  return out;
}

function texArrayBytes(w, h, layers, mips) {
  let sum = 0;
  for (let m = 0; m < mips; m++) sum += Math.max(1, w >> m) * Math.max(1, h >> m) * 4 * layers;
  return sum;
}

// ---------------------------------------------------------------------------------------------------------------
// GPU Pass

export function createPass(ctx) {
  const device = ctx?.device;
  if (
    typeof device?.createComputePipeline !== 'function' ||
    typeof device?.createRenderPipeline !== 'function' ||
    typeof device?.createBindGroupLayout !== 'function' ||
    typeof device?.createPipelineLayout !== 'function' ||
    typeof device?.createSampler !== 'function' ||
    !ctx?.shaders
  ) {
    return null;
  }
  return build(ctx);
}

async function build(ctx) {
  const {device, profiler, shaders, targets, pools, scene} = ctx;
  const includeRender = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample'];
  await shaders.load([...includeRender, 'crowns']);

  const composed = shaders.compose({name: 'crowns'}, {include: includeRender});
  const module = shaders.createModule(device, 'vt:crowns', composed);
  const mipModule = device.createShaderModule({label: 'vt:crowns:mipgen', code: MIPGEN_WGSL});

  const vramTracked = new Map();
  const trackVram = (label, bytes) => {
    if (!bytes) return;
    track(label, bytes);
    vramTracked.set(label, (vramTracked.get(label) ?? 0) + bytes);
  };
  const untrackVram = (label, bytes) => {
    if (!bytes) return;
    untrack(label, bytes);
    vramTracked.set(label, Math.max(0, (vramTracked.get(label) ?? 0) - bytes));
  };

  // --- Explicit Bind Group Layouts ---
  const emptyLayout = device.createBindGroupLayout({label: 'vt:crowns:empty', entries: []});
  const emptyGroup = device.createBindGroup({label: 'vt:crowns:empty', layout: emptyLayout, entries: []});

  const g0RenderLayout = device.createBindGroupLayout({label: 'vt:crowns:g0:render', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT | STAGE.COMPUTE, buffer: {type: 'uniform'}},
    {binding: 7, visibility: STAGE.VERTEX | STAGE.FRAGMENT | STAGE.COMPUTE, sampler: {type: 'filtering'}},
    {binding: 9, visibility: STAGE.FRAGMENT | STAGE.COMPUTE, texture: {sampleType: 'float', viewDimension: '2d'}},
    {binding: 10, visibility: STAGE.VERTEX | STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '3d'}},
  ]});
  const g0ShadowLayout = device.createBindGroupLayout({label: 'vt:crowns:g0:shadow', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
  ]});
  const g2RenderLayout = device.createBindGroupLayout({label: 'vt:crowns:g2:render', entries: [
    {binding: 0, visibility: STAGE.FRAGMENT, texture: {sampleType: 'depth', viewDimension: '2d-array'}},
    {binding: 1, visibility: STAGE.FRAGMENT, sampler: {type: 'comparison'}},
    {binding: 2, visibility: STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 3, visibility: STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
    {binding: 4, visibility: STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
    {binding: 5, visibility: STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
    {binding: 6, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d'}},
  ]});

  const ce = (binding, rest) => ({binding, visibility: STAGE.COMPUTE, ...rest});
  const g3CullCellsLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:cullCells', entries: [
    ce(0, {buffer: {type: 'uniform'}}),
    ce(2, {buffer: {type: 'uniform', hasDynamicOffset: true}}),
    ce(4, {buffer: {type: 'read-only-storage'}}),
    ce(5, {buffer: {type: 'storage'}}),
    ce(6, {buffer: {type: 'storage'}}),
    ce(8, {buffer: {type: 'storage'}}),
    ce(11, {texture: {sampleType: 'unfilterable-float', viewDimension: '2d'}}),
  ]});
  const g3CullCrownsLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:cullCrowns', entries: [
    ce(0, {buffer: {type: 'uniform'}}),
    ce(1, {buffer: {type: 'uniform'}}),
    ce(2, {buffer: {type: 'uniform', hasDynamicOffset: true}}),
    ce(3, {buffer: {type: 'read-only-storage'}}),
    ce(5, {buffer: {type: 'storage'}}),
    ce(7, {buffer: {type: 'storage'}}),
    ce(8, {buffer: {type: 'storage'}}),
    ce(10, {texture: {sampleType: 'unfilterable-float', viewDimension: '2d'}}),
    ce(11, {texture: {sampleType: 'unfilterable-float', viewDimension: '2d'}}),
  ]});
  const g3FinalizeLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:finalize', entries: [
    ce(0, {buffer: {type: 'uniform'}}),
    ce(1, {buffer: {type: 'uniform'}}),
    ce(8, {buffer: {type: 'storage'}}),
    ce(9, {buffer: {type: 'storage'}}),
    ce(20, {buffer: {type: 'storage'}}),
  ]});

  const g3DepthWoodLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:depthWood', entries: [
    {binding: 0, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
  ]});
  const g3DepthLeafLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:depthLeaf', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 14, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
  ]});
  const g3DepthImpLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:depthImp', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 16, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
  ]});

  const g3WoodLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:wood', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 21, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
  ]});
  const g3LeafLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:leaf', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 14, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 15, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
    {binding: 21, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
  ]});
  const g3ImpostorLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:impostor', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 16, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 17, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
    {binding: 21, visibility: STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
  ]});
  const g3ShadowWoodLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:shadowWood', entries: [
    {binding: 0, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 19, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
  ]});
  const g3ShadowLeafLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:shadowLeaf', entries: [
    {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 14, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
    {binding: 19, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
  ]});
  const g3ReflectMeshLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:reflectMesh', entries: [
    {binding: 0, visibility: STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 13, visibility: STAGE.VERTEX, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 14, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
    {binding: 19, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 21, visibility: STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
  ]});
  const g3ReflectImpLayout = device.createBindGroupLayout({label: 'vt:crowns:g3:reflectImp', entries: [
    {binding: 0, visibility: STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 12, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}},
    {binding: 16, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 17, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 18, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}},
    {binding: 19, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform', hasDynamicOffset: true}},
    {binding: 21, visibility: STAGE.FRAGMENT, buffer: {type: 'read-only-storage'}},
  ]});

  // --- Pipelines ---
  const computePipe = (label, g3, entryPoint, g0 = emptyLayout) => device.createComputePipeline({
    label: `vt:crowns:${label}`,
    layout: device.createPipelineLayout({label: `vt:crowns:${label}`, bindGroupLayouts: [g0, emptyLayout, emptyLayout, g3]}),
    compute: {module, entryPoint},
  });
  const colorTargets = [{format: 'rgba16float'}, {format: 'rg16float'}, {format: 'rgba8unorm'}];
  const depthPre = {format: DEPTH.format, depthWriteEnabled: true, depthCompare: DEPTH.compare};
  const depthEqual = {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'equal'};
  const depthMain = {format: DEPTH.format, depthWriteEnabled: true, depthCompare: DEPTH.compare};
  const shadowFmt = targets?.shadowCascades?.format ?? DEPTH.format;
  const depthShadow = {format: shadowFmt, depthWriteEnabled: true, depthCompare: DEPTH.compare, depthBias: 0, depthBiasSlopeScale: -1.0};

  const pipes = {
    cullCells: computePipe('cull-cells', g3CullCellsLayout, 'crownCullCells'),
    cullCrowns: computePipe('cull-crowns', g3CullCrownsLayout, 'crownCullCrowns'),
    finalize: computePipe('finalize', g3FinalizeLayout, 'crownFinalizeIndirect', g0RenderLayout),

    depthWood: device.createRenderPipeline({
      label: 'vt:crowns:depth-wood',
      layout: device.createPipelineLayout({label: 'vt:crowns:depth-wood', bindGroupLayouts: [g0ShadowLayout, emptyLayout, emptyLayout, g3DepthWoodLayout]}),
      vertex: {module, entryPoint: 'crownMeshDepthVs', buffers: [VT36_LAYOUT]},
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: depthPre,
    }),
    depthLeaf: device.createRenderPipeline({
      label: 'vt:crowns:depth-leaf',
      layout: device.createPipelineLayout({label: 'vt:crowns:depth-leaf', bindGroupLayouts: [g0ShadowLayout, emptyLayout, emptyLayout, g3DepthLeafLayout]}),
      vertex: {module, entryPoint: 'crownMeshDepthVs', buffers: [VT36_LAYOUT]},
      fragment: {module, entryPoint: 'crownLeafDepthFs', targets: []},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthPre,
    }),
    depthImpostor: device.createRenderPipeline({
      label: 'vt:crowns:depth-impostor',
      layout: device.createPipelineLayout({label: 'vt:crowns:depth-impostor', bindGroupLayouts: [g0ShadowLayout, emptyLayout, emptyLayout, g3DepthImpLayout]}),
      vertex: {module, entryPoint: 'crownImpostorDepthVs'},
      fragment: {module, entryPoint: 'crownImpostorDepthFs', targets: []},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthPre,
    }),

    wood: device.createRenderPipeline({
      label: 'vt:crowns:wood',
      layout: device.createPipelineLayout({label: 'vt:crowns:wood', bindGroupLayouts: [g0RenderLayout, emptyLayout, g2RenderLayout, g3WoodLayout]}),
      vertex: {module, entryPoint: 'crownMeshVs', buffers: [VT36_LAYOUT]},
      fragment: {module, entryPoint: 'crownWoodFs', targets: colorTargets},
      primitive: {topology: 'triangle-list', cullMode: 'back'},
      depthStencil: depthEqual,
    }),
    leaf: device.createRenderPipeline({
      label: 'vt:crowns:leaf',
      layout: device.createPipelineLayout({label: 'vt:crowns:leaf', bindGroupLayouts: [g0RenderLayout, emptyLayout, g2RenderLayout, g3LeafLayout]}),
      vertex: {module, entryPoint: 'crownMeshVs', buffers: [VT36_LAYOUT]},
      fragment: {module, entryPoint: 'crownLeafFs', targets: colorTargets},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthEqual,
    }),
    impostor: device.createRenderPipeline({
      label: 'vt:crowns:impostor',
      layout: device.createPipelineLayout({label: 'vt:crowns:impostor', bindGroupLayouts: [g0RenderLayout, emptyLayout, g2RenderLayout, g3ImpostorLayout]}),
      vertex: {module, entryPoint: 'crownImpostorVs'},
      fragment: {module, entryPoint: 'crownImpostorFs', targets: colorTargets},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthEqual,
    }),

    shadowWood: device.createRenderPipeline({
      label: 'vt:crowns:shadow-wood',
      layout: device.createPipelineLayout({label: 'vt:crowns:shadow-wood', bindGroupLayouts: [g0ShadowLayout, emptyLayout, emptyLayout, g3ShadowWoodLayout]}),
      vertex: {module, entryPoint: 'crownShadowVs', buffers: [VT36_LAYOUT]},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthShadow,
    }),
    shadowLeaf: device.createRenderPipeline({
      label: 'vt:crowns:shadow-leaf',
      layout: device.createPipelineLayout({label: 'vt:crowns:shadow-leaf', bindGroupLayouts: [g0ShadowLayout, emptyLayout, emptyLayout, g3ShadowLeafLayout]}),
      vertex: {module, entryPoint: 'crownShadowVs', buffers: [VT36_LAYOUT]},
      fragment: {module, entryPoint: 'crownShadowLeafFs', targets: []},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthShadow,
    }),

    reflectMesh: device.createRenderPipeline({
      label: 'vt:crowns:reflect-mesh',
      layout: device.createPipelineLayout({label: 'vt:crowns:reflect-mesh', bindGroupLayouts: [g0RenderLayout, emptyLayout, emptyLayout, g3ReflectMeshLayout]}),
      vertex: {module, entryPoint: 'crownReflectMeshVs', buffers: [VT36_LAYOUT]},
      fragment: {module, entryPoint: 'crownReflectMeshFs', targets: [{format: 'rgba16float'}]},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthMain,
    }),
    reflectImpostor: device.createRenderPipeline({
      label: 'vt:crowns:reflect-impostor',
      layout: device.createPipelineLayout({label: 'vt:crowns:reflect-impostor', bindGroupLayouts: [g0RenderLayout, emptyLayout, emptyLayout, g3ReflectImpLayout]}),
      vertex: {module, entryPoint: 'crownReflectImpostorVs'},
      fragment: {module, entryPoint: 'crownReflectImpostorFs', targets: [{format: 'rgba16float'}]},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: depthMain,
    }),
  };

  const mipGenLayout = device.createBindGroupLayout({label: 'vt:crowns:mipgen', entries: [
    {binding: 0, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d'}},
    {binding: 1, visibility: STAGE.FRAGMENT, buffer: {type: 'uniform'}},
  ]});
  const mipGenPipe = (format) => device.createRenderPipeline({
    label: `vt:crowns:mipgen:${format}`,
    layout: device.createPipelineLayout({label: 'vt:crowns:mipgen', bindGroupLayouts: [mipGenLayout]}),
    vertex: {module: mipModule, entryPoint: 'vs'},
    fragment: {module: mipModule, entryPoint: 'fs', targets: [{format}]},
    primitive: {topology: 'triangle-list'},
  });
  const mipPipes = {
    'rgba8unorm-srgb': mipGenPipe('rgba8unorm-srgb'),
    'rgba8unorm': mipGenPipe('rgba8unorm'),
  };
  const mipCfgBuf = device.createBuffer({label: 'vt:crowns:mipcfg', size: 16, usage: BUF.UNIFORM | BUF.COPY_DST});

  // --- Core GPU Buffers ---
  const allocBuf = (label, size, usage) => {
    trackVram(VRAM.buffers, size);
    return device.createBuffer({label: `vt:crowns:${label}`, size, usage});
  };
  const crownParamsBuf = allocBuf('params', CROWN_PARAMS_BYTES, BUF.UNIFORM | BUF.COPY_DST);
  const archTableBuf = allocBuf('arch-table', ARCHETYPE_TABLE_BYTES, BUF.UNIFORM | BUF.COPY_DST);
  const chunkParamsBuf = allocBuf('chunk-params', MAX_ACTIVE_CHUNKS * CHUNK_PARAMS_STRIDE, BUF.UNIFORM | BUF.COPY_DST);
  const cellTilesBuf = allocBuf('cell-tiles', MAX_TILES * 8, BUF.STORAGE);
  const dispatchArgsBuf = allocBuf('dispatch-args', MAX_ACTIVE_CHUNKS * 16, BUF.STORAGE | BUF.INDIRECT | BUF.COPY_DST);
  const visibleInstBuf = allocBuf('visible-instances', TOTAL_INSTANCE_SLOTS * CROWN_INSTANCE_BYTES, BUF.STORAGE);
  const cullCountersBuf = allocBuf('cull-counters', COUNTER_WORDS * 4, BUF.STORAGE | BUF.COPY_DST | BUF.COPY_SRC);
  const indirectArgsBuf = allocBuf('indirect-args', INDIRECT_BYTES, BUF.STORAGE | BUF.INDIRECT | BUF.COPY_DST);
  const drawSlotBuf = allocBuf('draw-slots', 49 * DRAW_SLOT_STRIDE, BUF.UNIFORM | BUF.COPY_DST);
  const viewOverrideBuf = allocBuf('view-override', 4 * VIEW_OVERRIDE_STRIDE, BUF.UNIFORM | BUF.COPY_DST);
  const skyIrrBuf = allocBuf('sky-irr', 48, BUF.STORAGE | BUF.COPY_DST);
  const hasFirstInstance = Boolean(device.features?.has?.('indirect-first-instance'));
  const readbackRing = Array.from({length: READBACK_RING}, (_, i) => ({
    buffer: allocBuf(`readback-${i}`, COUNTER_WORDS * 4, BUF.MAP_READ | BUF.COPY_DST),
    state: 'free',
  }));

  // Initialize static drawSlot entries once (slot 48 = [0,0,0,0] for indirect-first-instance single-bind fast path).
  {
    const slotInit = new Uint32Array((49 * DRAW_SLOT_STRIDE) / 4);
    for (let v = 0; v < VARIANT_COUNT; v++) {
      const species = Math.floor(v / 2);
      slotInit.set([v, species, LOD0_BASE + v * LOD0_PER_VARIANT, 0], (v * DRAW_SLOT_STRIDE) / 4);
      slotInit.set([v, species, LOD1_BASE + v * LOD1_PER_VARIANT, 1], ((16 + v) * DRAW_SLOT_STRIDE) / 4);
      slotInit.set([v, species, SHADOW_BASE + v * SHADOW_PER_VARIANT, 2], ((32 + v) * DRAW_SLOT_STRIDE) / 4);
    }
    slotInit.set([0, 0, 0, 0], ZERO_DRAW_SLOT_OFF / 4);
    device.queue.writeBuffer(drawSlotBuf, 0, slotInit);
    device.queue.writeBuffer(archTableBuf, 0, packArchetypeTable(null));
  }

  // --- Sampler & 1x1 Placeholder Textures ---
  const crownSampler = device.createSampler({
    label: 'vt:crowns:sampler', magFilter: 'linear', minFilter: 'linear', mipmapFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', maxAnisotropy: 1,
  });

  const placeholderTex = (label, size, format, data, usage = TEX.TEXTURE_BINDING | TEX.COPY_DST) => {
    const tex = device.createTexture({label: `vt:crowns:${label}`, size, format, usage});
    if (data) {
      const bpr = format === 'rgba16float' ? 8 : 4;
      const layers = size[2] ?? 1;
      for (let l = 0; l < layers; l++) {
        device.queue.writeTexture({texture: tex, origin: [0, 0, l]}, data, {bytesPerRow: bpr}, [1, 1, 1]);
      }
    }
    return tex;
  };
  const fallbackTerrainTex = placeholderTex('no-terrain', [1, 1], 'r32float', new Float32Array([0]));
  const fallbackTerrainView = fallbackTerrainTex.createView();
  const fallbackHizTex = placeholderTex('no-hiz', [1, 1], 'r32float', new Float32Array([0]));
  const fallbackHizView = fallbackHizTex.createView();

  // Default 1x1 atlas placeholders until real PNGs finish streaming.
  let leafAlbedoTex = placeholderTex('ph-leaf-alb', [1, 1, SPECIES_COUNT], 'rgba8unorm-srgb', new Uint8Array([80, 128, 56, 255]));
  let leafAlbedoView = leafAlbedoTex.createView({dimension: '2d-array'});
  let leafNraTex = placeholderTex('ph-leaf-nra', [1, 1, SPECIES_COUNT], 'rgba8unorm', new Uint8Array([128, 128, 140, 255]));
  let leafNraView = leafNraTex.createView({dimension: '2d-array'});
  let impColorTex = placeholderTex('ph-imp-col', [1, 1, VARIANT_COUNT], 'rgba8unorm-srgb', new Uint8Array([72, 118, 52, 255]));
  let impColorView = impColorTex.createView({dimension: '2d-array'});
  let impNdTex = placeholderTex('ph-imp-nd', [1, 1, VARIANT_COUNT], 'rgba8unorm', new Uint8Array([128, 255, 128, 128]));
  let impNdView = impNdTex.createView({dimension: '2d-array'});
  let atlasBytes = 0;

  // Fallback shadow/light/ao bindings when sibling passes are off.
  let fallbackShadowTex = null, fallbackShadowUniform = null, fallbackLightBuf = null, fallbackAoTex = null, fallbackSkyTex = null, fallbackAerialTex = null;
  let fallbacks = null;
  function getFallbacks() {
    if (fallbacks) return fallbacks;
    fallbackShadowTex = device.createTexture({label: 'vt:crowns:no-shadow', size: [1, 1, 1], format: 'depth32float', usage: TEX.TEXTURE_BINDING | TEX.RENDER_ATTACHMENT});
    fallbackShadowUniform = device.createBuffer({label: 'vt:crowns:no-cascades', size: 224, usage: BUF.UNIFORM});
    fallbackLightBuf = device.createBuffer({label: 'vt:crowns:no-lights', size: 16, usage: BUF.STORAGE});
    fallbackAoTex = placeholderTex('no-ao', [1, 1], 'r8unorm', new Uint8Array([255]));
    fallbackSkyTex = placeholderTex('no-sky', [1, 1], 'rgba16float', new Uint16Array([0x3c00, 0x3c00, 0x3c00, 0x3c00]));
    fallbackAerialTex = device.createTexture({label: 'vt:crowns:no-aerial', size: [1, 1, 1], dimension: '3d', format: 'rgba16float', usage: TEX.TEXTURE_BINDING | TEX.COPY_DST});
    device.queue.writeTexture({texture: fallbackAerialTex}, new Uint16Array([0, 0, 0, 0x3c00]), {bytesPerRow: 8, rowsPerImage: 1}, [1, 1, 1]);
    fallbacks = {
      shadows: {
        view: fallbackShadowTex.createView({dimension: '2d-array'}),
        sampler: device.createSampler({label: 'vt:crowns:no-shadow', compare: 'greater-equal'}),
        uniforms: fallbackShadowUniform,
      },
      lights: {lights: fallbackLightBuf, cells: fallbackLightBuf, indices: fallbackLightBuf},
      ao: fallbackAoTex.createView(),
      sky: {skyView: fallbackSkyTex.createView(), aerial: fallbackAerialTex.createView(), sampler: crownSampler},
    };
    return fallbacks;
  }

  // --- Archetype Geometry & Texture Streaming ---
  let megaVB = null, megaIB = null, geomBytes = 0;
  let archetypesStarted = false, archetypesReady = false, archetypesVersion = 0;
  let archetypesPromise = null;
  const variantMeta = Array.from({length: VARIANT_COUNT}, () => ({
    refHeightM: 20, refRadiusM: 4, impRadius: 12, impCenter: [0, 10, 0],
    lod0Loaded: false, lod1Loaded: false,
    lod0Wood: {indexCount: 0, firstIndex: 0, baseVertex: 0},
    lod0Leaf: {indexCount: 0, firstIndex: 0, baseVertex: 0},
    lod1Wood: {indexCount: 0, firstIndex: 0, baseVertex: 0},
    lod1Leaf: {indexCount: 0, firstIndex: 0, baseVertex: 0},
  }));

  function generateLayerMips(texture, format, layer, mips, {alphaBoost = 1.12, isNormalDepth = false} = {}) {
    if (mips <= 1 || typeof device.createCommandEncoder !== 'function') return;
    device.queue.writeBuffer(mipCfgBuf, 0, new Float32Array([alphaBoost, isNormalDepth ? 1 : 0, 0, 0]));
    const enc = device.createCommandEncoder({label: 'vt:crowns:mipgen'});
    const pipe = mipPipes[format];
    for (let m = 1; m < mips; m++) {
      const srcView = texture.createView({dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m - 1, mipLevelCount: 1});
      const dstView = texture.createView({dimension: '2d', baseArrayLayer: layer, arrayLayerCount: 1, baseMipLevel: m, mipLevelCount: 1});
      const bg = device.createBindGroup({label: 'vt:crowns:mipgen', layout: mipGenLayout, entries: [
        {binding: 0, resource: srcView}, {binding: 1, resource: {buffer: mipCfgBuf}},
      ]});
      const rp = enc.beginRenderPass({label: 'vt:crowns:mipgen', colorAttachments: [{
        view: dstView, clearValue: {r: 0, g: 0, b: 0, a: 0}, loadOp: 'clear', storeOp: 'store',
      }]});
      rp.setPipeline(pipe);
      rp.setBindGroup(0, bg);
      rp.draw(3);
      rp.end();
    }
    device.queue.submit([enc.finish()]);
  }

  async function decodeImage(buf, resizeSize = null) {
    if (typeof globalThis.createImageBitmap !== 'function' || typeof globalThis.Blob !== 'function') return null;
    const blob = new Blob([buf], {type: 'image/png'});
    if (resizeSize) {
      return createImageBitmap(blob, {resizeWidth: resizeSize, resizeHeight: resizeSize, resizeQuality: 'high'});
    }
    return createImageBitmap(blob);
  }

  async function loadArchetypesFrom(treesApi) {
    if (!treesApi?.manifest?.archetypes || typeof treesApi.fetch !== 'function') return false;
    if (archetypesStarted) return archetypesPromise;
    archetypesStarted = true;
    archetypesPromise = (async () => {
      const manifest = treesApi.manifest;
      // 1. Fetch & parse all 16 variants x (LOD0 + LOD1) VT36 meshes.
      const meshJobs = [];
      for (let s = 0; s < SPECIES_COUNT; s++) {
        const entry = manifest.archetypes[String(s + 1)];
        if (!entry?.variants?.length) continue;
        for (let v = 0; v < 2; v++) {
          const vd = entry.variants[v] ?? entry.variants[0];
          const vi = s * 2 + v;
          variantMeta[vi].refHeightM = vd.ref_height_m ?? 20;
          variantMeta[vi].refRadiusM = vd.ref_crown_radius_m ?? 4;
          if (vd.impostor) {
            variantMeta[vi].impCenter = vd.impostor.center ?? [0, variantMeta[vi].refHeightM * 0.5, 0];
            variantMeta[vi].impRadius = vd.impostor.radius ?? variantMeta[vi].refHeightM * 0.55;
          }
          if (vd.lod?.lod0?.path) meshJobs.push({vi, lod: 0, path: vd.lod.lod0.path});
          if (vd.lod?.lod1?.path) meshJobs.push({vi, lod: 1, path: vd.lod.lod1.path});
        }
      }

      // Bounded parallel fetch (6 concurrent).
      const parsedMeshes = [];
      let cursor = 0;
      const runPool = async (items, fn, limit = 6) => {
        const workers = Array.from({length: Math.min(limit, items.length)}, async () => {
          while (cursor < items.length && !disposed) {
            const idx = cursor++;
            await fn(items[idx], idx);
          }
        });
        await Promise.all(workers);
      };
      await runPool(meshJobs, async (job) => {
        try {
          const buf = await treesApi.fetch(job.path);
          if (disposed) return;
          parsedMeshes.push({...job, parsed: parseArchetypeVt36(buf)});
        } catch (err) {
          console.warn(`crowns: failed to load ${job.path}:`, err?.message ?? err);
        }
      }, 6);
      if (disposed) return false;

      // Pack into one mega-VB and one uint32 mega-IB.
      let totalVerts = 0, totalIdx = 0;
      for (const m of parsedMeshes) {
        totalVerts += m.parsed.vertexCount;
        totalIdx += m.parsed.indexCount;
      }
      if (totalVerts > 0 && totalIdx > 0) {
        const vbBytes = totalVerts * VT36_STRIDE;
        const ibBytes = totalIdx * 4;
        const vbData = new Uint8Array(vbBytes);
        const ibData = new Uint32Array(totalIdx);
        let vOff = 0, iOff = 0;
        for (const {vi, lod, parsed} of parsedMeshes) {
          vbData.set(parsed.vertices, vOff * VT36_STRIDE);
          ibData.set(parsed.indices, iOff);
          const woodSub = parsed.submeshes.find((s) => s.slot === 54) ?? null;
          const leafSub = parsed.submeshes.find((s) => s.slot === 52 || s.slot === 53) ?? null;
          const meta = variantMeta[vi];
          const wObj = woodSub ? {indexCount: woodSub.indexCount, firstIndex: iOff + woodSub.firstIndex, baseVertex: vOff} : {indexCount: 0, firstIndex: 0, baseVertex: 0};
          const lObj = leafSub ? {indexCount: leafSub.indexCount, firstIndex: iOff + leafSub.firstIndex, baseVertex: vOff} : {indexCount: 0, firstIndex: 0, baseVertex: 0};
          if (lod === 0) { meta.lod0Wood = wObj; meta.lod0Leaf = lObj; meta.lod0Loaded = true; }
          else { meta.lod1Wood = wObj; meta.lod1Leaf = lObj; meta.lod1Loaded = true; }
          vOff += parsed.vertexCount;
          iOff += parsed.indexCount;
        }
        megaVB?.destroy?.();
        megaIB?.destroy?.();
        if (geomBytes) untrackVram(VRAM.geometry, geomBytes);
        megaVB = device.createBuffer({label: 'vt:crowns:mega-vb', size: vbBytes, usage: BUF.VERTEX | BUF.COPY_DST});
        megaIB = device.createBuffer({label: 'vt:crowns:mega-ib', size: ibBytes, usage: BUF.INDEX | BUF.COPY_DST});
        device.queue.writeBuffer(megaVB, 0, vbData);
        device.queue.writeBuffer(megaIB, 0, ibData);
        geomBytes = vbBytes + ibBytes;
        trackVram(VRAM.geometry, geomBytes);
        device.queue.writeBuffer(archTableBuf, 0, packArchetypeTable(variantMeta));
      }

      // 2. Allocate & upload 2D-array leaf atlases (8 layers) and 8x8 octahedral impostor atlases (16 layers).
      if (typeof device.queue?.copyExternalImageToTexture === 'function' && typeof globalThis.createImageBitmap === 'function') {
        const usage = TEX.TEXTURE_BINDING | TEX.COPY_DST | TEX.RENDER_ATTACHMENT;
        const newLeafAlb = device.createTexture({label: 'vt:crowns:leaf-albedo', size: [LEAF_ATLAS_SIZE, LEAF_ATLAS_SIZE, SPECIES_COUNT], format: 'rgba8unorm-srgb', mipLevelCount: ATLAS_MIPS, usage});
        const newLeafNra = device.createTexture({label: 'vt:crowns:leaf-nra', size: [LEAF_ATLAS_SIZE, LEAF_ATLAS_SIZE, SPECIES_COUNT], format: 'rgba8unorm', mipLevelCount: ATLAS_MIPS, usage});
        const newImpCol = device.createTexture({label: 'vt:crowns:imp-color', size: [IMPOSTOR_ATLAS_SIZE, IMPOSTOR_ATLAS_SIZE, VARIANT_COUNT], format: 'rgba8unorm-srgb', mipLevelCount: ATLAS_MIPS, usage});
        const newImpNd = device.createTexture({label: 'vt:crowns:imp-nd', size: [IMPOSTOR_ATLAS_SIZE, IMPOSTOR_ATLAS_SIZE, VARIANT_COUNT], format: 'rgba8unorm', mipLevelCount: ATLAS_MIPS, usage});

        const texJobs = [];
        for (let s = 0; s < SPECIES_COUNT; s++) {
          const entry = manifest.archetypes[String(s + 1)];
          if (!entry) continue;
          if (entry.leaf_atlas?.albedo?.path) texJobs.push({kind: 'leafAlb', layer: s, path: entry.leaf_atlas.albedo.path, dst: newLeafAlb, fmt: 'rgba8unorm-srgb', size: LEAF_ATLAS_SIZE});
          if (entry.leaf_atlas?.nra?.path) texJobs.push({kind: 'leafNra', layer: s, path: entry.leaf_atlas.nra.path, dst: newLeafNra, fmt: 'rgba8unorm', size: LEAF_ATLAS_SIZE});
          for (let v = 0; v < 2; v++) {
            const vd = entry.variants?.[v] ?? entry.variants?.[0];
            const vi = s * 2 + v;
            if (vd?.impostor?.color?.path) texJobs.push({kind: 'impCol', layer: vi, path: vd.impostor.color.path, dst: newImpCol, fmt: 'rgba8unorm-srgb', size: IMPOSTOR_ATLAS_SIZE});
            if (vd?.impostor?.normal_depth?.path) texJobs.push({kind: 'impNd', layer: vi, path: vd.impostor.normal_depth.path, dst: newImpNd, fmt: 'rgba8unorm', size: IMPOSTOR_ATLAS_SIZE});
          }
        }
        cursor = 0;
        await runPool(texJobs, async (job) => {
          try {
            const buf = await treesApi.fetch(job.path);
            if (disposed) return;
            const bmp = await decodeImage(buf, job.size);
            if (!bmp || disposed) { bmp?.close?.(); return; }
            device.queue.copyExternalImageToTexture({source: bmp, flipY: false}, {texture: job.dst, origin: [0, 0, job.layer]}, [job.size, job.size]);
            bmp.close?.();
            generateLayerMips(job.dst, job.fmt, job.layer, ATLAS_MIPS, {
              alphaBoost: job.kind === 'leafAlb' || job.kind === 'leafNra' ? 1.14 : 1.04,
              isNormalDepth: job.kind === 'impNd',
            });
          } catch (err) {
            console.warn(`crowns: failed texture ${job.path}:`, err?.message ?? err);
          }
        }, 6);

        if (disposed) {
          for (const t of [newLeafAlb, newLeafNra, newImpCol, newImpNd]) t.destroy?.();
          return false;
        }
        for (const t of [leafAlbedoTex, leafNraTex, impColorTex, impNdTex]) t.destroy?.();
        if (atlasBytes) untrackVram(VRAM.textures, atlasBytes);
        leafAlbedoTex = newLeafAlb; leafAlbedoView = newLeafAlb.createView({dimension: '2d-array'});
        leafNraTex = newLeafNra; leafNraView = newLeafNra.createView({dimension: '2d-array'});
        impColorTex = newImpCol; impColorView = newImpCol.createView({dimension: '2d-array'});
        impNdTex = newImpNd; impNdView = newImpNd.createView({dimension: '2d-array'});
        atlasBytes =
          texArrayBytes(LEAF_ATLAS_SIZE, LEAF_ATLAS_SIZE, SPECIES_COUNT, ATLAS_MIPS) * 2 +
          texArrayBytes(IMPOSTOR_ATLAS_SIZE, IMPOSTOR_ATLAS_SIZE, VARIANT_COUNT, ATLAS_MIPS) * 2;
        trackVram(VRAM.textures, atlasBytes);
      }

      archetypesReady = true;
      archetypesVersion++;
      bindKey = null;
      return true;
    })();
    return archetypesPromise;
  }

  // --- Terrain Heightfield ---
  let terrainInfo = null;        // {view, bounds, scaleY, offsetY, minY, maxY, ownedTex, bytes}
  let terrainSourceRef = null;
  let terrainVersion = 0;
  let defaultGroundM = 0;

  function freeOwnedTerrain() {
    if (terrainInfo?.ownedTex) {
      terrainInfo.ownedTex.destroy?.();
      untrackVram(VRAM.terrain, terrainInfo.bytes);
    }
    terrainInfo = null;
  }

  function setTerrainHeight(source) {
    if (source === terrainSourceRef && source !== null) return;
    terrainSourceRef = source;
    freeOwnedTerrain();
    terrainVersion++;
    chunkBindDirty = true;
    if (!source) return;
    if (typeof source.defaultGroundM === 'number' && !source.texture && !source.view && !source.data) {
      defaultGroundM = source.defaultGroundM;
      return;
    }
    if (source.view || source.texture) {
      terrainInfo = {
        view: source.view ?? source.texture.createView(),
        bounds: source.bounds,
        scaleY: source.scaleY ?? 1,
        offsetY: source.offsetY ?? 0,
        minY: source.minY ?? -20,
        maxY: source.maxY ?? 260,
        ownedTex: null, bytes: 0,
      };
      return;
    }
    if (source.data && source.width > 0 && source.height > 0 && source.bounds) {
      const w = source.width | 0, h = source.height | 0;
      const f32 = source.data instanceof Float32Array ? source.data : Float32Array.from(source.data);
      let minV = Infinity, maxV = -Infinity;
      for (let i = 0; i < f32.length; i++) {
        const v = f32[i];
        if (v < minV) minV = v;
        if (v > maxV) maxV = v;
      }
      const scaleY = source.scaleY ?? 1, offsetY = source.offsetY ?? 0;
      const tex = device.createTexture({label: 'vt:crowns:terrain', size: [w, h], format: 'r32float', usage: TEX.TEXTURE_BINDING | TEX.COPY_DST});
      device.queue.writeTexture({texture: tex}, f32, {bytesPerRow: w * 4, rowsPerImage: h}, [w, h]);
      const bytes = w * h * 4;
      trackVram(VRAM.terrain, bytes);
      terrainInfo = {
        view: tex.createView(),
        bounds: source.bounds,
        scaleY, offsetY,
        minY: Number.isFinite(minV) ? minV * scaleY + offsetY : -20,
        maxY: Number.isFinite(maxV) ? maxV * scaleY + offsetY : 260,
        ownedTex: tex, bytes,
      };
    }
  }

  // --- Chunk Cache (synced only when renderAssets.crowns.version changes) ---
  const chunkCache = new Map(); // "col,row" -> {chunk, cellBuf, cellBytes, cullCellsGroup, cullCrownsGroup, version}
  let lastCrownsVersion = -1;
  let chunkBindDirty = true;

  function dropChunk(key) {
    const c = chunkCache.get(key);
    if (!c) return;
    c.cellBuf.destroy?.();
    untrackVram(VRAM.cells, c.cellBytes);
    chunkCache.delete(key);
  }

  function syncResidentChunks(crownsApi) {
    if (!crownsApi || typeof crownsApi.getResidentChunks !== 'function') {
      for (const k of [...chunkCache.keys()]) dropChunk(k);
      lastCrownsVersion = -1;
      return;
    }
    if (crownsApi.version === lastCrownsVersion) return;
    lastCrownsVersion = crownsApi.version;
    const resident = crownsApi.getResidentChunks();
    const keep = new Set();
    for (const ch of resident) {
      const key = `${ch.column},${ch.row}`;
      keep.add(key);
      const have = chunkCache.get(key);
      if (have && have.chunk === ch && have.version === ch.version) continue;
      if (have) dropChunk(key);
      const cells = ch.cells instanceof Uint32Array ? ch.cells : new Uint32Array(ch.cells ?? [0, ch.count]);
      const cellBytes = Math.max(16, cells.byteLength);
      const cellBuf = device.createBuffer({label: `vt:crowns:cells:${key}`, size: cellBytes, usage: BUF.STORAGE | BUF.COPY_DST});
      device.queue.writeBuffer(cellBuf, 0, cells);
      trackVram(VRAM.cells, cellBytes);
      chunkCache.set(key, {chunk: ch, cellBuf, cellBytes, cullCellsGroup: null, cullCrownsGroup: null, version: ch.version});
    }
    for (const k of [...chunkCache.keys()]) if (!keep.has(k)) dropChunk(k);
    chunkBindDirty = true;
  }

  function ensureChunkGroups(entry, tView, hView) {
    if (entry.cullCellsGroup && entry.cullCrownsGroup && !chunkBindDirty) return;
    entry.cullCellsGroup = device.createBindGroup({label: 'vt:crowns:cullCells', layout: g3CullCellsLayout, entries: [
      {binding: 0, resource: {buffer: crownParamsBuf}},
      {binding: 2, resource: {buffer: chunkParamsBuf, offset: 0, size: CHUNK_PARAMS_BYTES}},
      {binding: 4, resource: {buffer: entry.cellBuf}},
      {binding: 5, resource: {buffer: cellTilesBuf}},
      {binding: 6, resource: {buffer: dispatchArgsBuf}},
      {binding: 8, resource: {buffer: cullCountersBuf}},
      {binding: 11, resource: hView},
    ]});
    entry.cullCrownsGroup = device.createBindGroup({label: 'vt:crowns:cullCrowns', layout: g3CullCrownsLayout, entries: [
      {binding: 0, resource: {buffer: crownParamsBuf}},
      {binding: 1, resource: {buffer: archTableBuf}},
      {binding: 2, resource: {buffer: chunkParamsBuf, offset: 0, size: CHUNK_PARAMS_BYTES}},
      {binding: 3, resource: {buffer: entry.chunk.buffer}},
      {binding: 5, resource: {buffer: cellTilesBuf}},
      {binding: 7, resource: {buffer: visibleInstBuf}},
      {binding: 8, resource: {buffer: cullCountersBuf}},
      {binding: 10, resource: tView},
      {binding: 11, resource: hView},
    ]});
  }

  const finalizeGroup = device.createBindGroup({label: 'vt:crowns:finalize', layout: g3FinalizeLayout, entries: [
    {binding: 0, resource: {buffer: crownParamsBuf}},
    {binding: 1, resource: {buffer: archTableBuf}},
    {binding: 8, resource: {buffer: cullCountersBuf}},
    {binding: 9, resource: {buffer: indirectArgsBuf}},
    {binding: 20, resource: {buffer: skyIrrBuf}},
  ]});

  // --- Bind Group & RenderBundle Caches for Render / Shadow / Reflection ---
  let bindKey = null, bindGroups = null, depthBundle = null, shadeBundle = null, bundleCalls = 0;
  let lastHizView = null;
  const sameKey = (a, b) => a && b && a.length === b.length && a.every((x, i) => x === b[i]);
  const bg = (label, layout, entries) => device.createBindGroup({
    label: `vt:crowns:${label}`, layout,
    entries: entries.map(([binding, resource]) => ({binding, resource})),
  });
  const bufRes = (buffer, size) => (size ? {buffer, offset: 0, size} : {buffer});

  function encodeVariantRange(passEnc, pipe, g3Bg, indirectBase, drawSlotBase, isLod0, extraDyn = null) {
    passEnc.setPipeline(pipe);
    let calls = 0;
    if (hasFirstInstance) {
      passEnc.setBindGroup(3, g3Bg, extraDyn !== null ? [ZERO_DRAW_SLOT_OFF, extraDyn] : [ZERO_DRAW_SLOT_OFF]);
      for (let v = 0; v < VARIANT_COUNT; v++) {
        if (isLod0 ? variantMeta[v].lod0Loaded : variantMeta[v].lod1Loaded) {
          passEnc.drawIndexedIndirect(indirectArgsBuf, (indirectBase + v) * 20);
          calls++;
        }
      }
    } else {
      for (let v = 0; v < VARIANT_COUNT; v++) {
        if (isLod0 ? variantMeta[v].lod0Loaded : variantMeta[v].lod1Loaded) {
          const slotOff = (drawSlotBase + v) * DRAW_SLOT_STRIDE;
          passEnc.setBindGroup(3, g3Bg, extraDyn !== null ? [slotOff, extraDyn] : [slotOff]);
          passEnc.drawIndexedIndirect(indirectArgsBuf, (indirectBase + v) * 20);
          calls++;
        }
      }
    }
    return calls;
  }

  function encodeWoodAndLeaf(passEnc, woodPipe, woodBg, leafPipe, leafBg) {
    if (!megaVB || !megaIB) return 0;
    passEnc.setVertexBuffer(0, megaVB);
    passEnc.setIndexBuffer(megaIB, 'uint32');
    let calls = 0;
    calls += encodeVariantRange(passEnc, woodPipe, woodBg, 0, 0, true);
    calls += encodeVariantRange(passEnc, woodPipe, woodBg, 32, 16, false);
    calls += encodeVariantRange(passEnc, leafPipe, leafBg, 16, 0, true);
    calls += encodeVariantRange(passEnc, leafPipe, leafBg, 48, 16, false);
    return calls;
  }

  function rebuildRenderBundles(g) {
    depthBundle = null;
    shadeBundle = null;
    bundleCalls = 0;
    if (typeof device.createRenderBundleEncoder !== 'function') return;
    const db = device.createRenderBundleEncoder({
      label: 'vt:crowns:depth-bundle',
      colorFormats: [],
      depthStencilFormat: DEPTH.format,
      depthReadOnly: false,
    });
    db.setBindGroup(0, g.g0Shadow);
    db.setBindGroup(1, emptyGroup);
    db.setBindGroup(2, emptyGroup);
    let calls = encodeWoodAndLeaf(db, pipes.depthWood, g.g3DepthWood, pipes.depthLeaf, g.g3DepthLeaf);
    db.setPipeline(pipes.depthImpostor);
    db.setBindGroup(3, g.g3DepthImp);
    db.drawIndirect(indirectArgsBuf, 96 * 20);
    calls++;
    depthBundle = db.finish();

    const sb = device.createRenderBundleEncoder({
      label: 'vt:crowns:shade-bundle',
      colorFormats: ['rgba16float', 'rg16float', 'rgba8unorm'],
      depthStencilFormat: DEPTH.format,
      depthReadOnly: true,
    });
    sb.setBindGroup(0, g.g0Render);
    sb.setBindGroup(1, emptyGroup);
    sb.setBindGroup(2, g.g2Render);
    calls += encodeWoodAndLeaf(sb, pipes.wood, g.g3Wood, pipes.leaf, g.g3Leaf);
    sb.setPipeline(pipes.impostor);
    sb.setBindGroup(3, g.g3Impostor);
    sb.drawIndirect(indirectArgsBuf, 96 * 20);
    calls++;
    shadeBundle = sb.finish();
    bundleCalls = calls;
  }

  function ensureRenderGroups(frame) {
    const fb = getFallbacks();
    const sky = pools?.sky?.skyView ? pools.sky : fb.sky;
    const shadows = frame.shadows?.view ? frame.shadows : fb.shadows;
    const cBuf = pools?.lights?.clusterBuffers;
    const lights = cBuf?.lights ? cBuf : fb.lights;
    const aoView = targets?.get ? (() => { try { return targets.get('ao').view; } catch { return fb.ao; } })() : fb.ao;
    const key = [
      frame.uniforms, sky.sampler, sky.skyView, sky.aerial,
      shadows.view, shadows.sampler, shadows.uniforms,
      lights.lights, lights.cells, lights.indices, aoView,
      archetypesVersion,
    ];
    if (sameKey(key, bindKey)) return bindGroups;
    bindKey = key;
    const g0Render = bg('g0:render', g0RenderLayout, [
      [0, bufRes(frame.uniforms)], [7, sky.sampler], [9, sky.skyView], [10, sky.aerial],
    ]);
    const g0Shadow = bg('g0:shadow', g0ShadowLayout, [[0, bufRes(frame.uniforms)]]);
    const g2Render = bg('g2:render', g2RenderLayout, [
      [0, shadows.view], [1, shadows.sampler], [2, bufRes(shadows.uniforms)],
      [3, bufRes(lights.lights)], [4, bufRes(lights.cells)], [5, bufRes(lights.indices)], [6, aoView],
    ]);
    bindGroups = {
      g0Render, g0Shadow, g2Render,
      g3DepthWood: bg('g3:depthWood', g3DepthWoodLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)],
      ]),
      g3DepthLeaf: bg('g3:depthLeaf', g3DepthLeafLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)],
        [14, leafAlbedoView], [18, crownSampler],
      ]),
      g3DepthImp: bg('g3:depthImp', g3DepthImpLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [16, impColorView], [18, crownSampler],
      ]),
      g3Wood: bg('g3:wood', g3WoodLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)], [21, bufRes(skyIrrBuf)],
      ]),
      g3Leaf: bg('g3:leaf', g3LeafLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)],
        [14, leafAlbedoView], [15, leafNraView], [18, crownSampler], [21, bufRes(skyIrrBuf)],
      ]),
      g3Impostor: bg('g3:impostor', g3ImpostorLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [16, impColorView], [17, impNdView], [18, crownSampler], [21, bufRes(skyIrrBuf)],
      ]),
      g3ShadowWood: bg('g3:shadowWood', g3ShadowWoodLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)],
        [19, bufRes(viewOverrideBuf, VIEW_OVERRIDE_BYTES)],
      ]),
      g3ShadowLeaf: bg('g3:shadowLeaf', g3ShadowLeafLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)],
        [14, leafAlbedoView], [18, crownSampler],
        [19, bufRes(viewOverrideBuf, VIEW_OVERRIDE_BYTES)],
      ]),
      g3ReflectMesh: bg('g3:reflectMesh', g3ReflectMeshLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [13, bufRes(drawSlotBuf, 16)],
        [14, leafAlbedoView], [18, crownSampler],
        [19, bufRes(viewOverrideBuf, VIEW_OVERRIDE_BYTES)], [21, bufRes(skyIrrBuf)],
      ]),
      g3ReflectImp: bg('g3:reflectImp', g3ReflectImpLayout, [
        [0, bufRes(crownParamsBuf)], [1, bufRes(archTableBuf)],
        [12, bufRes(visibleInstBuf)], [16, impColorView], [17, impNdView], [18, crownSampler],
        [19, bufRes(viewOverrideBuf, VIEW_OVERRIDE_BYTES)], [21, bufRes(skyIrrBuf)],
      ]),
    };
    rebuildRenderBundles(bindGroups);
    return bindGroups;
  }

  // --- Per-Frame State ---
  let disposed = false;
  let active = false;
  let hasCulledOnce = false;
  let culledFrameIndex = -1;
  let activeChunks = [];
  let anchorWorld = null;
  let lastCamPos = [0, 0, 0];
  let prevTimeSec = 0;
  let lastFrame = null;
  let manualHiz = null;
  let lodConfig = {...CROWN_LOD};
  let seasonOverride = {autumn: 0, winter: 0, snow: 0};
  const crownParamsData = new ArrayBuffer(CROWN_PARAMS_BYTES);
  const chunkScratch = new Uint8Array(MAX_ACTIVE_CHUNKS * CHUNK_PARAMS_STRIDE);
  const dispatchInit = new Uint32Array(MAX_ACTIVE_CHUNKS * 4);
  const overrideScratch = new ArrayBuffer(VIEW_OVERRIDE_BYTES);
  const stats = {residentChunks: 0, activeChunks: 0, residentCrowns: 0, cellsVis: 0, cellsCulled: 0, lod0: 0, lod1: 0, impostors: 0, shadows: 0, overflow: 0};

  function pollReadback() {
    for (const slot of readbackRing) {
      if (slot.state !== 'pending') continue;
      slot.state = 'mapping';
      slot.buffer.mapAsync(MAP_READ).then(() => {
        if (disposed) return;
        const w = new Uint32Array(slot.buffer.getMappedRange().slice(0));
        slot.buffer.unmap();
        let lod0 = 0, lod1 = 0, shadows = 0;
        for (let i = 0; i < VARIANT_COUNT; i++) {
          lod0 += Math.min(w[i], LOD0_PER_VARIANT);
          lod1 += Math.min(w[16 + i], LOD1_PER_VARIANT);
          shadows += Math.min(w[32 + i], SHADOW_PER_VARIANT);
        }
        stats.lod0 = lod0;
        stats.lod1 = lod1;
        stats.shadows = shadows;
        stats.impostors = Math.min(w[48], IMPOSTOR_CAP);
        stats.cellsVis = w[50];
        stats.cellsCulled = w[51];
        stats.overflow = w[55];
        profiler?.setCounter?.('crowns.lod0', lod0);
        profiler?.setCounter?.('crowns.lod1', lod1);
        profiler?.setCounter?.('crowns.impostors', stats.impostors);
        profiler?.setCounter?.('crowns.cellsVis', stats.cellsVis);
      }).catch(() => {}).finally(() => { slot.state = 'free'; });
    }
  }

  function queueReadback(encoder) {
    const slot = readbackRing.find((s) => s.state === 'free');
    if (!slot) return;
    encoder.copyBufferToBuffer(cullCountersBuf, 0, slot.buffer, 0, COUNTER_WORDS * 4);
    slot.state = 'pending';
  }

  function encodeCull(encoder, frame) {
    if (!active || !activeChunks.length) return;
    if (culledFrameIndex === frame.index) return;
    culledFrameIndex = frame.index;

    const hizObj = frame.hiz ?? pools?.hiz ?? scene?.hiz ?? manualHiz;
    const hView = hizObj?.sampled ?? fallbackHizView;
    const tView = terrainInfo?.view ?? fallbackTerrainView;
    if (hView !== lastHizView) { lastHizView = hView; chunkBindDirty = true; }

    encoder.clearBuffer(cullCountersBuf, 0, COUNTER_WORDS * 4);
    const cp = encoder.beginComputePass({label: 'vt:crowns:cull'});
    for (let i = 0; i < activeChunks.length; i++) {
      const entry = activeChunks[i];
      ensureChunkGroups(entry, tView, hView);
      const dynOff = i * CHUNK_PARAMS_STRIDE;
      const side = entry.chunk.cellsPerSide ?? 16;
      const cellCount = side * side;
      cp.setPipeline(pipes.cullCells);
      cp.setBindGroup(0, emptyGroup);
      cp.setBindGroup(1, emptyGroup);
      cp.setBindGroup(2, emptyGroup);
      cp.setBindGroup(3, entry.cullCellsGroup, [dynOff]);
      cp.dispatchWorkgroups(Math.ceil(cellCount / 64));

      cp.setPipeline(pipes.cullCrowns);
      cp.setBindGroup(3, entry.cullCrownsGroup, [dynOff]);
      cp.dispatchWorkgroupsIndirect(dispatchArgsBuf, i * 16);
    }
    chunkBindDirty = false;

    const g = ensureRenderGroups(frame);
    cp.setPipeline(pipes.finalize);
    cp.setBindGroup(0, g.g0Render);
    cp.setBindGroup(1, emptyGroup);
    cp.setBindGroup(2, emptyGroup);
    cp.setBindGroup(3, finalizeGroup);
    cp.dispatchWorkgroups(1);
    cp.end();

    hasCulledOnce = true;
    if (((frame?.index ?? 0) & 15) === 0) queueReadback(encoder);
  }

  const pass = {
    name: 'crowns',
    budgetMs: {laptop: 1.20, rtx5090: 0.45},
    shadowDynamic: true,
    get active() { return active; },
    get archetypesReady() { return archetypesReady; },
    get stats() { return {...stats}; },
    setTerrainHeight,
    setHiz(hiz) { manualHiz = hiz; chunkBindDirty = true; },
    setLodConfig(partial) { lodConfig = {...lodConfig, ...partial}; },
    setSeason(partial) { seasonOverride = {...seasonOverride, ...partial}; },
    loadArchetypes: loadArchetypesFrom,
    encodeCull,

    resize() {
      bindKey = null;
      chunkBindDirty = true;
    },

    prepare(frame) {
      pollReadback();
      lastFrame = frame;
      const ra = pools?.renderAssets ?? frame.scene?.renderAssets ?? scene?.renderAssets ?? null;
      if (ra?.trees && !archetypesStarted) loadArchetypesFrom(ra.trees);

      const autoTerrain = frame.scene?.terrainHeight ?? scene?.terrainHeight ?? pools?.ground?.terrainHeight ?? null;
      if (autoTerrain && autoTerrain !== terrainSourceRef) setTerrainHeight(autoTerrain);

      const crownsApi = ra?.crowns ?? null;
      syncResidentChunks(crownsApi);
      stats.residentChunks = chunkCache.size;

      const cam = frame.camera;
      if (!crownsApi || chunkCache.size === 0 || !cam?.position) {
        active = false;
        activeChunks = [];
        stats.activeChunks = 0;
        stats.residentCrowns = 0;
        return;
      }

      const pos = cam.position;
      lastCamPos = pos;
      // Anchor updates only on > 2 km jumps so CrownInstance coords stay valid across shadow/reflection frames.
      if (!anchorWorld || Math.hypot(pos[0] - anchorWorld[0], pos[2] - anchorWorld[2]) > 2000) {
        anchorWorld = [Math.round(pos[0]), 0, Math.round(pos[2])];
      }

      const chunkSizeM = crownsApi.chunkSizeM ?? 2000;
      const cullCellM = crownsApi.cullCellM ?? 125;
      const maxDist = lodConfig.maxDist;

      // Coarse chunk selection within maxDist + frustum/shadow AABB test (skips chunks wholly behind camera).
      const camPlanes = cam.viewProjNoJitter ? frustumPlanes(cam.viewProjNoJitter) : null;
      const minY = (terrainInfo?.minY ?? defaultGroundM - 10) - pos[1] - 2;
      const maxY = (terrainInfo?.maxY ?? defaultGroundM + 200) - pos[1] + 50;
      const shadowReach = frame.shadows?.active ? lodConfig.shadowMaxDist : 0;
      const chosen = [];
      let totalCrowns = 0;
      for (const entry of chunkCache.values()) {
        totalCrowns += entry.chunk.count;
        const [x0, z0, x1, z1] = entry.chunk.bounds ?? [
          entry.chunk.column * chunkSizeM, entry.chunk.row * chunkSizeM,
          (entry.chunk.column + 1) * chunkSizeM, (entry.chunk.row + 1) * chunkSizeM,
        ];
        const dx = Math.max(x0 - pos[0], 0, pos[0] - x1);
        const dz = Math.max(z0 - pos[2], 0, pos[2] - z1);
        const d = Math.hypot(dx, dz);
        if (d > maxDist) continue;
        if (camPlanes && d > shadowReach) {
          const bmin = [x0 - pos[0] - 20, minY, z0 - pos[2] - 20];
          const bmax = [x1 - pos[0] + 20, maxY, z1 - pos[2] + 20];
          if (!aabbInPlanes(bmin, bmax, camPlanes)) continue;
        }
        chosen.push([d, entry]);
      }
      chosen.sort((a, b) => a[0] - b[0]);
      activeChunks = chosen.slice(0, MAX_ACTIVE_CHUNKS).map(([, e]) => e);
      stats.activeChunks = activeChunks.length;
      stats.residentCrowns = totalCrowns;
      active = activeChunks.length > 0;
      if (!active) return;

      // Pack per-chunk uniform blocks & indirect dispatch headers ([0, 1, 1, 0]).
      for (let i = 0; i < activeChunks.length; i++) {
        const buf = packChunkParams(activeChunks[i].chunk, {camPos: pos, anchorWorld, chunkSizeM, cullCellM, slot: i});
        chunkScratch.set(new Uint8Array(buf), i * CHUNK_PARAMS_STRIDE);
        dispatchInit.set([0, 1, 1, 0], i * 4);
      }
      device.queue.writeBuffer(chunkParamsBuf, 0, chunkScratch, 0, activeChunks.length * CHUNK_PARAMS_STRIDE);
      device.queue.writeBuffer(dispatchArgsBuf, 0, dispatchInit, 0, activeChunks.length * 4);

      const hizObj = frame.hiz ?? pools?.hiz ?? scene?.hiz ?? manualHiz;
      const useHiz = Boolean(hizObj?.sampled && hizObj?.size?.mips > 0 && !frame.historyReset && (frame.index ?? 0) > 0);
      const shadowsActive = Boolean(frame.shadows?.active);
      // Use cascade 1's viewProj if available, else approximate around camera.
      const shadowPlanes = frame.shadowPlanes ?? null;
      const currTime = (frame.time ?? 0) % 3600;
      const prevT = frame.historyReset ? currTime : prevTimeSec;
      prevTimeSec = currTime;

      const season = frame.season ?? scene?.season ?? seasonOverride;
      packCrownParams({
        cam, shadowPlanes: shadowPlanes ?? frustumPlanes(cam.viewProjNoJitter),
        anchorWorld, defaultGroundM, currTime, prevTime: prevT,
        lod: lodConfig, season, terrain: terrainInfo,
        screen: [frame.width ?? targets?.width ?? 1920, frame.height ?? targets?.height ?? 1080],
        hiz: useHiz, hizMips: hizObj?.size?.mips ?? 0, shadowsActive, firstInstance: hasFirstInstance,
      }, crownParamsData);
      device.queue.writeBuffer(crownParamsBuf, 0, crownParamsData);
    },

    encode(encoder, frame) {
      if (!active || !frame.uniforms) return;
      encodeCull(encoder, frame);
      const g = ensureRenderGroups(frame);

      // Pass 1: Depth-only alpha-test pre-pass (0 color attachments -> peak depth rate!).
      const depthAtt = frame.attach('depth');
      const dp = encoder.beginRenderPass({
        label: 'vt:crowns:depth',
        colorAttachments: [],
        depthStencilAttachment: depthAtt,
      });
      if (depthBundle && typeof dp.executeBundles === 'function') {
        dp.executeBundles([depthBundle]);
      } else {
        dp.setBindGroup(0, g.g0Shadow);
        dp.setBindGroup(1, emptyGroup);
        dp.setBindGroup(2, emptyGroup);
        frame.stats.calls += encodeWoodAndLeaf(dp, pipes.depthWood, g.g3DepthWood, pipes.depthLeaf, g.g3DepthLeaf);
        dp.setPipeline(pipes.depthImpostor);
        dp.setBindGroup(3, g.g3DepthImp);
        dp.drawIndirect(indirectArgsBuf, 96 * 20);
        frame.stats.calls++;
      }
      dp.end();

      // Pass 2: Split shading pass with depthCompare='equal' & ZERO discard -> 100% hardware Early-Z!
      const rp = encoder.beginRenderPass({
        label: 'vt:crowns:render',
        colorAttachments: [frame.attach('hdr'), frame.attach('motion'), frame.attach('normal')],
        depthStencilAttachment: {view: depthAtt.view, depthReadOnly: true},
      });
      if (shadeBundle && typeof rp.executeBundles === 'function') {
        rp.executeBundles([shadeBundle]);
        frame.stats.calls += bundleCalls;
      } else {
        rp.setBindGroup(0, g.g0Render);
        rp.setBindGroup(1, emptyGroup);
        rp.setBindGroup(2, g.g2Render);
        frame.stats.calls += encodeWoodAndLeaf(rp, pipes.wood, g.g3Wood, pipes.leaf, g.g3Leaf);
        rp.setPipeline(pipes.impostor);
        rp.setBindGroup(3, g.g3Impostor);
        rp.drawIndirect(indirectArgsBuf, 96 * 20);
        frame.stats.calls++;
      }
      rp.end();
    },

    encodeShadow(renderPass, cascade, viewProj, info = {}) {
      if (!active || !hasCulledOnce || !megaVB || !megaIB || !lastFrame?.uniforms) return;
      if (cascade > 0) return; // cascade 0 covers crisp near/mid canopy shadows (<= 100 m)
      const g = ensureRenderGroups(lastFrame);
      const anchorRel = anchorWorld ? [anchorWorld[0] - lastCamPos[0], anchorWorld[1] - lastCamPos[1], anchorWorld[2] - lastCamPos[2]] : [0, 0, 0];
      packViewOverride({
        viewProj,
        sunDir: info.sunDir ?? [0, 1, 0],
        extraW: (info.texel ?? 0.25) * SHADOW.normalInsetTexels,
        biasX: SHADOW.casterPushMetres,
        mode: 0,
        anchorRel,
      }, overrideScratch);
      const cascadeOff = cascade * VIEW_OVERRIDE_STRIDE;
      device.queue.writeBuffer(viewOverrideBuf, cascadeOff, overrideScratch);

      renderPass.setBindGroup(0, g.g0Shadow);
      renderPass.setBindGroup(1, emptyGroup);
      renderPass.setBindGroup(2, emptyGroup);
      renderPass.setVertexBuffer(0, megaVB);
      renderPass.setIndexBuffer(megaIB, 'uint32');
      encodeVariantRange(renderPass, pipes.shadowWood, g.g3ShadowWood, 64, 32, false, cascadeOff);
      encodeVariantRange(renderPass, pipes.shadowLeaf, g.g3ShadowLeaf, 80, 32, false, cascadeOff);
    },

    encodeReflection(renderPass, info = {}) {
      if (!active || !hasCulledOnce || !lastFrame?.uniforms || !info?.viewProj) return;
      const g = ensureRenderGroups(lastFrame);
      const anchorRel = anchorWorld ? [anchorWorld[0] - lastCamPos[0], anchorWorld[1] - lastCamPos[1], anchorWorld[2] - lastCamPos[2]] : [0, 0, 0];
      packViewOverride({
        viewProj: info.viewProj,
        sunDir: [0, 1, 0],
        extraW: info.planeY ?? 0,
        biasX: lastCamPos[1],
        mode: 1,
        anchorRel,
      }, overrideScratch);
      const reflOff = 3 * VIEW_OVERRIDE_STRIDE;
      device.queue.writeBuffer(viewOverrideBuf, reflOff, overrideScratch);

      renderPass.setBindGroup(0, g.g0Render);
      renderPass.setBindGroup(1, emptyGroup);
      renderPass.setBindGroup(2, emptyGroup);
      if (megaVB && megaIB) {
        renderPass.setVertexBuffer(0, megaVB);
        renderPass.setIndexBuffer(megaIB, 'uint32');
        encodeVariantRange(renderPass, pipes.reflectMesh, g.g3ReflectMesh, 32, 16, false, reflOff);
        encodeVariantRange(renderPass, pipes.reflectMesh, g.g3ReflectMesh, 48, 16, false, reflOff);
      }

      renderPass.setPipeline(pipes.reflectImpostor);
      renderPass.setBindGroup(3, g.g3ReflectImp, [reflOff]);
      renderPass.drawIndirect(indirectArgsBuf, 96 * 20);
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      for (const k of [...chunkCache.keys()]) dropChunk(k);
      freeOwnedTerrain();
      megaVB?.destroy?.(); megaIB?.destroy?.();
      for (const b of [
        crownParamsBuf, archTableBuf, chunkParamsBuf, cellTilesBuf, dispatchArgsBuf,
        visibleInstBuf, cullCountersBuf, indirectArgsBuf, drawSlotBuf, viewOverrideBuf, skyIrrBuf, mipCfgBuf,
        ...readbackRing.map((s) => s.buffer),
      ]) b?.destroy?.();
      for (const t of [
        fallbackTerrainTex, fallbackHizTex, leafAlbedoTex, leafNraTex, impColorTex, impNdTex,
        fallbackShadowTex, fallbackAoTex, fallbackSkyTex, fallbackAerialTex,
      ]) t?.destroy?.();
      fallbackShadowUniform?.destroy?.();
      fallbackLightBuf?.destroy?.();
      for (const [label, bytes] of vramTracked) {
        if (bytes > 0) untrack(label, bytes);
      }
      vramTracked.clear();
    },
  };

  return pass;
}
