// Pass "opaque" (ARCH1 3.2, 3.3, 3.9, 4; beads P2-10 & vilnius-yxl.65):
// Whole-city opaque forward pass (detail VT36, massing VM16 with owner collapse, ground, resident Pastatai_3D roofs),
// plus encodeLate (phase-2 Hi-Z survivors), encodeShadow (per-cascade frustum-culled casters) and encodeReflection
// (Neris & Vilnele river mirror for passes/water.js).
// Budget: 3.25 ms on RTX 4080 Laptop, 1.25 ms on RTX 5090.

import {
  BIN, BIND_GROUP_LAYOUTS, DEPTH, INDEX_FORMAT, INDIRECT_ARGS_BYTES, MATERIAL_TABLE_BYTES,
  SLOT, VM16_LAYOUT, VT36_LAYOUT, WGSL_CONSTANTS,
} from '../engine/contract.js';
import {track, untrack} from '../engine/device.js';
import {createMaterialTable} from '../engine/material-table.js';
import {TEXTURE_USAGE} from '../engine/targets.js';
import {binSlots, frustumPlanes, sphereInFrustum} from './cull.js';
import {SHADOW} from './shadows.js';

// WebGPU enum values (globals are browser-only).
const BUF = Object.freeze({COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80});
const STAGE = Object.freeze({VERTEX: 1, FRAGMENT: 2});
const U = TEXTURE_USAGE;

export const OP_FLAG = Object.freeze({
  MASS_GROUND: 0x10000,
  BASE_TERRAIN: 0x20000,
  SWAPPED_ROOF: 0x40000,
});

export const OWNER_HEADER_WORDS = 8;
export const AUX_BYTES = 96;
const AUX_STRIDE = 256;          // minUniformBufferOffsetAlignment
const AUX_SLOTS = 4;             // 0..2 shadow cascades, 3 reflection mirror
const CASCADES_BYTES = 224;
const OPAQUE_FORMATS = Object.freeze(['rgba16float', 'rg16float', 'rgba8unorm']);
const GROUND_SLOT = SLOT['orthophoto ground'];
const NO_INSTANCE = WGSL_CONSTANTS.NO_INSTANCE;

// --- Pure helpers (shared with tests and engine.js) --------------------------------------------------------

const signNotZero = (v) => (v < 0 ? -1 : 1);

/** Exact JS mirror of opaque.wgsl octEncodeZ (matches engine/convert.js and shaders/ao.wgsl). */
export function octEncodeZ(x, y, z) {
  const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z);
  if (!(l1 > 0)) return [0, 1];
  let u = x / l1, v = y / l1;
  if (z < 0) [u, v] = [(1 - Math.abs(v)) * signNotZero(u), (1 - Math.abs(u)) * signNotZero(v)];
  return [u, v];
}

/** Exact JS mirror of opaque.wgsl / ao.wgsl octDecodeZ. */
export function octDecodeZ(ex, ey) {
  const z = 1 - Math.abs(ex) - Math.abs(ey);
  let x = ex, y = ey;
  if (z < 0) [x, y] = [(1 - Math.abs(ey)) * signNotZero(ex), (1 - Math.abs(ex)) * signNotZero(ey)];
  const len = Math.hypot(x, y, z) || 1;
  return [x / len, y / len, z / len];
}

/**
 * Pack the massing owner-leaf bitset buffer (group 1 binding 4): 8-word header + bitset words.
 * Header: [f32 frameX, f32 frameZ, f32 chunkSize, f32 leafSize, i32 rectX, i32 rectZ, u32 rectW, u32 rectH].
 */
export function packOwnerBits({frame = [0, 0], chunkSize = 2000, leafSize = 500, rect = [0, 0, 0, 0], data = null} = {}) {
  const w = Math.max(0, rect[2] | 0), h = Math.max(0, rect[3] | 0);
  const bitWords = Math.max(1, Math.ceil((w * h) / 32));
  const out = new Uint32Array(OWNER_HEADER_WORDS + bitWords);
  const dv = new DataView(out.buffer);
  dv.setFloat32(0, frame[0] ?? 0, true);
  dv.setFloat32(4, frame[1] ?? 0, true);
  dv.setFloat32(8, chunkSize > 0 ? chunkSize : 2000, true);
  dv.setFloat32(12, leafSize > 0 ? leafSize : 500, true);
  dv.setInt32(16, rect[0] | 0, true);
  dv.setInt32(20, rect[1] | 0, true);
  dv.setUint32(24, w, true);
  dv.setUint32(28, h, true);
  if (data && w > 0 && h > 0) {
    const n = Math.min(w * h, data.length);
    for (let i = 0; i < n; i++) {
      if (data[i] > 127) out[OWNER_HEADER_WORDS + (i >>> 5)] |= 1 << (i & 31);
    }
  }
  return out;
}

/** Pure JS mirror of opaque.wgsl massDrawn(leaf). */
export function isLeafDrawn(ownerWords, leafX, leafZ) {
  if (!ownerWords || ownerWords.length <= OWNER_HEADER_WORDS) return false;
  const dv = new DataView(ownerWords.buffer, ownerWords.byteOffset, ownerWords.byteLength);
  const ox = dv.getInt32(16, true), oz = dv.getInt32(20, true);
  const w = dv.getUint32(24, true), h = dv.getUint32(28, true);
  const tx = leafX - ox, tz = leafZ - oz;
  if (tx < 0 || tz < 0 || tx >= w || tz >= h) return false;
  const bit = tz * w + tx;
  const word = OWNER_HEADER_WORDS + (bit >>> 5);
  return word < ownerWords.length && ((ownerWords[word] & (1 << (bit & 31))) !== 0);
}

/** Pure JS mirror of opaque.wgsl massOwnerCollapsed (exact Tyaicoon massing.js:124-142). */
export function isMassingOwnerCollapsed(ownerWords, chunkWorldX, chunkWorldZ, ownerByte) {
  const massCode = ownerByte & WGSL_CONSTANTS.VM_OWNER_CODE_MASK;
  if (massCode === 0 || !ownerWords || ownerWords.length <= OWNER_HEADER_WORDS) return false;
  const dv = new DataView(ownerWords.buffer, ownerWords.byteOffset, ownerWords.byteLength);
  const fx = dv.getFloat32(0, true), fz = dv.getFloat32(4, true);
  const chunkSize = Math.max(dv.getFloat32(8, true), 1);
  const cx = Math.floor((chunkWorldX + fx) / chunkSize);
  const cz = Math.floor((chunkWorldZ + fz) / chunkSize);
  const k = massCode - 1;
  const q = Math.trunc(k / 6);
  const lx = cx * 4 - 1 + (k - q * 6);
  const lz = cz * 4 - 1 + q;
  return isLeafDrawn(ownerWords, lx, lz);
}

const ROOF_GUARD_BELOW_M = 2.0;
const ROOF_GUARD_ABOVE_M = 4.0;
const ROOF_MAX_RISE_M = 14.0;
const ROOF_HASH_MULT = 2654435761;
const _f32Tmp = new Float32Array(1);
const _u32Tmp = new Uint32Array(_f32Tmp.buffer);
const f32ToU32 = (v) => { _f32Tmp[0] = v; return _u32Tmp[0]; };
const u32ToF32 = (v) => { _u32Tmp[0] = v; return _f32Tmp[0]; };

/**
 * Build the GPU open-addressed active-building table for opaqueRoofVs / opaqueShadowRoofVs (group 1 binding 2 in g1Roof),
 * and filter resident Pastatai_3D roof leaves to those that actually have >= 1 active building in `activeBuildings`.
 * Header: [mask (0 = inactive/passthrough), activeCount, 0, 0].
 * Slot s at 4 + s*4: [featureKey, f32(eaveY), f32(maxAllowedY), f32(minAllowedY)].
 */
export function packRoofActiveTable(activeBuildings, residentRoofs = []) {
  if (!activeBuildings || !activeBuildings.map) {
    return {activeLeaves: residentRoofs, table: new Uint32Array(8), activeCount: 0};
  }
  const bMap = activeBuildings.map;
  const activeLeaves = [];
  const matched = new Map(); // featureKey -> [eaveY, maxAllowedY, minAllowedY]
  for (let i = 0; i < residentRoofs.length; i++) {
    const leaf = residentRoofs[i];
    const bldgs = leaf?.buildings;
    if (!Array.isArray(bldgs) || bldgs.length === 0) {
      activeLeaves.push(leaf);
      continue;
    }
    let hits = 0;
    for (let j = 0; j < bldgs.length; j++) {
      const b = bldgs[j];
      const fkey = b.featureKey >>> 0;
      if (!fkey) continue;
      const rec = bMap.get(fkey);
      if (!rec) continue;
      hits++;
      const baseY = rec[0];
      const topY = rec[1];
      const rise = Math.min(Math.max(b.riseM ?? 1.5, 1.5), ROOF_MAX_RISE_M);
      const maxAllowed = Math.max(baseY, topY) + rise + ROOF_GUARD_ABOVE_M;
      const minAllowed = baseY - ROOF_GUARD_BELOW_M;
      const prev = matched.get(fkey);
      if (!prev) {
        matched.set(fkey, [baseY, maxAllowed, minAllowed]);
      } else {
        if (maxAllowed > prev[1]) prev[1] = maxAllowed;
        if (minAllowed < prev[2]) prev[2] = minAllowed;
      }
    }
    if (hits > 0) activeLeaves.push(leaf);
  }

  const count = matched.size;
  if (count === 0) {
    // Active buildings table is live, and zero resident roof buildings matched -> mask = 1 (2 empty slots -> reject all).
    const table = new Uint32Array(4 + 2 * 4);
    table[0] = 1;
    table[1] = 0;
    return {activeLeaves, table, activeCount: 0};
  }
  let cap = 16;
  while (cap < count * 4) cap <<= 1;
  const mask = cap - 1;
  const table = new Uint32Array(4 + cap * 4);
  table[0] = mask >>> 0;
  table[1] = count >>> 0;
  for (const [fkey, [eaveY, maxY, minY]] of matched) {
    const h = Math.imul(fkey, ROOF_HASH_MULT) >>> 0;
    for (let step = 0; step < 16; step++) {
      const slot = (h + step) & mask;
      const base = 4 + slot * 4;
      if (table[base] === 0 || table[base] === fkey) {
        table[base] = fkey;
        table[base + 1] = f32ToU32(eaveY);
        table[base + 2] = f32ToU32(maxY);
        table[base + 3] = f32ToU32(minY);
        break;
      }
    }
  }
  return {activeLeaves, table, activeCount: count};
}

/** Exact JS mirror of opaque.wgsl roofVertexAllowed(featureKey, worldY). */
export function lookupRoofActive(table, featureKey, worldY) {
  if (!table || table.length < 8) return true;
  const mask = table[0] >>> 0;
  if (mask === 0) return true;
  const key = featureKey >>> 0;
  if (key === 0) return false;
  const h = Math.imul(key, ROOF_HASH_MULT) >>> 0;
  for (let step = 0; step < 16; step++) {
    const slot = (h + step) & mask;
    const base = 4 + slot * 4;
    if (base + 3 >= table.length) return false;
    const k = table[base] >>> 0;
    if (k === 0) return false;
    if (k === key) {
      const maxY = u32ToF32(table[base + 2]);
      const minY = u32ToF32(table[base + 3]);
      return worldY >= minY && worldY <= maxY;
    }
  }
  return false;
}

/** Pack OpaqueAux uniform (96 B) for shadow cascades and reflection mirror. */
export function packOpaqueAux(viewProj, param0 = [0, 0, 0, 0], param1 = [0, 0, 0, 0], out = new Float32Array(AUX_BYTES / 4)) {
  out.set(viewProj, 0);
  out.set(param0, 16);
  out.set(param1, 20);
  return out;
}

/**
 * Build direct-draw (recordId, instanceId) visibleIds pairs + per-record pair offsets.
 * Matches cull.wgsl visibleOut pair layout so direct, shadow, and reflection draws share the exact same vertex shader.
 * When binStart is supplied, only packs opaque bins (VT36_OPAQUE + VM16_MASSING) so large foliage bins are skipped.
 */
export function packDirectPairs(recordCount, recordsBuffer, out = null, binStart = null) {
  const dv = new DataView(recordsBuffer);
  const ranges = binStart
    ? [[binStart[BIN.VT36_OPAQUE], binStart[BIN.VT36_OPAQUE + 1]], [binStart[BIN.VM16_MASSING], binStart[BIN.VM16_MASSING + 1]]]
    : [[0, recordCount]];
  let totalPairs = 0;
  for (const [s, e] of ranges) {
    for (let i = s; i < e; i++) totalPairs += dv.getUint32(i * 64 + 36, true); // instCount
  }
  const pairs = out && out.length >= totalPairs * 2 ? out : new Uint32Array(Math.max(2, totalPairs * 2));
  const offsets = new Uint32Array(recordCount);
  let cursor = 0;
  for (const [s, e] of ranges) {
    for (let i = s; i < e; i++) {
      const firstInst = dv.getUint32(i * 64 + 32, true);
      const instCount = dv.getUint32(i * 64 + 36, true);
      offsets[i] = cursor;
      for (let j = 0; j < instCount; j++) {
        const p = (cursor + j) * 2;
        pairs[p] = i;
        pairs[p + 1] = firstInst === NO_INSTANCE ? NO_INSTANCE : firstInst + j;
      }
      cursor += instCount;
    }
  }
  return {pairs, offsets, pairCount: totalPairs};
}

// --- Pass implementation -----------------------------------------------------------------------------------

/** Returns null synchronously on minimal/mock devices; else a Promise of the opaque pass. */
export function createPass(ctx) {
  const device = ctx?.device;
  if (typeof device?.createRenderPipeline !== 'function'
      || typeof device?.createBindGroupLayout !== 'function'
      || typeof device?.createPipelineLayout !== 'function'
      || typeof device?.createSampler !== 'function'
      || !ctx.shaders || !ctx.targets) {
    return null;
  }
  return build(ctx);
}

async function build(ctx) {
  const {device, targets, pools, scene, shaders} = ctx;
  const include = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample', 'lighting', 'material', 'ground'];
  await shaders.load([...include, 'opaque']);
  const module = shaders.createModule(device, 'vt:opaque', shaders.compose({name: 'opaque'}, {include}));

  // Explicit contract bind group layouts (groups 0, 1, 2) + pass-local aux (group 3).
  const g0Layout = device.createBindGroupLayout(BIND_GROUP_LAYOUTS.frame);
  const g1Layout = device.createBindGroupLayout(BIND_GROUP_LAYOUTS.scene);
  const g2Layout = device.createBindGroupLayout(BIND_GROUP_LAYOUTS.lighting);
  const emptyLayout = device.createBindGroupLayout({label: 'vt:opaque:empty', entries: []});
  const auxLayout = device.createBindGroupLayout({label: 'vt:opaque:g3', entries: [
    {binding: 0, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}}]});

  const mainLayout = device.createPipelineLayout({label: 'vt:opaque:main', bindGroupLayouts: [g0Layout, g1Layout, g2Layout]});
  const reflectLayout = device.createPipelineLayout({label: 'vt:opaque:reflect', bindGroupLayouts: [g0Layout, g1Layout, emptyLayout, auxLayout]});
  const shadowLayout = device.createPipelineLayout({label: 'vt:opaque:shadow', bindGroupLayouts: [emptyLayout, g1Layout, emptyLayout, auxLayout]});

  const mainTargets = OPAQUE_FORMATS.map((format) => ({format}));
  const mainDepth = {format: DEPTH.format, depthWriteEnabled: true, depthCompare: DEPTH.compare};
  const shadeDepth = {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'equal'};
  const shadowFormat = targets.shadowCascades?.format ?? DEPTH.format;
  const shadowDepth = {format: shadowFormat, depthWriteEnabled: true, depthCompare: DEPTH.compare, depthBias: 0, depthBiasSlopeScale: -1.0};

  const mainPipe = (label, vs, bufferLayout, fs = 'opaqueFs', depthStencil = mainDepth) => device.createRenderPipeline({
    label: `vt:opaque:${label}`, layout: mainLayout,
    vertex: {module, entryPoint: vs, buffers: [bufferLayout]},
    fragment: {module, entryPoint: fs, targets: mainTargets},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil,
  });
  const zPrePipe = (label, vs, bufferLayout) => device.createRenderPipeline({
    label: `vt:opaque:${label}`, layout: mainLayout,
    vertex: {module, entryPoint: vs, buffers: [bufferLayout]},
    fragment: {module, entryPoint: 'opaqueDepthFs', targets: []},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: mainDepth,
  });
  const reflectPipe = (label, vs, bufferLayout) => device.createRenderPipeline({
    label: `vt:opaque:${label}`, layout: reflectLayout,
    vertex: {module, entryPoint: vs, buffers: [bufferLayout]},
    fragment: {module, entryPoint: 'opaqueReflectFs', targets: [{format: 'rgba16float'}]},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: mainDepth,
  });
  const shadowPipe = (label, vs, bufferLayout) => device.createRenderPipeline({
    label: `vt:opaque:${label}`, layout: shadowLayout,
    vertex: {module, entryPoint: vs, buffers: [bufferLayout]},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: shadowDepth,
  });

  const pipes = {
    vt36: mainPipe('vt36', 'opaqueVt36Vs', VT36_LAYOUT, 'opaqueFs', mainDepth),
    vm16: mainPipe('vm16', 'opaqueVm16Vs', VM16_LAYOUT, 'opaqueFs', mainDepth),
    roof: mainPipe('roof', 'opaqueRoofVs', VT36_LAYOUT, 'opaqueFs', mainDepth),
    zVt36: zPrePipe('z-vt36', 'opaqueVt36Vs', VT36_LAYOUT),
    zVm16: zPrePipe('z-vm16', 'opaqueVm16Vs', VM16_LAYOUT),
    zRoof: zPrePipe('z-roof', 'opaqueRoofVs', VT36_LAYOUT),
    shadeVt36: mainPipe('shade-vt36', 'opaqueVt36Vs', VT36_LAYOUT, 'opaqueShadeFs', shadeDepth),
    shadeVm16: mainPipe('shade-vm16', 'opaqueVm16Vs', VM16_LAYOUT, 'opaqueShadeFs', shadeDepth),
    shadeRoof: mainPipe('shade-roof', 'opaqueRoofVs', VT36_LAYOUT, 'opaqueShadeFs', shadeDepth),
    reflectVt36: reflectPipe('reflect-vt36', 'opaqueReflectVt36Vs', VT36_LAYOUT),
    reflectVm16: reflectPipe('reflect-vm16', 'opaqueReflectVm16Vs', VM16_LAYOUT),
    shadowVt36: shadowPipe('shadow-vt36', 'opaqueShadowVt36Vs', VT36_LAYOUT),
    shadowVm16: shadowPipe('shadow-vm16', 'opaqueShadowVm16Vs', VM16_LAYOUT),
    shadowRoof: shadowPipe('shadow-roof', 'opaqueShadowRoofVs', VT36_LAYOUT),
  };

  // Fixed resources (P3-04 material table syncs with textures.version).
  const materialTable = createMaterialTable({device, textures: pools?.textures ?? null});
  track('materials/table', MATERIAL_TABLE_BYTES);

  const auxBuf = device.createBuffer({label: 'vt:opaque:aux', size: AUX_STRIDE * AUX_SLOTS, usage: BUF.UNIFORM | BUF.COPY_DST});
  track('drawlists/opaque-aux', AUX_STRIDE * AUX_SLOTS);
  const auxData = new Float32Array(AUX_BYTES / 4);

  const repeatSampler = device.createSampler({label: 'vt:opaque:repeat', magFilter: 'linear', minFilter: 'linear',
    mipmapFilter: 'linear', addressModeU: 'repeat', addressModeV: 'repeat', maxAnisotropy: 8});
  const clampSampler = device.createSampler({label: 'vt:opaque:clamp', magFilter: 'linear', minFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge'});

  const emptyGroup = device.createBindGroup({label: 'vt:opaque:empty', layout: emptyLayout, entries: []});
  const auxGroups = Array.from({length: AUX_SLOTS}, (_, i) => device.createBindGroup({
    label: `vt:opaque:aux:${i}`, layout: auxLayout,
    entries: [{binding: 0, resource: {buffer: auxBuf, offset: i * AUX_STRIDE, size: AUX_BYTES}}],
  }));

  // Lightweight fallback textures/buffers for optional passes (sky, shadows, clusters, ao, ground, renderAssets).
  const fbTex = (label, size, format, dimension = '2d', extraUsage = 0) =>
    device.createTexture({label: `vt:opaque:fb:${label}`, size, format, dimension, usage: U.TEXTURE_BINDING | U.COPY_DST | extraUsage});
  const fb = {
    trans: fbTex('trans', [1, 1], 'rgba16float'),
    sky: fbTex('sky', [1, 1], 'rgba16float'),
    aerial: fbTex('aerial', [1, 1, 1], 'rgba16float', '3d'),
    shadowDepth: fbTex('shadow', [1, 1, 1], 'depth32float', '2d', U.RENDER_ATTACHMENT),
    shadowSampler: device.createSampler({label: 'vt:opaque:fb:shadow', compare: 'greater-equal'}),
    cascades: device.createBuffer({label: 'vt:opaque:fb:cascades', size: CASCADES_BYTES, usage: BUF.UNIFORM | BUF.COPY_DST}),
    ao: fbTex('ao', [1, 1], 'r8unorm'),
    skyVis: fbTex('skyvis', [1, 1], 'rgba8unorm'),
    surf2d: fbTex('surf', [1, 1, 1], 'rgba8unorm'),
    ortho: fbTex('ortho', [1, 1, 1], 'rgba8unorm-srgb'),
    nearGround: fbTex('near', [1, 1, 1], 'rgba8uint'),
    storage: device.createBuffer({label: 'vt:opaque:fb:storage', size: 64, usage: BUF.STORAGE | BUF.COPY_DST}),
  };
  device.queue.writeTexture?.({texture: fb.ao}, new Uint8Array([255]), {bytesPerRow: 1}, [1, 1]);
  device.queue.writeTexture?.({texture: fb.skyVis}, new Uint8Array([255, 255, 255, 255]), {bytesPerRow: 4}, [1, 1]);
  const fbViews = {
    trans: fb.trans.createView(),
    sky: fb.sky.createView(),
    aerial: fb.aerial.createView({dimension: '3d'}),
    shadowDepth: fb.shadowDepth.createView({dimension: '2d-array'}),
    ao: fb.ao.createView(),
    skyVis: fb.skyVis.createView(),
    surf2d: fb.surf2d.createView({dimension: '2d-array'}),
    ortho: fb.ortho.createView({dimension: '2d-array'}),
    nearGround: fb.nearGround.createView({dimension: '2d-array'}),
  };

  // Direct-draw visibleIds buffer (also used by encodeShadow and encodeReflection for per-view CPU-culled draws).
  let directBuf = null, directCap = 0, directBytes = 0;
  let directPairs = new Uint32Array(0), directOffsets = new Uint32Array(0), directGen = -1;
  let lastDirectShadow = new Uint32Array(0), lastDirectWords = 0;
  function ensureDirectVisible(pairCount) {
    const needWords = Math.max(2, pairCount * 2);
    if (needWords <= directCap) return false;
    if (directBuf) { directBuf.destroy?.(); untrack('drawlists/opaque-visible', directBytes); }
    directCap = Math.max(16384, 2 ** Math.ceil(Math.log2(needWords)));
    directBytes = directCap * 4;
    directBuf = device.createBuffer({label: 'vt:opaque:direct-visible', size: directBytes, usage: BUF.STORAGE | BUF.COPY_DST});
    track('drawlists/opaque-visible', directBytes);
    directPairs = new Uint32Array(directCap);
    lastDirectWords = 0;
    g1Direct = null;
    g1DirectKey = null;
    return true;
  }

  // Per-leaf origins buffer and active-building elevation-guard table for resident Pastatai_3D roofs.
  let roofOriginsBuf = null, roofOriginsCap = 0, roofOriginsBytes = 0, roofOriginsData = new Float32Array(0);
  function ensureRoofOrigins(leafCount) {
    if (leafCount <= roofOriginsCap) return;
    if (roofOriginsBuf) { roofOriginsBuf.destroy?.(); untrack('drawlists/opaque-roof-origins', roofOriginsBytes); }
    roofOriginsCap = Math.max(16, 2 ** Math.ceil(Math.log2(leafCount)));
    roofOriginsBytes = roofOriginsCap * 32; // 2 * vec4f per leaf
    roofOriginsBuf = device.createBuffer({label: 'vt:opaque:roof-origins', size: roofOriginsBytes, usage: BUF.STORAGE | BUF.COPY_DST});
    track('drawlists/opaque-roof-origins', roofOriginsBytes);
    roofOriginsData = new Float32Array(roofOriginsCap * 8);
  }

  let roofActiveBuf = null, roofActiveBytes = 0;
  function uploadRoofActiveTable(table) {
    const need = Math.max(32, table.byteLength);
    if (!roofActiveBuf || need > roofActiveBytes) {
      if (roofActiveBuf) { roofActiveBuf.destroy?.(); untrack('drawlists/opaque-roof-active', roofActiveBytes); }
      roofActiveBytes = Math.max(64, 2 ** Math.ceil(Math.log2(need)));
      roofActiveBuf = device.createBuffer({label: 'vt:opaque:roof-active', size: roofActiveBytes, usage: BUF.STORAGE | BUF.COPY_DST});
      track('drawlists/opaque-roof-active', roofActiveBytes);
      g1Roof = null;
      g1RoofKey = null;
    }
    device.queue.writeBuffer(roofActiveBuf, 0, table);
  }

  // Bind group and GPURenderBundle caches with version/identity keys.
  const sameKey = (a, b) => a && b && a.length === b.length && a.every((v, i) => v === b[i]);
  let g0 = null, g0Key = null, g0Rev = 0;
  let g1Cull = null, g1CullKey = null, g1CullRev = 0;
  let g1Direct = null, g1DirectKey = null;
  let g1Roof = null, g1RoofKey = null, g1RoofRev = 0;
  let g2 = null, g2Key = null, g2Rev = 0;
  let roofBundle = null, roofBundleKey = '', roofBundleCalls = 0, roofBundleTris = 0;
  let zRoofBundle = null, zRoofBundleKey = '';

  // Frame 0 (and the first frame after resize) has no valid half-res AO yet (ao pass runs after opaque).
  let aoReadyGen = -1;
  let lastFrame = null;
  let lastDraws = null;
  let residentRoofs = [];
  let lastRoofsVer = -1, lastActiveBldgVer = -1, lastRoofActiveFrame = -100, roofListRev = 0;

  function bindGroup0(frame) {
    materialTable.sync();
    const tex = pools?.textures;
    const arrays = tex?.arrays;
    const sky = pools?.sky;
    const ground = pools?.ground?.pages;
    const s2a = arrays?.surf2kAlbedo?.view ?? fbViews.surf2d;
    const s2n = arrays?.surf2kNra?.view ?? fbViews.surf2d;
    const s1a = arrays?.surf1kAlbedo?.view ?? fbViews.surf2d;
    const s1n = arrays?.surf1kNra?.view ?? fbViews.surf2d;
    const clamp = sky?.sampler ?? clampSampler;
    const trans = sky?.transmittance ?? fbViews.trans;
    const skyView = sky?.skyView ?? fbViews.sky;
    const aerial = sky?.aerial ?? fbViews.aerial;
    const ortho = ground?.orthoPages?.view ?? fbViews.ortho;
    const nearG = ground?.nearGroundPages?.view ?? fbViews.nearGround;
    const texVer = tex?.version ?? 0;
    const key = [frame.uniforms, texVer, s2a, s2n, s1a, s1n, clamp, trans, skyView, aerial, ortho, nearG];
    if (g0 && sameKey(key, g0Key)) return g0;
    g0Key = key;
    g0Rev++;
    g0 = device.createBindGroup({
      label: 'vt:opaque:g0', layout: g0Layout,
      entries: [
        {binding: 0, resource: {buffer: frame.uniforms}},
        {binding: 1, resource: s2a},
        {binding: 2, resource: s2n},
        {binding: 3, resource: s1a},
        {binding: 4, resource: s1n},
        {binding: 5, resource: {buffer: materialTable.buffer}},
        {binding: 6, resource: repeatSampler},
        {binding: 7, resource: clamp},
        {binding: 8, resource: trans},
        {binding: 9, resource: skyView},
        {binding: 10, resource: aerial},
        {binding: 11, resource: ortho},
        {binding: 12, resource: nearG},
      ],
    });
    return g0;
  }

  function makeGroup1(label, records, instances, visibleIds, origins, ownerBits, hiddenBuf) {
    return device.createBindGroup({
      label, layout: g1Layout,
      entries: [
        {binding: 0, resource: {buffer: records}},
        {binding: 1, resource: {buffer: instances}},
        {binding: 2, resource: {buffer: visibleIds}},
        {binding: 3, resource: {buffer: origins}},
        {binding: 4, resource: {buffer: ownerBits}},
        {binding: 5, resource: {buffer: hiddenBuf}},
      ],
    });
  }

  function bindGroup1Cull(db, vis) {
    const hiddenBuf = pools?.renderAssets?.hiddenFeatures?.buffer ?? fb.storage;
    const ownerBuf = db.ownerBits ?? fb.storage;
    const key = [db.records, db.instances, vis.visibleIds, db.origins, ownerBuf, hiddenBuf];
    if (g1Cull && sameKey(key, g1CullKey)) return g1Cull;
    g1CullKey = key;
    g1CullRev++;
    g1Cull = makeGroup1('vt:opaque:g1:cull', db.records, db.instances, vis.visibleIds, db.origins, ownerBuf, hiddenBuf);
    return g1Cull;
  }

  function bindGroup1Direct(db) {
    const hiddenBuf = pools?.renderAssets?.hiddenFeatures?.buffer ?? fb.storage;
    const ownerBuf = db.ownerBits ?? fb.storage;
    const visBuf = directBuf ?? fb.storage;
    const key = [db.records, db.instances, visBuf, db.origins, ownerBuf, hiddenBuf];
    if (g1Direct && sameKey(key, g1DirectKey)) return g1Direct;
    g1DirectKey = key;
    g1Direct = makeGroup1('vt:opaque:g1:direct', db.records, db.instances, visBuf, db.origins, ownerBuf, hiddenBuf);
    return g1Direct;
  }

  function bindGroup1Roof(db) {
    const hiddenBuf = pools?.renderAssets?.hiddenFeatures?.buffer ?? fb.storage;
    const ownerBuf = db?.ownerBits ?? fb.storage;
    const originsBuf = roofOriginsBuf ?? fb.storage;
    const activeBuf = roofActiveBuf ?? fb.storage;
    const key = [activeBuf, originsBuf, ownerBuf, hiddenBuf];
    if (g1Roof && sameKey(key, g1RoofKey)) return g1Roof;
    g1RoofKey = key;
    g1RoofRev++;
    g1Roof = makeGroup1('vt:opaque:g1:roof', fb.storage, fb.storage, activeBuf, originsBuf, ownerBuf, hiddenBuf);
    return g1Roof;
  }

  function bindGroup2(frame) {
    const sh = frame.shadows;
    const shView = sh?.view ?? fbViews.shadowDepth;
    const shSamp = sh?.sampler ?? fb.shadowSampler;
    const shUni = sh?.uniforms ?? fb.cascades;
    const cb = pools?.lights?.clusterBuffers;
    const lBuf = cb?.lights ?? fb.storage;
    const cBuf = cb?.cells ?? fb.storage;
    const iBuf = cb?.indices ?? fb.storage;
    const aoView = aoReadyGen === targets.generation ? (targets.get('ao')?.view ?? fbViews.ao) : fbViews.ao;
    const skyVis = pools?.renderAssets?.skyVisibility?.view ?? fbViews.skyVis;
    const key = [shView, shSamp, shUni, lBuf, cBuf, iBuf, aoView, skyVis];
    if (g2 && sameKey(key, g2Key)) return g2;
    g2Key = key;
    g2Rev++;
    g2 = device.createBindGroup({
      label: 'vt:opaque:g2', layout: g2Layout,
      entries: [
        {binding: 0, resource: shView},
        {binding: 1, resource: shSamp},
        {binding: 2, resource: {buffer: shUni}},
        {binding: 3, resource: {buffer: lBuf}},
        {binding: 4, resource: {buffer: cBuf}},
        {binding: 5, resource: {buffer: iBuf}},
        {binding: 6, resource: aoView},
        {binding: 7, resource: skyVis},
      ],
    });
    return g2;
  }

  function binCount(db, bin) {
    return db?.binStart ? (db.binStart[bin + 1] - db.binStart[bin]) : 0;
  }

  function singleBankFor(format, db = null, bin = -1) {
    const banks = pools?.geometry?.banks;
    if (!banks) return null;
    if (banks[format]?.length === 1 && banks.index?.length === 1) {
      return {vBank: banks[format][0], iBank: banks.index[0]};
    }
    // Multi-bank fallback: if every record in this bin actually shares one (vertexBuffer, indexBuffer), still use indirect!
    if (db?.draws && db.binStart && bin >= 0) {
      const start = db.binStart[bin], end = db.binStart[bin + 1];
      let vBuf = null, iBuf = null, vId = 0, iId = 0;
      for (let i = start; i < end; i++) {
        const e = db.draws[i]?.entry;
        if (!e?.vertexBuffer || !e?.indexBuffer) continue;
        if (!vBuf) { vBuf = e.vertexBuffer; iBuf = e.indexBuffer; vId = e.vertexBank ?? 0; iId = e.indexBank ?? 0; }
        else if (e.vertexBuffer !== vBuf || e.indexBuffer !== iBuf) return null;
      }
      if (vBuf && iBuf) return {vBank: {id: vId, buffer: vBuf}, iBank: {id: iId, buffer: iBuf}};
    }
    return null;
  }

  function canUseIndirect(db, vis) {
    if (!vis || !vis.firstInstance || vis.recordCount !== db.recordCount) return false;
    const hasVt = binCount(db, BIN.VT36_OPAQUE) > 0;
    const hasVm = binCount(db, BIN.VM16_MASSING) > 0;
    if (hasVt && !singleBankFor('VT36', db, BIN.VT36_OPAQUE)) return false;
    if (hasVm && !singleBankFor('VM16', db, BIN.VM16_MASSING)) return false;
    return true;
  }

  function syncDirectPairs(db) {
    if (!db || !(db.recordCount > 0) || !db.recordsCpu || db.generation === directGen) return;
    const res = packDirectPairs(db.recordCount, db.recordsCpu, directPairs, db.binStart);
    const grown = ensureDirectVisible(res.pairCount);
    if (res.pairs !== directPairs) directPairs.set(res.pairs.subarray(0, res.pairCount * 2));
    directOffsets = res.offsets;
    const words = res.pairCount * 2;
    if (words > 0) {
      if (grown || lastDirectWords === 0) {
        if (lastDirectShadow.length < words) lastDirectShadow = new Uint32Array(Math.max(words, 1024));
        lastDirectShadow.set(directPairs.subarray(0, words));
        lastDirectWords = words;
        device.queue.writeBuffer(directBuf, 0, directPairs, 0, words);
      } else {
        if (lastDirectShadow.length < words) {
          const grownS = new Uint32Array(Math.max(words, lastDirectShadow.length * 2));
          grownS.set(lastDirectShadow.subarray(0, lastDirectWords));
          lastDirectShadow = grownS;
        }
        const common = Math.min(words, lastDirectWords);
        let firstW = words, lastW = -1;
        for (let i = 0; i < common; i++) {
          if (directPairs[i] !== lastDirectShadow[i]) {
            if (firstW === words) firstW = i;
            lastW = i;
          }
        }
        if (words > lastDirectWords) {
          if (firstW === words) firstW = lastDirectWords;
          lastW = words - 1;
        }
        lastDirectWords = words;
        if (firstW <= lastW) {
          for (let i = firstW; i <= lastW; i++) lastDirectShadow[i] = directPairs[i];
          device.queue.writeBuffer(directBuf, firstW * 4, directPairs, firstW, lastW - firstW + 1);
        }
      }
    }
    directGen = db.generation;
  }

  function drawIndirectBin(rp, region, bin, vis, db, grp0, grp1, grp2, keyTag, mode = 'late') {
    const slots = binSlots(region, bin, vis.recordCount, vis.binStart);
    if (!slots.count) return 0;
    const fmt = bin === BIN.VM16_MASSING ? 'VM16' : 'VT36';
    const bank = singleBankFor(fmt, db, bin);
    if (!bank) return 0;
    const isVm = bin === BIN.VM16_MASSING;
    const pipe = mode === 'zpre'
      ? (isVm ? pipes.zVm16 : pipes.zVt36)
      : mode === 'shade'
        ? (isVm ? pipes.shadeVm16 : pipes.shadeVt36)
        : (isVm ? pipes.vm16 : pipes.vt36);
    const colorFormats = mode === 'zpre' ? [] : OPAQUE_FORMATS;
    if (typeof device.createRenderBundleEncoder === 'function' && typeof vis.bundle === 'function') {
      const b = vis.bundle({
        region, bin, key: `${mode}:${keyTag}:${bank.vBank.id}:${bank.iBank.id}`,
        descriptor: {colorFormats, depthStencilFormat: DEPTH.format},
        setup(enc) {
          enc.setPipeline(pipe);
          enc.setBindGroup(0, grp0);
          enc.setBindGroup(1, grp1);
          enc.setBindGroup(2, grp2);
          enc.setVertexBuffer(0, bank.vBank.buffer);
          enc.setIndexBuffer(bank.iBank.buffer, INDEX_FORMAT);
        },
      });
      rp.executeBundles([b]);
    } else {
      rp.setPipeline(pipe);
      rp.setBindGroup(0, grp0);
      rp.setBindGroup(1, grp1);
      rp.setBindGroup(2, grp2);
      rp.setVertexBuffer(0, bank.vBank.buffer);
      rp.setIndexBuffer(bank.iBank.buffer, INDEX_FORMAT);
      for (let s = 0; s < slots.count; s++) {
        rp.drawIndexedIndirect(vis.indirect, (slots.first + s) * INDIRECT_ARGS_BYTES);
      }
    }
    return slots.count;
  }

  // Direct draw fallback (multi-bank, no indirect-first-instance, or cull off).
  function drawDirectBins(rp, db, grp0, grp1, grp2, stats, mode = 'late') {
    const draws = db.draws;
    if (!draws?.length) return;
    const dv = new DataView(db.recordsCpu);
    for (const bin of [BIN.VT36_OPAQUE, BIN.VM16_MASSING]) {
      const start = db.binStart[bin], end = db.binStart[bin + 1];
      if (end <= start) continue;
      const isVm = bin === BIN.VM16_MASSING;
      const pipe = mode === 'zpre'
        ? (isVm ? pipes.zVm16 : pipes.zVt36)
        : mode === 'shade'
          ? (isVm ? pipes.shadeVm16 : pipes.shadeVt36)
          : (isVm ? pipes.vm16 : pipes.vt36);
      rp.setPipeline(pipe);
      rp.setBindGroup(0, grp0);
      rp.setBindGroup(1, grp1);
      rp.setBindGroup(2, grp2);
      let lastV = null, lastI = null;
      for (let i = start; i < end; i++) {
        const entry = draws[i]?.entry;
        if (!entry?.vertexBuffer || !entry?.indexBuffer) continue;
        if (entry.vertexBuffer !== lastV) { rp.setVertexBuffer(0, entry.vertexBuffer); lastV = entry.vertexBuffer; }
        if (entry.indexBuffer !== lastI) { rp.setIndexBuffer(entry.indexBuffer, INDEX_FORMAT); lastI = entry.indexBuffer; }
        const firstIndex = dv.getUint32(i * 64 + 20, true);
        const indexCount = dv.getUint32(i * 64 + 24, true);
        const baseVertex = dv.getInt32(i * 64 + 28, true);
        const instCount = dv.getUint32(i * 64 + 36, true);
        if (!indexCount || !instCount) continue;
        rp.drawIndexed(indexCount, instCount, firstIndex, baseVertex, directOffsets[i]);
        if (stats) { stats.calls++; stats.triangles += Math.floor(indexCount / 3) * instCount; }
      }
    }
  }

  const roofPlanesBuf = new Float32Array(24);
  const roofVisIdx = [];
  const roofRelTmp = [0, 0, 0];

  function drawResidentRoofs(rp, db, grp0, grp2, stats, camera = null, mode = 'shade') {
    if (!residentRoofs.length) return;
    // Frustum-cull resident Pastatai_3D roof leaves (skip 60-75% behind-camera roof geometry on GPU).
    roofVisIdx.length = 0;
    const useCull = Boolean(camera?.viewProjNoJitter && camera?.position);
    let visKey = 'all';
    if (useCull) {
      frustumPlanes(camera.viewProjNoJitter, roofPlanesBuf);
      const pos = camera.position;
      const px = pos[0], py = pos[1], pz = pos[2];
      visKey = '';
      for (let i = 0; i < residentRoofs.length; i++) {
        const leaf = residentRoofs[i];
        if (!leaf.indexCount || !leaf.vertexBuffer || !leaf.indexBuffer) continue;
        roofRelTmp[0] = leaf.origin[0] - px;
        roofRelTmp[1] = leaf.origin[1] - py;
        roofRelTmp[2] = leaf.origin[2] - pz;
        if (!sphereInFrustum(roofPlanesBuf, roofRelTmp, (leaf.radius || 360) + 32)) continue;
        roofVisIdx.push(i);
        visKey += (visKey ? ',' : '') + i;
      }
      if (!roofVisIdx.length) return;
    } else {
      for (let i = 0; i < residentRoofs.length; i++) {
        const leaf = residentRoofs[i];
        if (leaf.indexCount && leaf.vertexBuffer && leaf.indexBuffer) roofVisIdx.push(i);
      }
      if (!roofVisIdx.length) return;
    }

    const grp1 = bindGroup1Roof(db);
    const isZ = mode === 'zpre';
    const pipe = isZ ? pipes.zRoof : pipes.shadeRoof;
    const colorFormats = isZ ? [] : OPAQUE_FORMATS;
    if (typeof device.createRenderBundleEncoder === 'function' && typeof rp.executeBundles === 'function') {
      const bKey = `${mode}:${roofListRev}:${visKey}:${g0Rev}:${g1RoofRev}:${g2Rev}`;
      const cached = isZ ? (zRoofBundleKey === bKey ? zRoofBundle : null) : (roofBundleKey === bKey ? roofBundle : null);
      let b = cached;
      if (!b) {
        const enc = device.createRenderBundleEncoder({
          label: isZ ? 'vt:opaque:z-roof-bundle' : 'vt:opaque:roof-bundle',
          colorFormats,
          depthStencilFormat: DEPTH.format,
        });
        if (typeof enc.drawIndexed === 'function') {
          enc.setPipeline(pipe);
          enc.setBindGroup(0, grp0);
          enc.setBindGroup(1, grp1);
          enc.setBindGroup(2, grp2);
          let calls = 0, tris = 0;
          for (let k = 0; k < roofVisIdx.length; k++) {
            const i = roofVisIdx[k];
            const leaf = residentRoofs[i];
            enc.setVertexBuffer(0, leaf.vertexBuffer);
            enc.setIndexBuffer(leaf.indexBuffer, INDEX_FORMAT);
            enc.drawIndexed(leaf.indexCount, 1, 0, 0, i);
            calls++;
            tris += Math.floor(leaf.indexCount / 3);
          }
          b = enc.finish({label: isZ ? 'vt:opaque:z-roof-bundle' : 'vt:opaque:roof-bundle'});
          if (isZ) {
            zRoofBundle = b;
            zRoofBundleKey = bKey;
          } else {
            roofBundle = b;
            roofBundleKey = bKey;
            roofBundleCalls = calls;
            roofBundleTris = tris;
          }
        }
      }
      if (b) {
        rp.executeBundles([b]);
        if (stats && !isZ) { stats.calls += roofBundleCalls; stats.triangles += roofBundleTris; }
        return;
      }
    }
    rp.setPipeline(pipe);
    rp.setBindGroup(0, grp0);
    rp.setBindGroup(1, grp1);
    rp.setBindGroup(2, grp2);
    for (let k = 0; k < roofVisIdx.length; k++) {
      const i = roofVisIdx[k];
      const leaf = residentRoofs[i];
      rp.setVertexBuffer(0, leaf.vertexBuffer);
      rp.setIndexBuffer(leaf.indexBuffer, INDEX_FORMAT);
      rp.drawIndexed(leaf.indexCount, 1, 0, 0, i);
      if (stats && !isZ) { stats.calls++; stats.triangles += Math.floor(leaf.indexCount / 3); }
    }
  }

  // Flat ground, road, sidewalk, plaza, grass, mud, ballast and water slots never cast sun shadows onto buildings.
  const NON_SHADOW_SLOTS = new Set([32, 33, 34, 35, 36, 37, 38, 39, 41, 42, 48]);

  // Shared per-view frustum-culled draw helper for shadows and river reflections (zero per-draw allocations).
  const cullPosTmp = [0, 0, 0];
  let cachedRecBuf = null, cachedRecF32 = null, cachedRecU32 = null, cachedRecI32 = null;
  function drawCulledView(rp, db, planes, {vtPipe, vmPipe, g0Group, g2Group, g3Group, skipGround = false, skipFlatGround = false, skipCanopy = false, minWorldY = -Infinity, camY = 0, minRadius = 0, maxDistSq = Infinity}) {
    const draws = db.draws;
    if (!draws?.length || !db.recordsCpu || !db.originsCpu) return;
    if (cachedRecBuf !== db.recordsCpu) {
      cachedRecBuf = db.recordsCpu;
      cachedRecF32 = new Float32Array(cachedRecBuf);
      cachedRecU32 = new Uint32Array(cachedRecBuf);
      cachedRecI32 = new Int32Array(cachedRecBuf);
    }
    const f32 = cachedRecF32, u32 = cachedRecU32, i32 = cachedRecI32;
    const orig = db.originsCpu; // Float32Array [2*i] = current camera-relative xyz (8 floats per origin)
    const g1 = bindGroup1Direct(db);
    const minYRel = minWorldY - camY;
    for (const bin of [BIN.VT36_OPAQUE, BIN.VM16_MASSING]) {
      const start = db.binStart[bin], end = db.binStart[bin + 1];
      if (end <= start) continue;
      let bound = false, lastV = null, lastI = null;
      for (let i = start; i < end; i++) {
        const slot = draws[i]?.slot;
        if (skipFlatGround && NON_SHADOW_SLOTS.has(slot)) continue;
        if (skipCanopy && slot === 52) continue;
        if (skipGround && slot === GROUND_SLOT) continue;
        const entry = draws[i]?.entry;
        if (!entry?.vertexBuffer || !entry?.indexBuffer) continue;
        const w = i * 16;
        const r = f32[w + 3];
        if (r < minRadius) continue;
        const oi = u32[w + 4] * 8;
        const cx = orig[oi] + f32[w];
        const cy = orig[oi + 1] + f32[w + 1];
        const cz = orig[oi + 2] + f32[w + 2];
        if (cy + r < minYRel) continue;
        if (maxDistSq < Infinity) {
          const d2 = cx * cx + cy * cy + cz * cz;
          if (d2 > maxDistSq && Math.sqrt(d2) - r > Math.sqrt(maxDistSq)) continue;
        }
        cullPosTmp[0] = cx; cullPosTmp[1] = cy; cullPosTmp[2] = cz;
        if (!sphereInFrustum(planes, cullPosTmp, r)) continue;
        const firstIndex = u32[w + 5];
        const indexCount = u32[w + 6];
        const baseVertex = i32[w + 7];
        const instCount = u32[w + 9];
        if (!indexCount || !instCount) continue;
        if (!bound) {
          rp.setPipeline(bin === BIN.VM16_MASSING ? vmPipe : vtPipe);
          if (g0Group) rp.setBindGroup(0, g0Group);
          rp.setBindGroup(1, g1);
          if (g2Group) rp.setBindGroup(2, g2Group);
          rp.setBindGroup(3, g3Group);
          bound = true;
        }
        if (entry.vertexBuffer !== lastV) { rp.setVertexBuffer(0, entry.vertexBuffer); lastV = entry.vertexBuffer; }
        if (entry.indexBuffer !== lastI) { rp.setIndexBuffer(entry.indexBuffer, INDEX_FORMAT); lastI = entry.indexBuffer; }
        rp.drawIndexed(indexCount, instCount, firstIndex, baseVertex, directOffsets[i]);
      }
    }
  }

  let frameUseIndirect = false;
  let frameBundleKey = '';
  const planesBuf = new Float32Array(24);

  return {
    name: 'opaque',
    budgetMs: {laptop: 3.25, rtx5090: 1.25},

    resize() {
      aoReadyGen = -1;
      g2 = null;
      g2Key = null;
    },

    prepare(frame) {
      lastFrame = frame;
      const db = frame.scene?.drawBuffers ?? scene.drawBuffers ?? null;
      lastDraws = db;

      // Refresh resident Pastatai_3D roof leaves + active-building elevation table ONLY when roofs or buildings change,
      // coalesced during live frames so 64 KiB roof-active uploads never stack onto busy streaming frames!
      const roofsApi = pools?.renderAssets?.roofs ?? null;
      const rVer = roofsApi?.version ?? -1;
      const activeBldgs = frame.scene?.activeBuildings ?? scene.activeBuildings ?? null;
      const abVer = activeBldgs?.version ?? -1;
      const fi = frame.index ?? 0;
      const roofChanged = roofsApi && (rVer !== lastRoofsVer || abVer !== lastActiveBldgVer || (rVer === -1 && residentRoofs.length === 0));
      const deferRoof = !frame.warmup && residentRoofs.length > 0 && fi > 10 && rVer === lastRoofsVer && (frame.skipAuxUploads || (fi - lastRoofActiveFrame) < 12);
      if (roofChanged && !deferRoof) {
        lastRoofsVer = rVer;
        lastActiveBldgVer = abVer;
        lastRoofActiveFrame = fi;
        const rawRoofs = roofsApi.getResidentLeaves?.() ?? [];
        if (activeBldgs && rawRoofs.length) {
          const packed = packRoofActiveTable(activeBldgs, rawRoofs);
          residentRoofs = packed.activeLeaves;
          uploadRoofActiveTable(packed.table);
        } else {
          residentRoofs = rawRoofs;
        }
        roofListRev++;
        roofBundle = null;
        zRoofBundle = null;
      } else if (!roofsApi) {
        if (residentRoofs.length) { residentRoofs = []; roofListRev++; roofBundle = null; zRoofBundle = null; }
      }

      if (residentRoofs.length && frame.camera) {
        ensureRoofOrigins(residentRoofs.length);
        const pos = frame.camera.position;
        const prev = frame.camera.prevPosition ?? pos;
        const px = pos[0], py = pos[1], pz = pos[2];
        const ppx = prev[0], ppy = prev[1], ppz = prev[2];
        for (let i = 0; i < residentRoofs.length; i++) {
          const o = residentRoofs[i].origin;
          const b = i * 8;
          roofOriginsData[b] = o[0] - px;
          roofOriginsData[b + 1] = o[1] - py;
          roofOriginsData[b + 2] = o[2] - pz;
          roofOriginsData[b + 3] = 0;
          roofOriginsData[b + 4] = o[0] - ppx;
          roofOriginsData[b + 5] = o[1] - ppy;
          roofOriginsData[b + 6] = o[2] - ppz;
          roofOriginsData[b + 7] = 0;
        }
        device.queue.writeBuffer(roofOriginsBuf, 0, roofOriginsData, 0, residentRoofs.length * 8);
      }
    },

    encode(encoder, frame) {
      const db = lastDraws;
      const hasOpaque = db && (binCount(db, BIN.VT36_OPAQUE) > 0 || binCount(db, BIN.VM16_MASSING) > 0);
      if (!hasOpaque && !residentRoofs.length) return;
      if (!frame.uniforms) return;

      const grp0 = bindGroup0(frame);
      const grp2 = bindGroup2(frame);
      const vis = frame.scene?.visibility ?? scene.visibility ?? null;
      frameUseIndirect = Boolean(hasOpaque && canUseIndirect(db, vis));

      // Pass 1: Depth-only pre-pass (resolves clipMask & classic-roof handoff discards with zero PBR/texture cost).
      const grp1 = hasOpaque ? (frameUseIndirect ? bindGroup1Cull(db, vis) : (syncDirectPairs(db), bindGroup1Direct(db))) : null;
      if (hasOpaque && frameUseIndirect) frameBundleKey = `${g0Rev}:${g1CullRev}:${g2Rev}`;

      const zrp = encoder.beginRenderPass({
        label: 'vt:opaque:zpre',
        colorAttachments: [],
        depthStencilAttachment: frame.attach('depth'),
      });
      if (hasOpaque && frameUseIndirect) {
        drawIndirectBin(zrp, 'early', BIN.VT36_OPAQUE, vis, db, grp0, grp1, grp2, frameBundleKey, 'zpre');
        drawResidentRoofs(zrp, db, grp0, grp2, null, frame.camera, 'zpre');
        drawIndirectBin(zrp, 'early', BIN.VM16_MASSING, vis, db, grp0, grp1, grp2, frameBundleKey, 'zpre');
      } else {
        if (hasOpaque) drawDirectBins(zrp, db, grp0, grp1, grp2, null, 'zpre');
        drawResidentRoofs(zrp, db, grp0, grp2, null, frame.camera, 'zpre');
      }
      zrp.end();

      // Pass 2: Early-Z-clean opaque shade pass (depthCompare='equal', depthWrite=false, zero discard -> 1.00x overdraw!).
      const rp = encoder.beginRenderPass({
        label: 'vt:opaque',
        colorAttachments: [frame.attach('hdr'), frame.attach('motion'), frame.attach('normal')],
        depthStencilAttachment: frame.attach('depth'),
      });
      if (hasOpaque && frameUseIndirect) {
        const c0 = drawIndirectBin(rp, 'early', BIN.VT36_OPAQUE, vis, db, grp0, grp1, grp2, frameBundleKey, 'shade');
        drawResidentRoofs(rp, db, grp0, grp2, frame.stats, frame.camera, 'shade');
        const c1 = drawIndirectBin(rp, 'early', BIN.VM16_MASSING, vis, db, grp0, grp1, grp2, frameBundleKey, 'shade');
        frame.stats.calls += c0 + c1;
      } else {
        if (hasOpaque) drawDirectBins(rp, db, grp0, grp1, grp2, frame.stats, 'shade');
        drawResidentRoofs(rp, db, grp0, grp2, frame.stats, frame.camera, 'shade');
      }
      rp.end();

      // The AO pass runs later in this same frame, so starting next frame targets.get('ao') holds valid GTAO.
      aoReadyGen = targets.generation;
    },

    encodeLate(encoder, frame) {
      if (!frameUseIndirect || frame.historyReset || !(frame.index > 0) || !frame.wrote?.has('depth')) return;
      const db = lastDraws;
      const vis = frame.scene?.visibility ?? scene.visibility ?? null;
      if (!db || !vis || !canUseIndirect(db, vis)) return;

      const grp0 = bindGroup0(frame);
      const grp1 = bindGroup1Cull(db, vis);
      const grp2 = bindGroup2(frame);
      const key = `${g0Rev}:${g1CullRev}:${g2Rev}`;

      const rp = encoder.beginRenderPass({
        label: 'vt:opaque:late',
        colorAttachments: [frame.attach('hdr'), frame.attach('motion'), frame.attach('normal')],
        depthStencilAttachment: frame.attach('depth'),
      });
      drawIndirectBin(rp, 'late', BIN.VT36_OPAQUE, vis, db, grp0, grp1, grp2, key);
      drawIndirectBin(rp, 'late', BIN.VM16_MASSING, vis, db, grp0, grp1, grp2, key);
      rp.end();
    },

    /** Per-cascade frustum-culled static shadow caster (called by passes/shadows.js). */
    encodeShadow(rp, cascade, viewProj, info = {}) {
      const db = lastDraws;
      const cam = lastFrame?.camera;
      if (!cam || !viewProj || cascade < 0 || cascade >= 3) return;
      const sun = info.sunDir ?? [0, 1, 0];
      const inset = (info.texel ?? 0) * SHADOW.normalInsetTexels;
      packOpaqueAux(viewProj, [sun[0], sun[1], sun[2], inset], [SHADOW.casterPushMetres, cam.position[0], cam.position[2], cam.position[1]], auxData);
      device.queue.writeBuffer(auxBuf, cascade * AUX_STRIDE, auxData);
      frustumPlanes(viewProj, planesBuf);

      if (db && db.recordCount > 0) {
        syncDirectPairs(db);
        drawCulledView(rp, db, planesBuf, {
          vtPipe: pipes.shadowVt36, vmPipe: pipes.shadowVm16,
          g0Group: emptyGroup, g2Group: emptyGroup, g3Group: auxGroups[cascade],
          skipGround: true, skipFlatGround: true, skipCanopy: cascade >= 2, minRadius: cascade >= 2 ? 20.0 : 0,
        });
      }

      if (residentRoofs.length && cascade < 2) {
        let bound = false;
        for (let i = 0; i < residentRoofs.length; i++) {
          const leaf = residentRoofs[i];
          if (!leaf.indexCount || !leaf.vertexBuffer || !leaf.indexBuffer) continue;
          const rel = [leaf.origin[0] - cam.position[0], leaf.origin[1] - cam.position[1], leaf.origin[2] - cam.position[2]];
          if (!sphereInFrustum(planesBuf, rel, leaf.radius || 360)) continue;
          if (!bound) {
            rp.setPipeline(pipes.shadowRoof);
            rp.setBindGroup(0, emptyGroup);
            rp.setBindGroup(1, bindGroup1Roof(db));
            rp.setBindGroup(2, emptyGroup);
            rp.setBindGroup(3, auxGroups[cascade]);
            bound = true;
          }
          rp.setVertexBuffer(0, leaf.vertexBuffer);
          rp.setIndexBuffer(leaf.indexBuffer, INDEX_FORMAT);
          rp.drawIndexed(leaf.indexCount, 1, 0, 0, i);
        }
      }
    },

    /** River mirror reflection hook (called by passes/water.js). */
    encodeReflection(rp, info) {
      const db = lastDraws;
      const frame = lastFrame;
      const cam = frame?.camera;
      if (!db || !db.recordCount || !cam || !frame?.uniforms || !info?.viewProj) return;
      syncDirectPairs(db);
      packOpaqueAux(info.viewProj, [info.planeY ?? 0, cam.position[1], 0, 0], [cam.position[0], cam.position[2], 0, 0], auxData);
      device.queue.writeBuffer(auxBuf, 3 * AUX_STRIDE, auxData);
      frustumPlanes(info.viewProj, planesBuf);
      drawCulledView(rp, db, planesBuf, {
        vtPipe: pipes.reflectVt36, vmPipe: pipes.reflectVm16,
        g0Group: bindGroup0(frame), g2Group: emptyGroup, g3Group: auxGroups[3],
        skipGround: false, minWorldY: (info.planeY ?? -Infinity) - 2, camY: cam.position[1], minRadius: 10.0, maxDistSq: 1600 * 1600,
      });
    },

    dispose() {
      materialTable.dispose?.();
      untrack('materials/table', MATERIAL_TABLE_BYTES);
      auxBuf.destroy?.();
      untrack('drawlists/opaque-aux', AUX_STRIDE * AUX_SLOTS);
      if (directBuf) { directBuf.destroy?.(); untrack('drawlists/opaque-visible', directBytes); directBuf = null; }
      if (roofOriginsBuf) { roofOriginsBuf.destroy?.(); untrack('drawlists/opaque-roof-origins', roofOriginsBytes); roofOriginsBuf = null; }
      if (roofActiveBuf) { roofActiveBuf.destroy?.(); untrack('drawlists/opaque-roof-active', roofActiveBytes); roofActiveBuf = null; }
      for (const r of Object.values(fb)) r.destroy?.();
      g0 = g1Cull = g1Direct = g1Roof = g2 = roofBundle = zRoofBundle = null;
    },
  };
}
