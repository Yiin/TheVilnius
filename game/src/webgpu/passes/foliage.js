// Pass "foliage" (ARCH1 3.9, 4; bead P4-02): botanical trees for the parks, hills, riverbanks and streets.
// Budget: 1.20 (with crowns) ms on RTX 4080 Laptop, 0.45 (with crowns) ms on RTX 5090.
//
// Draws the BIN_FOLIAGE records of cull.js (instanced Tyaicoon trees: crown meshes, leaf cards and impostor
// quads, DrawRecord.slotFlags bits 24-25) with shaders/foliage.wgsl:
//   encode       the early region into hdr, motion, normal and depth: opaque crown core depth, alpha-tested depth
//                prepass, then shading with depth 'equal' (three cached render bundles, one render pass)
//   encodeLate   the late region (records the rebuilt Hi-Z let through)
//   encodeShadow the shadow region into a sun cascade, without wind: the static cascade cache keeps it and the
//                shadow never shimmers. Not shadowDynamic.
// Wind runs at this frame's and the previous frame's clock in the vertex stage, so TAA gets true leaf motion.
// The pass keeps the previous clock itself and drops it on camera cuts (frame.historyReset).
//
// Season and date come from the URL (?date=YYYY-MM-DD, ?season=summer; Tyaicoon keeps them there) or today:
// spring flush, summer Baltic green, autumn gold and amber as the trees turn, leaf fall, bare winter
// broadleaves with snow on branches and evergreen needles.
//
// Textures: setTextures({leaves, impostors}) on the pass (also pools.foliage) takes 2d-array views: leaves
// layer 0 broadleaf and layer 1 needles, impostors 8 x 8 azimuth x elevation cells per layer. Without them the
// pass binds leaf-cluster and needle-tuft masks it bakes at start (bakeLeafMasks), turned per tree so stands do
// not repeat, and the shader draws procedural crown silhouettes on the impostors.
//
// Inputs: ctx.scene.visibility (cull.js), ctx.scene.drawBuffers {records, origins, instances},
// ctx.pools.geometry.banks (VT36 vertices and uint32 indices). Shortcut: bank 0 only, because DrawRecord has
// no bank id; upgrade when the geometry pool spills past one bank.

import {BIN, VT36_LAYOUT, INDIRECT_ARGS_BYTES, DEPTH} from '../engine/contract.js';
import {skyState} from './sky.js';
import {fogSources} from './fog.js';
import {binSlots} from './cull.js';

const BUF = {COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80};
const TEX = {COPY_DST: 0x2, TEXTURE_BINDING: 0x4};
const STAGE = {VERTEX: 1, FRAGMENT: 2};

export const FOLIAGE_PARAMS_BYTES = 128;
export const LOD_KIND_SHIFT = 24;   // DrawRecord.slotFlags bits 24-25 (foliage.wgsl FOL_KIND_SHIFT)
export const LOD_KIND = Object.freeze({CROWN: 0, CARDS: 1, IMPOSTOR: 2});
export const ATLAS = Object.freeze({IMPOSTOR: 2});   // FoliageParams.clock.w bits
export const LEAF_TILE = 128;      // baked procedural leaf mask, texels per side
export const FLUTTER_FADE_M = 80;   // leaf flutter fades out between half this and this distance
export const MAX_FRAME_STEP_S = 0.25;
const CLOCK_WRAP_S = 3600;          // keeps the f32 clock precise; one pop per hour
const CASCADES_BYTES = 224;         // common.wgsl struct Cascades (fallback when the shadows pass is off)
const SUN_E = 4.0;                  // sky.js SKY_SUN_E
const COLOR_FORMATS = Object.freeze(['rgba16float', 'rg16float', 'rgba8unorm']);
const RAD = Math.PI / 180;

const clamp01 = (x) => Math.min(Math.max(x, 0), 1);
const ramp = (a, b, x) => clamp01((x - a) / (b - a));
const smoothstep = (a, b, x) => { const t = ramp(a, b, x); return t * t * (3 - 2 * t); };

// Day of year (1-365) that stands for a season name.
const SEASON_DAY = Object.freeze({winter: 15, spring: 130, summer: 196, autumn: 283});

/** Day of year from ?date=YYYY-MM-DD or ?season=, else from `date` (a Date). */
export function dayOfYear({search = '', date = new Date()} = {}) {
  const params = new URLSearchParams(search);
  const season = params.get('season');
  if (season && SEASON_DAY[season]) return SEASON_DAY[season];
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(params.get('date') ?? '');
  const d = m ? new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])) : date;
  const start = Date.UTC(d.getUTCFullYear(), 0, 1);
  const day = Math.floor((Date.UTC(d.getUTCFullYear(), d.getUTCMonth(), d.getUTCDate()) - start) / 86400000) + 1;
  return Number.isFinite(day) ? Math.min(day, 365) : SEASON_DAY.summer;
}

/**
 * Vilnius tree phenology for a day of year: budburst mid-April to early May, fresh spring green until June,
 * birches and limes turn from mid-September, leaves fall from mid-October to mid-November, snow December to
 * mid-March. Returns {leafOff, turned, spring, snow, tint, translucency, wind}.
 */
export function seasonLook(day) {
  const leafOff = day < 200 ? 1 - ramp(105, 130, day) : ramp(283, 320, day);
  const turned = ramp(250, 293, day);
  const spring = ramp(100, 121, day) * (1 - ramp(121, 166, day));
  const snow = Math.max(1 - ramp(60, 75, day), ramp(335, 345, day));
  // Late summer drying: a little less saturated in August.
  const dry = ramp(200, 240, day) * (1 - turned);
  const tint = [0.95 + 0.05 * dry, 1.0 - 0.06 * dry, 0.9 - 0.1 * dry];
  return {leafOff, turned, spring, snow, tint, translucency: 0.9 * (1 - 0.5 * leafOff),
    wind: 0.55 + 0.35 * Math.max(turned, snow)};
}

/**
 * Wind clock: this frame's and the previous frame's time, wrapped together so the difference stays exact.
 * prev = null (first frame or camera cut) gives the same time twice, so no motion is invented.
 */
export function windClock(time, prev) {
  const step = prev == null ? 0 : Math.min(Math.max(time - prev, 0), MAX_FRAME_STEP_S);
  const now = ((time % CLOCK_WRAP_S) + CLOCK_WRAP_S) % CLOCK_WRAP_S;
  return [now, now - step];
}

/** Pack FoliageParams (foliage.wgsl, 128 B). */
export function packFoliageParams({sources, sky, look, clock, atlas = 0, windDir = [0.953, 0.303]},
  out = new Float32Array(FOLIAGE_PARAMS_BYTES / 4)) {
  const el = Math.asin(Math.min(Math.max(sources.sun[1], -1), 1)) / RAD;
  out.set([...sources.sun, SUN_E * smoothstep(-1, 1.5, el)], 0);
  out.set([...sources.moon, sky.moonE], 4);
  out.set([windDir[0], windDir[1], look.wind, 0.6], 8);
  out.set([clock[0], clock[1], FLUTTER_FADE_M, atlas], 12);
  out.set([...look.tint, look.leafOff], 16);
  out.set([0, 0, 0, look.turned], 20);
  out.set([look.snow, look.translucency, 0.5, 1.0], 24);
  out.set([sky.altitudeKm, look.spring, 0, 0], 28);
  return out;
}

// Procedural botanical leaf tiles, signed distance (> 0 inside) plus per-leaf luminance for bakeLeafMasks().
// Broadleaf: branching twig with ~22 pointed ovate leaves (birch, linden) in inner, mid and outer sprays.
// Needles: pine/spruce shoots radiating with fine needle pairs. Every feature stays inside radius 0.46 so a
// tile turned about its centre never clips its edges, while the centre (0.5, 0.5) stays solid for inset cores.
function hash1(n) { const x = Math.sin(n * 127.1 + 311.7) * 43758.5453; return x - Math.floor(x); }

function ovateLeafSd(qx, qy, cx, cy, angle, len, wid) {
  const ca = Math.cos(angle), sa = Math.sin(angle);
  const rx = qx - cx, ry = qy - cy;
  const x = rx * ca + ry * sa, y = -rx * sa + ry * ca;
  const u = x / len;
  // Pointed ovate silhouette: wider near the base (u ~ -0.15), tapering to a sharp tip at u = +1.
  const taper = Math.max(0.08, (1 - u * u) * (1 - 0.35 * Math.max(u, 0)));
  const v = y / (wid * taper);
  return (1 - Math.hypot(u, v)) * wid * 0.85;
}

const BROADLEAF_SPRIG = (() => {
  const leaves = [];
  // Central tight leaf cluster keeps (0.5, 0.5) solid for the inset core mesh.
  for (let i = 0; i < 6; i++) {
    const a = i * (Math.PI * 2 / 6) + 0.25;
    leaves.push({cx: Math.cos(a) * 0.08, cy: Math.sin(a) * 0.08, a: a + (hash1(i + 1) - 0.5) * 0.4,
      len: 0.12 + 0.02 * hash1(i + 11), wid: 0.068, shade: 0.39 + 0.14 * hash1(i + 21)});
  }
  // Mid ring: 9 varied birch/linden leaves around the core.
  for (let i = 0; i < 9; i++) {
    const a = i * (Math.PI * 2 / 9) + 0.12 + (hash1(i + 31) - 0.5) * 0.22;
    const r = 0.20 + 0.04 * hash1(i + 41);
    leaves.push({cx: Math.cos(a) * r, cy: Math.sin(a) * r, a: a + (hash1(i + 51) - 0.5) * 0.75,
      len: 0.115 + 0.025 * hash1(i + 61), wid: 0.062, shade: 0.38 + 0.22 * hash1(i + 71)});
  }
  // Outer tips: 8 smaller sunlit outer leaves, strictly inside radius 0.45.
  for (let i = 0; i < 8; i++) {
    const a = i * (Math.PI * 2 / 8) + 0.42 + (hash1(i + 81) - 0.5) * 0.28;
    const r = 0.31 + 0.03 * hash1(i + 91);
    leaves.push({cx: Math.cos(a) * r, cy: Math.sin(a) * r, a: a + (hash1(i + 101) - 0.5) * 0.6,
      len: 0.095 + 0.02 * hash1(i + 111), wid: 0.050, shade: 0.46 + 0.20 * hash1(i + 121)});
  }
  return leaves;
})();

function leafClusterSample(u, v) {
  const qx = u - 0.5, qy = v - 0.5;
  let bestD = 0.10 - Math.hypot(qx, qy), shade = 0.40;
  for (let i = 0; i < BROADLEAF_SPRIG.length; i++) {
    const L = BROADLEAF_SPRIG[i];
    const d = ovateLeafSd(qx, qy, L.cx, L.cy, L.a, L.len, L.wid);
    if (d > bestD) { bestD = d; shade = L.shade; }
  }
  return [bestD, shade];
}

function needlesSample(u, v) {
  const qx = u - 0.5, qy = v - 0.5;
  const r = Math.hypot(qx, qy);
  const ang = Math.atan2(qy, qx);
  // 5 main conifer shoots with fine needle notches along each fan.
  const shoot = Math.pow(0.5 + 0.5 * Math.cos(ang * 5 + 0.4), 1.4);
  const fine = 0.5 + 0.5 * Math.cos(ang * 29 + r * 26);
  const env = (0.36 + 0.09 * shoot - r) * 0.32 + (fine - 0.52) * 0.045;
  const core = 0.11 - r;
  const d = Math.max(core, env);
  const shade = 0.36 + 0.18 * fine + 0.08 * shoot;
  return [d, shade];
}

/**
 * Bake the procedural leaf masks once: layer 0 broadleaf, layer 1 needles, rgba8 with a full mip chain.
 * rgb is a neutral grey around 0.5 (the shader doubles it onto the leaf colour) with per-leaf tonal variation;
 * alpha is 4 x 4 supersampled coverage. Returns levels[mip][layer] = Uint8Array(size * size * 4).
 * A texture fetch replaces the mask maths, which ran for every overlapping leaf card in the depth prepass.
 */
export function bakeLeafMasks(size = LEAF_TILE) {
  const SS = 4;
  const level0 = [leafClusterSample, needlesSample].map((sample) => {
    const px = new Uint8Array(size * size * 4);
    for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      let cover = 0, lumSum = 0;
      for (let j = 0; j < SS; j++) for (let i = 0; i < SS; i++) {
        const [d, shade] = sample((x + (i + 0.5) / SS) / size, (y + (j + 0.5) / SS) / size);
        if (d > 0) { cover++; lumSum += shade + 0.08 * Math.min(d / 0.025, 1); }
      }
      const lum = Math.min(0.85, cover ? lumSum / cover : 0.46);
      const o = (y * size + x) * 4;
      px.set([lum * 255, lum * 255, lum * 255, cover / (SS * SS) * 255].map(Math.round), o);
    }
    return px;
  });
  const levels = [level0];
  for (let w = size >> 1; w >= 1; w >>= 1) {
    levels.push(levels[levels.length - 1].map((src) => {
      const dst = new Uint8Array(w * w * 4), sw = w * 2;
      for (let y = 0; y < w; y++) for (let x = 0; x < w; x++) for (let c = 0; c < 4; c++) {
        const at = (yy, xx) => src[((2 * y + yy) * sw + 2 * x + xx) * 4 + c];
        dst[(y * w + x) * 4 + c] = Math.round((at(0, 0) + at(0, 1) + at(1, 0) + at(1, 1)) / 4);
      }
      return dst;
    }));
  }
  return levels;
}

/** null (feature off) without explicit layouts, render bundles, samplers or the shader library. */
export function createPass(ctx) {
  const device = ctx?.device;
  if (typeof device?.createPipelineLayout !== 'function' || typeof device?.createBindGroupLayout !== 'function' ||
    typeof device?.createRenderBundleEncoder !== 'function' || typeof device?.createSampler !== 'function' ||
    !ctx.shaders) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, shaders, targets, pools, scene} = ctx;
  const include = ['common', 'sky-sample', 'shadow-sample'];
  await shaders.load([...include, 'foliage']);
  const module = shaders.createModule(device, 'vt:foliage', shaders.compose({name: 'foliage'}, {include}));

  // Depth prepass (alpha test, no colour writes), then shading with depth 'equal' and no discard, so the shading
  // runs once per pixel with early depth instead of once per overlapping leaf card.
  const eye = (label, vs, entryPoint, writeMask, depthWriteEnabled, depthCompare) => device.createRenderPipeline({label,
    layout: 'auto', vertex: {module, entryPoint: vs, buffers: [VT36_LAYOUT]},
    fragment: {module, entryPoint, targets: COLOR_FORMATS.map((format) => ({format, writeMask}))},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: DEPTH.format, depthWriteEnabled, depthCompare}});
  const core = eye('vt:foliage:core', 'foliageCoreVs', 'foliageCoreFs', 0, true, DEPTH.compare);
  const prepass = eye('vt:foliage:depth', 'foliageDepthVs', 'foliageDepthFs', 0, true, DEPTH.compare);
  const main = eye('vt:foliage', 'foliageVs', 'foliageFs', 0xf, false, 'equal');

  // Shadow caster: groups 0 and 2 empty and group 3 = CasterParams, exactly as passes/shadows.js sets them.
  const storage = (binding) => ({binding, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}});
  const empty = device.createBindGroupLayout({label: 'vt:foliage:empty', entries: []});
  const shadowG1 = device.createBindGroupLayout({label: 'vt:foliage:shadow-g1', entries: [
    storage(0), storage(1), storage(2), storage(3),
    {binding: 6, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform'}},
    {binding: 7, visibility: STAGE.FRAGMENT, texture: {sampleType: 'float', viewDimension: '2d-array'}},
    {binding: 8, visibility: STAGE.FRAGMENT, sampler: {type: 'filtering'}}]});
  const casterG3 = device.createBindGroupLayout({label: 'vt:foliage:caster-g3', entries: [
    {binding: 0, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}}]});
  const shadowFormat = targets?.shadowCascades?.format;
  const shadow = shadowFormat ? device.createRenderPipeline({label: 'vt:foliage:shadow',
    layout: device.createPipelineLayout({label: 'vt:foliage:shadow', bindGroupLayouts: [empty, shadowG1, empty, casterG3]}),
    vertex: {module, entryPoint: 'foliageShadowVs', buffers: [VT36_LAYOUT]},
    fragment: {module, entryPoint: 'foliageShadowFs', targets: []},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: shadowFormat, depthWriteEnabled: true, depthCompare: 'greater', depthBiasSlopeScale: -1.0}}) : null;

  const params = device.createBuffer({label: 'vt:foliage:params', size: FOLIAGE_PARAMS_BYTES, usage: BUF.UNIFORM | BUF.COPY_DST});
  const paramData = new Float32Array(FOLIAGE_PARAMS_BYTES / 4);
  const sampler = device.createSampler({label: 'vt:foliage:atlas', magFilter: 'linear', minFilter: 'linear',
    mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', maxAnisotropy: 1});

  // Baked procedural leaf masks until setTextures() hands in a real leaf atlas; one transparent texel stands in
  // for the impostor atlas.
  const levels = bakeLeafMasks();
  const baked = device.createTexture({label: 'vt:foliage:leaf-masks', size: [LEAF_TILE, LEAF_TILE, 2], format: 'rgba8unorm',
    mipLevelCount: levels.length, usage: TEX.TEXTURE_BINDING | TEX.COPY_DST});
  levels.forEach((layers, mipLevel) => layers.forEach((data, layer) => {
    const w = LEAF_TILE >> mipLevel;
    device.queue.writeTexture({texture: baked, mipLevel, origin: [0, 0, layer]}, data, {bytesPerRow: w * 4, rowsPerImage: w}, [w, w, 1]);
  }));
  const bakedView = baked.createView({dimension: '2d-array'});
  const blank = device.createTexture({label: 'vt:foliage:blank', size: [1, 1, 1], format: 'rgba8unorm',
    usage: TEX.TEXTURE_BINDING | TEX.COPY_DST});
  const blankView = blank.createView({dimension: '2d-array'});
  const atlases = {leaves: null, impostors: null};

  let fallback = null;
  const fallbacks = () => fallback ??= (() => {
    const depth = device.createTexture({label: 'vt:foliage:no-shadow', size: [1, 1, 1], format: 'depth32float',
      usage: TEX.TEXTURE_BINDING | 0x10});
    const buffer = (label, size, usage) => device.createBuffer({label: `vt:foliage:${label}`, size, usage});
    return {
      shadows: {view: depth.createView({dimension: '2d-array'}),
        sampler: device.createSampler({label: 'vt:foliage:no-shadow', compare: 'greater-equal'}),
        uniforms: buffer('no-cascades', CASCADES_BYTES, BUF.UNIFORM)},
      lights: {lights: buffer('no-lights', 16, BUF.STORAGE), cells: buffer('no-cells', 16, BUF.STORAGE),
        indices: buffer('no-indices', 16, BUF.STORAGE)},
      instances: buffer('no-instances', 64, BUF.STORAGE),
      destroy() {
        depth.destroy?.();
        for (const b of [this.shadows.uniforms, ...Object.values(this.lights), this.instances]) b.destroy?.();
      },
    };
  })();

  const buf = (buffer) => ({buffer});
  const group = (layout, entries, label) => device.createBindGroup({label: `vt:foliage:${label}`, layout,
    entries: entries.map(([binding, resource]) => ({binding, resource}))});

  let bind = null, prebind = null, corebind = null, bindKey = null, version = 0;
  let caster = null, casterKey = null;
  let prevTime = null;
  let crownsCovering = false;
  const sourceCache = {};

  function sphereInPlanes(planes, cx, cy, cz, r) {
    for (let k = 0; k < planes.length; k++) {
      const p = planes[k];
      if (p[0] * cx + p[1] * cy + p[2] * cz + p[3] < -r) return false;
    }
    return true;
  }

  // Avoid double-rendering Tyaicoon trees when the 6.5M Medziu_lajos crowns pass is explicitly active
  // (scene.crownsActive) or has both resident crown chunks covering the view AND resolved terrain elevation
  // (without terrainHeight, hillside crowns sit at y=0 and Tyaicoon trees must stay visible).
  function checkCrownsCovering(frame) {
    if (frame?.scene?.crownsActive || scene?.crownsActive) return true;
    const hasTerrain = Boolean(frame?.scene?.terrainHeight ?? scene?.terrainHeight ?? pools?.ground?.terrainHeight);
    if (!hasTerrain) return false;
    const crownsApi = pools?.renderAssets?.crowns ?? frame?.scene?.renderAssets?.crowns ?? scene?.renderAssets?.crowns ?? null;
    if (!crownsApi || typeof crownsApi.getResidentChunks !== 'function') return false;
    const chunks = crownsApi.getResidentChunks();
    if (!chunks || chunks.length === 0) return false;
    const camPos = frame?.camera?.position;
    if (!camPos) return chunks.some((c) => c.count > 0);
    const cx = camPos[0], cz = camPos[2];
    for (let k = 0; k < chunks.length; k++) {
      const ch = chunks[k];
      if (!(ch.count > 0)) continue;
      const b = ch.bounds;
      if (!b || (cx >= b[0] - 250 && cx <= b[2] + 250 && cz >= b[1] - 250 && cz <= b[3] + 250)) return true;
    }
    return false;
  }

  // Geometry and visibility, shared by the eye view and the shadow caster.
  function sceneInputs() {
    const vis = scene?.visibility;
    const draw = scene?.drawBuffers;
    const banks = pools?.geometry?.banks;
    if (!vis || !vis.firstInstance || !draw?.records || !draw.origins || !banks?.VT36?.[0] || !banks.index?.[0]) return null;
    return {vis, draw, instances: draw.instances ?? fallbacks().instances,
      vertices: banks.VT36[0].buffer, indices: banks.index[0].buffer};
  }

  function inputs(frame) {
    const i = sceneInputs();
    const sky = pools?.sky;
    if (!i || !sky || !frame.uniforms) return null;
    const shadows = frame.shadows?.view ? frame.shadows : fallbacks().shadows;
    const clusterBuffers = pools?.lights?.clusterBuffers;
    const lights = clusterBuffers?.lights ? clusterBuffers : fallbacks().lights;
    return {...i, sky, shadows, lights};
  }

  const sceneGroup = (i) => [[0, buf(i.draw.records)], [1, buf(i.instances)], [2, buf(i.vis.visibleIds)],
    [3, buf(i.draw.origins)]];
  const sceneKey = (i) => [i.draw.records, i.instances, i.vis.visibleIds, i.draw.origins, atlases.leaves, atlases.impostors];
  const memoKey = (frame, i) => [...sceneKey(i), frame.uniforms, i.sky.sampler, i.sky.transmittance, i.sky.skyView,
    i.sky.aerial, i.shadows.view, i.shadows.sampler, i.shadows.uniforms, i.lights.lights, i.lights.cells, i.lights.indices];
  const sameKey = (a, b) => a && b && a.length === b.length && a.every((x, k) => x === b[k]);

  function buildGroups(frame, i) {
    return [
      group(main.getBindGroupLayout(0), [[0, buf(frame.uniforms)], [7, i.sky.sampler], [8, i.sky.transmittance],
        [9, i.sky.skyView], [10, i.sky.aerial]], 'g0'),
      group(main.getBindGroupLayout(1), sceneGroup(i), 'g1'),
      group(main.getBindGroupLayout(2), [[0, i.shadows.view], [1, i.shadows.sampler], [2, buf(i.shadows.uniforms)],
        [3, buf(i.lights.lights)], [4, buf(i.lights.cells)], [5, buf(i.lights.indices)]], 'g2'),
      group(main.getBindGroupLayout(3), atlasGroup(), 'g3'),
    ];
  }

  // The prepass 'auto' layout holds only what its stages use: frame, scene, params and atlases; no group 2.
  const atlasGroup = () => [[1, buf(params)], [2, atlases.leaves ?? bakedView], [3, atlases.impostors ?? blankView],
    [4, sampler]];
  const buildPrepassGroups = (frame, i) => [[0, group(prepass.getBindGroupLayout(0), [[0, buf(frame.uniforms)]], 'depth-g0')],
    [1, group(prepass.getBindGroupLayout(1), sceneGroup(i), 'depth-g1')],
    [3, group(prepass.getBindGroupLayout(3), atlasGroup(), 'depth-g3')]];
  const buildCoreGroups = (frame, i) => [[0, group(core.getBindGroupLayout(0), [[0, buf(frame.uniforms)]], 'core-g0')],
    [1, group(core.getBindGroupLayout(1), sceneGroup(i), 'core-g1')],
    [3, group(core.getBindGroupLayout(3), [[1, buf(params)]], 'core-g3')]];

  function live(frame) {
    const i = inputs(frame);
    if (!i) return null;
    const key = memoKey(frame, i);
    if (!sameKey(key, bindKey)) { bind = buildGroups(frame, i); prebind = buildPrepassGroups(frame, i); corebind = buildCoreGroups(frame, i); bindKey = key; version++; }
    return i;
  }

  const slotsOf = (i, region) => binSlots(region, BIN.FOLIAGE, i.vis.recordCount, i.vis.binStart);

  function draw(encoder, frame, region) {
    if (crownsCovering) return;
    const i = live(frame);
    if (!i || slotsOf(i, region).count === 0) return;
    const bundle = (key, pipeline, groups) => i.vis.bundle({region, bin: BIN.FOLIAGE, key: `${key}:${version}`,
      descriptor: {colorFormats: COLOR_FORMATS, depthStencilFormat: DEPTH.format},
      setup(e) {
        e.setPipeline(pipeline);
        groups.forEach(([k, g]) => e.setBindGroup(k, g));
        e.setVertexBuffer(0, i.vertices);
        e.setIndexBuffer(i.indices, 'uint32');
      }});
    const bundles = [bundle('foliage-core', core, corebind), bundle('foliage-depth', prepass, prebind), bundle('foliage', main, bind.map((g, k) => [k, g]))];
    const rp = encoder.beginRenderPass({label: `vt:foliage:${region}`,
      colorAttachments: ['hdr', 'motion', 'normal'].map((name) => frame.attach(name)),
      depthStencilAttachment: frame.attach('depth')});
    rp.executeBundles(bundles);
    rp.end();
    frame.stats.calls += bundles.length * slotsOf(i, region).count;
  }

  const pass = {
    name: 'foliage',
    budgetMs: {laptop: 1.20, rtx5090: 0.45},
    resize() {},

    prepare(frame) {
      crownsCovering = checkCrownsCovering(frame);
      if (crownsCovering) return;
      const cam = frame.camera;
      const sources = fogSources(frame.scene ?? scene, sourceCache);
      const cameraY = cam ? cam.cameraWorldHi[1] + cam.cameraWorldLo[1] : 0;
      const sky = skyState(sources, cameraY);
      const day = frame.season ? SEASON_DAY[frame.season] ?? SEASON_DAY.summer
        : dayOfYear({search: globalThis.location?.search ?? ''});
      const time = frame.time ?? 0;
      const clock = windClock(time, frame.historyReset ? null : prevTime);
      prevTime = time;
      const atlas = atlases.impostors ? ATLAS.IMPOSTOR : 0;
      device.queue.writeBuffer(params, 0, packFoliageParams({sources, sky, look: seasonLook(day), clock, atlas}, paramData));
    },

    encode(encoder, frame) { draw(encoder, frame, 'early'); },
    encodeLate(encoder, frame) { draw(encoder, frame, 'late'); },

    // Rigid caster: same geometry as the eye view, no wind (shaders/foliage.wgsl foliageShadowVs).
    // Culls per cascade against info.cull.planes and skips cascade 2 (far alpha-tested leaves are sub-texel).
    encodeShadow(rp, cascadeIdx, lightViewProj, info = null) {
      if (crownsCovering || cascadeIdx >= 2) return;
      const i = shadow ? sceneInputs() : null;
      if (!i) return;
      const key = sceneKey(i);
      if (!sameKey(key, casterKey)) {
        caster = group(shadowG1, [...sceneGroup(i), [6, buf(params)], [7, atlases.leaves ?? bakedView], [8, sampler]], 'shadow-g1');
        casterKey = key;
      }
      const {first, count} = slotsOf(i, 'shadow');
      if (count === 0) return;
      const planes = info?.cull?.planes;
      const recordsCpu = i.draw.recordsCpu;
      const originsCpu = i.draw.originsCpu;
      if (planes && recordsCpu && originsCpu) {
        const dv = new DataView(recordsCpu);
        const recBase = i.vis.binStart[BIN.FOLIAGE];
        const minR = cascadeIdx >= 1 ? (info?.texel ?? 0) * 3.0 : 0;
        let bound = false;
        for (let s = 0; s < count; s++) {
          const off = (recBase + s) * 64;
          const r = dv.getFloat32(off + 12, true);
          if (r < minR) continue;
          const oi = dv.getUint32(off + 16, true) * 8;
          const cx = originsCpu[oi] + dv.getFloat32(off, true);
          const cy = originsCpu[oi + 1] + dv.getFloat32(off + 4, true);
          const cz = originsCpu[oi + 2] + dv.getFloat32(off + 8, true);
          if (!sphereInPlanes(planes, cx, cy, cz, r)) continue;
          if (!bound) {
            rp.setPipeline(shadow);
            rp.setBindGroup(1, caster);
            rp.setVertexBuffer(0, i.vertices);
            rp.setIndexBuffer(i.indices, 'uint32');
            bound = true;
          }
          rp.drawIndexedIndirect(i.vis.indirect, (first + s) * INDIRECT_ARGS_BYTES);
        }
        return;
      }
      rp.setPipeline(shadow);
      rp.setBindGroup(1, caster);
      rp.setVertexBuffer(0, i.vertices);
      rp.setIndexBuffer(i.indices, 'uint32');
      for (let s = 0; s < count; s++) rp.drawIndexedIndirect(i.vis.indirect, (first + s) * INDIRECT_ARGS_BYTES);
    },

    /** Leaf and impostor atlases (2d-array views), or null for the baked procedural masks. */
    setTextures({leaves = null, impostors = null} = {}) {
      atlases.leaves = leaves;
      atlases.impostors = impostors;
    },

    dispose() {
      params.destroy?.();
      blank.destroy?.();
      baked.destroy?.();
      fallback?.destroy();
      if (pools?.foliage === pass) delete pools.foliage;
    },
  };
  if (pools) pools.foliage = pass;
  return pass;
}
