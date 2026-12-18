// Pass "post" (ARCH1 3.9, 4; bead P3-06): TAA, histogram auto-exposure, bloom and AgX, output to frame.output.
// Budget: 1.20 ms on RTX 4080 Laptop, 0.45 ms on RTX 5090.
//
// GPU work per frame, two profiler scopes:
//   "post"   one compute pass: TAA resolve (taa.wgsl) into this frame's history texture, the 96-bin exposure
//            meter (tonemap.wgsl), bloom prefilter, 3 downsamples and 3 upsamples (bloom.wgsl)
//   "post/2" one render pass: exposure, bloom and the AgX 40^3 LUT to the swap chain (tonemap.wgsl)
//
// Motion target convention (rg16float, read by taa.wgsl): unjittered uvCurrent - uvPrevious in [0, 1] UV
// space (y down). Exactly 0 means "not written": TAA then reprojects the pixel from depth and the camera
// matrices, which is exact for everything that does not move on its own.
//
// History: historyA/historyB ping-pong on this pass's own frame count. rgb = resolved HDR, a = view distance
// (m) for disocclusion tests. History drops on camera cuts (frame.historyReset: teleports, ?cam= jumps,
// engine.cut()), on resize, after a frame without HDR, and every frame with ?aa=off.
//
// Until a pass writes the HDR target (P2-10), encode() presents nothing and the frame graph's fallback shows.

import {track, untrack} from '../engine/device.js';
import {CUT_DISTANCE_M} from '../engine/camera.js';
import {TEXTURE_USAGE} from '../engine/targets.js';

const BUFFER = Object.freeze({COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80});
const U = TEXTURE_USAGE;

export const AGX_MIN_EV = -12.47393;
export const AGX_MAX_EV = 4.026069;
export const AGX_LUT_SIZE = 40;
// Medium High Contrast look: contrast 1.2 around 18 % grey in AgX log space (a fit of Blender's look).
export const AGX_CONTRAST = 1.2;
export const BLOOM_LEVELS = 4;          // 1/4, 1/8, 1/16, 1/32
export const BLOOM_MIN_SIZE = 8;        // smallest 1/4 level, keeps 4 mips on tiny canvases
export const POST_BYTES = 48;
export const EXPOSURE_BYTES = 16;
export const MAX_DT_S = 0.25;
const WG = 8;                           // workgroup edge of the TAA and bloom kernels

// Pass-local WGSL structs, prepended to every post shader. packPost() below is the only writer of Post.
export const POST_STRUCTS_WGSL = `struct Post {
  cameraDelta : vec4f,  // xyz camera move since last frame (m, pairs with Frame.prevViewProj), w frame time (s)
  flags       : vec4u,  // x frame count, y drop history, z ?aa=off, w snap exposure (teleport)
  params      : vec4f,  // x 1 = encode sRGB in the shader (swap chain is not *-srgb)
}
struct Exposure {
  ev       : f32,       // adapted compensation (stops)
  measured : f32,       // trimmed mean log2 luminance of the scene
  scale    : f32,       // exp2(ev) * toneMappingExposure: the linear multiplier before AgX
  valid    : f32,       // 0 until the meter has run once
}
`;

// --- AgX (Troy Sobotka, Blender 4; polynomial sigmoid fit by Benjamin Wrensch) -----------------------------

// Rows of the inset and outset matrices (linear Rec.709 in and out).
const AGX_INSET = [
  [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
  [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
  [0.0423756549057051, 0.0784336, 0.879142973793104],
];
const AGX_OUTSET = [
  [1.19687900512017, -0.0980208811401368, -0.0990297440797205],
  [-0.0528968517574562, 1.15190312990417, -0.0989611768448433],
  [-0.0529716355144438, -0.0980434501171241, 1.15107367264116],
];
const AGX_SPAN = AGX_MAX_EV - AGX_MIN_EV;
const AGX_PIVOT = (Math.log2(0.18) - AGX_MIN_EV) / AGX_SPAN;
const clamp01 = (x) => Math.min(1, Math.max(0, x));
const apply = (m, v) => m.map((r) => r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);

/** AgX sigmoid on the normalised log2 value x in [0, 1]. */
export function agxSigmoid(x) {
  const x2 = x * x, x4 = x2 * x2;
  return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

/** Exposed scene-linear Rec.709 [r, g, b] -> display-linear [r, g, b] in [0, 1] (AgX, Medium High Contrast). */
export function agx(rgb) {
  const inset = apply(AGX_INSET, rgb.map((c) => Math.max(c, 0)));
  const curve = inset.map((c) => {
    const ev = Math.min(AGX_MAX_EV, Math.max(AGX_MIN_EV, Math.log2(Math.max(c, 1e-10))));
    return agxSigmoid(clamp01(AGX_PIVOT + ((ev - AGX_MIN_EV) / AGX_SPAN - AGX_PIVOT) * AGX_CONTRAST));
  });
  return apply(AGX_OUTSET, curve).map((c) => clamp01(Math.max(c, 0) ** 2.2));
}

/** The shaper tonemap.wgsl indexes the LUT with: log2 of each channel, normalised to [0, 1]. */
export const agxShaper = (c) => clamp01((Math.log2(Math.max(c, 1e-10)) - AGX_MIN_EV) / AGX_SPAN);
const unshape = (s) => 2 ** (AGX_MIN_EV + s * AGX_SPAN);

/** AgX LUT: size^3 RGBA texels, red fastest, as float32 values and rgba16float bits. Deterministic. */
export function buildAgxLut(size = AGX_LUT_SIZE) {
  const values = new Float32Array(size * size * size * 4);
  const axis = Array.from({length: size}, (_, i) => unshape(i / (size - 1)));
  let o = 0;
  for (let b = 0; b < size; b++) {
    for (let g = 0; g < size; g++) {
      for (let r = 0; r < size; r++) {
        const [x, y, z] = agx([axis[r], axis[g], axis[b]]);
        values[o++] = x; values[o++] = y; values[o++] = z; values[o++] = 1;
      }
    }
  }
  const half = new Uint16Array(values.length);
  for (let i = 0; i < values.length; i++) half[i] = toHalf(values[i]);
  return {size, values, half};
}

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

/** float32 -> IEEE half bits, round to nearest. */
export function toHalf(value) {
  f32[0] = value;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = (x >>> 23) & 0xff;
  const mant = x & 0x7fffff;
  if (exp === 0xff) return sign | 0x7c00 | (mant ? 0x200 : 0);
  const e = exp - 112;                     // rebias 127 -> 15
  if (e >= 0x1f) return sign | 0x7c00;
  if (e <= 0) {                            // subnormal half or zero
    if (e < -10) return sign;
    const m = mant | 0x800000;
    const shift = 14 - e;
    return sign | ((m >> shift) + ((m >> (shift - 1)) & 1));
  }
  return (sign | (e << 10) | (mant >> 13)) + ((mant >> 12) & 1);
}

// --- per-frame state ------------------------------------------------------------------------------------

/** True when the URL asks for ?aa=off (TAA off for clean spatial comparisons). */
export const aaOffFrom = (search = '') => new URLSearchParams(search).get('aa') === 'off';

/**
 * Post uniform values for one frame. memo: {lastTime, lastPosition, historyValid} from the previous frame,
 * updated in place. Pure apart from memo, so tests drive it directly.
 */
export function postState(frame, memo, {aaOff = false, encodeSrgb = true} = {}) {
  const cam = frame.camera ?? {};
  const position = cam.position ?? [0, 0, 0];
  const previous = cam.prevPosition ?? position;
  const dt = memo.lastTime == null ? 0 : Math.min(MAX_DT_S, Math.max(0, frame.time - memo.lastTime));
  const moved = memo.lastPosition ? Math.hypot(...position.map((p, i) => p - memo.lastPosition[i])) : Infinity;
  memo.lastTime = frame.time;
  memo.lastPosition = [...position];
  return {
    cameraDelta: position.map((p, i) => p - previous[i]),
    dt,
    count: memo.count ?? 0,
    dropHistory: !!frame.historyReset || !memo.historyValid,
    aaOff,
    snapExposure: moved > CUT_DISTANCE_M,
    encodeSrgb,
  };
}

/** Pack the Post uniform (POST_STRUCTS_WGSL struct Post, 48 B). */
export function packPost(s, out = new ArrayBuffer(POST_BYTES)) {
  const f = new Float32Array(out), u = new Uint32Array(out);
  f.set([...s.cameraDelta, s.dt], 0);
  u.set([s.count >>> 0, s.dropHistory ? 1 : 0, s.aaOff ? 1 : 0, s.snapExposure ? 1 : 0], 4);
  f.set([s.encodeSrgb ? 1 : 0, 0, 0, 0], 8);
  return out;
}

const groupsOf = (n) => Math.ceil(n / WG);
export const bloomBaseSize = (w, h) => [Math.max(BLOOM_MIN_SIZE, Math.ceil(w / 4)), Math.max(BLOOM_MIN_SIZE, Math.ceil(h / 4))];
export const mipSize = ([w, h], level) => [Math.max(1, w >> level), Math.max(1, h >> level)];

// --- the pass -------------------------------------------------------------------------------------------

export function createPass(ctx) {
  // Post needs compute pipelines and the shader library. Without them it stays off (a synchronous null) and
  // the frame graph's fallback blit presents (the P2-09 skeleton tests run on a render-only fake device).
  if (typeof ctx?.device?.createComputePipeline !== 'function' || !ctx.shaders || !ctx.targets) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, targets, shaders} = ctx;
  await shaders.load(['common', 'taa', 'bloom', 'tonemap']);
  const compose = (name, include) => shaders.compose(POST_STRUCTS_WGSL + shaders.source(name), {include});
  const module = (name, include) => shaders.createModule(device, `vt:post:${name}`, compose(name, include));
  const taaModule = module('taa', ['common']);
  const bloomModule = module('bloom', []);
  const toneModule = module('tonemap', ['common']);
  const compute = (mod, entryPoint) => device.createComputePipeline({
    label: `vt:post:${entryPoint}`, layout: 'auto', compute: {module: mod, entryPoint}});
  const pipes = {
    taa: compute(taaModule, 'resolve'),
    meter: compute(toneModule, 'meter'),
    prefilter: compute(bloomModule, 'prefilter'),
    down: compute(bloomModule, 'down'),
    up: compute(bloomModule, 'up'),
  };
  let tonePipe = null, toneFormat = null;

  const sampler = device.createSampler({label: 'vt:post:linear', magFilter: 'linear', minFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge', addressModeW: 'clamp-to-edge'});
  const postBuf = device.createBuffer({label: 'vt:post:uniform', size: POST_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const exposureBuf = device.createBuffer({label: 'vt:post:exposure', size: EXPOSURE_BYTES, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
  const lut = buildAgxLut();
  const lutBytes = lut.half.byteLength;
  const lutTex = device.createTexture({label: 'vt:post:agx-lut', size: [lut.size, lut.size, lut.size], dimension: '3d',
    format: 'rgba16float', usage: U.TEXTURE_BINDING | U.COPY_DST});
  device.queue.writeTexture({texture: lutTex}, lut.half, {bytesPerRow: lut.size * 8, rowsPerImage: lut.size}, [lut.size, lut.size, lut.size]);
  const lutView = lutTex.createView({dimension: '3d'});
  track('targets/post-agx-lut', lutBytes);

  const aaOff = aaOffFrom(globalThis.location?.search ?? '');
  const memo = {lastTime: null, lastPosition: null, historyValid: false, count: 0};
  const uniformData = new ArrayBuffer(POST_BYTES);
  let bloom = null;          // {base, down, up, downViews, upViews, bytes}
  let groups = null, groupsKey = null;

  function freeBloom() {
    if (!bloom) return;
    bloom.down.destroy?.();
    bloom.up.destroy?.();
    untrack('targets/post-bloom', bloom.bytes);
    bloom = null;
  }

  function allocBloom(w, h) {
    freeBloom();
    const base = bloomBaseSize(w, h);
    const make = (label, mips) => device.createTexture({label: `vt:post:${label}`, size: base, format: 'rgba16float',
      mipLevelCount: mips, usage: U.TEXTURE_BINDING | U.STORAGE_BINDING});
    const down = make('bloom-down', BLOOM_LEVELS);
    const up = make('bloom-up', BLOOM_LEVELS - 1);
    const views = (t, n) => Array.from({length: n}, (_, i) => t.createView({baseMipLevel: i, mipLevelCount: 1}));
    let bytes = 0;
    for (let i = 0; i < BLOOM_LEVELS; i++) {
      const [mw, mh] = mipSize(base, i);
      bytes += mw * mh * 8 * (i < BLOOM_LEVELS - 1 ? 2 : 1);
    }
    track('targets/post-bloom', bytes);
    bloom = {base, down, up, downViews: views(down, BLOOM_LEVELS), upViews: views(up, BLOOM_LEVELS - 1), bytes};
    groups = null;
  }

  const bind = (pipeline, index, entries) => device.createBindGroup({label: 'vt:post', layout: pipeline.getBindGroupLayout(index),
    entries: entries.map(([binding, resource]) => ({binding, resource}))});
  // Auto layouts span groups 0..3; the groups a shader does not use still need an (empty) bind group.
  const empty = (pipeline, indices) => indices.map((i) => [i, bind(pipeline, i, [])]);

  function buildGroups(frame) {
    const frameRes = {buffer: frame.uniforms};
    const post = {buffer: postBuf};
    const exposure = {buffer: exposureBuf};
    const view = (name) => targets.get(name).view;
    const {downViews, upViews} = bloom;
    const parity = [0, 1].map((p) => {
      const {read, write} = targets.history(p);
      return {
        taa: [[0, bind(pipes.taa, 0, [[0, frameRes]])], ...empty(pipes.taa, [1, 2]), [3, bind(pipes.taa, 3, [
          [0, post], [1, view('hdr')], [2, view('depth')], [3, view('motion')], [4, read.view], [5, write.view], [6, sampler]])]],
        meter: [[0, bind(pipes.meter, 0, [[0, frameRes]])], ...empty(pipes.meter, [1, 2]), [3, bind(pipes.meter, 3, [
          [0, post], [1, write.view], [2, exposure]])]],
        prefilter: [[0, bind(pipes.prefilter, 0, [[1, write.view], [3, downViews[0]], [4, sampler], [5, exposure]])]],
        tone: [...empty(tonePipe, [0, 1, 2]), [3, bind(tonePipe, 3, [
          [0, post], [1, write.view], [3, upViews[0]], [4, lutView], [5, sampler], [6, exposure]])]],
      };
    });
    const down = Array.from({length: BLOOM_LEVELS - 1}, (_, i) =>
      [[0, bind(pipes.down, 0, [[1, downViews[i]], [3, downViews[i + 1]], [4, sampler]])]]);
    const up = Array.from({length: BLOOM_LEVELS - 1}, (_, i) => {
      const src = i === BLOOM_LEVELS - 2 ? downViews[i + 1] : upViews[i + 1];
      return [[0, bind(pipes.up, 0, [[1, src], [2, downViews[i]], [3, upViews[i]], [4, sampler]])]];
    });
    return {parity, down, up};
  }

  function ensureTonePipe(format) {
    if (tonePipe && toneFormat === format) return;
    tonePipe = device.createRenderPipeline({label: 'vt:post:agx', layout: 'auto',
      vertex: {module: toneModule, entryPoint: 'vs'},
      fragment: {module: toneModule, entryPoint: 'fs', targets: [{format}]},
      primitive: {topology: 'triangle-list'}});
    toneFormat = format;
    groups = null;
  }

  const setGroups = (pass, list) => { for (const [i, g] of list) pass.setBindGroup(i, g); };

  return {
    name: 'post',
    budgetMs: {laptop: 1.2, rtx5090: 0.45},

    resize(w, h) {
      allocBloom(w, h);
      memo.historyValid = false;
    },

    prepare(frame) {
      const format = frame.format ?? ctx.format ?? 'bgra8unorm';
      const state = postState(frame, memo, {aaOff, encodeSrgb: !format.endsWith('-srgb')});
      device.queue.writeBuffer(postBuf, 0, packPost(state, uniformData));
    },

    encode(encoder, frame) {
      if (!frame.wrote?.has('hdr')) {   // nothing drew: keep the fallback, and the history is stale after this
        memo.historyValid = false;
        return;
      }
      if (!bloom) allocBloom(targets.width, targets.height);
      ensureTonePipe(frame.format ?? ctx.format ?? 'bgra8unorm');
      const key = `${targets.generation}:${bloom.base}:${toneFormat}`;
      if (!groups || groupsKey !== key || groups.uniforms !== frame.uniforms) {
        groups = buildGroups(frame);
        groups.uniforms = frame.uniforms;
        groupsKey = key;
      }
      const g = groups.parity[memo.count & 1];
      const {width, height} = targets;

      const cp = encoder.beginComputePass({label: 'vt:post'});
      cp.setPipeline(pipes.taa);
      setGroups(cp, g.taa);
      cp.dispatchWorkgroups(groupsOf(width), groupsOf(height));
      cp.setPipeline(pipes.meter);
      setGroups(cp, g.meter);
      cp.dispatchWorkgroups(1);
      cp.setPipeline(pipes.prefilter);
      setGroups(cp, g.prefilter);
      cp.dispatchWorkgroups(groupsOf(bloom.base[0]), groupsOf(bloom.base[1]));
      cp.setPipeline(pipes.down);
      for (let i = 0; i < BLOOM_LEVELS - 1; i++) {
        const [mw, mh] = mipSize(bloom.base, i + 1);
        setGroups(cp, groups.down[i]);
        cp.dispatchWorkgroups(groupsOf(mw), groupsOf(mh));
      }
      cp.setPipeline(pipes.up);
      for (let i = BLOOM_LEVELS - 2; i >= 0; i--) {
        const [mw, mh] = mipSize(bloom.base, i);
        setGroups(cp, groups.up[i]);
        cp.dispatchWorkgroups(groupsOf(mw), groupsOf(mh));
      }
      cp.end();

      const rp = encoder.beginRenderPass({label: 'vt:post:agx', colorAttachments: [{
        view: frame.output, clearValue: {r: 0, g: 0, b: 0, a: 1}, loadOp: 'clear', storeOp: 'store'}]});
      rp.setPipeline(tonePipe);
      setGroups(rp, g.tone);
      rp.draw(3);
      rp.end();

      frame.presented = true;
      memo.count++;
      memo.historyValid = true;
    },

    dispose() {
      freeBloom();
      lutTex.destroy?.();
      untrack('targets/post-agx-lut', lutBytes);
      postBuf.destroy?.();
      exposureBuf.destroy?.();
      groups = null;
    },
  };
}
