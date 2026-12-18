// Post pass (bead P3-06): pass wiring on a recording fake device, TAA history ping-pong and cut reset, AgX
// monotonicity and gamut, LUT accuracy, exposure meter convergence, and WGSL constants that must match JS.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {createTargets} from '../src/webgpu/engine/targets.js';
import {createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {
  AGX_LUT_SIZE, AGX_MAX_EV, AGX_MIN_EV, BLOOM_LEVELS, POST_BYTES, aaOffFrom, agx, agxShaper, bloomBaseSize,
  buildAgxLut, createPass, mipSize, packPost, postState, toHalf,
} from '../src/webgpu/passes/post.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const quiet = {error() {}, warn() {}};

function fakeDevice() {
  const log = [];
  const pipeline = (kind) => (d) => { log.push({type: kind, d}); return {d, getBindGroupLayout: (i) => ({i})}; };
  return {
    log,
    limits: {maxTextureDimension2D: 8192},
    createBuffer: ({size, label}) => ({size, label, destroy() {}}),
    createSampler: (d) => ({sampler: d}),
    createTexture(desc) {
      const t = {desc, destroy() {}, createView: (d) => ({texture: t, desc: d})};
      return t;
    },
    createShaderModule: (d) => { log.push({type: 'shader', d}); return {d}; },
    createComputePipeline: pipeline('compute-pipeline'),
    createRenderPipeline: pipeline('render-pipeline'),
    createBindGroup: (d) => ({d}),
    queue: {writeBuffer: (...a) => log.push({type: 'writeBuffer', a}), writeTexture: (...a) => log.push({type: 'writeTexture', a})},
  };
}

let device;

async function setup(w = 320, h = 180) {
  device = fakeDevice();
  const targets = createTargets({device, vram: {track() {}, untrack() {}}});
  targets.resize(w, h);
  const shaders = createShaderLib({read: readShader, log: quiet});
  const pass = await createPass({device, targets, shaders, format: 'bgra8unorm'});
  pass.resize(w, h);
  const enc = {
    beginComputePass: (d) => fakePass('compute', d),
    beginRenderPass: (d) => fakePass('render', d),
  };
  const fakePass = (type, desc) => {
    const entry = {type, desc, calls: []};
    device.log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), draw: rec('draw'),
      dispatchWorkgroups: rec('dispatch'), end: () => { entry.ended = true; }};
  };
  let time = 0;
  const run = ({hdr = true, historyReset = false, position = [0, 2, 0]} = {}) => {
    time += 1 / 60;
    const frame = {uniforms: {frame: true}, output: {swap: true}, format: 'bgra8unorm', targets, time, historyReset,
      wrote: new Set(hdr ? ['hdr'] : []), camera: {position, prevPosition: position}};
    const start = device.log.length;
    pass.prepare(frame);
    pass.encode(enc, frame);
    const entries = device.log.slice(start);
    const post = new DataView(entries.find((e) => e.type === 'writeBuffer').a[2]);
    return {frame, entries, flags: [16, 20, 24, 28].map((o) => post.getUint32(o, true))};
  };
  return {targets, pass, run};
}

// Resources bound in group `index` of the pipeline used by the n-th setPipeline call with that label.
function groupResources(computeEntry, entryPoint, index) {
  const calls = computeEntry.calls;
  const at = calls.findIndex((c) => c[0] === 'setPipeline' && c[1].d.label === `vt:post:${entryPoint}`);
  const bind = calls.slice(at + 1).find((c) => c[0] === 'setBindGroup' && c[1] === index);
  return Object.fromEntries(bind[2].d.entries.map((e) => [e.binding, e.resource]));
}

test('createPass stays off without compute pipelines, shaders or targets', async () => {
  assert.equal(createPass({}), null);
  const {createComputePipeline, ...renderOnly} = fakeDevice();
  assert.equal(typeof createComputePipeline, 'function');
  assert.equal(createPass({device: renderOnly, targets: {}, shaders: {}}), null);
  assert.equal(createPass({device: fakeDevice(), targets: null, shaders: {}}), null);
});

test('encode: one compute pass (TAA, meter, bloom chain) and one AgX render pass to the swap chain', async () => {
  const {targets, run} = await setup(320, 180);
  const {frame, entries} = run();
  const passes = entries.filter((e) => e.type === 'compute' || e.type === 'render');
  assert.deepEqual(passes.map((p) => p.type), ['compute', 'render']);
  assert.ok(passes.every((p) => p.ended));
  const dispatches = passes[0].calls.filter((c) => c[0] === 'dispatch').map((c) => c.slice(1));
  const base = bloomBaseSize(320, 180);
  const g = (n) => Math.ceil(n / 8);
  const expected = [[g(320), g(180)], [1], [g(base[0]), g(base[1])]];
  for (let i = 1; i < BLOOM_LEVELS; i++) expected.push([g(mipSize(base, i)[0]), g(mipSize(base, i)[1])]);
  for (let i = BLOOM_LEVELS - 2; i >= 0; i--) expected.push([g(mipSize(base, i)[0]), g(mipSize(base, i)[1])]);
  assert.deepEqual(dispatches, expected);
  assert.deepEqual(passes[1].desc.colorAttachments[0].view, frame.output);
  assert.deepEqual(passes[1].calls.find((c) => c[0] === 'draw'), ['draw', 3]);
  assert.equal(frame.presented, true);
  // TAA reads hdr, depth and motion and writes the frame's history; tone reads that same history.
  const taa = groupResources(passes[0], 'resolve', 3);
  assert.equal(taa[1], targets.get('hdr').view);
  assert.equal(taa[2], targets.get('depth').view);
  assert.equal(taa[3], targets.get('motion').view);
  const tone = passes[1].calls.find((c) => c[0] === 'setBindGroup' && c[1] === 3)[2].d.entries;
  assert.equal(tone.find((e) => e.binding === 1).resource, taa[5]);
  // Every compute and render pipeline compiled from the three post shaders, with entry points that exist.
  const shaders = device.log.filter((e) => e.type === 'shader').map((e) => e.d.label);
  assert.deepEqual(shaders.sort(), ['vt:post:bloom', 'vt:post:taa', 'vt:post:tonemap']);
});

test('nothing drew HDR: no GPU work, no present, and the history is dropped', async () => {
  const {run} = await setup();
  run();
  const empty = run({hdr: false});
  assert.equal(empty.entries.some((e) => e.type === 'compute' || e.type === 'render'), false);
  assert.equal(empty.frame.presented, undefined);
  assert.equal(run().flags[1], 1, 'history dropped after a frame without HDR');
});

test('TAA history ping-pongs between historyA and historyB, and resets on cuts and resize', async () => {
  const {targets, pass, run} = await setup();
  const A = targets.get('historyA').view, B = targets.get('historyB').view;
  const writes = [], reads = [], drops = [];
  for (let i = 0; i < 4; i++) {
    const {entries, flags} = run();
    const taa = groupResources(entries.find((e) => e.type === 'compute'), 'resolve', 3);
    writes.push(taa[5]); reads.push(taa[4]); drops.push(flags[1]);
  }
  assert.deepEqual(writes, [A, B, A, B]);
  assert.deepEqual(reads, [B, A, B, A]);
  assert.deepEqual(drops, [1, 0, 0, 0], 'first frame has no history');
  assert.equal(run({historyReset: true}).flags[1], 1, 'camera cut drops history');
  assert.equal(run().flags[1], 0);
  pass.resize(320, 180);
  assert.equal(run().flags[1], 1, 'resize drops history');
  assert.equal(run({position: [100, 2, 0]}).flags[3], 1, 'a teleport snaps exposure');
  assert.equal(run({position: [100.5, 2, 0]}).flags[3], 0);
});

test('postState and packPost: frame time, flags and ?aa=off', () => {
  const memo = {lastTime: null, lastPosition: null, historyValid: true, count: 7};
  const first = postState({time: 10, camera: {position: [1, 2, 3], prevPosition: [1, 2, 2]}}, memo);
  assert.equal(first.dt, 0);
  assert.deepEqual(first.cameraDelta, [0, 0, 1]);
  const second = postState({time: 12, camera: {position: [1, 2, 3]}}, memo, {aaOff: true, encodeSrgb: false});
  assert.equal(second.dt, 0.25, 'long stalls clamp the adaptation step');
  const bytes = packPost(second);
  assert.equal(bytes.byteLength, POST_BYTES);
  assert.deepEqual([...new Uint32Array(bytes, 16, 4)], [7, 0, 1, 0]);
  assert.equal(new Float32Array(bytes)[3], 0.25);
  assert.equal(new Float32Array(bytes)[8], 0);
  assert.equal(aaOffFrom('?aa=off&cam=1'), true);
  assert.equal(aaOffFrom('?aa=on'), false);
  assert.equal(aaOffFrom(''), false);
});

test('AgX: grey ramp rises monotonically, outputs stay in [0, 1], hues stay in gamut', () => {
  let prev = -1;
  for (let ev = -14; ev <= 8; ev += 0.05) {
    const v = 0.18 * 2 ** ev;
    const [r, g, b] = agx([v, v, v]);
    assert.ok(Math.abs(r - g) < 1e-3 && Math.abs(g - b) < 1e-3, `grey stays neutral at ${ev} EV`);
    assert.ok(g >= prev - 1e-9, `monotonic at ${ev} EV`);
    prev = g;
  }
  const mid = agx([0.18, 0.18, 0.18])[1];
  assert.ok(mid > 0.12 && mid < 0.30, `middle grey maps to a mid display value (${mid})`);
  assert.ok(agx([1000, 1000, 1000])[1] > 0.95, 'highlights roll off to white');
  for (const c of [[50, 0, 0], [0, 50, 0], [0, 0, 50], [10, 3, 0], [0.01, 0.2, 5], [-1, 2, 0.5]]) {
    for (const v of agx(c)) assert.ok(v >= 0 && v <= 1 && Number.isFinite(v), `in gamut for ${c}`);
  }
  // Bright saturated light desaturates toward white instead of clipping to a pure primary.
  const [r, g, b] = agx([200, 0, 0]);
  assert.ok(r > 0.9 && g > 0.05 && b > 0.05);
});

test('AgX LUT: deterministic, float16 encoded, trilinear lookup matches the analytic curve', () => {
  const lut = buildAgxLut();
  assert.equal(lut.size, AGX_LUT_SIZE);
  assert.equal(lut.half.length, AGX_LUT_SIZE ** 3 * 4);
  assert.deepEqual(buildAgxLut(8).half, buildAgxLut(8).half);
  const n = lut.size;
  const fetch = (r, g, b, ch) => lut.values[((b * n + g) * n + r) * 4 + ch];
  const sample = (rgb) => {
    const p = rgb.map((c) => agxShaper(c) * (n - 1));
    const i = p.map((x) => Math.min(n - 2, Math.floor(x)));
    const f = p.map((x, k) => x - i[k]);
    return [0, 1, 2].map((ch) => {
      let s = 0;
      for (let k = 0; k < 8; k++) {
        const o = [k & 1, (k >> 1) & 1, k >> 2];
        const w = o.reduce((a, bit, j) => a * (bit ? f[j] : 1 - f[j]), 1);
        s += w * fetch(i[0] + o[0], i[1] + o[1], i[2] + o[2], ch);
      }
      return s;
    });
  };
  let worst = 0;
  for (const rgb of [[0.18, 0.18, 0.18], [1, 0.5, 0.2], [0.02, 0.03, 0.05], [5, 4, 3], [0.3, 2, 0.1], [12, 1, 0.4]]) {
    const want = agx(rgb), got = sample(rgb);
    for (let k = 0; k < 3; k++) worst = Math.max(worst, Math.abs(want[k] - got[k]));
  }
  assert.ok(worst < 0.01, `LUT error ${worst}`);
});

test('toHalf: exact for representable values, rounds and saturates', () => {
  assert.equal(toHalf(0), 0);
  assert.equal(toHalf(1), 0x3c00);
  assert.equal(toHalf(-2), 0xc000);
  assert.equal(toHalf(0.5), 0x3800);
  assert.equal(toHalf(65504), 0x7bff);
  assert.equal(toHalf(1e6), 0x7c00);
  assert.equal(toHalf(2 ** -24), 1);
  assert.equal(toHalf(1 + 2 ** -11 + 2 ** -12), 0x3c01, 'rounds up past half an ulp');
});

// --- exposure meter: a CPU model of tonemap.wgsl meter(), driven by the shader's own constants ---------------

const wgslConst = (src, name) => {
  const m = src.match(new RegExp(`const\\s+${name}\\s*:\\s*\\w+\\s*=\\s*(?:vec2f\\()?([-\\d.e]+)u?(?:,\\s*([-\\d.e]+))?`));
  assert.ok(m, `${name} declared`);
  return m[2] === undefined ? Number(m[1]) : [Number(m[1]), Number(m[2])];
};

test('WGSL constants match passes/post.js', async () => {
  const tone = await readShader('tonemap');
  assert.equal(wgslConst(tone, 'AGX_MIN_EV'), AGX_MIN_EV);
  assert.equal(wgslConst(tone, 'AGX_MAX_EV'), AGX_MAX_EV);
  assert.equal(wgslConst(tone, 'AGX_LUT_SIZE'), AGX_LUT_SIZE);
  assert.equal(wgslConst(tone, 'BLOOM_LEVELS'), BLOOM_LEVELS);
  assert.equal(wgslConst(tone, 'METER_BINS'), 96);
  assert.match(tone, /array<atomic<u32>, 96>/);
});

test('exposure: the meter converges, day stays brighter than night, and dark scenes adapt slower', async () => {
  const tone = await readShader('tonemap');
  const C = Object.fromEntries(['METER_BINS', 'METER_BINS_PER_STOP', 'METER_EV_MIN', 'METER_TRIM_LOW', 'METER_TRIM_HIGH',
    'METER_KEY', 'METER_COMPENSATION', 'METER_EV_RANGE', 'METER_BRIGHTEN_RATE', 'METER_DARKEN_RATE'].map((k) => [k, wgslConst(tone, k)]));
  // Scene: log2 luminances, 75 % around the key, 10 % black doorways, 15 % sky.
  const scene = (key) => Array.from({length: 1000}, (_, i) => key + (i < 750 ? (i % 7 - 3) * 0.3 : i < 850 ? -4 : 3));
  const measure = (evs) => {
    const bins = new Array(C.METER_BINS).fill(0);
    for (const ev of evs) bins[Math.min(C.METER_BINS - 1, Math.max(0, Math.floor((ev - C.METER_EV_MIN) * C.METER_BINS_PER_STOP)))]++;
    let before = 0, sum = 0, accepted = 0;
    bins.forEach((count, b) => {
      const after = before + count;
      const take = Math.max(0, Math.min(evs.length * C.METER_TRIM_HIGH, after) - Math.max(evs.length * C.METER_TRIM_LOW, before));
      sum += take * ((b + 0.5) / C.METER_BINS_PER_STOP + C.METER_EV_MIN);
      accepted += take;
      before = after;
    });
    return sum / Math.max(accepted, 1);
  };
  const goalFor = (key) => Math.min(C.METER_EV_RANGE[1], Math.max(C.METER_EV_RANGE[0],
    (Math.log2(C.METER_KEY) - measure(scene(key))) * C.METER_COMPENSATION));
  const adapt = (ev, key, seconds) => {
    const goal = goalFor(key);
    for (let t = 0; t < seconds; t += 1 / 60) {
      const rate = goal > ev ? C.METER_BRIGHTEN_RATE : C.METER_DARKEN_RATE;
      ev += (goal - ev) * (1 - Math.exp(-rate / 60));
    }
    return ev;
  };
  const day = Math.log2(0.18) + 2, night = Math.log2(0.18) - 6;
  // The trimmed mean ignores the sky and the black doorways: it lands within a bin of the bulk of the scene.
  assert.ok(Math.abs(measure(scene(day)) - day) < 0.4);
  const dayEv = adapt(0, day, 5), nightEv = adapt(dayEv, night, 5);
  assert.ok(Math.abs(dayEv - goalFor(day)) < 0.01, 'converges in daylight');
  assert.ok(Math.abs(nightEv - goalFor(night)) < 0.05, 'converges at night');
  assert.ok(day + dayEv > night + nightEv + 1, 'night still exposes darker than day');
  assert.ok(nightEv > dayEv, 'the camera opens up at night');
  const brighten = adapt(dayEv, night, 0.5) - dayEv, darken = adapt(nightEv, day, 0.5) - nightEv;
  assert.ok(Math.abs(darken) > Math.abs(brighten), 'stops down faster than it opens up');
});

test('bloom and night exposure caps stay restrained to prevent blown-out night halos', async () => {
  const bloom = await readShader('bloom');
  const tone = await readShader('tonemap');
  assert.ok(wgslConst(bloom, 'BLOOM_THRESHOLD') >= 2.0, 'threshold above normal roads and facades');
  assert.ok(wgslConst(bloom, 'BLOOM_CAP') > 0 && wgslConst(bloom, 'BLOOM_CAP') <= 12.0, 'soft highlight cap in prefilter');
  assert.ok(wgslConst(tone, 'BLOOM_MIX') <= 0.25, 'tasteful filmic bloom mix');
  assert.ok(wgslConst(tone, 'METER_EV_RANGE')[1] <= 1.5, 'night auto-exposure stays moody');
});
