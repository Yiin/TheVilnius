// GPU visibility (bead P3-01): frustum planes, screen-space-error LOD, Hi-Z mip sizes and odd-size footprints,
// indirect layout and bin partition, the history-reset bypass, WGSL mirrors, and the pass on a fake device.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {BIN, INDIRECT_ARGS_BYTES, STRUCTS} from '../src/webgpu/engine/contract.js';
import {createCamera} from '../src/webgpu/engine/camera.js';
import {createShaderLib, stripComments} from '../src/webgpu/engine/shader-lib.js';
import {
  CNT, COUNTER_WORDS, PARAMS_BYTES, REGIONS, STATS, WORKGROUP, binSlots, bufferSizes, counterStats, createPass,
  frustumPlanes, hizFootprint, hizSize, hizUsable, lodVisible, mipSize, packParams, pixelsPerMetre, sphereInFrustum,
} from '../src/webgpu/passes/cull.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};

// Camera at the origin looking down world -Z (identity rotation), 1920x1080, 60 degree vertical FOV.
const camera = (overrides = {}) => createCamera().update({position: [0, 0, 0], world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  fovY: Math.PI / 3, aspect: 1920 / 1080, near: 0.5, width: 1920, height: 1080, jitter: false, ...overrides});

// --- frustum and LOD ----------------------------------------------------------------------------------------

test('frustum planes keep what is in front and reject what is behind, beside or before the near plane', () => {
  const planes = frustumPlanes(camera().viewProjNoJitter);
  for (let i = 0; i < 5; i++) {
    const n = planes.subarray(i * 4, i * 4 + 3);
    assert.ok(Math.abs(Math.hypot(...n) - 1) < 1e-6, `plane ${i} has a unit normal`);
  }
  assert.deepEqual([...planes.subarray(20, 24)], [0, 0, 0, 1], 'the infinite far plane passes everything');
  assert.ok(sphereInFrustum(planes, [0, 0, -50], 1));
  assert.ok(sphereInFrustum(planes, [0, 0, -1e6], 1), 'no far clip');
  assert.ok(!sphereInFrustum(planes, [0, 0, 50], 1), 'behind the camera');
  assert.ok(!sphereInFrustum(planes, [0, 0, -0.2], 0.1), 'in front of the near plane');
  assert.ok(sphereInFrustum(planes, [0, 0, -0.2], 0.5), 'straddles the near plane');
  // Half-width at depth 100: tan(30 deg) * aspect * 100 = 102.6 m.
  assert.ok(!sphereInFrustum(planes, [110, 0, -100], 5), 'right of the view');
  assert.ok(sphereInFrustum(planes, [110, 0, -100], 9), 'touches the right plane');
  assert.ok(!sphereInFrustum(planes, [0, -70, -100], 5), 'below the view');
});

test('screen-space-error LOD: a proxy and its detail with one centre never both draw and never both vanish', () => {
  const ppm = pixelsPerMetre(camera().proj, 1080);
  assert.ok(Math.abs(ppm - 1080 / 2 / Math.tan(Math.PI / 6)) < 1e-6);
  for (const distance of [1, 10, 100, 935, 936, 1000, 10000]) {
    const proxy = lodVisible(1, distance, ppm, 0.5), detail = lodVisible(-1, distance, ppm, 0.5);
    assert.notEqual(proxy, detail, `exactly one draws at ${distance} m`);
  }
  assert.ok(lodVisible(1, 2000, ppm, 0.5) && !lodVisible(1, 100, ppm, 0.5), 'a 1 m proxy draws only far away');
  assert.ok(lodVisible(0, 1, ppm, 0.5) && lodVisible(0, 1e9, ppm, 0.5), 'lodError 0 always draws');
});

// --- Hi-Z sizes and footprints ------------------------------------------------------------------------------

test('Hi-Z level 0 halves the depth target with floor and the chain reaches 1x1', () => {
  assert.deepEqual(hizSize(1920, 1080), {width: 960, height: 540, mips: 10});
  assert.deepEqual(hizSize(1921, 1081), {width: 960, height: 540, mips: 10});
  assert.deepEqual(hizSize(1366, 768), {width: 683, height: 384, mips: 10});
  assert.deepEqual(hizSize(3, 3), {width: 1, height: 1, mips: 1});
  assert.deepEqual(hizSize(1, 1), {width: 1, height: 1, mips: 1});
  assert.deepEqual(hizSize(2, 9), {width: 1, height: 4, mips: 3});
  const {width, height, mips} = hizSize(1366, 768);
  assert.deepEqual(mipSize(width, height, mips - 1), [1, 1]);
  assert.deepEqual(mipSize(width, height, 1), [341, 192]);
});

test('odd source sizes reduce 3 taps, even sizes 2, never past the edge', () => {
  assert.deepEqual(hizFootprint(0, 4), [0, 1]);
  assert.deepEqual(hizFootprint(1, 4), [2, 3]);
  assert.deepEqual(hizFootprint(0, 5), [0, 2]);
  assert.deepEqual(hizFootprint(1, 5), [2, 4]);
  assert.deepEqual(hizFootprint(0, 1), [0, 0]);
  assert.deepEqual(hizFootprint(0, 3), [0, 2]);
});

// Reduce a depth image the way hiz.wgsl does, then check every pyramid texel the cull samples for a UV holds a
// depth no nearer than any depth pixel at that UV: a gap next to a thin spire is never lost.
function pyramid(depth, w, h) {
  const levels = [];
  let src = {data: depth, w, h};
  const {width, height, mips} = hizSize(w, h);
  for (let l = 0; l < mips; l++) {
    const [dw, dh] = mipSize(width, height, l);
    const data = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      for (let x = 0; x < dw; x++) {
        const [x0, x1] = hizFootprint(x, src.w), [y0, y1] = hizFootprint(y, src.h);
        let m = 1;
        for (let sy = y0; sy <= y1; sy++) for (let sx = x0; sx <= x1; sx++) m = Math.min(m, src.data[sy * src.w + sx]);
        data[y * dw + x] = m;
      }
    }
    src = {data, w: dw, h: dh};
    levels.push(src);
  }
  return levels;
}

test('every Hi-Z texel covers every depth pixel that maps onto it, for odd and even sizes', () => {
  let seed = 7;
  const rand = () => ((seed = (seed * 1103515245 + 12345) >>> 0) / 2 ** 32);
  for (const [w, h] of [[37, 23], [64, 32], [33, 1], [5, 7], [99, 54]]) {
    const depth = Float32Array.from({length: w * h}, () => 0.2 + 0.8 * rand());
    const levels = pyramid(depth, w, h);
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const d = depth[y * w + x];
        for (const [u, v] of [[x / w, y / h], [(x + 0.999) / w, (y + 0.999) / h]]) {
          for (const level of levels) {
            const tx = Math.min(Math.floor(u * level.w), level.w - 1), ty = Math.min(Math.floor(v * level.h), level.h - 1);
            assert.ok(level.data[ty * level.w + tx] <= d, `${w}x${h} pixel ${x},${y} level ${level.w}x${level.h}`);
          }
        }
      }
    }
  }
});

// --- layouts and WGSL mirrors -------------------------------------------------------------------------------

test('indirect args are 20 B and each region splits into disjoint bin ranges', () => {
  assert.equal(INDIRECT_ARGS_BYTES, 20);
  assert.equal(STRUCTS.DrawIndexedIndirectArgs.size, 20);
  const binStart = [0, 4, 10, 10, 12, 15, 16];
  const seen = new Set();
  for (const region of REGIONS) {
    for (let bin = 0; bin < BIN.COUNT; bin++) {
      const {first, count} = binSlots(region, bin, 16, binStart);
      for (let s = first; s < first + count; s++) {
        assert.ok(!seen.has(s), `slot ${s} used once`);
        seen.add(s);
      }
    }
  }
  assert.equal(seen.size, 3 * 16);
  assert.equal(Math.max(...seen), 47);
  assert.deepEqual(binSlots('late', 1, 16, binStart), {first: 20, count: 6});
  assert.throws(() => binSlots('mirror', 0, 16, binStart), /unknown region/);
  assert.deepEqual(bufferSizes(1000, 3000), {indirect: 60000, visibleIds: 48000, candidates: 4000});
});

test('cull.wgsl counters, flags and params match the JS mirror', async () => {
  const wgsl = stripComments(await readShader('cull'));
  const u32 = (name) => Number(wgsl.match(new RegExp(`const ${name}\\s*:\\s*u32\\s*=\\s*(\\d+)u`))[1]);
  assert.deepEqual([u32('CNT_EARLY'), u32('CNT_LATE'), u32('CNT_SHADOW'), u32('CNT_CURSOR'), u32('CNT_SHADOW_CUR'),
    u32('CNT_CANDIDATES'), u32('CNT_STATS')], [CNT.EARLY, CNT.LATE, CNT.SHADOW, CNT.CURSOR, CNT.SHADOW_CURSOR, CNT.CANDIDATES, CNT.STATS]);
  assert.equal(u32('STAT_WORDS'), STATS.length);
  assert.equal(u32('COUNTER_WORDS'), COUNTER_WORDS);
  assert.ok(CNT.STATS + STATS.length <= COUNTER_WORDS);
  assert.equal(u32('CULL_FLAG_HIZ'), 1);
  assert.equal(u32('STAT_TRIS'), STATS.indexOf('triangles'));
  // CullParams: 2 mat4 + 6 planes + 2 binStart vec4 + screen + lod + counts.
  assert.equal(PARAMS_BYTES, 2 * 64 + 6 * 16 + 2 * 16 + 3 * 16);
  for (const ep of ['cullEarly', 'cullLate']) assert.match(wgsl, new RegExp(`@compute @workgroup_size\\(${WORKGROUP}\\)\\s*fn ${ep}\\(`));
  const hiz = stripComments(await readShader('hiz'));
  for (const ep of ['hizFromDepth', 'hizReduce']) assert.match(hiz, new RegExp(`@compute @workgroup_size\\(8, 8\\)\\s*fn ${ep}\\(`));
});

// Tint rejects a module-scope name declared twice; cull.wgsl is composed after common.wgsl (Chrome caught visibleIds).
test('cull.wgsl declares no module-scope name that common.wgsl already declares', async () => {
  const names = (src) => new Set([...stripComments(src).matchAll(/^(?:@[^\n]*?\s)?(?:var(?:<[^>]*>)?|const|override|fn|struct|alias)\s+([A-Za-z_]\w*)/gm)].map((m) => m[1]));
  const common = names(await readShader('common'));
  const clash = [...names(await readShader('cull'))].filter((n) => common.has(n));
  assert.deepEqual(clash, []);
  assert.ok(common.has('visibleIds') && common.has('drawRecords'), 'the scan finds common.wgsl bindings');
});

test('packParams writes matrices, planes, bins and counts at the WGSL offsets', () => {
  const cam = camera();
  const buf = packParams(cam, {recordCount: 16, binStart: [0, 4, 10, 10, 12, 15, 16], pairCap: 40, width: 1920, height: 1080, mips: 10, hiz: true});
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  assert.equal(buf.byteLength, PARAMS_BYTES);
  assert.deepEqual([...f32.subarray(0, 16)], [...Float32Array.from(cam.viewProjNoJitter)]);
  assert.deepEqual([...f32.subarray(32, 56)], [...frustumPlanes(cam.viewProjNoJitter)]);
  assert.deepEqual([...u32.subarray(56, 64)], [0, 4, 10, 10, 12, 15, 16, 0]);
  assert.equal(f32[66], Math.fround(1 / 1920));
  assert.equal(f32[70], Math.fround(0.5), 'near');
  assert.deepEqual([...u32.subarray(72, 76)], [16, 40, 1, 10]);
  assert.equal(new Uint32Array(packParams(cam, {recordCount: 1, binStart: [0, 1, 1, 1, 1, 1, 1], pairCap: 1, width: 4, height: 4, mips: 2, hiz: false}))[74], 0);
});

test('phase 1 skips the old pyramid on frame 0, camera cuts and frames without one', () => {
  assert.equal(hizUsable({frameIndex: 0, historyReset: false, hizValid: true}), false);
  assert.equal(hizUsable({frameIndex: 5, historyReset: true, hizValid: true}), false);
  assert.equal(hizUsable({frameIndex: 5, historyReset: false, hizValid: false}), false);
  assert.equal(hizUsable({frameIndex: 5, historyReset: false, hizValid: true}), true);
});

test('counterStats sums bins and names the stat words', () => {
  const words = new Uint32Array(COUNTER_WORDS);
  words.set([3, 4, 0, 0, 1, 0], CNT.EARLY);
  words.set([1, 1, 0, 0, 0, 0], CNT.LATE);
  words.set([9, 9, 0, 0, 0, 0], CNT.SHADOW);
  words[CNT.CANDIDATES] = 5;
  words.set([20, 2, 6, 5, 2, 3, 0, 12345], CNT.STATS);
  assert.deepEqual(counterStats(words), {submitted: 20, lodCulled: 2, frustumCulled: 6, occluded: 5, late: 2, hidden: 3,
    overflow: 0, triangles: 12345, visible: 8, lateDraws: 2, shadow: 18, candidates: 5});
});

// --- the pass on a fake device ------------------------------------------------------------------------------

function fakeGpu() {
  const log = [];
  const object = (kind) => (d = {}) => ({kind, ...d});
  const device = {
    log,
    features: new Set(['indirect-first-instance']),
    createBuffer: ({size, label, usage}) => ({size, label, usage, destroyed: false, destroy() { this.destroyed = true; },
      mapAsync: () => Promise.resolve(), getMappedRange: () => new Uint32Array(COUNTER_WORDS).buffer, unmap() {}}),
    createTexture: (d) => ({...d, destroyed: false, destroy() { this.destroyed = true; },
      createView: (v = {}) => ({view: d.label, ...v})}),
    createShaderModule: object('module'),
    createBindGroupLayout: object('layout'),
    createPipelineLayout: object('pipelineLayout'),
    createComputePipeline: (d) => ({entryPoint: d.compute.entryPoint}),
    createBindGroup: object('group'),
    createRenderBundleEncoder: (d) => {
      const calls = [];
      return {calls, descriptor: d, drawIndexedIndirect: (b, offset) => calls.push(offset), finish: () => ({calls, label: d.label})};
    },
    queue: {writeBuffer: (buffer, offset, data) => log.push(['write', buffer.label, data.byteLength])},
  };
  const encoder = () => {
    const calls = [];
    return {calls,
      clearBuffer: (b, offset, size) => calls.push(['clear', b.label, size]),
      copyBufferToBuffer: (a, ao, b) => calls.push(['copy', a.label, b.label]),
      beginComputePass: (d) => {
        calls.push(['begin', d.label]);
        return {setBindGroup: () => {}, setPipeline: (p) => calls.push(['pipeline', p.entryPoint]),
          dispatchWorkgroups: (...n) => calls.push(['dispatch', ...n]), end: () => calls.push(['end'])};
      }};
  };
  return {device, encoder};
}

async function makePass() {
  const {device, encoder} = fakeGpu();
  let generation = 0;
  const targets = {width: 1920, height: 1080, get generation() { return generation; }, bump() { generation++; },
    get: (name) => ({view: {target: name, generation}})};
  const counters = {};
  const profiler = {setCounter: (k, v) => { counters[k] = v; }};
  const shaders = createShaderLib({read: readShader, log: {error() {}, warn() {}}});
  await shaders.load();
  const scene = {};
  const pass = await createPass({device, profiler, shaders, targets, scene});
  const drawBuffers = {records: device.createBuffer({label: 'records', size: 64 * 200}),
    origins: device.createBuffer({label: 'origins', size: 32 * 200}), recordCount: 200, instanceCount: 50,
    binStart: [0, 120, 190, 190, 200, 200, 200], generation: 1};
  return {device, encoder, targets, counters, pass, scene, drawBuffers};
}

const frameOf = (index, scene, {historyReset = false, depth = true} = {}) => ({
  index, scene, camera: camera(), historyReset, wrote: new Set(depth ? ['depth'] : [])});
const dispatches = (calls) => calls.filter((c) => c[0] === 'pipeline' || c[0] === 'dispatch');

test('createPass is null without compute or shaders', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {}}), null);
  assert.equal(createPass({device: {createComputePipeline() {}}}), null);
});

test('the pass culls in two phases, rebuilds Hi-Z between them, and bypasses the old pyramid on cuts', async () => {
  const {device, encoder, counters, pass, scene, drawBuffers} = await makePass();
  assert.equal(pass.name, 'cull');
  assert.equal(pass.budgetMs.rtx5090, 0.45);
  assert.deepEqual(pass.hiz.size, {width: 960, height: 540, mips: 10});

  // Nothing resident: inactive, nothing encoded.
  pass.prepare(frameOf(0, scene));
  assert.equal(pass.active, false);
  const idle = encoder();
  pass.encode(idle);
  pass.encodeLate(idle, frameOf(0, scene));
  assert.deepEqual(idle.calls, []);

  // Frame 0: phase 1 without occlusion, Hi-Z built, no phase 2.
  scene.drawBuffers = drawBuffers;
  pass.prepare(frameOf(0, scene));
  assert.ok(pass.active);
  assert.equal(pass.occlusion, false);
  assert.equal(counters['cull.hizBypass'], 1);
  const vis = scene.visibility;
  assert.equal(vis.recordCount, 200);
  assert.equal(vis.pairCap, 250);
  assert.equal(vis.firstInstance, true);
  assert.equal(vis.indirect.size, 3 * 200 * 20);
  assert.equal(vis.regionOffset('late'), 200 * 20);
  assert.ok(device.log.some((w) => w[1] === 'vt:cull:params' && w[2] === PARAMS_BYTES));
  let enc = encoder();
  pass.encode(enc);
  assert.deepEqual(enc.calls.slice(0, 2), [['clear', 'vt:cull:counters', undefined], ['clear', 'vt:cull:indirect', 3 * 200 * 20]]);
  assert.deepEqual(dispatches(enc.calls), [['pipeline', 'cullEarly'], ['dispatch', Math.ceil(200 / 64)]]);
  enc = encoder();
  pass.encodeLate(enc, frameOf(0, scene));
  const hizCalls = dispatches(enc.calls);
  assert.deepEqual(hizCalls.slice(0, 4), [['pipeline', 'hizFromDepth'], ['dispatch', 120, 68], ['pipeline', 'hizReduce'], ['dispatch', 60, 34]]);
  assert.equal(hizCalls.filter((c) => c[0] === 'dispatch').length, 10, 'one dispatch per mip');
  assert.ok(!hizCalls.some((c) => c[1] === 'cullLate'), 'no candidates without the old pyramid');
  assert.ok(enc.calls.some((c) => c[0] === 'copy' && c[2] === 'vt:cull:readback-0'));

  // Frame 1: the pyramid from frame 0 is trusted; phase 2 runs after the rebuild.
  pass.prepare(frameOf(1, scene));
  assert.equal(pass.occlusion, true);
  assert.equal(scene.visibility, vis, 'same residency keeps the published view');
  enc = encoder();
  pass.encodeLate(enc, frameOf(1, scene));
  const late = dispatches(enc.calls);
  assert.deepEqual(late.slice(-2), [['pipeline', 'cullLate'], ['dispatch', Math.ceil(200 / 64)]]);
  assert.ok(late.findIndex((c) => c[1] === 'hizReduce') < late.findIndex((c) => c[1] === 'cullLate'), 'Hi-Z before phase 2');

  // A camera cut draws everything frustum-visible at once.
  pass.prepare(frameOf(2, scene, {historyReset: true}));
  assert.equal(pass.occlusion, false);
  enc = encoder();
  pass.encodeLate(enc, frameOf(2, scene, {historyReset: true}));
  assert.ok(!dispatches(enc.calls).some((c) => c[1] === 'cullLate'));

  // A frame that drew no depth leaves no pyramid for the next one.
  pass.prepare(frameOf(3, scene));
  enc = encoder();
  pass.encodeLate(enc, frameOf(3, scene, {depth: false}));
  assert.deepEqual(dispatches(enc.calls), []);
  pass.prepare(frameOf(4, scene));
  assert.equal(pass.occlusion, false);
});

test('resize reallocates the pyramid and drops it as history', async () => {
  const {pass, scene, drawBuffers, encoder} = await makePass();
  scene.drawBuffers = drawBuffers;
  pass.prepare(frameOf(0, scene));
  pass.encodeLate(encoder(), frameOf(0, scene));
  const old = pass.hiz.texture;
  pass.resize(1281, 721);
  assert.ok(old.destroyed);
  assert.deepEqual(pass.hiz.size, {width: 640, height: 360, mips: 10});
  assert.equal(pass.hiz.texture.mipLevelCount, 10);
  pass.prepare(frameOf(1, scene));
  assert.equal(pass.occlusion, false, 'a fresh pyramid is not history');
  pass.resize(1281, 721);
  assert.equal(pass.hiz.size.width, 640, 'same size keeps the pyramid');
});

test('bundles issue one indirect draw per bin slot, cache, and re-record on residency changes', async () => {
  const {pass, scene, drawBuffers} = await makePass();
  scene.drawBuffers = drawBuffers;
  pass.prepare(frameOf(0, scene));
  let setups = 0;
  const options = (region, bin) => ({region, bin, key: 'k', descriptor: {colorFormats: ['rgba16float'], depthStencilFormat: 'depth32float'},
    setup: () => { setups++; }});
  const early = scene.visibility.bundle(options('early', 0));
  assert.deepEqual(early.calls, Array.from({length: 120}, (_, s) => s * 20));
  assert.equal(scene.visibility.bundle(options('early', 0)), early, 'cached');
  const late = scene.visibility.bundle(options('late', 1));
  assert.deepEqual(late.calls, Array.from({length: 70}, (_, s) => (200 + 120 + s) * 20));
  const shadow = scene.visibility.bundle(options('shadow', 3));
  assert.deepEqual(shadow.calls, Array.from({length: 10}, (_, s) => (400 + 190 + s) * 20));
  assert.equal(setups, 3);

  const generation = scene.visibility.generation;
  scene.drawBuffers = {...drawBuffers, generation: 2, binStart: [0, 100, 190, 190, 200, 200, 200]};
  pass.prepare(frameOf(1, scene));
  assert.equal(scene.visibility.generation, generation + 1);
  assert.equal(scene.visibility.bundle(options('early', 0)).calls.length, 100, 're-recorded');

  // Growth reallocates the buffers and republishes.
  const indirect = scene.visibility.indirect;
  scene.drawBuffers = {...drawBuffers, recordCount: 400, binStart: [0, 400, 400, 400, 400, 400, 400]};
  pass.prepare(frameOf(2, scene));
  assert.ok(indirect.destroyed);
  assert.equal(scene.visibility.indirect.size, 3 * 400 * 20);
  pass.dispose();
  assert.equal(scene.visibility, null);
});

test('large instanced scenes enable parallel cullExpand dispatch and workgroup-shared compaction', async () => {
  const wgsl = stripComments(await readShader('cull'));
  assert.match(wgsl, /@compute @workgroup_size\(256\)\s*fn cullExpand\(/);
  assert.match(wgsl, /var<workgroup> wgBinCount/);
  assert.match(wgsl, /candidates\[cull\.counts\.x \+ id\]/);

  const {encoder, pass, scene, drawBuffers} = await makePass();
  scene.drawBuffers = {...drawBuffers, instanceCount: 50000, generation: 2};
  pass.prepare(frameOf(0, scene));
  const enc = encoder();
  pass.encode(enc);
  const d = dispatches(enc.calls);
  assert.equal(d.length, 4, 'cullEarly + cullExpand in one compute pass');
  assert.deepEqual(d.slice(0, 2), [['pipeline', 'cullEarly'], ['dispatch', Math.ceil(200 / 64)]]);
  assert.equal(d[2][1], 'cullExpand');
  assert.ok(d[3][1] >= 1 && d[3][1] <= 512);
  pass.dispose();
});
