// Fog pass (bead P4-11): presets, uniform packing, slice mapping, WGSL layout and per-frame encoding.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {vram} from '../src/webgpu/engine/device.js';
import {directionFrom} from '../src/webgpu/passes/sky.js';
import {
  createPass, depthSlice, fogPreset, packFogParams, seasonOf, sliceDepth, sliceJitter,
  DISPATCH, FOG_FAR_M, FOG_NEAR_M, FOG_PARAMS_BYTES, FOG_VRAM_LABEL, FROXEL_GRID, FROXEL_VOLUME_BYTES, HISTORY_WEIGHT,
  WORKGROUP,
} from '../src/webgpu/passes/fog.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps * Math.max(1, Math.abs(b));

function fakeDevice() {
  const log = [];
  const pass = (type, d) => {
    const entry = {type, d, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), draw: rec('draw'),
      dispatchWorkgroups: rec('dispatch'), end() {}};
  };
  const pipeline = (d) => ({d, getBindGroupLayout: (i) => ({i})});
  return {
    log,
    createShaderModule: (d) => ({d}),
    createComputePipeline: (d) => { log.push({type: 'compute-pipeline', d}); return pipeline(d); },
    createRenderPipeline: (d) => { log.push({type: 'render-pipeline', d}); return pipeline(d); },
    createBindGroup: (d) => ({d}),
    createSampler: (d) => ({d}),
    createBuffer: (d) => ({...d, destroy() { this.destroyed = true; }}),
    createTexture: (desc) => ({desc, destroy() { this.destroyed = true; }, createView: () => ({desc})}),
    queue: {writeBuffer: (buffer, offset, data) => log.push({type: 'write', buffer, data: Float32Array.from(data)})},
    encoder: {beginComputePass: (d) => pass('compute', d), beginRenderPass: (d) => pass('render', d)},
  };
}

const sceneAt = (azimuth, elevation) => {
  const v = directionFrom(azimuth, elevation);
  const dome = {material: {uniforms: {sunDirection: {value: {x: v[0], y: v[1], z: v[2]}}}}};
  return {three: {getObjectByName: (n) => (n === 'Sky dome' ? dome : null)}, sun: {dir: v}};
};

const frameAt = (index, {scene = sceneAt(250, 8), wrote = ['hdr'], move = [0, 0, 0], reset = false} = {}) => ({
  index, scene, time: 10, season: 'autumn', uniforms: {frame: true}, stats: {calls: 0},
  wrote: new Set(wrote), historyReset: reset,
  camera: {cameraWorldHi: [0, 30, 0], cameraWorldLo: [0, 0, 0], position: move, prevPosition: [0, 0, 0]},
  attach: (name) => ({view: name}),
});

test('fog stays off without compute (stub contract and test fakes)', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}, shaders: {}}), null);
});

test('slice mapping is exponential, inverse of itself, and spans near..far', () => {
  assert.ok(close(sliceDepth(0), FOG_NEAR_M));
  assert.ok(close(sliceDepth(FROXEL_GRID[2]), FOG_FAR_M));
  for (const d of [1.5, 12, 80, 640, 2500]) assert.ok(close(sliceDepth(depthSlice(d)), d, 1e-9));
  // Each slice is the same ratio deeper than the last.
  const ratio = sliceDepth(1) / sliceDepth(0);
  assert.ok(close(sliceDepth(31) / sliceDepth(30), ratio, 1e-9));
});

test('slice jitter is the R1 sequence in 0..1 and covers a slice evenly in 10 frames', () => {
  const j = Array.from({length: 10}, (_, i) => sliceJitter(i));
  assert.ok(j.every((x) => x >= 0 && x < 1));
  const sorted = [...j].sort((a, b) => a - b);
  const gaps = sorted.slice(1).map((x, i) => x - sorted[i]);
  assert.ok(Math.max(...gaps) < 0.17, `largest gap ${Math.max(...gaps)}`);
});

test('seasons come from the URL date or the month', () => {
  assert.equal(seasonOf({search: '?date=2026-10-03'}), 'autumn');
  assert.equal(seasonOf({search: '?date=2026-01-15'}), 'winter');
  assert.equal(seasonOf({search: '?season=summer&date=2026-01-15'}), 'summer');
  assert.equal(seasonOf({month: 4}), 'spring');
  assert.equal(seasonOf({}), 'summer');
});

test('presets: morning mist is thickest, midday is crisp, golden hour has the strongest forward lobe', () => {
  const morning = fogPreset(directionFrom(100, 4));   // low sun in the east
  const midday = fogPreset(directionFrom(180, 55));
  const golden = fogPreset(directionFrom(260, 6));     // low sun in the west
  const night = fogPreset(directionFrom(0, -25));
  assert.ok(morning.mist > 5 * midday.mist, 'morning river mist');
  assert.ok(morning.mist > golden.mist && golden.mist > midday.mist);
  assert.ok(golden.haze > midday.haze, 'golden-hour haze carries the shafts');
  assert.ok(night.haze > midday.haze && night.mist > midday.mist, 'damp night air');
  assert.ok(close(golden.g, 0.72, 1e-3) && close(morning.g, 0.72, 0.02), `g ${golden.g}`);
  assert.ok(midday.g < 0.65);
  assert.equal(midday.lamps, 0);
  assert.equal(night.lamps, 1);
  const autumn = fogPreset(directionFrom(100, 4), 'autumn');
  assert.ok(autumn.mist > morning.mist && autumn.mistHeight > morning.mistHeight);
  assert.deepEqual(fogPreset(directionFrom(100, 4), 'no-such-season'), morning);
});

test('FogParams packs 8 vec4 (128 B) in fog.wgsl order', async () => {
  const wgsl = await readShader('fog');
  const struct = /struct FogParams \{([\s\S]*?)\}/.exec(wgsl)[1];
  const fields = [...struct.matchAll(/^\s*(\w+)\s*:\s*vec4f/gm)].map((m) => m[1]);
  assert.deepEqual(fields, ['sun', 'moon', 'medium', 'shape', 'scatter', 'grid', 'history', 'misc']);
  assert.equal(fields.length * 16, FOG_PARAMS_BYTES);

  const sun = directionFrom(260, 6);
  const preset = fogPreset(sun);
  const out = packFogParams({sources: {sun, moon: [0, 1, 0]}, preset, sky: {moonE: 0.05, altitudeKm: 0.2},
    jitter: 0.25, cameraMove: [1, 2, 3], historyWeight: HISTORY_WEIGHT, seconds: 3700});
  assert.equal(out.length * 4, FOG_PARAMS_BYTES);
  assert.ok(out[3] > 0, 'sun lights the fog above the horizon');
  assert.ok(close(out[8], preset.haze) && close(out[10], preset.mist));
  assert.ok(close(out[16], preset.g) && close(out[19], preset.lamps));
  assert.deepEqual([...out.slice(20, 24)].map((x) => +x.toFixed(4)),
    [FOG_NEAR_M, FOG_FAR_M, +Math.log(FOG_FAR_M / FOG_NEAR_M).toFixed(4), 0.25]);
  assert.deepEqual([...out.slice(24, 28)].map((x) => +x.toFixed(4)), [1, 2, 3, HISTORY_WEIGHT]);
  assert.equal(out[28], 100, 'wind clock wraps each hour');
  const below = packFogParams({sources: {sun: directionFrom(0, -10), moon: [0, 1, 0]}, preset, sky: {moonE: 0, altitudeKm: 0},
    jitter: 0, cameraMove: [0, 0, 0], historyWeight: 0, seconds: 0});
  assert.equal(below[3], 0, 'no sun below the horizon');
});

test('WGSL grid, workgroups and dispatches match fog.js and cover every froxel', async () => {
  const wgsl = await readShader('fog');
  const grid = /FOG_GRID = vec3u\((\d+)u, (\d+)u, (\d+)u\)/.exec(wgsl).slice(1).map(Number);
  assert.deepEqual(grid, [...FROXEL_GRID]);
  assert.deepEqual(FROXEL_GRID, [160, 90, 48]);
  assert.match(wgsl, /FOG_SLICES = 48\.0/);
  const sizes = [...wgsl.matchAll(/@workgroup_size\((\d+), (\d+), (\d+)\)\s*fn (\w+)/g)]
    .map((m) => [m[4], m.slice(1, 4).map(Number)]);
  assert.deepEqual(sizes, [['injectMain', [...WORKGROUP]], ['accumulateMain', [...WORKGROUP]]]);
  for (let a = 0; a < 3; a++) assert.ok(DISPATCH.inject[a] * WORKGROUP[a] >= FROXEL_GRID[a]);
  for (let a = 0; a < 2; a++) assert.ok(DISPATCH.accumulate[a] * WORKGROUP[a] >= FROXEL_GRID[a]);
  assert.equal(DISPATCH.accumulate[2], 1, 'one thread marches a whole column');
  for (const fn of ['applyVs', 'applySkyFs', 'applySceneFs']) assert.match(wgsl, new RegExp(`fn ${fn}\\(`));
  // 3 rgba16float volumes: two history buffers and the integrated one.
  assert.equal(FROXEL_VOLUME_BYTES * 3, 160 * 90 * 48 * 8 * 3);
});

test('fog encodes inject + march every frame, fogs the sky dome, ping-pongs and resets history', async () => {
  const device = fakeDevice();
  const shaders = createShaderLib({read: readShader, log: {error() {}, warn() {}}});
  const sky = {sampler: {s: 1}, transmittance: {t: 1}, skyView: {v: 1}};
  const ctx = {device, shaders, scene: {}, pools: {sky}, targets: {get: () => ({view: {depth: 1}})}};
  const pass = await createPass(ctx);
  assert.equal(pass.name, 'fog');
  assert.deepEqual(pass.budgetMs, {laptop: 0.5, rtx5090: 0.2});
  assert.deepEqual(device.log.filter((e) => e.type === 'compute-pipeline').map((e) => e.d.compute.entryPoint),
    ['injectMain', 'accumulateMain']);
  assert.equal((vram.snapshot().pools.water?.labels[FOG_VRAM_LABEL]), FROXEL_VOLUME_BYTES * 3);
  assert.equal(typeof ctx.pools.fog.apply, 'function');

  const run = (frame) => {
    device.log.length = 0;
    pass.prepare(frame);
    pass.encode(device.encoder, frame);
    const write = device.log.find((e) => e.type === 'write');
    const compute = device.log.find((e) => e.type === 'compute');
    const render = device.log.find((e) => e.type === 'render');
    return {
      weight: write.data[27], jitter: write.data[23],
      dispatches: compute ? compute.calls.filter((c) => c[0] === 'dispatch').map((c) => c.slice(1)) : [],
      // The inject group 3 (binding 1 reads history, binding 2 writes): the written view tells the parity.
      inject3: compute?.calls.filter((c) => c[0] === 'setBindGroup' && c[1] === 3)[0][2].d.entries,
      draws: render ? render.calls.filter((c) => c[0] === 'draw').length : 0,
    };
  };

  const first = run(frameAt(0));
  assert.deepEqual(first.dispatches, [DISPATCH.inject, DISPATCH.accumulate]);
  assert.equal(first.weight, 0, 'first frame has no history');
  assert.equal(first.draws, 1, 'sky dome fogged');
  const second = run(frameAt(1, {move: [0.5, 0, 0]}));
  assert.ok(close(second.weight, HISTORY_WEIGHT));
  assert.notEqual(second.jitter, first.jitter);
  const view = (r, binding) => r.inject3.find((e) => e.binding === binding).resource;
  assert.equal(view(second, 1), view(first, 2), 'this frame reads what the last frame wrote');
  assert.notEqual(view(second, 2), view(first, 2));
  assert.equal(run(frameAt(2, {reset: true})).weight, 0, 'camera cut drops history');
  assert.equal(run(frameAt(3, {wrote: []})).draws, 0, 'no sky drawn: no sky composite');

  // The scene composite needs this frame's volume, HDR and depth.
  const scene = (frame) => { device.log.length = 0; return ctx.pools.fog.apply(device.encoder, frame); };
  assert.equal(scene(frameAt(4, {wrote: ['hdr']})), false);
  pass.prepare(frameAt(5));
  assert.equal(scene(frameAt(5, {wrote: ['hdr', 'depth']})), false, 'not encoded this frame');
  pass.encode(device.encoder, frameAt(5));
  assert.equal(scene(frameAt(5, {wrote: ['hdr', 'depth']})), true);
  assert.equal(device.log.find((e) => e.type === 'render').d.label, 'vt:fog:scene');

  // A frame without the sky pool encodes nothing and drops history.
  ctx.pools.sky = undefined;
  assert.deepEqual(run(frameAt(6)).dispatches, []);
  ctx.pools.sky = sky;
  assert.equal(run(frameAt(7)).weight, 0);

  pass.dispose();
  assert.equal(ctx.pools.fog, undefined);
  assert.equal((vram.snapshot().pools.water?.labels[FOG_VRAM_LABEL]) ?? 0, 0);
});
