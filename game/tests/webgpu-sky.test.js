// Sky pass (bead P3-02): state, refresh thresholds, uniform packing, LUT scheduling and WGSL layout.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import * as contract from '../src/webgpu/engine/contract.js';
import {createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {
  createPass, aerialReference, directionFrom, needsRefresh, packSkyParams, skySources, skyState, starBasis,
  skyAltitudeKm, SKY_PARAMS_BYTES, VILNIUS_LATITUDE,
} from '../src/webgpu/passes/sky.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const close = (a, b, eps = 1e-6) => Math.abs(a - b) < eps;

function fakeDevice() {
  const log = [];
  const pass = (type) => {
    const entry = {type, calls: []};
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
    queue: {writeBuffer: (...a) => log.push({type: 'write', a})},
    encoder: {beginComputePass: () => pass('compute'), beginRenderPass: () => pass('render')},
  };
}

const sceneAt = (azimuth, elevation, {lightOn = true} = {}) => {
  const v = directionFrom(azimuth, elevation);
  const dome = {material: {uniforms: {sunDirection: {value: {x: v[0], y: v[1], z: v[2]}}}}};
  return {three: {getObjectByName: (n) => (n === 'Sky dome' ? dome : null)}, sun: lightOn ? {dir: v} : null};
};

const frameAt = (scene, cameraY = 2) => ({
  scene, time: 10, uniforms: {frame: true}, stats: {calls: 0},
  camera: {cameraWorldHi: [0, cameraY, 0], cameraWorldLo: [0, 0, 0]},
  attach: (name) => ({view: name}),
});

test('sky pass stays off without compute (stub contract and test fakes)', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}, shaders: {}}), null);
});

test('directions follow Tyaicoon sun.js: north is -z, east is +x', () => {
  const north = directionFrom(0, 0), east = directionFrom(90, 0), up = directionFrom(0, 90);
  assert.ok(close(north[2], -1) && close(east[0], 1) && close(up[1], 1));
});

test('aerial reference matches sky-sample.wgsl: frame sun xz, +x when there is none', () => {
  assert.deepEqual(aerialReference(null), [1, 0]);
  assert.deepEqual(aerialReference([0, 1, 0]), [1, 0]);
  const r = aerialReference([0.3, 0.5, -0.4]);
  assert.ok(close(r[0], 0.6) && close(r[1], -0.8));
});

test('the true sun comes from the sky dome, so it stays valid below the horizon', () => {
  const night = skySources(sceneAt(330, -12, {lightOn: false}));
  assert.ok(night.sun[1] < -0.2, 'sun below the horizon');
  assert.equal(night.frameSun, null);
  assert.ok(close(Math.hypot(...night.moon), 1), 'default moon');
  const lamp = {isDirectionalLight: true, position: {x: 0, y: 500, z: -500}, target: {position: {x: 0, y: 0, z: 0}}};
  const withMoon = skySources({three: {getObjectByName: (n) => (n === 'Moon' ? lamp : null)}, sun: {dir: [0, 1, 0]}});
  assert.ok(close(withMoon.moon[1], Math.SQRT1_2) && close(withMoon.moon[2], -Math.SQRT1_2));
  assert.deepEqual(withMoon.sun, [0, 1, 0]);
});

test('sky state fades day -> twilight -> night', () => {
  const at = (el) => skyState(skySources(sceneAt(200, el)), 10);
  assert.equal(at(30).night, 0);
  assert.equal(at(30).moonE, 0);
  assert.equal(at(-12).night, 1);
  assert.equal(at(-12).stars, 1);
  assert.ok(at(-2).glow >= 0.5 && at(-2).night > 0 && at(-2).night < 1);
  assert.ok(close(at(30).altitudeKm, 0.16) && close(skyAltitudeKm(-50), 0.15));
});

test('LUT refresh trips only past the thresholds', () => {
  const s = (az, el, y = 10) => skyState(skySources(sceneAt(az, el)), y);
  assert.equal(needsRefresh(null, s(200, 20)), true);
  assert.equal(needsRefresh(s(200, 20), s(200, 20.05)), false);
  assert.equal(needsRefresh(s(200, 20), s(200, 20.2)), true);
  assert.equal(needsRefresh(s(200, 20, 10), s(200, 20, 25)), false, '15 m of altitude');
  assert.equal(needsRefresh(s(200, 20, 10), s(200, 20, 60)), true, '50 m of altitude');
  // The aerial reference follows the frame sun's azimuth, with the same angle threshold.
  assert.equal(needsRefresh(s(200, 20), s(200.05, 20)), false);
  const lightOff = skyState(skySources(sceneAt(200, 20, {lightOn: false})), 10);
  assert.equal(needsRefresh(s(200, 20), lightOff), true, 'sun light off: reference jumps to +x');
});

test('star basis is orthonormal with the pole at Vilnius latitude', () => {
  const [e1, e2, pole] = starBasis(directionFrom(250, -20));
  const d = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (const v of [e1, e2, pole]) assert.ok(close(d(v, v), 1));
  assert.ok(close(d(e1, e2), 0) && close(d(e1, pole), 0) && close(d(e2, pole), 0));
  assert.ok(close(Math.asin(pole[1]) * 180 / Math.PI, VILNIUS_LATITUDE) && pole[2] < 0);
});

test('SkyParams packs 8 vec4 (128 B) in sky.wgsl order', async () => {
  const state = skyState(skySources(sceneAt(200, 20)), 0);
  const p = packSkyParams(state, 3605);
  assert.equal(p.byteLength, SKY_PARAMS_BYTES);
  assert.deepEqual([...p.slice(0, 3)], state.sun.map(Math.fround));
  assert.equal(p[3], 4);
  assert.ok(close(p[8], 0.15, 1e-6) && p[15] === 5);
  assert.deepEqual([...p.slice(16, 18)], state.refDir.map(Math.fround));
  const wgsl = await readShader('sky');
  const fields = wgsl.match(/struct SkyParams \{([\s\S]*?)\}/)[1].match(/:\s*vec4f/g);
  assert.equal(fields.length * 16, SKY_PARAMS_BYTES);
});

test('WGSL workgroup sizes cover the contract LUT sizes with the dispatch counts sky.js uses', async () => {
  const wgsl = await readShader('sky');
  const size = (entry) => wgsl.match(new RegExp(`@workgroup_size\\(([^)]*)\\)\\s*fn ${entry}`))[1].split(',').map(Number);
  const [tx, ty] = size('transmittanceMain');
  assert.deepEqual([32 * tx, 8 * ty], contract.TEXTURES.transmittanceLut.size);
  const [sx, sy] = size('skyViewMain');
  assert.ok(24 * sx >= 192 && 27 * sy >= 108);
  const [ax, ay] = size('aerialMain');
  assert.deepEqual([4 * ax, 4 * ay], contract.TEXTURES.aerialLut.size.slice(0, 2));
  assert.deepEqual(size('multiMain'), [64]);
});

test('sky-sample.wgsl keeps the contract signatures and the sky.js mappings', async () => {
  const src = await readShader('sky-sample');
  for (const sig of contract.SAMPLE_FUNCTIONS['sky-sample']) assert.ok(src.includes(sig), sig);
  assert.match(src, /6360\.0 \+ max\(frame\.cameraWorldHi\.y \+ frame\.cameraWorldLo\.y, 0\.0\) \* 0\.001 \+ 0\.15/);
  assert.match(src, /dist \* 0\.001 \/ 40\.0/);
  assert.match(await readShader('sky'), /AERIAL_MAX_KM = 40\.0/);
});

test('LUTs render once at start, sky-view and aerial only on refresh, dome every frame', async () => {
  const device = fakeDevice();
  const shaders = createShaderLib({read: readShader, log: {error() {}, warn() {}}});
  await shaders.load();
  const ctx = {device, contract, shaders, scene: {}, pools: {}, targets: {}};
  const pass = await createPass(ctx);
  assert.equal(pass.name, 'sky');
  assert.deepEqual(device.log.filter((e) => e.type === 'compute-pipeline').map((e) => e.d.compute.entryPoint),
    ['transmittanceMain', 'multiMain', 'skyViewMain', 'aerialMain']);
  assert.ok(ctx.pools.sky.transmittance && ctx.pools.sky.skyView && ctx.pools.sky.aerial && ctx.pools.sky.sampler);

  const run = (frame) => {
    device.log.length = 0;
    pass.prepare(frame);
    pass.encode(device.encoder, frame);
    const dispatches = device.log.filter((e) => e.type === 'compute').flatMap((e) => e.calls.filter((c) => c[0] === 'dispatch'));
    const render = device.log.find((e) => e.type === 'render');
    return {dispatches: dispatches.map((c) => c.slice(1)), draws: render.calls.filter((c) => c[0] === 'draw').length,
      groups: render.calls.filter((c) => c[0] === 'setBindGroup').map((c) => c[1])};
  };
  const first = run(frameAt(sceneAt(200, 20)));
  assert.deepEqual(first.dispatches, [[32, 8], [32, 32], [24, 27], [4, 4]]);
  assert.equal(first.draws, 1);
  assert.deepEqual(first.groups, [0, 1, 2, 3]);
  assert.deepEqual(run(frameAt(sceneAt(200, 20.05))).dispatches, [], 'below threshold: no LUT work');
  assert.deepEqual(run(frameAt(sceneAt(200, 20.3))).dispatches, [[24, 27], [4, 4]]);
  pass.dispose();
  assert.equal(ctx.pools.sky, undefined);
});
