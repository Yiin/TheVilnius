// Sun shadow cascades (passes/shadows.js, shaders/shadow*.wgsl): split math, texel snapping, static-cache
// scheduling, night skip, Cascades packing and the pass wiring on a recording fake device.

import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {STRUCTS} from '../src/webgpu/engine/contract.js';
import {MODULE_ORDER, createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {
  CASCADES_BYTES, SHADOW, angleDeg, cascadeCull, cascadeMatrix, cascadeSphere, createPass, createShadowSchedule, lightBasis,
  packCascades, placeCascade, practicalSplits, rangeScale, sliceSphere, texelOf,
} from '../src/webgpu/passes/shadows.js';

const readShader = (name) => readFile(new URL(`../src/webgpu/shaders/${name}.wgsl`, import.meta.url), 'utf8').catch(() => null);

const SUN = {dir: [0.4, 0.7, 0.3], illuminance: 100000};
const camera = (position, forward = [0, -0.5, -0.8660254]) => ({position, forward, fovY: 50 * Math.PI / 180, aspect: 16 / 9});

test('practical splits rise strictly, end at far and sit near the 100 / 300 / 1400 m design', () => {
  const s = practicalSplits(SHADOW.near, SHADOW.far);
  assert.equal(s.length, 3);
  assert.ok(s[0] > SHADOW.near && s[0] < s[1] && s[1] < s[2]);
  assert.ok(Math.abs(s[2] - SHADOW.far) < 1e-9);
  assert.ok(s[0] > 80 && s[0] < 130, `split 0 ${s[0]}`);
  assert.ok(s[1] > 250 && s[1] < 380, `split 1 ${s[1]}`);
  for (const lambda of [0, 0.5, 1]) {
    const t = practicalSplits(1, 1000, 3, lambda);
    assert.ok(t[0] < t[1] && t[1] < t[2], `lambda ${lambda}`);
  }
  assert.deepEqual([100, 350, 351, 700, 701, 5000].map((h) => rangeScale(h)), [1, 1, 2, 2, 4, 4]);
});

test('slice sphere contains every corner of its frustum slice', () => {
  for (const [k, n, f] of [[0.95, 0, 108], [0.95, 97, 313], [0.3, 10, 20], [2, 5, 50]]) {
    const {centre, radius} = sliceSphere(k, n, f);
    for (const z of [n, f]) assert.ok(Math.hypot(z - centre, z * k) <= radius + 1e-9, `k ${k} z ${z}`);
  }
});

test('texel snapping: a fixed world point keeps its sub-texel position under camera pans', () => {
  const basis = lightBasis(SUN.dir);
  const world = [1234.56, 3.21, -987.65];
  const rel = (cam) => world.map((x, i) => x - cam[i]);
  const frac = (x) => x - Math.floor(x);
  let first = null;
  for (let step = 0; step < 40; step++) {
    // Sub-texel and multi-texel moves, then re-place the box each time (the worst case).
    const pos = [1000 + step * 0.037, 80 + step * 0.011, -900 - step * 0.913];
    const cam = camera(pos);
    const p = placeCascade(cascadeSphere(cam, 0, 108), basis, {slack: 0.1});
    const t = texelOf(cascadeMatrix(p, pos), rel(pos));
    const f = [frac(t[0]), frac(t[1])];
    if (!first) first = f;
    // Float32 matrices: allow a tiny error, far below a visible shift (1/256 texel).
    assert.ok(Math.abs(f[0] - first[0]) < 4e-3 && Math.abs(f[1] - first[1]) < 4e-3, `step ${step}: ${f} vs ${first}`);
  }
});

test('the cascade box keeps its size under rotation and its texels under a sub-texel pan', () => {
  const basis = lightBasis(SUN.dir);
  const a = placeCascade(cascadeSphere(camera([0, 50, 0]), 0, 108), basis, {slack: 0.1});
  const b = placeCascade(cascadeSphere(camera([0, 50, 0], [0.7071, -0.7071, 0]), 0, 108), basis, {slack: 0.1});
  assert.equal(a.half, b.half);
  assert.equal(a.texel, b.texel);
  const c = placeCascade(cascadeSphere(camera([a.texel * 0.2, 50, 0]), 0, 108), basis, {slack: 0.1});
  // The snapped centre moves by whole texels only (0 or 1 here), never by a fraction.
  for (const k of ['u', 'v']) {
    const steps = (c[k] - a[k]) / a.texel;
    assert.ok(Math.abs(steps - Math.round(steps)) < 1e-6 && Math.abs(steps) <= 1, `${k} moved ${steps} texels`);
  }
});

test('cascade matrix maps the box to clip space with reverse-Z towards the sun', () => {
  const basis = lightBasis(SUN.dir);
  const pos = [500, 60, -200];
  const sphere = cascadeSphere(camera(pos), 0, 108);
  const p = placeCascade(sphere, basis, {slack: 0.1});
  const m = cascadeMatrix(p, pos);
  const rel = sphere.centre.map((x, i) => x - pos[i]);
  const t = texelOf(m, rel);
  assert.ok(Math.abs(t[0] - SHADOW.size / 2) < 2 && Math.abs(t[1] - SHADOW.size / 2) < 2, 'centre near the map centre');
  const up = texelOf(m, rel.map((x, i) => x + basis.w[i] * 10));
  assert.ok(up[2] > t[2] && t[2] > 0 && up[2] < 1, 'closer to the sun = larger depth');
});

test('schedule: first frame renders all, a still frame renders none, sub-slack pans stay cached', () => {
  const s = createShadowSchedule();
  const pos = [100, 60, 100];
  assert.deepEqual(s.update({camera: camera(pos), sun: SUN, residency: 1, frameIndex: 0}).render, [0, 1, 2]);
  assert.deepEqual(s.update({camera: camera(pos), sun: SUN, residency: 1, frameIndex: 1}).render, []);
  const plan = s.update({camera: camera([100.5, 60, 100.3]), sun: SUN, residency: 1, frameIndex: 2});
  assert.deepEqual(plan.render, [], 'half-metre pan is inside every slack');
  // A long pan pushes cascade 0 out of its box first; the far cascades keep their cache.
  const far = s.update({camera: camera([140, 60, 100]), sun: SUN, residency: 1, frameIndex: 3});
  assert.deepEqual(far.render, [0]);
});

test('schedule: sun steps and residency changes queue cascades one per frame, oldest and nearest first', () => {
  const s = createShadowSchedule();
  const cam = camera([0, 60, 0]);
  s.update({camera: cam, sun: SUN, residency: 1, frameIndex: 0});
  assert.deepEqual(s.update({camera: cam, sun: {...SUN, dir: [0.4, 0.7, 0.301]}, residency: 1, frameIndex: 1}).render, [], 'below sunStepDeg');
  const moved = {...SUN, dir: [0.42, 0.7, 0.3]};
  assert.ok(angleDeg(moved.dir, SUN.dir) > SHADOW.sunStepDeg);
  const order = [];
  for (let f = 2; f < 8; f++) order.push(s.update({camera: cam, sun: moved, residency: 1, frameIndex: f}).render);
  assert.deepEqual(order.slice(0, 3), [[0], [1], [2]]);
  assert.deepEqual(order.slice(3), [[], [], []]);
  const res = [];
  for (let f = 8; f < 12; f++) res.push(s.update({camera: cam, sun: moved, residency: f === 8 ? 2 : 2, frameIndex: f}).render);
  assert.deepEqual(res, [[0], [1], [2], []]);
});

test('schedule: a long-waiting request renders alongside camera re-centres (maxLagFrames)', () => {
  const s = createShadowSchedule();
  s.update({camera: camera([0, 60, 0]), sun: SUN, residency: 1, frameIndex: 0});
  s.update({camera: camera([0, 60, 0]), sun: SUN, residency: 2, frameIndex: 1});   // queues all; renders 0
  let x = 0;
  const plans = [];
  for (let f = 2; f < 6; f++) plans.push(s.update({camera: camera([(x += 30), 60, 0]), sun: SUN, residency: 2, frameIndex: f}).render);
  assert.ok(plans[0].includes(0), 'camera re-centre of cascade 0');
  assert.ok(plans.flat().includes(1) && plans.flat().includes(2), `queued cascades drained: ${JSON.stringify(plans)}`);
});

test('night: no sun or a sun at or below the horizon renders nothing and zeroes the splits', () => {
  const s = createShadowSchedule();
  s.update({camera: camera([0, 60, 0]), sun: SUN, residency: 1, frameIndex: 0});
  for (const sun of [null, {dir: [0.5, 0, 0.5], illuminance: 1}, {dir: [0.5, -0.2, 0.5], illuminance: 1}, {...SUN, illuminance: 0}]) {
    const plan = s.update({camera: camera([0, 60, 0]), sun, residency: 1, frameIndex: 1});
    assert.equal(plan.active, false);
    assert.deepEqual(plan.render, []);
    assert.deepEqual(plan.splits, [0, 0, 0]);
  }
  assert.deepEqual(s.update({camera: camera([0, 60, 0]), sun: SUN, residency: 1, frameIndex: 2}).render, [0, 1, 2], 'sunrise re-renders all');
});

test('packCascades fills the 224-byte Cascades uniform at the contract offsets', () => {
  assert.equal(CASCADES_BYTES, 224);
  const matrices = [0, 1, 2].map((c) => Float32Array.from({length: 16}, (_, i) => c * 100 + i));
  const buf = packCascades({matrices, splits: [108, 313, 1400], texels: [0.11, 0.35, 1.6]});
  assert.equal(buf.byteLength, 224);
  const f = new Float32Array(buf);
  const off = Object.fromEntries(STRUCTS.Cascades.fields.map(([n, o]) => [n, o / 4]));
  assert.equal(off.viewProj, 0);
  for (let c = 0; c < 3; c++) for (let i = 0; i < 16; i++) assert.equal(f[off.viewProj + c * 16 + i], c * 100 + i);
  assert.deepEqual([...f.slice(off.splits, off.splits + 4)], [108, 313, 1400, 0]);
  assert.deepEqual([...f.slice(off.texelSize, off.texelSize + 4)].map((x) => Math.round(x * 100) / 100), [0.11, 0.35, 1.6, 0]);
  assert.ok(new Float32Array(packCascades({})).every((x) => x === 0), 'inactive: all zero, sunShadow returns 1');
});

// --- pass on a recording fake device ----------------------------------------------------------------------------

function fakeDevice() {
  const log = [];
  const pass = (desc) => {
    const entry = {desc, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), draw: rec('draw'), end: rec('end')};
  };
  return {
    log,
    createBindGroupLayout: (d) => ({layout: d}),
    createPipelineLayout: (d) => ({pipelineLayout: d}),
    createShaderModule: (d) => ({module: d}),
    createRenderPipeline: (d) => ({pipeline: d}),
    createBuffer: (d) => ({...d, destroy() {}}),
    createSampler: (d) => ({sampler: d}),
    createBindGroup: (d) => ({group: d}),
    createTexture: (d) => ({desc: d, createView: (v) => ({view: v, of: d.label}), destroy() {}}),
    queue: {writeBuffer: (...a) => log.push({write: a})},
    encoder: {beginRenderPass: (d) => pass(d)},
  };
}

async function makePass() {
  const device = fakeDevice();
  const shaders = createShaderLib({read: readShader});
  await shaders.load();
  const cascades = {format: 'depth32float', view: {array: true}, texture: {createView: (v) => ({layer: v.baseArrayLayer})}};
  let resident = 10;
  const pools = {geometry: {stats: () => ({resident})}};
  const pass = await createPass({device, shaders, targets: {shadowCascades: cascades}, pools, profiler: null});
  return {device, pass, setResident: (r) => { resident = r; }};
}

const frameAt = (index, {sun = SUN, casters = [], position = [0, 60, 0]} = {}) =>
  ({index, camera: {...camera(position)}, scene: {sun}, casters});

test('createPass returns null without a device that builds explicit layouts', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}, shaders: {}, targets: {shadowCascades: {}}}), null);
});

test('pass: static and dynamic casters get the hook per cascade, a still frame encodes nothing, night is free', async () => {
  const {device, pass, setResident} = await makePass();
  assert.equal(pass.name, 'shadows');
  assert.deepEqual(pass.budgetMs, {laptop: 2.20, rtx5090: 0.85});
  const calls = [];
  const opaque = {encodeShadow: (p, i, m, info) => calls.push(['opaque', i, info.mode, m.length, !!info.pipelines.vt36])};
  const transit = {shadowDynamic: true, encodeShadow: (p, i, m, info) => calls.push(['transit', i, info.mode])};
  const run = (frame) => {
    pass.prepare(frame);
    const before = device.log.length;
    pass.encode(device.encoder, frame);
    return device.log.slice(before).filter((e) => e.desc);
  };

  let frame = frameAt(0, {casters: [opaque]});
  let passes = run(frame);
  assert.equal(frame.shadows.active, true);
  assert.ok(frame.shadows.sampler && frame.shadows.uniforms);
  assert.deepEqual(calls, [['opaque', 0, 'static', 16, true], ['opaque', 1, 'static', 16, true], ['opaque', 2, 'static', 16, true]]);
  // Cascades 0-1 render into their cache and blit to the layer; cascade 2 renders straight into its layer.
  assert.deepEqual(passes.map((p) => p.desc.label), ['vt:shadows:static0', 'vt:shadows:layer0', 'vt:shadows:static1',
    'vt:shadows:layer1', 'vt:shadows:static2']);

  calls.length = 0;
  assert.deepEqual(run(frameAt(1, {casters: [opaque]})), [], 'still camera and sun: nothing encoded');

  passes = run(frameAt(2, {casters: [opaque, transit]}));
  assert.deepEqual(calls, [['transit', 0, 'dynamic'], ['transit', 1, 'dynamic']], 'dynamic casters skip cascade 2');
  assert.deepEqual(passes.map((p) => p.desc.label), ['vt:shadows:layer0', 'vt:shadows:layer1']);

  calls.length = 0;
  setResident(11);
  run(frameAt(3, {casters: [opaque]}));
  assert.deepEqual(calls, [['opaque', 0, 'static', 16, true]], 'residency change: one queued cascade this frame');

  calls.length = 0;
  const night = frameAt(4, {casters: [opaque, transit], sun: {dir: [0, -1, 0], illuminance: 0}});
  assert.deepEqual(run(night), []);
  assert.equal(night.shadows.active, false);
  assert.deepEqual(calls, []);
  pass.dispose();
});

test('shadow WGSL: sample keeps its stub contract, caster shader has both vertex formats', async () => {
  const sample = await readShader('shadow-sample');
  assert.match(sample, /fn sunShadow\(posCam: vec3f, nrm: vec3f, depthVS: f32\) -> f32/);
  assert.match(sample, /textureSampleCompareLevel/);
  const caster = await readShader('shadow');
  for (const entry of ['shadowVT36', 'shadowVM16', 'shadowBlitVs', 'shadowBlitFs']) assert.match(caster, new RegExp(`fn ${entry}\\(`));
  const lib = createShaderLib({read: readShader});
  await lib.load([...MODULE_ORDER, 'shadow']);
  const composed = lib.compose({name: 'shadow'}, {include: ['common']});
  assert.deepEqual(composed.modules, ['common', 'shadow']);
});

test('caster shader reads visibleIds as (record, instance) pairs', async () => {
  const caster = await readShader('shadow');
  assert.match(caster, /visibleIds\[2u \* ii \+ 1u\]/);
  assert.match(caster, /drawRecords\[visibleIds\[2u \* ii\]\]/);
  assert.doesNotMatch(caster, /instances\[visibleIds\[ii\]\]/);
  assert.equal((caster.match(/casterInstance\(ii\)/g) ?? []).length, 2);
});

test('cascadeCull: points in the box pass all planes, points outside fail one, sphere bounds the box', () => {
  const cam = camera([100, 50, -20]);
  const p = placeCascade(cascadeSphere(cam, 0, 108), lightBasis(SUN.dir), {slack: 0.1});
  const m = cascadeMatrix(p, cam.position);
  const {planes, sphere} = cascadeCull(p, m, cam.position);
  assert.equal(planes.length, 6);
  for (const q of planes) assert.ok(Math.abs(Math.hypot(q[0], q[1], q[2]) - 1) < 1e-5);
  const inside = (rel) => planes.every((q) => q[0] * rel[0] + q[1] * rel[1] + q[2] * rel[2] + q[3] >= -1e-3);
  const w = p.basis.w, u = p.basis.u;
  const rel = (du, dw) => [0, 1, 2].map((k) => p.u * u[k] + p.v * p.basis.v[k] + (p.wMin + dw) * w[k] + du * u[k] - cam.position[k]);
  assert.ok(inside(rel(0, p.half)), 'centre');
  assert.ok(!inside(rel(p.half * 1.1, p.half)), 'beside the box');
  assert.ok(!inside(rel(0, -1)), 'behind the near plane');
  assert.ok(!inside(rel(0, p.wMax - p.wMin + 1)), 'past the far plane');
  for (const dw of [0, p.wMax - p.wMin]) for (const du of [-p.half, p.half]) {
    const c = rel(du, dw);
    assert.ok(Math.hypot(c[0] - sphere[0], c[1] - sphere[1], c[2] - sphere[2]) <= sphere[3] + 1e-6);
  }
});

test('night threshold (illuminance <= 0.005) and Sky dome below horizon encode zero shadow passes', async () => {
  const s = createShadowSchedule();
  assert.equal(s.update({camera: camera([0, 60, 0]), sun: {...SUN, illuminance: 0.005}, residency: 1, frameIndex: 0}).active, false);
  assert.equal(s.update({camera: camera([0, 60, 0]), sun: {...SUN, illuminance: 0.006}, residency: 1, frameIndex: 1}).active, true);

  // Even when engine.js sunFrom() falls back to the Moon (positive Y, intensity 0.2), Sky dome sunDirection.y <= 0 skips shadows.
  const {device, pass} = await makePass();
  const calls = [];
  const opaque = {encodeShadow: () => calls.push('opaque')};
  const transit = {shadowDynamic: true, encodeShadow: () => calls.push('transit')};
  const nightThree = {
    getObjectByName: (name) => name === 'Sky dome'
      ? {material: {uniforms: {sunDirection: {value: {x: 0.3, y: -0.12, z: 0.9}}}}}
      : null,
  };
  const frame = {
    index: 0,
    camera: {...camera([0, 60, 0])},
    scene: {sun: {dir: [0.2, 0.5, 0.8], illuminance: 0.25}, three: nightThree},
    casters: [opaque, transit],
  };
  pass.prepare(frame);
  const before = device.log.length;
  pass.encode(device.encoder, frame);
  assert.equal(frame.shadows.active, false);
  assert.deepEqual(device.log.slice(before).filter((e) => e.desc), []);
  assert.deepEqual(calls, []);
  pass.dispose();
});
