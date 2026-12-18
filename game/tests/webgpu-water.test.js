// Water pass (bead P4-01): plane pick, mirror camera with the oblique clip, mip chain, VRAM and per-frame encoding.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {createCamera} from '../src/webgpu/engine/camera.js';
import {vram} from '../src/webgpu/engine/device.js';
import {directionFrom} from '../src/webgpu/passes/sky.js';
import {
  createPass, isWaterDraw, mipCount, mirrorCamera, mirrorSize, packParams, reflectY, screenBox, selectPlane, visibleWater,
  waterBytes, MIRROR_MIPS, VRAM, WATER_DRAW_BYTES, WATER_PARAMS_BYTES,
} from '../src/webgpu/passes/water.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const W = 1920, H = 1080;

// Camera-to-world rotation looking along `forward` (column-major).
function cameraWorld(forward) {
  const n = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
  const z = n(forward.map((x) => -x));
  const x = n([z[2], 0, -z[0]]);
  const y = [z[1] * x[2] - z[2] * x[1], z[2] * x[0] - z[0] * x[2], z[0] * x[1] - z[1] * x[0]];
  return [...x, 0, ...y, 0, ...z, 0, 0, 0, 0, 1];
}
const cameraAt = (position, forward) => createCamera().update({position, world: cameraWorld(forward),
  fovY: 55 * Math.PI / 180, aspect: W / H, near: 0.5, width: W, height: H});
const apply = (m, [x, y, z]) => [0, 1, 2, 3].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]);

// A flat river strip as the facade hands it over: a three-like mesh with the Tyaicoon water key.
function river(len, width, x, y, z) {
  const array = new Float32Array([-len / 2, 0, -width / 2, len / 2, 0, -width / 2, -len / 2, 0, width / 2, len / 2, 0, width / 2]);
  return {
    material: {userData: {vtKey: 'geo:water'}},
    matrixWorld: {elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, y, z, 1]},
    geometry: {attributes: {position: {array, count: 4, itemSize: 3, version: 0}},
      index: {array: new Uint16Array([0, 2, 1, 1, 2, 3]), count: 6, version: 0},
      boundingBox: {min: {x: -len / 2, y: 0, z: -width / 2}, max: {x: len / 2, y: 0, z: width / 2}}},
  };
}

test('water stays off without render pipelines or samplers (stub contract and test fakes)', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {}, shaders: {}}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}, shaders: {}}), null);
});

test('water draws: Tyaicoon water key or BIN_WATER records only', () => {
  assert.ok(isWaterDraw({material: {userData: {vtKey: 'geo:water'}}}));
  assert.ok(isWaterDraw({bin: 4}));
  assert.ok(!isWaterDraw({bin: 0, material: {userData: {vtKey: 'geo:road'}}}));
  assert.ok(!isWaterDraw(null));
});

test('mirror is half resolution with 5 mips; VRAM bytes add up', () => {
  assert.deepEqual(mirrorSize(W, H), [960, 540]);
  assert.deepEqual(mirrorSize(1, 1), [1, 1]);
  assert.equal(mipCount(960, 540), MIRROR_MIPS);
  assert.equal(mipCount(4, 4), 3, 'tiny mirrors stop at 1 px');
  const b = waterBytes(W, H);
  const levels = [0, 1, 2, 3, 4].reduce((s, k) => s + (960 >> k) * (540 >> k) * 8, 0);
  assert.deepEqual(b, {mirror: levels, mirrorDepth: 960 * 540 * 4, hdrCopy: W * H * 8, depthCopy: W * H * 4});
});

test('dominant plane: weighted groups within 0.5 m, hysteresis keeps the last plane', () => {
  assert.equal(selectPlane([]), null);
  assert.equal(selectPlane([{y: 92, weight: 0}]), null);
  const p = selectPlane([{y: 92.0, weight: 1}, {y: 92.4, weight: 1}, {y: 97, weight: 1.5}]);
  assert.ok(Math.abs(p.y - 92.2) < 1e-9 && p.weight === 2, 'the Neris pieces group and outweigh the Vilnele');
  assert.equal(selectPlane([{y: 92, weight: 1}, {y: 97, weight: 1.1}], 92).y, 92, 'within 80 %: keep the last plane');
  assert.equal(selectPlane([{y: 92, weight: 1}, {y: 97, weight: 2}], 92).y, 97, 'clearly bigger: switch');
});

test('reflectY mirrors y about the plane and keeps x, z', () => {
  const m = reflectY(-20);
  assert.deepEqual(apply(m, [3, -15, 7]), [3, -25, 7, 1]);
  assert.deepEqual(apply(m, [3, -20, 7]), [3, -20, 7, 1]);
});

test('oblique reverse-Z clip: above the water stays in 0..1, below it is clipped past the near plane', () => {
  const cam = cameraAt([0, 120, 0], [0.2, -0.35, -1]);
  const h = 92 - 120;
  const mirror = mirrorCamera(cam, h);
  assert.ok(mirror.oblique);
  let inside = 0;
  for (let x = -300; x <= 300; x += 25) for (let z = -600; z <= 0; z += 25) for (const dy of [-6, -0.5, 0.5, 6, 40]) {
    const c = apply(mirror.viewProj, [x, h + dy, z]);
    if (c[3] <= 1e-6) continue;
    const [nx, ny, nz] = [c[0] / c[3], c[1] / c[3], c[2] / c[3]];
    if (Math.abs(nx) > 1 || Math.abs(ny) > 1) continue;
    inside++;
    if (dy > 0) assert.ok(nz >= -1e-6 && nz < 1, `above the water at ${x}, ${dy}, ${z}: depth ${nz}`);
    else assert.ok(nz > 1, `below the water at ${x}, ${dy}, ${z} must clip: depth ${nz}`);
  }
  assert.ok(inside > 100, `enough points in the mirror frustum (${inside})`);
  // A point on the plane sits on the near plane.
  const on = apply(mirror.viewProj, [10, h, -200]);
  assert.ok(Math.abs(on[2] / on[3] - 1) < 1e-6);
  // xy is the plain mirrored projection: the oblique row changes depth only.
  const plain = apply(mirror.proj, apply(cam.view, apply(reflectY(h), [10, h + 5, -200])));
  const obl = apply(mirror.viewProj, [10, h + 5, -200]);
  for (const k of [0, 1, 3]) assert.ok(Math.abs(plain[k] - obl[k]) < 1e-9 * Math.max(1, Math.abs(plain[k])), `row ${k}`);
  assert.equal(mirrorCamera(cam, 5), null, 'camera under the water: no mirror');
});

test('visible water: draws behind the camera are skipped, flow and weight come from the box', () => {
  const cam = cameraAt([0, 120, 0], [0, -0.3, -1]);
  const ahead = river(800, 110, 0, 92, -300), behind = river(800, 110, 0, 92, 600);
  const {list, box} = visibleWater([ahead, behind, {material: {}}], cam);
  assert.equal(list.length, 1);
  assert.equal(list[0].object, ahead);
  assert.equal(list[0].y, 92);
  assert.deepEqual(list[0].flow, [-1, 0, 0.6], 'flow along the long side');
  assert.ok(box[0] < box[2] && box[1] < box[3]);
  assert.deepEqual(visibleWater([behind], cam).list, []);
  // A long river extending behind the camera still clips tightly to the lower part of the screen (no full-screen mirror).
  const spanning = river(800, 110, 0, 92, -40);
  const spanBox = visibleWater([spanning], cam).box;
  assert.ok(spanBox && spanBox[1] > 0.25 && spanBox[3] <= 1, `clipped spanning river box: ${spanBox}`);
  assert.deepEqual(screenBox([[0, -10, -20], [0, -10, 5]], cam.viewProjNoJitter), [0, 0, 1, 1], 'non-AABB fallback kept');
});

test('water.wgsl restricts foam to steep banks/piers via bedSlope and darkens Baltic river absorption', async () => {
  const wgsl = await readShader('water');
  assert.match(wgsl, /let bedSlope\b/);
  assert.match(wgsl, /let steepBank\s*=\s*smoothstep\(/);
  assert.match(wgsl, /foamBand\s*=[\s\S]*steepBank/);
  assert.match(wgsl, /let wetBed\b/);
  assert.match(wgsl, /let effPath\b/);
  const mat = await readShader('material');
  assert.match(mat, /i\.slot == 38u/);
});

test('WaterParams packs 9 vec4 + 2 mat4 into 256 B in water.wgsl order', async () => {
  const wgsl = await readShader('water');
  const struct = wgsl.match(/struct WaterParams \{([\s\S]*?)\}/)[1];
  const fields = [...struct.matchAll(/^\s*(\w+)\s*:\s*(\w+)/gm)].map((m) => [m[1], m[2]]);
  assert.deepEqual(fields.map((f) => f[1]), ['mat4x4f', 'mat4x4f', ...Array(7).fill('vec4f')]);
  assert.equal(WATER_PARAMS_BYTES, 2 * 64 + 7 * 16 + 16, 'one spare vec4 of padding');
  const draw = wgsl.match(/struct WaterDraw \{([\s\S]*?)\}/)[1];
  assert.equal([...draw.matchAll(/:\s*vec4f/g)].length * 16, WATER_DRAW_BYTES);
  for (const fn of ['mirrorVs', 'mirrorSkyFs', 'mirrorFilterFs', 'waterVs', 'waterFs']) assert.match(wgsl, new RegExp(`fn ${fn}\\(`));

  const cam = cameraAt([0, 120, 0], [0, -0.3, -1]);
  const mirror = mirrorCamera(cam, -28);
  const sources = {sun: directionFrom(250, 20), moon: [0, 1, 0]};
  const p = packParams({mirror, sources, sky: {moonE: 0, altitudeKm: 0.27, night: 0}, planeY: 92, cam, screenH: H,
    mirrorH: 540, mips: 5, seconds: 3725, depthValid: true, rect: [0.1, 0.2, 0.9, 1]});
  assert.equal(p.length * 4, WATER_PARAMS_BYTES);
  assert.deepEqual([...p.slice(40, 44)].map((x) => +x.toFixed(3)), [-28, 92, 1, 125], 'plane: relative y, world y, valid, seconds');
  assert.equal(p[47], 1, 'depth valid');
  assert.deepEqual([...p.slice(52, 56)].map((x) => +x.toFixed(3)), [0.1, 0.2, 0.9, 1]);
  assert.equal(p[56], 5);
});

function fakeDevice() {
  const log = [];
  const pass = (type, d) => {
    const entry = {type, d, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), draw: rec('draw'), drawIndexed: rec('drawIndexed'),
      setVertexBuffer: rec('setVertexBuffer'), setIndexBuffer: rec('setIndexBuffer'), setScissorRect: rec('scissor'), end() {}};
  };
  return {
    log,
    createShaderModule: (d) => ({d}),
    createRenderPipeline: (d) => { log.push({type: 'pipeline', d}); return {d, getBindGroupLayout: (i) => ({i})}; },
    createBindGroup: (d) => ({d}),
    createSampler: (d) => ({d}),
    createBuffer: (d) => ({...d, destroy() { this.destroyed = true; }}),
    createTexture: (desc) => ({desc, destroy() { this.destroyed = true; }, createView: (v) => ({desc, v})}),
    queue: {writeBuffer: (buffer, offset, data) => log.push({type: 'write', buffer, offset})},
    encoder: {beginRenderPass: (d) => pass('render', d), copyTextureToTexture: (...a) => log.push({type: 'copy', a})},
  };
}

const sceneWith = (draws) => {
  const v = directionFrom(250, 20);
  const dome = {material: {uniforms: {sunDirection: {value: {x: v[0], y: v[1], z: v[2]}}}}};
  return {draws, three: {getObjectByName: (n) => (n === 'Sky dome' ? dome : null)}, sun: {dir: v}};
};

test('water encodes mirror, 4 filter levels, 2 copies and the shade; nothing at all when off screen', async () => {
  const device = fakeDevice();
  const shaders = createShaderLib({read: readShader, log: {error() {}, warn() {}}});
  const sky = {sampler: {s: 1}, transmittance: {t: 1}, skyView: {v: 1}, aerial: {a: 1}};
  const targets = {width: W, height: H, get: (name) => ({texture: {name}, view: {name}})};
  const pass = await createPass({device, shaders, scene: {}, pools: {sky}, targets});
  assert.equal(pass.name, 'water');
  assert.deepEqual(pass.budgetMs, {laptop: 1.55, rtx5090: 0.60});
  assert.deepEqual(device.log.filter((e) => e.type === 'pipeline').map((e) => e.d.fragment.entryPoint),
    ['mirrorSkyFs', 'mirrorFilterFs', 'waterFs']);
  const labels = () => vram.snapshot().pools.water?.labels ?? {};
  const bytes = waterBytes(W, H);
  for (const k of ['mirror', 'mirrorDepth', 'hdrCopy', 'depthCopy']) assert.equal(labels()[VRAM[k]], bytes[k], k);

  const reflections = [];
  const caster = {encodeShadow() {}, encodeReflection: (rp, info) => reflections.push(info)};
  const run = (forward, draws) => {
    device.log.length = 0;
    const camera = cameraAt([0, 120, 0], forward);
    const frame = {index: 0, time: 12, width: W, height: H, camera, scene: sceneWith(draws), uniforms: {frame: 1},
      stats: {calls: 0, triangles: 0}, wrote: new Set(['hdr', 'depth']), casters: [caster], attach: (name) => ({view: name})};
    pass.prepare(frame);
    pass.encode(device.encoder, frame);
    return {frame, renders: device.log.filter((e) => e.type === 'render'), copies: device.log.filter((e) => e.type === 'copy'),
      writes: device.log.filter((e) => e.type === 'write')};
  };

  const neris = river(800, 110, 0, 92, -300), vilnele = river(300, 12, 150, 97, -200);
  const on = run([0, -0.3, -1], [neris, vilnele, {material: {}}]);
  assert.deepEqual(on.renders.map((r) => r.d.label),
    ['vt:water:mirror', 'vt:water:mip1', 'vt:water:mip2', 'vt:water:mip3', 'vt:water:mip4', 'vt:water:shade']);
  assert.equal(on.copies.length, 2, 'hdr + depth copies');
  assert.equal(reflections.length, 1);
  assert.equal(reflections[0].frontFace, 'cw');
  assert.equal(reflections[0].width, 960);
  assert.equal(reflections[0].viewProj.length, 16);
  assert.ok(Math.abs(reflections[0].planeY - 92) < 0.01, 'the Neris is the dominant plane');
  const mirrorPass = on.renders[0];
  const scissor = mirrorPass.calls.find((c) => c[0] === 'scissor');
  assert.ok(scissor[3] * scissor[4] < 960 * 540, 'mirror cropped to the water box');
  const shade = on.renders[5];
  assert.equal(shade.calls.filter((c) => c[0] === 'drawIndexed').length, 2);
  assert.deepEqual(shade.calls.filter((c) => c[0] === 'drawIndexed').map((c) => c[5]), [0, 1], 'firstInstance = draw record');
  assert.equal(on.frame.stats.calls, 3);

  // A reflector without encodeShadow draws into the mirror when the graph hands frame.reflectors.
  const mirrorOnly = [];
  device.log.length = 0;
  const reflFrame = {index: 0, time: 12, width: W, height: H, camera: cameraAt([0, 120, 0], [0, -0.3, -1]), scene: sceneWith([neris]),
    uniforms: {frame: 1}, stats: {calls: 0, triangles: 0}, wrote: new Set(['hdr', 'depth']), casters: [],
    reflectors: [{encodeReflection: (rp, info) => mirrorOnly.push(info)}], attach: (name) => ({view: name})};
  pass.prepare(reflFrame);
  pass.encode(device.encoder, reflFrame);
  assert.equal(mirrorOnly.length, 1);
  assert.equal(reflections.length, 1, 'casters are ignored when reflectors is set');

  // Looking away from the river: no pass, no copy, no buffer write.
  const off = run([0, 0.3, 1], [neris, vilnele]);
  assert.deepEqual([off.renders.length, off.copies.length, off.writes.length], [0, 0, 0]);
  assert.equal(reflections.length, 1);
  // No draws at all.
  const none = run([0, -0.3, -1], []);
  assert.deepEqual([none.renders.length, none.copies.length, none.writes.length], [0, 0, 0]);

  // Without scene depth the shader is told the water is deep, and the depth copy is skipped.
  device.log.length = 0;
  const camera = cameraAt([0, 120, 0], [0, -0.3, -1]);
  const frame = {index: 1, time: 12, width: W, height: H, camera, scene: sceneWith([neris]), uniforms: {frame: 1},
    stats: {calls: 0, triangles: 0}, wrote: new Set(['hdr']), casters: [], attach: (name) => ({view: name})};
  pass.prepare(frame);
  pass.encode(device.encoder, frame);
  assert.equal(device.log.filter((e) => e.type === 'copy').length, 1);

  // Resize reallocates and retracks; dispose releases everything.
  pass.resize(1280, 720);
  assert.equal(labels()[VRAM.hdrCopy], 1280 * 720 * 8);
  assert.ok(labels()[VRAM.meshes] > 0);
  pass.dispose();
  for (const k of Object.values(VRAM)) assert.equal(labels()[k] ?? 0, 0, k);
});
