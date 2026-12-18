import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {CLASS} from '../src/webgpu/engine/lights.js';
import {LIGHT_FLAG} from '../src/webgpu/engine/contract.js';
import {
  createPass, buildMeshes, MESHES, VERTEX_STRIDE, VEHICLE_INST_BYTES, WIRE_SEGMENT_BYTES, LINE_PARAMS_BYTES,
  createPoseTracker, packVehicles, packPoleRibbons, packPoleLineParams, instanceCount, vehicleInstances,
  vehicleLights, packWires, wireCoverage, packLineParams, paintOf, basisOf, FLAG, KIND, WIRE_MIN_PX,
  WIRE_CHUNK_M, TELEPORT_M, MAX_LIT_VEHICLES, POLE_RIBBON_M, POLE_RADIUS_M,
} from '../src/webgpu/passes/transit.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const close = (a, b, eps = 1e-5) => Math.abs(a - b) <= eps * Math.max(1, Math.abs(b));

const bus = (x, {id = 'b1', spawn = 0, kind = 'trolleybus', braking = false} = {}) => ({
  id, kind, spawn, braking, color: '#c4122f',
  parts: [{position: [x, 0, 100], dir: [1, 0, 0]}, {position: [x - 9.4, 0, 100], dir: [1, 0, 0]}],
});
const car = (id, x, z = 0) => ({id, kind: 'car', parts: [{position: [x, 0, z], dir: [0, 0, 1]}]});
const cam = (position, prevPosition = position) => ({position, prevPosition, fovY: Math.PI / 3, height: 1080, near: 0.1});

test('transit stays off without a render device (stub contract and test fakes)', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}}), null);
});

test('meshes: every triangle winds counter-clockwise around its outward normal', () => {
  const {data, meshes, vertexCount} = buildMeshes();
  assert.equal(data.byteLength, vertexCount * VERTEX_STRIDE);
  const f32 = new Float32Array(data), u32 = new Uint32Array(data);
  for (const name of MESHES) {
    const {first, count} = meshes[name];
    assert.ok(count > 0 && count % 3 === 0, name);
    for (let t = first; t < first + count; t += 3) {
      const p = [0, 1, 2].map((k) => Array.from(f32.subarray((t + k) * 7, (t + k) * 7 + 3)));
      const n = Array.from(f32.subarray(t * 7 + 3, t * 7 + 6));
      const u = p[1].map((v, k) => v - p[0][k]), w = p[2].map((v, k) => v - p[0][k]);
      const c = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
      assert.ok(c[0] * n[0] + c[1] * n[1] + c[2] * n[2] > 0, `${name} triangle ${t}`);
      assert.ok(u32[t * 7 + 6] <= 3, 'part id');
    }
  }
});

test('basis is orthonormal and keeps up close to +y on a slope', () => {
  const {X, Y, Z} = basisOf([3, 0.3, 4]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  for (const v of [X, Y, Z]) assert.ok(close(dot(v, v), 1));
  assert.ok(Math.abs(dot(X, Y)) < 1e-9 && Math.abs(dot(X, Z)) < 1e-9 && Math.abs(dot(Y, Z)) < 1e-9);
  assert.ok(Y[1] > 0.99);
});

test('an articulated trolleybus is front body, rear body, roof pod and two poles reaching the wires', () => {
  const inst = vehicleInstances(bus(0));
  assert.deepEqual(inst.map((i) => i.mesh), ['busFront', 'busRear', 'pod', 'pole', 'pole']);
  assert.equal(inst[0].flags & (FLAG.FRONT | FLAG.REAR), FLAG.FRONT);
  assert.equal(inst[1].flags & (FLAG.FRONT | FLAG.REAR), FLAG.REAR);
  assert.equal(inst[0].flags >> FLAG.KIND_SHIFT, KIND.trolleybus);
  for (const pole of inst.slice(3)) {
    const tipY = pole.pos[1] + pole.X[1] * pole.scale;
    assert.ok(close(tipY, 5.8, 1e-6), 'pole tip at wire height');
    assert.ok(pole.X[0] < 0, 'poles trail behind');
  }
  const rigid = vehicleInstances({id: 'c', kind: 'bus', parts: [{position: [0, 0, 0], dir: [0, 0, 1], length: 13.2}]});
  assert.deepEqual(rigid.map((i) => i.mesh), ['bus']);
  assert.equal(rigid[0].flags & 3, FLAG.FRONT | FLAG.REAR);
  assert.ok(close(rigid[0].scale, 1.1) && close(rigid[0].dims[0], 6.6));
  assert.deepEqual(vehicleInstances({id: 'x', kind: 'car', parts: []}), []);
});

test('pose tracker keeps last frame for motion and resets on cut, respawn, jump and new vehicles', () => {
  const t = createPoseTracker();
  let out = t.update([bus(0)]);
  assert.equal(out[0].prev, out[0].curr, 'new vehicle: prev = curr');
  out = t.update([bus(0.5)]);
  assert.equal(out[0].prev[0].pos[0], 0, 'moving vehicle keeps last pose');
  assert.equal(out[0].curr[0].pos[0], 0.5);
  out = t.update([bus(1)], {reset: true});
  assert.equal(out[0].prev, out[0].curr, 'camera cut');
  out = t.update([bus(1.5, {spawn: 1})]);
  assert.equal(out[0].prev, out[0].curr, 'respawn');
  out = t.update([bus(1.5 + TELEPORT_M + 1, {spawn: 1})]);
  assert.equal(out[0].prev, out[0].curr, 'teleport');
  t.update([]);
  assert.equal(t.size, 0, 'gone vehicles are forgotten');
});

test('packed instances: current rows relative to this camera, previous rows to the previous camera', () => {
  const t = createPoseTracker();
  t.update([bus(1000)]);
  const tracked = t.update([bus(1000.25)]);
  const camera = cam([1000.5, 2, 90], [1000, 2, 90]);
  const buffer = new ArrayBuffer(instanceCount(tracked) * VEHICLE_INST_BYTES);
  const {count, draws} = packVehicles(tracked, camera, buffer);
  assert.equal(count, 5);
  assert.deepEqual(draws.map((d) => [d.mesh, d.firstInstance, d.instanceCount]),
    [['busFront', 0, 1], ['busRear', 1, 1], ['pod', 2, 1], ['pole', 3, 2]]);
  const f32 = new Float32Array(buffer), u32 = new Uint32Array(buffer);
  // busFront: translation column (w of rows 0-2) current and previous.
  assert.ok(close(f32[3], 1000.25 - 1000.5) && close(f32[7], -2) && close(f32[11], 10));
  assert.ok(close(f32[15], 1000 - 1000) && close(f32[19], -2) && close(f32[23], 10));
  // Body moves 0.25 m, camera moves 0.5 m: the camera-relative change is the difference.
  assert.equal(u32[28], paintOf({color: '#c4122f'}));
  assert.equal(u32[31], MESHES.indexOf('busFront'));
  assert.equal(u32[28] & 0xff, 0xc4, 'red in the low byte (unpack4x8unorm .r)');
});

test('headlights and taillights: none by day, nearest vehicles at night, brake brightens the tail', () => {
  const t = createPoseTracker();
  const vehicles = [bus(10, {braking: true})];
  for (let i = 0; i < 80; i++) vehicles.push(car(`c${i}`, i * 1.5, 5));
  vehicles.push(car('far', 5000, 0));
  const tracked = t.update(vehicles);
  const eye = [10, 0, 100];
  assert.deepEqual(vehicleLights(tracked, eye, 0), []);
  assert.deepEqual(vehicleLights(tracked, eye, 0.1), [], 'below the switch-on level');
  const lights = vehicleLights(tracked, eye, 1);
  assert.equal(lights.length, MAX_LIT_VEHICLES * 2);
  assert.ok(!lights.some((l) => l.id.includes(':far:')));
  const head = lights.find((l) => l.id === 'transit:b1:head').light;
  const tail = lights.find((l) => l.id === 'transit:b1:tail').light;
  assert.equal(head.colorClass, CLASS.headlight);
  assert.equal(tail.colorClass, CLASS.taillight);
  assert.equal(head.flags & LIGHT_FLAG.VEHICLE, LIGHT_FLAG.VEHICLE);
  assert.equal(head.flags & LIGHT_FLAG.SPOT, LIGHT_FLAG.SPOT, 'headlight is a forward-cone spotlight');
  assert.ok(Array.isArray(head.dir) && close(head.dir[0], 1), 'headlight aims along vehicle forward axis');
  assert.ok(head.position[0] > 10 + 5.2, 'headlight pool ahead of the nose');
  assert.ok(tail.position[0] < 10 - 9.4 - 3.7, 'taillight behind the rear body');
  const calm = vehicleLights(t.update([bus(10)]), eye, 1).find((l) => l.id === 'transit:b1:tail').light;
  assert.ok(tail.intensity > calm.intensity);
});

test('wire ribbon: at least 1.25 px wide, alpha keeps the true coverage, no popping with distance', () => {
  let prev = Infinity;
  for (let d = 1; d <= 3000; d *= 1.5) {
    const c = wireCoverage(0.006, d, 935);
    assert.ok(c.core >= WIRE_MIN_PX);
    assert.ok(close(c.core * c.cover, Math.max(c.widthPx, 0)) || c.widthPx >= WIRE_MIN_PX);
    const energy = c.core * c.cover;   // ink per unit length: must fall smoothly, never jump
    assert.ok(energy <= prev + 1e-9);
    prev = energy;
  }
  const near = wireCoverage(0.006, 2, 935);
  assert.equal(near.cover, 1);
  assert.ok(near.widthPx > WIRE_MIN_PX && near.halfQuad === near.core / 2 + 1);
});

test('wires pack into chunk-local segments sorted by chunk', () => {
  const wires = {version: 1, lines: [
    {points: [10, 5.8, 10, 400, 5.8, 10, 600, 5.8, 10]},
    {points: [10, 5.8, 10.6, 10, 5.8, 10.6], radius: 0.007},   // zero-length: dropped
  ]};
  const {data, count, chunks} = packWires(wires);
  assert.equal(count, 2);
  assert.equal(data.byteLength, count * WIRE_SEGMENT_BYTES);
  assert.equal(chunks.length, 2);
  const f32 = new Float32Array(data), u32 = new Uint32Array(data);
  assert.deepEqual(chunks[1].origin, [WIRE_CHUNK_M, 0, 0]);
  assert.equal(u32[8 + 3], 1);
  assert.ok(close(f32[8], 400 - WIRE_CHUNK_M) && close(f32[12], 600 - WIRE_CHUNK_M));
  assert.ok(close(f32[7], 0.006));
  assert.equal(packWires(null).count, 0);
});

test('LineParams carries the camera move and the focal length in pixels', () => {
  const p = packLineParams(cam([10, 2, 3], [9, 2, 3]));
  assert.equal(p.length, LINE_PARAMS_BYTES / 4);
  assert.deepEqual(Array.from(p.slice(0, 3)), [1, 0, 0]);
  assert.ok(close(p[4], 540 / Math.tan(Math.PI / 6)));
  assert.ok(close(p[5], WIRE_MIN_PX));
});

test('WGSL structs and constants match transit.js', async () => {
  const transit = await readShader('transit');
  const lines = await readShader('lines');
  assert.match(transit, /struct VehicleInst \{\s+\/\/ 128 B/);
  assert.match(transit, new RegExp(`TRANSIT_FRONT\\s*: u32 = 0x${FLAG.FRONT}u`));
  assert.match(transit, new RegExp(`TRANSIT_REAR\\s*: u32 = 0x${FLAG.REAR}u`));
  assert.match(transit, new RegExp(`TRANSIT_BRAKE\\s*: u32 = 0x${FLAG.BRAKE}u`));
  assert.match(transit, new RegExp(`TRANSIT_KIND_SHIFT : u32 = ${FLAG.KIND_SHIFT}u`));
  assert.match(lines, /struct WireSegment \{\s+\/\/ 32 B/);
  assert.match(lines, /struct LineParams \{\s+\/\/ 64 B/);
  // Pixel-space ribbon terms must interpolate linearly on screen, or near-camera segments break into dots.
  for (const name of ['across', 'halfCore', 'cover']) assert.match(lines, new RegExp(`@interpolate\\(linear\\) ${name} :`));
});

// --- mock device --------------------------------------------------------------------------------------------

function fakeDevice() {
  const log = [];
  const pass = (type, d) => {
    const entry = {type, d, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), setVertexBuffer: rec('setVertexBuffer'),
      draw: rec('draw'), end() {}};
  };
  const pipeline = (d) => ({d, getBindGroupLayout: (i) => ({i})});
  return {
    log,
    createShaderModule: (d) => ({d}),
    createRenderPipeline: (d) => { log.push({type: 'render-pipeline', d}); return pipeline(d); },
    createBindGroupLayout: (d) => ({d}),
    createPipelineLayout: (d) => ({d}),
    createBindGroup: (d) => ({d}),
    createSampler: (d) => ({d}),
    createBuffer: (d) => ({...d, destroy() { this.destroyed = true; }}),
    createTexture: (desc) => ({desc, destroy() {}, createView: () => ({desc})}),
    queue: {writeBuffer: (buffer, offset, data) => log.push({type: 'write', buffer, offset})},
    encoder: {beginRenderPass: (d) => pass('render', d)},
  };
}

function fakeLights(night) {
  const dynamic = new Map();
  return {dynamic, night: () => night, registerDynamic: (id, l) => dynamic.set(id, l), remove: (id) => dynamic.delete(id),
    clusterBuffers: null};
}

async function makePass(night = 1) {
  const device = fakeDevice();
  const lights = fakeLights(night);
  const pools = {sky: {sampler: {}, skyView: {}, aerial: {}}, lights};
  const scene = {transit: {vehicles: [bus(0), car('c1', 20)], wires: {version: 1, lines: [{points: [-50, 5.8, 100, 50, 5.8, 100]}]}}};
  const shaders = createShaderLib({read: readShader});
  const pass = await createPass({device, shaders, pools, scene, targets: {shadowCascades: {format: 'depth32float'}}});
  return {device, pass, lights, scene};
}

const frameAt = (index, {reset = false, position = [0, 2, 80]} = {}) => ({
  index, time: 1, uniforms: {frame: true}, stats: {calls: 0, triangles: 0}, historyReset: reset,
  camera: cam(position), scene: null, attach: (name) => ({view: name}),
});

test('pass encodes vehicles then wires, casts shadows into cascades 0-1 only, and clears lights on dispose', async () => {
  const {device, pass, lights} = await makePass(1);
  assert.equal(pass.name, 'transit');
  assert.equal(pass.shadowDynamic, true);
  assert.deepEqual(pass.budgetMs, {laptop: 0.70, rtx5090: 0.25});
  const frame = frameAt(1);
  pass.prepare(frame);
  assert.deepEqual(pass.stats, {instances: 6, draws: 5, wireChunks: 1, vehicles: 2});
  assert.equal(lights.dynamic.size, 4, 'two vehicles x head + tail at night');

  pass.encode(device.encoder, frame);
  const passes = device.log.filter((e) => e.type === 'render');
  assert.equal(passes.length, 2);
  assert.equal(passes[0].d.colorAttachments.length, 3);
  assert.equal(passes[1].d.colorAttachments.length, 2);
  const draws = passes[0].calls.filter((c) => c[0] === 'draw');
  assert.equal(draws.reduce((n, c) => n + c[2], 0), 6);
  assert.equal(passes[1].calls.filter((c) => c[0] === 'draw')[0][1], 6, 'six vertices per wire segment');

  const shadow = {calls: []};
  const rp = {setPipeline: (...a) => shadow.calls.push(['setPipeline', ...a]), setBindGroup: (...a) => shadow.calls.push(['setBindGroup', ...a]),
    setVertexBuffer() {}, draw: (...a) => shadow.calls.push(['draw', ...a])};
  for (let i = 0; i < 3; i++) pass.encodeShadow(rp, i, new Float32Array(16), {sunDir: [0, 1, 0], texel: 0.1});
  const shadowDraws = shadow.calls.filter((c) => c[0] === 'draw');
  assert.equal(shadowDraws.length, 2 * 5, 'five meshes in each of cascades 0 and 1');
  assert.ok(shadow.calls.some((c) => c[0] === 'setBindGroup' && c[1] === 3));

  pass.dispose();
  assert.equal(lights.dynamic.size, 0);
});

test('by day no vehicle lights; with no vehicles and no wires nothing is encoded', async () => {
  const {device, pass, lights, scene} = await makePass(0);
  pass.prepare(frameAt(1));
  assert.equal(lights.dynamic.size, 0);
  scene.transit = {vehicles: [], wires: null};
  const frame = frameAt(2);
  pass.prepare(frame);
  const before = device.log.filter((e) => e.type === 'render').length;
  pass.encode(device.encoder, frame);
  assert.equal(device.log.filter((e) => e.type === 'render').length, before);
});

test('far trolleybus poles (> POLE_RIBBON_M) render via lines.wgsl ribbons instead of 5 cm 3D meshes', async () => {
  const t = createPoseTracker();
  t.update([bus(0)]);
  const tracked = t.update([bus(0.5)]);
  // Camera 120 m away (> POLE_RIBBON_M = 30 m).
  const farCam = cam([0, 10, 220], [0, 10, 220]);
  const buf = new ArrayBuffer(instanceCount(tracked) * VEHICLE_INST_BYTES);
  const packed = packVehicles(tracked, farCam, buf);
  assert.ok(!packed.draws.some((d) => d.mesh === 'pole'), 'far poles skip 3D mesh path');
  assert.equal(packed.poleRibbons.length, 2, 'both trolleybus poles route to ribbon segments');
  assert.equal(packed.poleRibbons[0].radius, POLE_RADIUS_M);
  assert.ok(close(packed.poleRibbons[0].prevDelta[0], -0.5, 1e-4), 'dynamic ribbon carries exact motion delta');

  // Verify coverage at 120 m stays >= WIRE_MIN_PX with smooth physical coverage alpha.
  const cov = wireCoverage(POLE_RADIUS_M, 120, 935);
  assert.ok(cov.core >= WIRE_MIN_PX && cov.cover > 0.25 && cov.cover < 1);

  const segBuf = new ArrayBuffer(2 * WIRE_SEGMENT_BYTES);
  const chunkBuf = new ArrayBuffer(2 * 16);
  assert.equal(packPoleRibbons(packed.poleRibbons, segBuf, chunkBuf), 2);
  const poleParams = packPoleLineParams(farCam);
  assert.equal(poleParams[12], 1, 'misc.x = 1 enables dynamic camera-relative ribbon mode in lines.wgsl');

  // End-to-end pass check: far trolleybus with no static wires still encodes the ribbon render pass for its poles.
  const {device, pass, scene} = await makePass(1);
  scene.transit = {vehicles: [bus(0)], wires: null};
  const frame = frameAt(1, {position: [0, 10, 220]});
  pass.prepareLights(frame);
  pass.prepare(frame);
  assert.equal(pass.poleRibbons, 2);
  assert.equal(pass.stats.instances, 3, 'front + rear + pod (2 poles moved to ribbons)');
  pass.encode(device.encoder, frame);
  const passes = device.log.filter((e) => e.type === 'render');
  assert.equal(passes.length, 2, 'vehicles pass + ribbon pass for far poles');
  const ribbonDraw = passes[1].calls.find((c) => c[0] === 'draw');
  assert.deepEqual(ribbonDraw, ['draw', 6, 2, 0, 0]);
  pass.dispose();
});

test('prepareLights registers lights for the current frame without double-stepping pose history in prepare', async () => {
  const {pass, lights, scene} = await makePass(1);
  scene.transit = {vehicles: [bus(0)], wires: null};
  const f1 = frameAt(1, {position: [0, 2, 80]});
  pass.prepareLights(f1);
  assert.equal(lights.dynamic.size, 2, 'head + tail registered before clusters.prepare');
  const h1 = lights.dynamic.get('transit:b1:head');
  assert.ok((h1.flags & LIGHT_FLAG.SPOT) && h1.dir, 'forward-cone spotlight metadata attached');
  pass.prepare(f1);
  // Move bus forward by 1 m on frame 2; prepareLights updates position immediately.
  scene.transit = {vehicles: [bus(1)], wires: null};
  const f2 = frameAt(2, {position: [0, 2, 80]});
  pass.prepareLights(f2);
  const h2 = lights.dynamic.get('transit:b1:head');
  assert.ok(close(h2.position[0] - h1.position[0], 1, 1e-6), 'light position matches frame 2 with 0-frame lag');
  pass.prepare(f2);
  pass.dispose();
});
