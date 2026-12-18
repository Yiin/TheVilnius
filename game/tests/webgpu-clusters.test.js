// Clustered night lighting (bead P3-07): Light packing, colour classes, the distant-lamp sidecar, depth-slice
// math shared by JS and WGSL, the cull parameters, counter stats, and the clusters pass on a fake device.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile, stat} from 'node:fs/promises';

import {LIGHT_FLAG, WGSL_CONSTANTS} from '../src/webgpu/engine/contract.js';
import {
  CLASS, CLUSTER, COLOR_CLASSES, HEADLIGHT_DIP_Y, LIGHT_RESIDENT_CAP, LIGHT_STRIDE, MIN_GPU_LIGHTS, RANGE_STEP_M,
  colorClassForKelvin, createLights, decodeDistantLamps, decodeIntensity, decodeSpotDir, distantLampClass,
  encodeIntensity, encodeSpotYaw, kelvinToLinear, nightFromSun, packLight, tileLampLights, unpackLight,
} from '../src/webgpu/engine/lights.js';
import {
  COUNTER_WORDS, PARAMS_BYTES, READBACK_BYTES, WORKGROUP, clusterGrid, clusterIndex, counterStats, createPass,
  depthSlice, packParams, sliceParams, clusterBox, sphereTouchesBox,
} from '../src/webgpu/passes/clusters.js';
import {createShaderLib, stripComments} from '../src/webgpu/engine/shader-lib.js';
import {createCamera} from '../src/webgpu/engine/camera.js';
import {CLUSTER_FAR_M, packFrame} from '../src/webgpu/engine/engine.js';
import {STRUCTS} from '../src/webgpu/engine/contract.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const LAMPS = '/srv/agent-shared/vilnius-data/generated/vilnius-massing/massing-lamps-3f5904e11e18b97d.bin';
const luminance = ([r, g, b]) => 0.2126 * r + 0.7152 * g + 0.0722 * b;

// --- packing ------------------------------------------------------------------------------------------------

test('packLight round-trips class, log intensity, quarter-metre range and flags', () => {
  for (const light of [
    {colorClass: CLASS['sodium-2200'], intensity: 192, range: 24, flags: LIGHT_FLAG.SPOT},
    {colorClass: CLASS.taillight, intensity: 0.02, range: 3.25, flags: LIGHT_FLAG.VEHICLE},
    {colorClass: 15, intensity: 60000, range: 63.75, flags: LIGHT_FLAG.SPOT | LIGHT_FLAG.SHADOW},
  ]) {
    const back = unpackLight(packLight(light));
    assert.equal(back.colorClass, light.colorClass);
    assert.ok(Math.abs(back.intensity / light.intensity - 1) < 0.003, `intensity ${light.intensity} -> ${back.intensity}`);
    assert.equal(back.range, light.range);
    assert.equal(back.flags, light.flags);
  }
  assert.equal(encodeIntensity(0), 0, 'code 0 is off');
  assert.equal(decodeIntensity(0), 0);
  assert.equal(encodeIntensity(1e9), 4095, 'clamped high');
  assert.equal(encodeIntensity(1e-9), 1, 'clamped low but still on');
  assert.equal(unpackLight(packLight({range: 1000})).range, 255 * RANGE_STEP_M, 'range clamps to 8 bits');
  assert.equal(packLight({colorClass: 17}) & 0xf, 1, 'class keeps 4 bits');
});

// --- colour classes -----------------------------------------------------------------------------------------

test('colour classes have luminance 1 and warm to cool order', () => {
  assert.equal(COLOR_CLASSES.length, 16);
  for (const c of COLOR_CLASSES) assert.ok(Math.abs(luminance(c.rgb) - 1) < 1e-6, c.name);
  const ratio = (name) => COLOR_CLASSES[CLASS[name]].rgb[2] / COLOR_CLASSES[CLASS[name]].rgb[0];
  const order = ['lantern-1900', 'sodium-2000', 'sodium-2200', 'led-2700', 'led-3000', 'led-3500', 'led-4000', 'led-5000', 'led-6500'];
  for (let i = 1; i < order.length; i++) assert.ok(ratio(order[i]) > ratio(order[i - 1]), `${order[i]} bluer than ${order[i - 1]}`);
  const d65 = kelvinToLinear(6500);
  assert.ok(Math.abs(d65[0] - d65[2]) < 0.05, 'about white at 6500 K');
  assert.ok(COLOR_CLASSES[CLASS.taillight].rgb[1] < 0.01, 'taillight is red');
});

test('kelvin maps to the nearest street class in mireds', () => {
  assert.equal(colorClassForKelvin(2200), CLASS['sodium-2200']);
  assert.equal(colorClassForKelvin(2100), CLASS['sodium-2200']);
  assert.equal(colorClassForKelvin(2750), CLASS['led-2700']);
  assert.equal(colorClassForKelvin(4000), CLASS['led-4000']);
  assert.equal(colorClassForKelvin(4300), CLASS['led-4000']);
  assert.equal(colorClassForKelvin(1800), CLASS['lantern-1900']);
  assert.equal(colorClassForKelvin(9000), CLASS['led-6500']);
  assert.equal(colorClassForKelvin(undefined), CLASS['led-3000'], 'unknown temperature');
});

test('distant lamps: warm LED in the Old Town, a fixed sodium and LED mix elsewhere', () => {
  const oldTown = new Set(), outer = new Map();
  for (let i = 0; i < 400; i++) oldTown.add(distantLampClass(2150 + (i % 20) * 7, 2150 + Math.floor(i / 20) * 7));
  assert.deepEqual([...oldTown].sort(), [CLASS['led-2700'], CLASS['led-3000']].sort());
  for (let i = 0; i < 2000; i++) {
    const c = distantLampClass(-6000 + (i % 50) * 31, 7000 + Math.floor(i / 50) * 29);
    outer.set(c, (outer.get(c) ?? 0) + 1);
  }
  assert.deepEqual([...outer.keys()].sort(), [CLASS['sodium-2200'], CLASS['led-3000'], CLASS['led-4000']].sort());
  assert.ok(outer.get(CLASS['sodium-2200']) > 700 && outer.get(CLASS['sodium-2200']) < 1100, 'about 45 % sodium');
  assert.equal(distantLampClass(123.4, 567.8), distantLampClass(123.4, 567.8), 'stable per position');
});

test('cluster-sample.wgsl palette matches COLOR_CLASSES', async () => {
  const src = stripComments(await readShader('cluster-sample'));
  const body = src.slice(src.indexOf('array<vec3f, 16>('));
  const rows = [...body.matchAll(/vec3f\(([-\d.]+),\s*([-\d.]+),\s*([-\d.]+)\)/g)].slice(0, 16).map((m) => m.slice(1, 4).map(Number));
  assert.equal(rows.length, 16);
  rows.forEach((row, i) => row.forEach((v, k) => {
    assert.ok(Math.abs(v - COLOR_CLASSES[i].rgb[k]) < 2e-4, `class ${i} (${COLOR_CLASSES[i].name}) channel ${k}: ${v} vs ${COLOR_CLASSES[i].rgb[k]}`);
  }));
  // Uplight classes in WGSL are the ones aimed up in JS.
  const up = COLOR_CLASSES.map((c, i) => (c.aim === 1 ? i : -1)).filter((i) => i >= 0);
  assert.deepEqual(up, [8, 9]);
  assert.match(src, /classId == 8u \|\| classId == 9u/);
});

// --- sources ------------------------------------------------------------------------------------------------

test('decodeDistantLamps reads int16 decimetres plus the owner leaf', () => {
  const raw = new Int16Array([123, 456, -789, 3 * 256 + 128 + 2, -5, 10, 20, -1 * 256 + 128 - 1]);
  const {positions, count} = decodeDistantLamps(raw.buffer);
  assert.equal(count, 2);
  const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, `${a} vs ${b}`);
  [12.3 + 1500, 45.6, -78.9 + 1000].forEach((v, i) => near(positions[i], v));
  [-0.5 - 500, 1, 2 - 500].forEach((v, i) => near(positions[3 + i], v));
  assert.throws(() => decodeDistantLamps(new ArrayBuffer(12)), /length/);
});

test('the real Vilnius lamp sidecar decodes to 62,795 lamps across the city', async (t) => {
  const exists = await stat(LAMPS).then(() => true, () => false);
  if (!exists) return t.skip('lamp sidecar not on this host');
  const bytes = await readFile(LAMPS);
  const lights = createLights();
  assert.equal(lights.loadDistantLamps(bytes), 62795);
  const {f32, count} = lights.snapshot();
  let minX = Infinity, maxX = -Infinity;
  for (let i = 0; i < count; i++) { minX = Math.min(minX, f32[i * 4]); maxX = Math.max(maxX, f32[i * 4]); }
  assert.ok(maxX - minX > 15000 && maxX - minX < 40000, `east-west extent ${maxX - minX} m`);
  assert.equal(count * LIGHT_STRIDE, 1004720, '62,795 lamps take about 1 MB resident');
});

test('tileLampLights places each head on its arm with power from the mount height', () => {
  const features = [
    {geometry: {coordinates: [0, 0]}, properties: {style: 'pole', height: 10, heads: [
      {role: 'roadway', bearing: 90, kelvin: 4000, mountHeight: 10}, {role: 'footway', bearing: 0, kelvin: 2200}]}},
    {geometry: {coordinates: [1, 1]}, properties: {style: 'floodlight', heads: [{role: 'facade', kelvin: 3000}]}},
    {geometry: {coordinates: [2, 2]}, properties: {style: 'unresolved-mount', heads: [{role: 'roadway'}]}},
  ];
  const out = tileLampLights(features, {project: ([a, b]) => [a * 100, b * 100], elevation: () => 5});
  assert.equal(out.length, 3, 'unresolved mounts skipped');
  const [road, foot, flood] = out;
  assert.ok(Math.abs(road.position[0] - 2.2) < 1e-9 && Math.abs(road.position[1] - 15.16) < 1e-9);
  assert.equal(road.colorClass, CLASS['led-4000']);
  assert.equal(road.intensity, 300);
  assert.equal(road.range, 30);
  assert.equal(foot.colorClass, CLASS['sodium-2200']);
  assert.ok(foot.intensity < road.intensity, 'footway heads are dimmer');
  assert.equal(flood.colorClass, CLASS['uplight-3000']);
  for (const l of out) assert.equal(l.flags, LIGHT_FLAG.SPOT);
});

test('lamp power: night by the moon, day by the sun, explicit setNight wins', () => {
  assert.equal(nightFromSun(null), 1);
  assert.equal(nightFromSun({illuminance: 0.3}), 1, "Tyaicoon's moon is night");
  assert.equal(nightFromSun({illuminance: 2.13}), 0, 'full sun is day');
  const dusk = nightFromSun({illuminance: 0.8});
  assert.ok(dusk > 0 && dusk < 1);
  const lights = createLights();
  assert.equal(lights.night({illuminance: 2.13}), 0);
  lights.setNight(0.7);
  assert.equal(lights.night({illuminance: 2.13}), 0.7);
  lights.setNight(null);
  assert.equal(lights.night(null), 1);
});

// --- registry -----------------------------------------------------------------------------------------------

function fakeQueueDevice() {
  const writes = [];
  return {
    writes,
    createBuffer: ({size, label}) => ({size, label, destroyed: false, destroy() { this.destroyed = true; }}),
    queue: {writeBuffer: (buffer, offset, data, dataOffset = 0, size) => writes.push({buffer, offset, dataOffset, size})},
  };
}

test('createLights packs static then dynamic lights relative to a float64 origin', () => {
  const lights = createLights();
  const base = [582000.25, 120, 6061000.75];
  lights.setTileLamps('a', [{position: base, colorClass: 1, intensity: 100, range: 20, flags: LIGHT_FLAG.SPOT},
    {position: [base[0] + 10, base[1], base[2] - 10], colorClass: 2, intensity: 50, range: 10}]);
  lights.registerDynamic('bus-1', {position: [base[0] + 3, base[1] + 1, base[2]], colorClass: CLASS.headlight, intensity: 20, range: 30,
    flags: LIGHT_FLAG.VEHICLE});
  assert.deepEqual(lights.origin, [base[0] + 5, base[1], base[2] - 5], 'origin is the centroid of the first lights');
  const {f32, u32, count} = lights.snapshot();
  assert.equal(count, 3);
  assert.deepEqual([...f32.subarray(0, 3)], [-5, 0, 5], 'exact after the float64 subtraction');
  assert.deepEqual([...f32.subarray(8, 11)], [-2, 1, 5]);
  assert.equal(unpackLight(u32[11]).colorClass, CLASS.headlight);
  assert.equal(unpackLight(u32[3]).flags, LIGHT_FLAG.SPOT);
  assert.equal(lights.staticCount, 2);
  assert.equal(lights.dynamicCount, 1);
  lights.remove('bus-1');
  lights.removeTile('a');
  assert.equal(lights.count, 0);
});

test('sync uploads the static region only when it changes and the dynamic region every frame', () => {
  const device = fakeQueueDevice();
  const lights = createLights();
  lights.setTileLamps('a', [{position: [0, 0, 0], intensity: 1, range: 5}]);
  const first = lights.sync(device);
  assert.equal(first.count, 1);
  assert.equal(first.buffer.size, MIN_GPU_LIGHTS * LIGHT_STRIDE, 'the resident buffer starts at 1 MiB');
  assert.equal(device.writes.length, 1);
  lights.sync(device);
  assert.equal(device.writes.length, 1, 'nothing changed, nothing uploaded');
  lights.registerDynamic('car', {position: [1, 0, 0], intensity: 1, range: 5});
  lights.sync(device);
  lights.sync(device);
  assert.equal(device.writes.length, 3, 'dynamic lights upload each frame');
  assert.deepEqual([device.writes[2].offset, device.writes[2].size], [LIGHT_STRIDE, LIGHT_STRIDE]);
  assert.equal(lights.sync(device).generation, first.generation, 'same buffer, same generation');

  const many = Array.from({length: MIN_GPU_LIGHTS + 5}, (_, i) => ({position: [i, 0, 0], intensity: 1, range: 5}));
  lights.setTileLamps('b', many);
  const grown = lights.sync(device);
  assert.equal(grown.buffer.size, 2 * MIN_GPU_LIGHTS * LIGHT_STRIDE);
  assert.ok(first.buffer.destroyed, 'the old buffer is freed');
  assert.equal(grown.generation, first.generation + 1);
  lights.dispose();
  assert.ok(grown.buffer.destroyed);
});

test('the resident cap matches the 17-bit index in the cluster sort key', async () => {
  assert.equal(LIGHT_RESIDENT_CAP, 1 << 17);
  const wgsl = await readShader('clusters');
  assert.match(wgsl, /index & 0x1ffffu/);
  const lights = createLights({capacity: 4});
  lights.setTileLamps('a', Array.from({length: 5}, () => ({position: [0, 0, 0], intensity: 1, range: 1})));
  assert.throws(() => lights.snapshot(), /exceed the 4 cap/);
});

// --- cluster math -------------------------------------------------------------------------------------------

test('clusterGrid and clusterIndex follow 32 px tiles and 24 slices', () => {
  const g = clusterGrid(1920, 1080);
  assert.deepEqual([g.tilesX, g.tilesY, g.slices, g.cells], [60, 34, 24, 60 * 34 * 24]);
  assert.equal(g.cellBytes, g.cells * 8);
  assert.equal(g.indexBytes, g.cells * 64 * 2, '64 u16 slots per cell');
  assert.equal(clusterIndex(0, 0, 0, g), 0);
  assert.equal(clusterIndex(1919, 1079, 23, g), g.cells - 1);
  assert.equal(clusterIndex(33, 65, 1, g), (1 * 34 + 2) * 60 + 1);
  assert.deepEqual([CLUSTER.tilePx, CLUSTER.slices, CLUSTER.maxLights, CLUSTER.visibleCap],
    [WGSL_CONSTANTS.CLUSTER_TILE_PX, WGSL_CONSTANTS.CLUSTER_SLICES, WGSL_CONSTANTS.CLUSTER_MAX_LIGHTS, WGSL_CONSTANTS.VISIBLE_LIGHT_CAP]);
  assert.ok(CLUSTER.visibleCap <= 1 << 14, 'clusterAssign packs visible indices in 14 bits');
  assert.ok(CLUSTER.slices <= 32, 'and slice numbers in 5 bits');
});

test('depth slices are logarithmic from near to the cluster far plane and match packFrame', () => {
  const near = 0.1;
  const params = sliceParams(near, CLUSTER_FAR_M);
  assert.equal(depthSlice(near, params), 0);
  assert.equal(depthSlice(0.01, params), 0, 'closer than near clamps');
  assert.equal(depthSlice(CLUSTER_FAR_M * 0.999, params), 23);
  assert.equal(depthSlice(1e6, params), 23, 'beyond far clamps');
  let last = 0;
  for (let d = near; d < CLUSTER_FAR_M; d *= 1.05) {
    const s = depthSlice(d, params);
    assert.ok(s >= last, 'monotonic');
    last = s;
  }
  // Each slice spans the same depth ratio.
  const ratio = (CLUSTER_FAR_M / near) ** (1 / 24);
  assert.equal(depthSlice(near * ratio ** 10.5, params), 10);

  const cam = createCamera().update({position: [0, 0, 0], world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    fovY: 1, aspect: 16 / 9, near, width: 1920, height: 1080, jitter: false});
  const frame = new Float32Array(packFrame(cam));
  const at = STRUCTS.Frame.fields.find(([name]) => name === 'clusterZ')[1] / 4;
  assert.ok(Math.abs(frame[at] - params[0]) < 1e-5 && Math.abs(frame[at + 1] - params[1]) < 1e-4);
});

test('packParams writes the world-to-view rows, the float64 origin offset and the counts', () => {
  const cam = createCamera().update({position: [1000.5, 30, -2000.25], world: [0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1000.5, 30, -2000.25, 1],
    fovY: Math.PI / 3, aspect: 2, near: 0.1, width: 800, height: 400, jitter: false});
  const buf = packParams(cam, [1100.5, 25, -2000.25], 0.5, 1234);
  assert.equal(buf.byteLength, PARAMS_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  // A point 100 m along world +X is in front of a camera turned to face +X: view -Z.
  const p = [100, -5, 0];
  const row = (r) => f32[r * 4] * p[0] + f32[r * 4 + 1] * p[1] + f32[r * 4 + 2] * p[2];
  assert.ok(Math.abs(row(2) + 100) < 1e-4, `view z ${row(2)}`);
  assert.ok(Math.abs(row(1) + 5) < 1e-4);
  assert.deepEqual([...f32.subarray(12, 16)], [100, -5, 0, 0.5]);
  assert.ok(Math.abs(f32[17] - 1 / Math.tan(Math.PI / 6)) < 1e-5);
  assert.ok(Math.abs(f32[16] - f32[17] / 2) < 1e-5);
  assert.deepEqual([...u32.subarray(20, 22)], [1234, CLUSTER.visibleCap]);
});

test('counterStats reads the overflow counters the profiler shows', async () => {
  const words = new Uint32Array(8);
  words.set([20000, 3615, 812, 9, 23615]);
  assert.deepEqual(counterStats(words), {visible: CLUSTER.visibleCap, visibleDropped: 3615, clusterOverflow: 812, tileOverflow: 9, culledIn: 23615});
  const wgsl = stripComments(await readShader('clusters'));
  const slot = (name) => Number(wgsl.match(new RegExp(`const ${name}\\s*:\\s*u32\\s*=\\s*(\\d+)u`))[1]);
  assert.deepEqual(['CNT_VISIBLE', 'CNT_VISIBLE_DROP', 'CNT_CLUSTER_DROP', 'CNT_TILE_DROP', 'CNT_CULLED_IN'].map(slot), [0, 1, 2, 3, 4]);
  assert.equal(slot('CNT_HIST') + slot('HIST_BINS'), COUNTER_WORDS);
  assert.equal(READBACK_BYTES, 8 * 4);
});

test('clusters.wgsl declares the three 64-thread entry points the pass dispatches', async () => {
  const wgsl = stripComments(await readShader('clusters'));
  for (const ep of ['lightHistogram', 'lightCompact', 'clusterAssign']) {
    assert.match(wgsl, new RegExp(`@compute @workgroup_size\\(${WORKGROUP}\\)\\s*fn ${ep}\\(`));
  }
});

// --- the pass on a fake device ------------------------------------------------------------------------------

function fakeGpu() {
  const log = [];
  let mapped = new Uint32Array(8);
  const device = {
    log,
    setMapped(words) { mapped = words; },
    createBuffer: ({size, label, usage}) => ({size, label, usage, destroyed: false, destroy() { this.destroyed = true; },
      mapAsync: () => Promise.resolve(), getMappedRange: () => mapped.slice().buffer, unmap() {}}),
    createShaderModule: (d) => ({label: d.label, code: d.code}),
    createBindGroupLayout: (d) => ({...d}),
    createPipelineLayout: (d) => ({...d}),
    createComputePipeline: (d) => ({entryPoint: d.compute.entryPoint}),
    createBindGroup: (d) => ({...d}),
    queue: {writeBuffer: (buffer, offset, data) => log.push(['write', buffer.label, data.byteLength ?? data.length])},
  };
  const encoder = () => {
    const calls = [];
    return {calls,
      clearBuffer: (b) => calls.push(['clear', b.label]),
      copyBufferToBuffer: (a, ao, b) => calls.push(['copy', a.label, b.label]),
      beginComputePass: (d) => {
        calls.push(['begin', d.label]);
        return {setBindGroup: (i) => calls.push(['group', i]), setPipeline: (p) => calls.push(['pipeline', p.entryPoint]),
          dispatchWorkgroups: (...n) => calls.push(['dispatch', ...n]), end: () => calls.push(['end'])};
      }};
  };
  return {device, encoder};
}

async function makePass({width = 1920, height = 1080, lamps = 1000} = {}) {
  const {device, encoder} = fakeGpu();
  const lights = createLights();
  lights.setTileLamps('t', Array.from({length: lamps}, (_, i) => ({position: [i, 0, -i], intensity: 100, range: 20, flags: LIGHT_FLAG.SPOT})));
  const counters = {};
  const profiler = {setCounter: (k, v) => { counters[k] = v; }};
  const shaders = createShaderLib({read: readShader, log: {error() {}, warn() {}}});
  await shaders.load();
  const pass = await createPass({device, pools: {lights}, profiler, shaders, targets: {width, height}});
  const cam = createCamera().update({position: [0, 10, 0], world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 10, 0, 1],
    fovY: 1, aspect: width / height, near: 0.1, width, height, jitter: false});
  const frame = {uniforms: device.createBuffer({size: 512, label: 'frame'}), camera: cam, scene: {}};
  return {device, encoder, lights, counters, pass, frame};
}

test('at night the pass culls every resident light and assigns one workgroup per tile', async () => {
  const {device, encoder, lights, counters, pass, frame} = await makePass({lamps: 65069});
  assert.equal(pass.name, 'clusters');
  assert.equal(pass.budgetMs.rtx5090, 0.55);
  assert.ok(lights.clusterBuffers.cells && lights.clusterBuffers.indices && lights.clusterBuffers.lights, 'outputs published');
  lights.setNight(1);
  pass.prepare(frame);
  assert.ok(pass.active);
  assert.equal(counters['lights.resident'], 65069);
  const enc = encoder();
  pass.encode(enc);
  const groups = Math.ceil(65069 / 64);
  assert.deepEqual(enc.calls.filter((c) => c[0] === 'pipeline' || c[0] === 'dispatch'), [
    ['pipeline', 'lightHistogram'], ['dispatch', groups], ['pipeline', 'lightCompact'], ['dispatch', groups],
    ['pipeline', 'clusterAssign'], ['dispatch', 60, 34]]);
  assert.deepEqual(enc.calls[0], ['clear', 'vt:clusters:counters'], 'counters reset before the cull');
  assert.ok(enc.calls.some((c) => c[0] === 'copy' && c[2] === 'vt:clusters:readback-0'), 'counters go to the readback ring');
  assert.ok(device.log.some((w) => w[1] === 'vt:clusters:params' && w[2] === PARAMS_BYTES));

  // The next frame maps the ring slot without waiting and hands the counts to the profiler.
  const words = new Uint32Array(8);
  words.set([9000, 12, 345, 6, 9012]);
  device.setMapped(words);
  pass.prepare(frame);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(counters['lights.visible'], 9000);
  assert.equal(counters['lights.visibleDropped'], 12);
  assert.equal(counters['clusters.overflow'], 345);
  assert.equal(counters['clusters.tileOverflow'], 6);
  pass.dispose();
  assert.equal(lights.clusterBuffers, null);
});

test('by day the pass clears the cells once and then encodes nothing', async () => {
  const {encoder, lights, counters, pass, frame} = await makePass();
  lights.setNight(1);
  pass.prepare(frame);
  pass.encode(encoder());
  lights.setNight(0);
  pass.prepare(frame);
  assert.equal(pass.active, false);
  assert.equal(counters['lights.visible'], 0);
  const first = encoder();
  pass.encode(first);
  assert.deepEqual(first.calls, [['clear', 'vt:clusters:cells']]);
  const second = encoder();
  pass.prepare(frame);
  pass.encode(second);
  assert.deepEqual(second.calls, [], 'daylight costs no GPU work');
});

test('resize reallocates the grid buffers and republishes them', async () => {
  const {lights, pass} = await makePass();
  const before = lights.clusterBuffers;
  pass.resize(1920, 1080);
  assert.equal(lights.clusterBuffers, before, 'same size keeps the buffers');
  pass.resize(2560, 1440);
  const after = lights.clusterBuffers;
  assert.notEqual(after.cells, before.cells);
  assert.ok(before.cells.destroyed);
  assert.equal(after.grid.tilesX, 80);
  assert.equal(after.cells.size, 80 * 45 * 24 * 8);
  assert.ok(after.generation > before.generation);
});

test('lamp-sphere vs cluster-box test rejects far diagonal lamps the screen box let through and keeps reachable ones', () => {
  const view = {width: 1920, height: 1080, projX: 1.732 / (16 / 9), projY: 1.732, near: 0.1, far: CLUSTER_FAR_M};
  const [scale, bias] = sliceParams(view.near, view.far);
  // Cluster at the centre tile, around 100 m deep.
  const slice = depthSlice(100, [scale, bias]);
  const box = clusterBox(30, 16, slice, view);
  assert.ok(box.lo[2] <= 100 && box.hi[2] >= 100);
  // A 12 m pool 40 m to the side of the line of sight at the same depth: its screen box can cover the tile, the sphere cannot.
  assert.equal(sphereTouchesBox([40, 0, 100], 12, box), false, 'out-of-range diagonal lamp rejected');
  assert.equal(sphereTouchesBox([40, 30, 100], 12, box), false);
  // A lamp on the line of sight, one just beyond the slice that still reaches in, one far beyond.
  assert.equal(sphereTouchesBox([0, 0, 100], 1, box), true, 'lamp inside');
  assert.equal(sphereTouchesBox([0, 0, box.hi[2] + 5], 6, box), true, 'pool that reaches back into the slice');
  assert.equal(sphereTouchesBox([0, 0, box.hi[2] + 50], 6, box), false, 'pool entirely behind');
  // Box edge: a sphere whose centre is just outside along x touches iff the gap is within the radius.
  const edge = box.hi[0];
  assert.equal(sphereTouchesBox([edge + 2, 0, 100], 2.1, box), true);
  assert.equal(sphereTouchesBox([edge + 2, 0, 100], 1.9, box), false);
  // Last slice is open-ended, slice 0 starts at the camera.
  assert.equal(sphereTouchesBox([0, 0, 5e5], 1, clusterBox(30, 16, 23, view)), true);
  assert.equal(sphereTouchesBox([0, 0, 0.01], 0.1, clusterBox(30, 16, 0, view)), true);
});

test('clusterAssign applies the same sphere-vs-box test as the JS reference', async () => {
  const wgsl = stripComments(await readShader('clusters'));
  assert.match(wgsl, /fn boxDistSq\(/);
  assert.match(wgsl, /boxDistSq\(vp, boxLo, boxHi\) > rr \* rr/);
});

test('vehicle headlight spotlights pack 6-bit forward yaw inside Light.packed and decode in cluster-sample/fog WGSL', async () => {
  for (const [dx, dz] of [[1, 0], [0, 1], [-1, 0], [0, -1], [0.707, 0.707], [-0.8, 0.6]]) {
    const packed = packLight({
      colorClass: CLASS.headlight, intensity: 65, range: 26,
      flags: LIGHT_FLAG.VEHICLE | LIGHT_FLAG.SPOT, dir: [dx, 0, dz],
    });
    const back = unpackLight(packed);
    assert.equal(back.colorClass, CLASS.headlight);
    assert.equal(back.range, 26);
    assert.equal(back.flags, (LIGHT_FLAG.VEHICLE | LIGHT_FLAG.SPOT) >>> 0);
    assert.equal(back.yaw, encodeSpotYaw([dx, 0, dz]));
    assert.deepEqual(back.dir, decodeSpotDir(back.yaw));
    // Forward direction matches input azimuth within half a 5.625 deg step (< 0.05 rad) and dips downward.
    const len = Math.hypot(dx, dz);
    const dotHoriz = (back.dir[0] * dx + back.dir[2] * dz) / (len * Math.hypot(back.dir[0], back.dir[2]));
    assert.ok(dotHoriz > Math.cos(Math.PI / 64) - 1e-6, `azimuth accuracy for (${dx}, ${dz}): dot=${dotHoriz}`);
    assert.equal(back.dir[1], HEADLIGHT_DIP_Y, 'dipped low-beam onto the road');
  }
  // Both cluster-sample.wgsl and fog.wgsl decode the forward cone when LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT are set.
  for (const name of ['cluster-sample', 'fog']) {
    const wgsl = stripComments(await readShader(name));
    assert.match(wgsl, /LIGHT_FLAG_VEHICLE \| LIGHT_FLAG_SPOT/);
    assert.match(wgsl, /smoothstep\(0\.70, 0\.95/);
  }
  const sample = stripComments(await readShader('cluster-sample'));
  assert.match(sample, /coreD2/);
  assert.match(sample, /min\(ndf \* vis,/);
});
