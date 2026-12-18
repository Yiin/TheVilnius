// P4-10 AO pass: page table window, AoParams packing, feature-off null, and the pass lifecycle on a recording
// fake device (open-sky clear before depth exists, GTAO dispatch plus resolve after, resize and VRAM tracking).
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {createPass, pageWindow, packAoParams, AO_PARAMS_BYTES, PAGE_WINDOW, AO_SETTINGS} from '../src/webgpu/passes/ao.js';
import {createShaderLib} from '../src/webgpu/engine/shader-lib.js';
import {createTargets} from '../src/webgpu/engine/targets.js';
import {createCamera} from '../src/webgpu/engine/camera.js';
import {vram} from '../src/webgpu/engine/device.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => { try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; } };

test('createPass returns null synchronously without compute', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {}, shaders: {}, targets: {}}), null);
});

test('pageWindow centres a 16 x 16 leaf window on the camera and stores layer + 1', () => {
  const leaves = [{column: 10, row: 20, layer: 0}, {column: 3, row: 13, layer: 4}, {column: 2, row: 20, layer: 7}];
  const w = pageWindow(leaves, 10 * 500 + 120, 20 * 500 + 499);
  assert.equal(w.column, 2);
  assert.equal(w.row, 12);
  assert.equal(w.table.length, PAGE_WINDOW * PAGE_WINDOW);
  assert.equal(w.table[8 * 16 + 8], 1, 'camera leaf, layer 0');
  assert.equal(w.table[1 * 16 + 1], 5);
  assert.equal(w.table[8 * 16 + 0], 8, 'west edge of the window');
  assert.equal(w.table.reduce((a, b) => a + (b > 0), 0), 3);
  const away = pageWindow(leaves, 100000, 100000);
  assert.ok(away.table.every((x) => x === 0), 'leaves outside the window are not in the table');
  assert.ok(pageWindow(null, -10, -10).table.every((x) => x === 0));
  assert.equal(pageWindow([], -10, -10).column, -9, 'negative coordinates floor');
});

const view = (position = [1234.5, 30, 2345.25]) => ({
  position, fovY: Math.PI / 3, aspect: 16 / 9, near: 0.1, width: 1920, height: 1080,
  world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...position, 1],
});

test('packAoParams matches the AoParams layout in ao.wgsl', async () => {
  const cam = createCamera().update(view());
  const window = pageWindow([], cam.position[0], cam.position[2]);
  const buf = packAoParams({cam, full: [1920, 1080], frameIndex: 7, normals: true, window});
  assert.equal(buf.byteLength, AO_PARAMS_BYTES);
  const f = new Float32Array(buf), u = new Uint32Array(buf);
  assert.deepEqual(Array.from(f.slice(0, 12)), [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0], 'identity camera axes');
  assert.ok(Math.abs(f[13] - Math.tan(Math.PI / 6)) < 1e-6, '1/P11 = tan(fovY / 2)');
  assert.ok(Math.abs(f[14] - 0.1) < 1e-7);
  assert.deepEqual(Array.from(f.slice(20, 24)), [960, 540, 1920, 1080]);
  assert.equal(f[24], AO_SETTINGS.radiusM);
  assert.ok(Math.abs(f[26] - cam.proj[0] * 960) < 1e-3, 'full-res px per (m / depth)');
  assert.ok(Math.abs(f[28] - (1234.5 - window.column * 500)) < 1e-3);
  assert.ok(Math.abs(f[29] - (2345.25 - window.row * 500)) < 1e-3);
  assert.deepEqual(Array.from(u.slice(36, 40)), [7, 1, PAGE_WINDOW, 0]);
  assert.deepEqual(Array.from(f.slice(32, 36)), [AO_SETTINGS.pageOffsetM, ...AO_SETTINGS.fadePx, AO_SETTINGS.power].map(Math.fround));

  const wgsl = await readShader('ao');
  const struct = wgsl.match(/struct AoParams \{([\s\S]*?)\n\}/)[1];
  const fields = [...struct.matchAll(/^\s+(\w+)\s*:\s*vec4[fu]/gm)].map((m) => m[1]);
  assert.deepEqual(fields, ['right', 'up', 'back', 'proj', 'jitter', 'size', 'gtao', 'cam', 'fuse', 'flags']);
  assert.equal(fields.length * 16, AO_PARAMS_BYTES);
  assert.match(wgsl, /array<vec4u, 64>/, 'page table holds 16 x 16 u32');
});

test('ao-sample keeps its signature, the 1x1 fallback and multi-bounce that maps 1 to 1', async () => {
  const code = await readShader('ao-sample');
  assert.match(code, /fn ambientOcclusion\(frag: vec4f, bakedAo: f32\) -> f32/);
  assert.match(code, /return bakedAo;/);
  const [a, b, c] = code.match(/\(\(v \* ([\d.]+) - ([\d.]+)\) \* v \+ ([\d.]+)\) \* v/).slice(1).map(Number);
  const albedo = 0.35;
  assert.ok(Math.abs(a - (2.0404 * albedo - 0.3324)) < 1e-4);
  assert.ok(Math.abs(-b - (-4.7951 * albedo + 0.6417)) < 1e-4);
  assert.ok(Math.abs(c - (2.7552 * albedo + 0.6903)) < 1e-4);
  const bounce = (v) => Math.max(v, ((v * a - b) * v + c) * v);
  assert.ok(Math.abs(bounce(1) - 1) < 1e-3);
  assert.ok(bounce(0.3) > 0.4, 'corners are lifted');
  for (let v = 0; v < 1; v += 0.05) assert.ok(bounce(v + 0.05) >= bounce(v), 'monotonic');
});

// --- lifecycle on a recording fake device ----------------------------------------------------------------

function fakeDevice() {
  const log = [];
  const texture = (desc) => ({desc, destroyed: false, createView: (v) => ({texture: desc.label, v}), destroy() { this.destroyed = true; }});
  const pipeline = (kind) => (desc) => ({kind, desc, getBindGroupLayout: (i) => ({i})});
  const pass = (type, desc) => {
    const entry = {type, label: desc?.label, desc, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), dispatchWorkgroups: rec('dispatch'),
      draw: rec('draw'), end: rec('end')};
  };
  return {
    log, limits: {maxTextureDimension2D: 8192},
    createTexture: texture,
    createBuffer: (desc) => ({...desc, destroy() {}}),
    createSampler: (desc) => desc,
    createShaderModule: (desc) => desc,
    createComputePipeline: pipeline('compute'),
    createRenderPipeline: pipeline('render'),
    createBindGroup: (desc) => desc,
    queue: {writeBuffer: (buf, off, data) => log.push({type: 'write', label: buf.label, bytes: data.byteLength}), writeTexture() {}},
    encoder: {beginComputePass: (d) => pass('compute', d), beginRenderPass: (d) => pass('render', d)},
  };
}

test('the pass clears ao to open sky before depth exists, then runs GTAO and the resolve', async () => {
  const device = fakeDevice();
  // ao.js charges the process-wide tracker in engine/device.js; read it back from there.
  const tracked = {get: (label) => vram.snapshot().pools[label.split('/')[0]]?.labels[label] ?? 0};
  const targets = createTargets({device});
  targets.resize(1920, 1080);
  const shaders = createShaderLib({read: readShader, log: {error() {}, warn() {}}});
  const leaves = [{column: 2, row: 4, layer: 0}];
  const pages = {view: {pages: true}, leaves};
  const pass = await createPass({device, targets, shaders, pools: {renderAssets: {skyVisibility: {pages}}}});
  assert.equal(pass.name, 'ao');
  assert.equal(pass.budgetMs.rtx5090, 0.3);

  const cam = createCamera().update(view([1100, 20, 2200]));
  const frame = (wrote) => ({index: 3, camera: cam, wrote: new Set(wrote),
    attach(name, o) { this.wrote.add(name); return {view: targets.get(name).view, storeOp: 'store', ...o}; }});

  pass.prepare(frame([]));
  pass.encode(device.encoder, frame([]));
  const open = device.log.filter((e) => e.type === 'render');
  assert.equal(open.length, 1);
  assert.deepEqual(open[0].desc.colorAttachments[0].clearValue, {r: 1, g: 1, b: 1, a: 1});
  assert.equal(device.log.filter((e) => e.type === 'compute').length, 0);

  device.log.length = 0;
  pass.encode(device.encoder, frame(['depth', 'normal']));
  const compute = device.log.filter((e) => e.type === 'compute');
  const render = device.log.filter((e) => e.type === 'render');
  assert.equal(compute.length, 1);
  assert.deepEqual(compute[0].calls.find((c) => c[0] === 'dispatch').slice(1), [120, 68], '960x540 in 8x8 groups');
  assert.deepEqual(render[0].calls.find((c) => c[0] === 'draw'), ['draw', 3]);
  const resolveGroup = render[0].calls.find((c) => c[0] === 'setBindGroup')[2];
  assert.deepEqual(resolveGroup.entries.find((e) => e.binding === 5).resource, {pages: true}, 'render-assets pages bound');
  assert.ok(device.log.some((e) => e.type === 'write' && e.label === 'vt:ao:pages'), 'page table uploaded');
  assert.equal(tracked.get('targets/ao-gtao'), 960 * 540 * 8);

  targets.resize(1280, 720);
  pass.resize(1280, 720);
  device.log.length = 0;
  pass.encode(device.encoder, frame(['depth']));
  assert.deepEqual(device.log.find((e) => e.type === 'compute').calls.find((c) => c[0] === 'dispatch').slice(1), [80, 45]);
  assert.equal(tracked.get('targets/ao-gtao'), 640 * 360 * 8, 'old gtao texture untracked on resize');
  assert.ok(!device.log.some((e) => e.label === 'vt:ao:pages'), 'unchanged page table is not re-uploaded');

  pass.dispose();
  assert.equal(tracked.get('targets/ao-gtao'), 0);
  assert.equal(tracked.get('drawlists/ao-uniforms'), 0);
});
