// Engine skeleton (bead P2-09): pass order and stubs, frame graph scopes and present fallback, targets
// lifetime, reverse-Z jittered camera and camera-relative precision, WGSL sample stubs and composition, and
// createEngine driven through the bridge facade. No GPU: a recording fake device stands in.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {DirectionalLight, PerspectiveCamera, Scene} from 'three';

import {SAMPLE_FUNCTIONS, SHADER_MODULE_ORDER, FRAME_BYTES, STRUCTS} from '../src/webgpu/engine/contract.js';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {createGpuProfiler} from '../src/webgpu/engine/profiler.js';
import {PASSES, PASS_ORDER} from '../src/webgpu/passes/index.js';
import {createFrameGraph, POST_LATE_ORDER, SKY_BLUE} from '../src/webgpu/engine/frame-graph.js';
import {createTargets, SCREEN_TARGETS, SHADOW_CASCADE_SIZE} from '../src/webgpu/engine/targets.js';
import {
  createCamera, halton, HALTON_16, invert4, jitterProjection, mul4, relative, reverseZInfinite, splitF64,
} from '../src/webgpu/engine/camera.js';
import {composeShader, createShaderLib, stripComments, SURFACE_FALLBACK} from '../src/webgpu/engine/shader-lib.js';
import {createEngine, packFrame, sunFrom} from '../src/webgpu/engine/engine.js';
import {createPresenter} from '../src/webgpu/bridge/facade.js';

const BLUEPRINT_ORDER = ['cull', 'shadows', 'sky', 'fog', 'clusters', 'opaque', 'water', 'foliage', 'crowns',
  'transit', 'ao', 'highlight', 'post'];
const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};

// --- fake WebGPU ----------------------------------------------------------------------------------------

function fakeDevice({timestamps = false, compute = false} = {}) {
  const log = [];
  const textures = [];
  const buffer = ({size, label}) => ({
    size, label, destroyed: false, destroy() { this.destroyed = true; },
    mapAsync: () => Promise.resolve(), getMappedRange: () => new ArrayBuffer(size), unmap() {},
  });
  const pass = (type, desc) => {
    const entry = {type, desc, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'), draw: rec('draw'),
      dispatchWorkgroups: rec('dispatch'), end: () => { entry.ended = true; }};
  };
  const device = {
    log, textures,
    features: new Set(timestamps ? ['timestamp-query'] : []),
    limits: {maxTextureDimension2D: 8192, maxBufferSize: 1 << 30},
    createBuffer: buffer,
    createQuerySet: (d) => ({...d}),
    createTexture(desc) {
      const t = {desc, destroyed: false, destroy() { this.destroyed = true; }, createView: (d) => ({texture: t, desc: d})};
      textures.push(t);
      return t;
    },
    createCommandEncoder: (d) => ({
      label: d?.label,
      beginRenderPass: (desc) => pass('render', desc),
      beginComputePass: (desc) => pass('compute', desc),
      resolveQuerySet: (...a) => log.push({type: 'resolve', a}),
      copyBufferToBuffer: (...a) => log.push({type: 'copy', a}),
      finish: () => { log.push({type: 'finish'}); return {label: d?.label}; },
    }),
    createShaderModule: (d) => { log.push({type: 'shader', d}); return {d}; },
    createRenderPipeline: (d) => { log.push({type: 'pipeline', d}); return {d, getBindGroupLayout: (i) => ({i})}; },
    createBindGroup: (d) => ({d}),
    queue: {
      submit: (list) => log.push({type: 'submit', list}),
      writeBuffer: (...a) => log.push({type: 'writeBuffer', a}),
      writeTexture: () => {},
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  if (compute) {
    // Compute-capable: sky, fog and clusters build instead of returning null.
    device.createComputePipeline = (d) => { log.push({type: 'pipeline', d}); return {d, getBindGroupLayout: (i) => ({i})}; };
    device.createSampler = (d) => ({d});
    device.createBindGroupLayout = (d) => ({d});
    device.createPipelineLayout = (d) => ({d});
  }
  return device;
}

function fakeContext() {
  return {
    configured: null,
    configure(c) { this.configured = c; },
    unconfigure() { this.configured = null; },
    getCurrentTexture: () => ({createView: () => ({swapChain: true})}),
  };
}

// A pass that records its calls. gpuPasses = number of render passes it begins in encode().
function recordingPass(name, calls, {gpuPasses = 1, late = false, lights = false, shadow = false, reflect = false, present = false, attach = null} = {}) {
  const pass = {
    name, budgetMs: {laptop: 1, rtx5090: 0.5},
    resize: (w, h) => calls.push(`${name}.resize(${w}x${h})`),
    prepare: () => calls.push(`${name}.prepare`),
    encode(encoder, frame) {
      calls.push(`${name}.encode`);
      for (let i = 0; i < gpuPasses; i++) {
        const colorAttachments = attach ? [frame.attach(attach)] : [];
        encoder.beginRenderPass({label: name, colorAttachments}).end();
      }
      if (present) frame.presented = true;
    },
    dispose: () => calls.push(`${name}.dispose`),
  };
  if (late) pass.encodeLate = () => calls.push(`${name}.late`);
  if (lights) pass.prepareLights = () => calls.push(`${name}.prepareLights`);
  if (shadow) pass.encodeShadow = () => {};
  if (reflect) pass.encodeReflection = () => {};
  return pass;
}

function graphCtx(device, profiler = null) {
  return {device, contract: {}, targets: createTargets({device, vram: createVramTracker()}), pools: {}, profiler, scene: {}};
}

const frameOf = (index = 0) => ({index, output: {swapChain: true}});

// --- pass list and stubs --------------------------------------------------------------------------------

test('passes/index.js lists all 13 passes in blueprint order', () => {
  assert.deepEqual(PASS_ORDER, BLUEPRINT_ORDER);
  assert.deepEqual(PASSES.map((p) => p.name), BLUEPRINT_ORDER);
  assert.ok(Object.isFrozen(PASSES));
});

test('every pass stub exports createPass and returns null (feature off)', async () => {
  for (const name of BLUEPRINT_ORDER) {
    const module = await import(`../src/webgpu/passes/${name}.js`);
    assert.equal(typeof module.createPass, 'function', name);
    assert.equal(module.createPass({}), null, name);
    assert.equal(PASSES.find((p) => p.name === name).createPass, module.createPass, name);
  }
});

// --- frame graph ----------------------------------------------------------------------------------------

test('frame graph runs prepareLights before clusters, encodeLate before ao/water/fog/post, then resolves before submit', async () => {
  const device = fakeDevice({timestamps: true});
  const profiler = createGpuProfiler({device});
  const calls = [];
  const ctx = graphCtx(device, profiler);
  ctx.pools.fog = {apply() { calls.push('fog.apply'); return true; }};
  const passes = BLUEPRINT_ORDER.map((name) => ({name, createPass: () => recordingPass(name, calls, {
    late: name === 'cull' || name === 'opaque' || name === 'foliage',
    lights: name === 'transit',
    shadow: name === 'opaque', reflect: name === 'opaque' || name === 'transit',
    present: name === 'post'})}));
  const graph = await createFrameGraph({ctx, passes, format: 'bgra8unorm'});
  assert.deepEqual(graph.order, BLUEPRINT_ORDER);
  graph.resize(640, 360);
  calls.length = 0;
  profiler.frame(0);
  const frame = frameOf();
  graph.run(frame);
  const early = BLUEPRINT_ORDER.filter((n) => !POST_LATE_ORDER.includes(n));
  assert.deepEqual(calls, [
    'transit.prepareLights',
    ...BLUEPRINT_ORDER.map((n) => `${n}.prepare`),
    ...early.map((n) => `${n}.encode`),
    'cull.late', 'opaque.late', 'foliage.late',
    'ao.encode', 'water.encode', 'highlight.encode', 'fog.apply', 'post.encode',
  ]);
  assert.ok(calls.indexOf('transit.prepareLights') < calls.indexOf('clusters.prepare'),
    'vehicle lights register before clusters.prepare uploads them (0-frame lag)');
  for (const lateName of ['cull.late', 'opaque.late', 'foliage.late']) {
    for (const consumer of ['ao.encode', 'water.encode', 'fog.apply', 'post.encode']) {
      assert.ok(calls.indexOf(lateName) < calls.indexOf(consumer), `${lateName} runs before ${consumer}`);
    }
  }
  assert.deepEqual(frame.casters.map((p) => p.name), ['opaque']);
  assert.deepEqual(frame.reflectors.map((p) => p.name), BLUEPRINT_ORDER.filter((n) => n === 'opaque' || n === 'transit'),
    'reflectors include passes without encodeShadow');
  const types = device.log.map((e) => e.type);
  assert.ok(types.indexOf('resolve') < types.indexOf('finish'), 'timestamps resolve inside the frame encoder');
  assert.ok(types.indexOf('finish') < types.indexOf('submit'));
  assert.equal(types.filter((t) => t === 'submit').length, 1);
  assert.ok(!device.log.some((e) => e.desc?.label?.startsWith?.('vt:present')), 'post presented: no fallback');
});

test('frame graph gives every GPU pass a paired profiler scope named after its pass', async () => {
  const device = fakeDevice({timestamps: true});
  const profiler = createGpuProfiler({device});
  const calls = [];
  const own = {querySet: {}, beginningOfPassWriteIndex: 30, endOfPassWriteIndex: 31};
  const passes = [
    {name: 'sky', createPass: () => recordingPass('sky', calls)},
    {name: 'opaque', createPass: () => recordingPass('opaque', calls, {gpuPasses: 2})},
    {name: 'post', createPass: () => ({...recordingPass('post', calls, {present: true}),
      encode(encoder, frame) { encoder.beginComputePass({timestampWrites: own}).end(); frame.presented = true; }})},
  ];
  const graph = await createFrameGraph({ctx: graphCtx(device, profiler), passes, format: 'bgra8unorm'});
  graph.resize(64, 64);
  profiler.frame(0);
  graph.run(frameOf());
  const begun = device.log.filter((e) => e.type === 'render' || e.type === 'compute');
  assert.deepEqual(begun.map((e) => e.desc.timestampWrites.beginningOfPassWriteIndex), [0, 2, 4, 30]);
  assert.deepEqual(begun.map((e) => e.desc.timestampWrites.endOfPassWriteIndex), [1, 3, 5, 31]);
  assert.ok(begun.every((e) => e.ended));
  const resolve = device.log.find((e) => e.type === 'resolve');
  assert.equal(resolve.a[2], 6, 'resolves 3 scopes x 2 timestamps');
  await new Promise((resolve) => setImmediate(resolve));   // the readback resolves
  assert.deepEqual(Object.keys(profiler.snapshot().passes), ['sky', 'opaque', 'opaque/2']);
  assert.equal(profiler.snapshot().ring.dropped, 0);
});

test('frame graph presents a sky-blue clear while nothing draws, an HDR blit once a pass writes HDR', async () => {
  const device = fakeDevice();
  const stubs = await createFrameGraph({ctx: graphCtx(device), format: 'bgra8unorm'});
  assert.deepEqual(stubs.order, [], 'every stub is off');
  stubs.resize(32, 32);
  stubs.run(frameOf());
  const clear = device.log.find((e) => e.type === 'render');
  assert.equal(clear.desc.label, 'vt:present:clear');
  assert.deepEqual(clear.desc.colorAttachments[0].clearValue, SKY_BLUE);
  assert.deepEqual(clear.desc.colorAttachments[0].view, {swapChain: true});

  const device2 = fakeDevice();
  const calls = [];
  const graph = await createFrameGraph({ctx: graphCtx(device2), format: 'bgra8unorm',
    passes: [{name: 'opaque', createPass: () => recordingPass('opaque', calls, {attach: 'hdr', gpuPasses: 2})}]});
  graph.resize(32, 32);
  const frame = frameOf();
  graph.run(frame);
  const renders = device2.log.filter((e) => e.type === 'render');
  assert.equal(renders[0].desc.colorAttachments[0].loadOp, 'clear', 'first HDR writer clears');
  assert.equal(renders[1].desc.colorAttachments[0].loadOp, 'load', 'later writers load');
  assert.equal(renders[2].desc.label, 'vt:present:blit');
  assert.deepEqual(renders[2].calls.find((c) => c[0] === 'draw'), ['draw', 3]);
  const shader = device2.log.find((e) => e.type === 'shader');
  assert.match(shader.d.code, /pow\(m/, 'non-sRGB swap chain gets a gamma encode');
  assert.equal(frame.attach('depth').depthClearValue, 0, 'reverse-Z depth clears to 0');
});

test('frame graph rejects a pass that breaks the interface', async () => {
  const device = fakeDevice();
  await assert.rejects(createFrameGraph({ctx: graphCtx(device), format: 'bgra8unorm',
    passes: [{name: 'bad', createPass: () => ({name: 'bad', budgetMs: {laptop: 1, rtx5090: 1}})}]}), /missing resize/);
});

test('frame graph resize reaches targets and passes once per size change; dispose disposes passes', async () => {
  const device = fakeDevice();
  const calls = [];
  const graph = await createFrameGraph({ctx: graphCtx(device), format: 'bgra8unorm',
    passes: [{name: 'sky', createPass: async () => recordingPass('sky', calls)}]});
  assert.equal(graph.resize(100, 50), true);
  assert.equal(graph.resize(100, 50), false);
  assert.equal(graph.resize(200, 50), true);
  graph.dispose();
  assert.deepEqual(calls, ['sky.resize(100x50)', 'sky.resize(200x50)', 'sky.dispose']);
});

// --- targets --------------------------------------------------------------------------------------------

test('targets reallocate on resize, free the old set and keep VRAM accounting exact', () => {
  const device = fakeDevice();
  const vram = createVramTracker();
  const targets = createTargets({device, vram});
  const cascades = targets.shadowCascades;
  assert.deepEqual(cascades.texture.desc.size, [SHADOW_CASCADE_SIZE, SHADOW_CASCADE_SIZE, 3]);
  assert.equal(cascades.texture.desc.format, 'depth32float');
  assert.equal(cascades.bytes, 48 * 1024 * 1024);
  assert.equal(vram.status('shadows').bytes, 48 * 1024 * 1024);
  assert.throws(() => targets.get('hdr'), /resize/);

  assert.equal(targets.resize(1920, 1080), true);
  const first = targets.names.map((n) => targets.get(n));
  assert.equal(first.length, Object.keys(SCREEN_TARGETS).length);
  assert.equal(targets.get('ao').width, 960, 'AO is half resolution');
  assert.equal(targets.get('depth').format, 'depth32float');
  const expected = 1920 * 1080 * (8 + 4 + 4 + 4 + 8 + 8) + 960 * 540;
  assert.equal(vram.status('targets').bytes, expected);
  assert.ok(expected < 0.45e9);

  assert.equal(targets.resize(1920, 1080), false);
  assert.equal(targets.resize(1280, 720), true);
  assert.ok(first.every((t) => t.texture.destroyed), 'old targets destroyed');
  assert.equal(targets.generation, 2);
  assert.equal(vram.status('targets').bytes, 1280 * 720 * 36 + 640 * 360);
  const {read, write} = targets.history(7);
  assert.notEqual(read, write);
  assert.equal(targets.history(8).read, write, 'history ping-pongs');

  targets.dispose();
  assert.equal(vram.snapshot().total, 0);
  assert.ok(cascades.texture.destroyed);
});

// --- camera ---------------------------------------------------------------------------------------------

const project = (m, [x, y, z]) => {
  const v = [0, 1, 2, 3].map((r) => m[r] * x + m[4 + r] * y + m[8 + r] * z + m[12 + r]);
  return [v[0] / v[3], v[1] / v[3], v[2] / v[3]];
};
const identityWorld = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const view = (over = {}) => ({position: [20000.123456, 35.5, -15000.654321], world: identityWorld,
  fovY: Math.PI / 3, aspect: 16 / 9, near: 0.5, width: 1920, height: 1080, ...over});

test('reverse-Z infinite projection: depth 1 at near, falls toward 0 with distance', () => {
  const p = reverseZInfinite(Math.PI / 3, 16 / 9, 0.5);
  assert.ok(Math.abs(project(p, [0, 0, -0.5])[2] - 1) < 1e-12);
  let last = 1;
  for (const d of [1, 10, 100, 1e4, 1e6]) {
    const z = project(p, [0, 0, -d])[2];
    assert.ok(z < last && z > 0, `depth at ${d} m`);
    last = z;
  }
  assert.ok(last < 1e-6);
});

test('Halton jitter: 16 distinct sub-pixel offsets, shifting every projected point by exactly the jitter', () => {
  assert.equal(halton(1, 2), 0.5);
  assert.equal(halton(2, 3), 2 / 3);
  assert.equal(new Set(HALTON_16.map(String)).size, 16);
  for (const [x, y] of HALTON_16) assert.ok(x >= -0.5 && x < 0.5 && y >= -0.5 && y < 0.5);
  const p = reverseZInfinite(1, 1.5, 0.3);
  const j = jitterProjection(p, 0.001, -0.002);
  for (const pt of [[1, 2, -5], [-30, 4, -900]]) {
    const a = project(p, pt), b = project(j, pt);
    assert.ok(Math.abs(b[0] - a[0] - 0.001) < 1e-12 && Math.abs(b[1] - a[1] + 0.002) < 1e-12);
    assert.ok(Math.abs(b[2] - a[2]) < 1e-15, 'jitter leaves depth alone');
  }
  const cam = createCamera();
  const seen = [];
  for (let i = 0; i < 17; i++) seen.push(cam.update(view()).jitter.slice(0, 2).map((v, k) => v * [1920, 1080][k] / 2));
  assert.deepEqual(seen[16].map((v) => +v.toFixed(9)), seen[0].map((v) => +v.toFixed(9)), 'sequence repeats after 16');
  assert.deepEqual(seen[0].map((v) => +v.toFixed(9)), HALTON_16[0].map((v) => +v.toFixed(9)));
});

test('camera: history resets on first frame, teleports, sharp turns, fov and size changes and cut()', () => {
  const cam = createCamera();
  assert.equal(cam.update(view()).historyReset, true, 'first frame');
  const steady = cam.update(view({position: [20000.6, 35.5, -15000.6]}));
  assert.equal(steady.historyReset, false);
  assert.equal(cam.update(view({position: [20100, 35.5, -15000]})).historyReset, true, '100 m teleport');
  assert.equal(cam.update(view({position: [20100, 35.5, -15000]})).historyReset, false);
  const c = Math.cos(0.7), s = Math.sin(0.7);   // 40 degree yaw
  assert.equal(cam.update(view({position: [20100, 35.5, -15000], world: [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]})).historyReset, true);
  assert.equal(cam.update(view({position: [20100, 35.5, -15000], world: [c, 0, -s, 0, 0, 1, 0, 0, s, 0, c, 0, 0, 0, 0, 1]})).historyReset, false);
  assert.equal(cam.update(view({position: [20100, 35.5, -15000], fovY: 0.9})).historyReset, true, 'fov and turn');
  assert.equal(cam.update(view({position: [20100, 35.5, -15000], fovY: 0.9, width: 1280, height: 720})).historyReset, true, 'resize');
  cam.cut();
  assert.equal(cam.update(view({position: [20100, 35.5, -15000], fovY: 0.9, width: 1280, height: 720})).historyReset, true, 'cut()');
});

test('camera: previous viewProj and jitter for motion vectors; reset frames have zero motion', () => {
  const cam = createCamera();
  const a = cam.update(view());
  assert.deepEqual(a.prevViewProj, a.viewProjNoJitter);
  assert.deepEqual(a.jitter.slice(2), a.jitter.slice(0, 2));
  const b = cam.update(view({position: [20001, 35.5, -15000.654321]}));
  assert.equal(b.prevViewProj, a.viewProjNoJitter);
  assert.deepEqual(b.jitter.slice(2), a.jitter.slice(0, 2));
  assert.deepEqual(b.prevPosition, a.position);
  // invViewProj inverts the jittered viewProj.
  const id = mul4(b.viewProj, b.invViewProj);
  for (let i = 0; i < 16; i++) assert.ok(Math.abs(id[i] - (i % 5 === 0 ? 1 : 0)) < 1e-9);
  assert.equal(invert4(new Float64Array(16)), null);
  // No world translation in any matrix: the camera-relative origin projects to the image centre.
  const [x, y] = project(b.viewProjNoJitter, [0, 0, -10]);
  assert.ok(Math.abs(x) < 1e-12 && Math.abs(y) < 1e-12);
});

test('camera-relative float32 positions keep sub-millimetre precision 25 km from the centre', () => {
  const camera = [24987.123456789, 112.25, -21013.987654321];
  const origin = [24987.6543210987, 100.125, -21012.3456789012];
  const rel = relative(origin, camera);
  const naive = [0, 1, 2].map((i) => Math.fround(origin[i]) - Math.fround(camera[i]));
  for (let i = 0; i < 3; i++) {
    const exact = origin[i] - camera[i];
    assert.ok(Math.abs(rel[i] - exact) < 1e-6, `relative error ${Math.abs(rel[i] - exact)}`);
  }
  assert.ok(naive.some((v, i) => Math.abs(v - (origin[i] - camera[i])) > 1e-4), 'naive float32 loses about a millimetre');
  for (const v of camera) {
    const [hi, lo] = splitF64(v);
    assert.equal(hi, Math.fround(v));
    assert.ok(Math.abs(hi + lo - v) < 1e-9);
  }
  const state = createCamera().update(view({position: camera}));
  assert.deepEqual(Array.from(state.relative(origin)), Array.from(rel));
});

// --- WGSL samples and composition -----------------------------------------------------------------------

const signatures = (code) => [...stripComments(code).matchAll(/\bfn\s+\w+\s*\([^)]*\)\s*->\s*[\w<>]+/g)]
  .map((m) => m[0].replace(/\s+/g, ' ').replace(/\( /g, '(').replace(/ \)/g, ')'));

test('every *-sample.wgsl stub exposes exactly its fixed signatures and nothing else', async () => {
  for (const [file, expected] of Object.entries(SAMPLE_FUNCTIONS)) {
    const code = await readShader(file);
    assert.ok(code, `${file}.wgsl exists`);
    assert.deepEqual(signatures(code), expected, file);
    const decls = stripComments(code).match(/^\s*(const|var|struct|alias|override)\b/gm);
    assert.equal(decls, null, `${file}.wgsl declares no module-scope names besides its functions`);
  }
  assert.match(await readShader('sky-sample'), /return color;/);
  assert.match(await readShader('shadow-sample'), /return 1\.0;/);
  assert.match(await readShader('cluster-sample'), /return vec3f\(0\.0\);/);
  assert.match(await readShader('ao-sample'), /return bakedAo;/);
});

test('shader-lib composes modules in contract order, once each, with a Surface fallback and line mapping', async () => {
  const lib = createShaderLib({read: readShader});
  await lib.load();
  const entry = '@fragment fn fs() -> @location(0) vec4f { return vec4f(sunShadow(vec3f(0.0), vec3f(0.0, 1.0, 0.0), 1.0)); }';
  const composed = lib.compose(entry);
  const order = [...composed.code.matchAll(/^\/\/ @module (\S+)$/gm)].map((m) => m[1]);
  const expected = [...SHADER_MODULE_ORDER.filter((n) => lib.source(n) !== null), 'entry'];
  if (!lib.source('material')) expected.splice(1, 0, 'surface-fallback');
  assert.deepEqual(order, expected);
  assert.deepEqual(composed.modules, order);
  const fallback = lib.compose(entry, {include: ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample']});
  assert.deepEqual(fallback.modules, ['common', 'surface-fallback', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample', 'entry']);
  const fns = [...stripComments(composed.code).matchAll(/\bfn\s+(\w+)/g)].map((m) => m[1]);
  assert.equal(new Set(fns).size, fns.length, 'no function defined twice');
  for (const sig of Object.values(SAMPLE_FUNCTIONS).flat()) assert.ok(signatures(composed.code).includes(sig), sig);

  // Line mapping: the entry's first line and a line inside shadow-sample.wgsl.
  const lines = composed.code.split('\n');
  assert.deepEqual(composed.locate(lines.indexOf(entry) + 1), {module: 'entry', line: 1});
  const sunLine = lines.findIndex((l) => l.startsWith('fn sunShadow')) + 1;
  const own = (await readShader('shadow-sample')).split('\n').findIndex((l) => l.startsWith('fn sunShadow')) + 1;
  assert.deepEqual(composed.locate(sunLine), {module: 'shadow-sample', line: own});

  // A subset keeps contract order; no Surface use means no fallback.
  const compute = lib.compose('@compute @workgroup_size(1) fn main() {}', {include: ['ao-sample', 'common']});
  assert.deepEqual(compute.modules, ['common', 'ao-sample', 'entry']);
  assert.throws(() => lib.compose('x', {include: ['nope']}), /unknown module/);
});

test('composeShader: a real Surface in material.wgsl replaces the fallback; missing required modules throw', () => {
  const modules = {common: '// common', 'cluster-sample': 'fn localLights(mat: Surface) -> vec3f { return vec3f(0.0); }',
    material: 'struct Surface { albedo: vec3f }'};
  const withMaterial = composeShader({entry: '', modules, include: ['common', 'cluster-sample', 'material']});
  assert.ok(!withMaterial.modules.includes('surface-fallback'));
  assert.equal(withMaterial.code.match(/struct Surface/g).length, 1);
  const without = composeShader({entry: '', modules, include: ['common', 'cluster-sample', 'lighting']});
  assert.deepEqual(without.modules, ['common', 'surface-fallback', 'cluster-sample', 'entry'], 'missing optional lighting skipped');
  assert.ok(without.code.includes(SURFACE_FALLBACK));
  assert.throws(() => composeShader({entry: '', modules: {}, include: ['common']}), /not loaded/);
  assert.deepEqual(SHADER_MODULE_ORDER.slice(0, 5), ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample']);
});

test('shader-lib load fails clearly when a required module is missing', async () => {
  const lib = createShaderLib({read: async (name) => (name === 'ao-sample' ? null : 'x')});
  await assert.rejects(lib.load(), /ao-sample\.wgsl failed to load/);
});

// --- engine ---------------------------------------------------------------------------------------------

test('packFrame writes the Frame uniform at the contract offsets', () => {
  const cam = createCamera().update(view());
  const buf = packFrame(cam, {frameIndex: 42, flags: 0x100, sun: {dir: [0, 1, 0], illuminance: 3, color: [1, 0.9, 0.8], sky: 0.5}});
  assert.equal(buf.byteLength, FRAME_BYTES);
  const f32 = new Float32Array(buf), u32 = new Uint32Array(buf);
  const at = Object.fromEntries(STRUCTS.Frame.fields.map(([n, o]) => [n, o / 4]));
  assert.equal(f32[at.viewProj + 11], -1);
  assert.equal(f32[at.screen], 1920);
  assert.equal(u32[at.frameIndex], 42);
  assert.equal(u32[at.flags], 0x100);
  assert.equal(f32[at.sunDir + 3], 3);
  assert.equal(u32[at.clusters], 60);
  assert.equal(u32[at.clusters + 1], 34);
  assert.equal(f32[at.cameraWorldHi] + f32[at.cameraWorldLo], Math.fround(20000.123456) + Math.fround(20000.123456 - Math.fround(20000.123456)));
});

test('sunFrom picks the brightest directional light and points toward the sun', () => {
  const sun = new DirectionalLight(0xffffff, 3);
  sun.position.set(0, 100, 100);
  sun.updateMatrixWorld();
  sun.target.updateMatrixWorld();
  const dim = new DirectionalLight(0xffffff, 0.5);
  const s = sunFrom([dim, sun]);
  assert.equal(s.illuminance, 3);
  assert.ok(Math.abs(s.dir[1] - Math.SQRT1_2) < 1e-9 && Math.abs(s.dir[2] - Math.SQRT1_2) < 1e-9);
  assert.equal(sunFrom([]), null);
});

test('createEngine drives the frame graph through the facade: uniforms, sky clear, settle frames, resize, dispose', async () => {
  const device = fakeDevice();
  const context = fakeContext();
  const canvas = {width: 320, height: 180, style: {}};
  let t = 0;
  const engine = await createEngine({adapter: {}, device, canvas, context, format: 'bgra8unorm', shaderRead: readShader, now: () => (t += 4)});
  assert.equal(context.configured.format, 'bgra8unorm');
  assert.deepEqual(engine.graph.order, [], 'all 13 stubs are off');
  assert.equal(engine.targets.width, 320);

  const frames = [];
  const presenter = createPresenter({canvas, engine, helper: () => { throw new Error('no helper'); },
    raf: (fn) => { frames.push(fn); return frames.length; }, caf: () => {}});
  const renderer = presenter.facade();
  const scene = new Scene();
  const sun = new DirectionalLight(0xffffff, 2);
  sun.position.set(1, 1, 0);
  scene.add(sun);
  const camera = new PerspectiveCamera(60, 16 / 9, 0.5, 1e5);
  camera.position.set(12000.25, 40, -8000.5);
  camera.updateMatrixWorld();
  renderer.render(scene, camera);
  assert.equal(presenter.presented, true);
  assert.ok(engine.scene.sun.illuminance === 2);

  const writes = device.log.filter((e) => e.type === 'writeBuffer');
  assert.equal(writes.length, 1);
  assert.equal(writes[0].a[2].byteLength, FRAME_BYTES);
  const clear = device.log.find((e) => e.type === 'render');
  assert.deepEqual(clear.desc.colorAttachments[0].clearValue, SKY_BLUE);
  assert.equal(device.log.filter((e) => e.type === 'submit').length, 1);
  const first = engine.camera.previous;
  assert.equal(first.historyReset, true);
  assert.deepEqual(first.position, [12000.25, 40, -8000.5]);

  // Settle frames: the loop renders nothing, the facade re-presents, the engine advances the jitter.
  renderer.setAnimationLoop(() => {});
  frames.shift()(0);
  const settled = engine.camera.previous;
  assert.notEqual(settled, first);
  assert.equal(settled.historyReset, false);
  assert.notDeepEqual(settled.jitter.slice(0, 2), first.jitter.slice(0, 2));
  assert.equal(device.log.filter((e) => e.type === 'submit').length, 2);

  // Resize reallocates targets and resets history on the next frame.
  const old = engine.targets.get('hdr').texture;
  renderer.setSize(640, 360);
  assert.equal(engine.targets.width, 640);
  assert.ok(old.destroyed);
  renderer.render(scene, camera);
  assert.equal(engine.camera.previous.historyReset, true);
  assert.equal(renderer.info.render.calls, 0);

  renderer.dispose();
  assert.equal(context.configured, null);
  assert.ok(device.textures.every((tex) => tex.destroyed), 'every texture freed on dispose');
});

// --- compute passes, fog hook and ?aa=off (beads yxl.58, .60, .63) ------------------------------------------

test('compute-capable engine registers sky, fog, clusters and post; fog.apply runs between the last scene pass and post', async () => {
  const device = fakeDevice({compute: true});
  const canvas = {width: 320, height: 180, style: {}};
  const engine = await createEngine({adapter: {}, device, canvas, context: fakeContext(), format: 'bgra8unorm',
    shaderRead: readShader, now: () => 0});
  const order = engine.graph.order;
  for (const name of ['sky', 'fog', 'clusters']) assert.ok(order.includes(name), `${name} joins the graph`);
  assert.ok(order.indexOf('sky') < order.indexOf('fog') && order.indexOf('fog') < order.indexOf('clusters'));
  assert.equal(typeof engine.pools.fog?.apply, 'function');
  engine.dispose?.();
});

test('frame graph calls pools.fog.apply after every pass before post, with its own profiler scope', async () => {
  const device = fakeDevice({timestamps: true});
  const profiler = createGpuProfiler({device});
  const calls = [];
  const ctx = graphCtx(device, profiler);
  ctx.pools.fog = {apply(encoder, frame) {
    calls.push('fog.apply');
    encoder.beginRenderPass({label: 'fog-apply', colorAttachments: [frame.attach('hdr')]}).end();
    return true;
  }};
  const names = ['opaque', 'transit', 'highlight', 'post'];
  const passes = names.map((name) => ({name, createPass: () => recordingPass(name, calls, {attach: 'hdr', present: name === 'post'})}));
  const graph = await createFrameGraph({ctx, passes, format: 'bgra8unorm'});
  graph.resize(640, 360);
  calls.length = 0;
  profiler.frame(0);
  graph.run(frameOf());
  const enc = calls.filter((c) => c.endsWith('.encode') || c === 'fog.apply');
  assert.deepEqual(enc, ['opaque.encode', 'transit.encode', 'highlight.encode', 'fog.apply', 'post.encode']);
  assert.ok(device.log.some((e) => e.type === 'render' && e.desc.label === 'fog-apply'));
  assert.ok(device.log.filter((e) => e.type === 'render').every((e) => e.desc.timestampWrites), 'every pass is profiled');
});

test('?aa=off zeroes the camera jitter for every frame', async () => {
  const saved = globalThis.location;
  globalThis.location = {search: '?aa=off'};
  try {
    const device = fakeDevice();
    const engine = await createEngine({adapter: {}, device, canvas: {width: 320, height: 180, style: {}},
      context: fakeContext(), format: 'bgra8unorm', shaderRead: readShader, now: () => 0});
    const renderer = createPresenter({canvas: {width: 320, height: 180, style: {}}, engine,
      helper: () => { throw new Error('no helper'); }, raf: () => 1, caf: () => {}}).facade();
    const camera = new PerspectiveCamera(60, 16 / 9, 0.5, 1e5);
    camera.updateMatrixWorld();
    for (let i = 0; i < 3; i++) {
      renderer.render(new Scene(), camera);
      assert.deepEqual(engine.camera.previous.jitter.slice(0, 2), [0, 0]);
    }
  } finally {
    if (saved === undefined) delete globalThis.location; else globalThis.location = saved;
  }
});
