import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';

import {createPass, bakeLeafMasks, dayOfYear, seasonLook, windClock, packFoliageParams, FOLIAGE_PARAMS_BYTES, LOD_KIND,
  LOD_KIND_SHIFT, MAX_FRAME_STEP_S} from '../src/webgpu/passes/foliage.js';
import {createShaderLib, stripComments} from '../src/webgpu/engine/shader-lib.js';
import {BIN, INDIRECT_ARGS_BYTES} from '../src/webgpu/engine/contract.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => { try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; } };

test('createPass returns null synchronously without a capable device', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {createPipelineLayout() {}, createBindGroupLayout() {}}, shaders: {}}), null,
    'no render bundles: feature off');
});

test('dayOfYear reads ?date and ?season, else the given date', () => {
  assert.equal(dayOfYear({search: '?date=2026-10-10'}), 283);
  assert.equal(dayOfYear({search: '?date=2026-01-01T10:00'}), 1);
  assert.equal(dayOfYear({search: '?season=winter'}), 15);
  assert.equal(dayOfYear({search: '', date: new Date(Date.UTC(2026, 6, 15))}), 196);
});

test('seasonLook follows Vilnius phenology', () => {
  const summer = seasonLook(196);
  assert.deepEqual([summer.leafOff, summer.turned, summer.snow, summer.spring], [0, 0, 0, 0]);
  const winter = seasonLook(15);
  assert.equal(winter.leafOff, 1);
  assert.equal(winter.snow, 1);
  assert.ok(seasonLook(130).spring > 0.5 && seasonLook(130).leafOff === 0, 'fresh spring green in May');
  const october = seasonLook(293);
  assert.equal(october.turned, 1);
  assert.ok(october.leafOff > 0 && october.leafOff < 1, 'leaves falling in late October');
  assert.equal(seasonLook(330).leafOff, 1, 'bare by late November');
  assert.ok(seasonLook(110).leafOff > 0 && seasonLook(110).leafOff < 1, 'budburst in April');
});

test('windClock keeps the exact frame step, caps it and resets on cuts', () => {
  assert.deepEqual(windClock(12.5, null), [12.5, 12.5]);
  const [now, prev] = windClock(100.016, 100);
  assert.ok(Math.abs(now - prev - 0.016) < 1e-9);
  const [n2, p2] = windClock(500, 100);
  assert.ok(Math.abs(n2 - p2 - MAX_FRAME_STEP_S) < 1e-9, 'a stall never makes a huge motion vector');
  const [n3, p3] = windClock(3600.01, 3599.99);
  assert.ok(n3 < 1 && Math.abs(n3 - p3 - 0.02) < 1e-6, 'wrap keeps the difference');
  assert.deepEqual(windClock(5, 6), [5, 5], 'time running back gives no step');
});

test('packFoliageParams matches struct FoliageParams in foliage.wgsl', async () => {
  const code = stripComments(await readShader('foliage'));
  const body = /struct FoliageParams\s*{([^}]*)}/.exec(code)[1];
  const fields = [...body.matchAll(/(\w+)\s*:\s*vec4f/g)].map((m) => m[1]);
  assert.deepEqual(fields, ['sun', 'moon', 'wind', 'clock', 'leaf', 'autumn', 'look', 'misc']);
  assert.equal(fields.length * 16, FOLIAGE_PARAMS_BYTES);
  const out = packFoliageParams({sources: {sun: [0, 1, 0], moon: [0, -1, 0]}, sky: {moonE: 0.1, altitudeKm: 0.2},
    look: seasonLook(293), clock: [10, 9.98], atlas: 3});
  assert.equal(out.length * 4, FOLIAGE_PARAMS_BYTES);
  assert.equal(out[3], 4, 'full sun irradiance at noon');
  assert.deepEqual([out[12], out[13], out[15]].map((x) => Math.fround(x)), [10, Math.fround(9.98), 3]);
  assert.equal(out[19], Math.fround(seasonLook(293).leafOff));
  assert.equal(out[23], 1, 'trees turned');
  assert.equal(out[28], Math.fround(0.2));
});

test('foliage.wgsl: wind at both clocks, unique bindings, kind bits and entry points', async () => {
  const code = stripComments(await readShader('foliage'));
  const common = stripComments(await readShader('common'));
  assert.match(code, /folWind\([^;]*fol\.clock\.x\)/);
  assert.match(code, /folWind\([^;]*fol\.clock\.y\)/);
  assert.match(code, /vec4f\(local,\s*1\.0\)\s*\*\s*t\.model/, 'instance affine translation is applied to positions');
  assert.match(code, /pow\(clamp\(dot\(-L, v\), 0\.0, 1\.0\), 3\.0\) \* translucency/);
  assert.doesNotMatch(code.slice(code.indexOf('fn foliageShadowVs')), /folWind/, 'shadows stay rigid');
  for (const entry of ['foliageVs', 'foliageFs', 'foliageDepthVs', 'foliageDepthFs', 'foliageCoreVs', 'foliageCoreFs', 'foliageShadowVs', 'foliageShadowFs']) assert.match(code, new RegExp(`fn ${entry}\\(`));
  assert.match(code, new RegExp(`FOL_KIND_SHIFT\\s*:\\s*u32 = ${LOD_KIND_SHIFT}u`));
  assert.match(code, new RegExp(`FOL_KIND_IMPOSTOR\\s*:\\s*u32 = ${LOD_KIND.IMPOSTOR}u`));
  const pairs = [...(common + code).matchAll(/@group\((\d)\)\s*@binding\((\d+)\)/g)].map((m) => `${m[1]}:${m[2]}`);
  assert.equal(new Set(pairs).size, pairs.length, 'no (group, binding) pair is declared twice');
  assert.ok(!/ao-sample|ambientOcclusion/.test(code), 'AO stays with its own pass');
});

// --- pass on a recording fake device ------------------------------------------------------------------

function fakeDevice() {
  const log = [];
  const obj = (type) => (d) => { const o = {type, d}; log.push(o); return o; };
  const layoutOf = (i) => ({auto: i});
  return {
    log,
    features: new Set(['indirect-first-instance']),
    createShaderModule: obj('module'),
    createRenderPipeline: (d) => { const p = {type: 'pipeline', d, getBindGroupLayout: layoutOf}; log.push(p); return p; },
    createPipelineLayout: obj('pipelineLayout'),
    createBindGroupLayout: obj('bindGroupLayout'),
    createBindGroup: obj('bindGroup'),
    createBuffer: obj('buffer'),
    createSampler: obj('sampler'),
    createTexture: (d) => ({d, createView: (v) => ({view: v}), destroy() {}}),
    createRenderBundleEncoder: () => { throw new Error('the cull pass records bundles'); },
    queue: {writeBuffer: (buffer, offset, data) => log.push({type: 'write', buffer, data: Float32Array.from(data)}),
      writeTexture: (dst, data, layout, size) => log.push({type: 'texture', dst, size})},
  };
}

function fakeScene(recordCount = 10) {
  const binStart = [0, 2, 3, 8, 8, 8, 10];   // foliage owns records 3..7: five slots per region
  const bundles = [];
  const visibility = {indirect: {name: 'indirect'}, visibleIds: {name: 'ids'}, recordCount, binStart, firstInstance: true,
    bundle(spec) {
      const calls = [];
      spec.setup(new Proxy({}, {get: (_, name) => (...a) => calls.push([name, ...a])}));
      bundles.push({...spec, calls});
      return {bundle: spec.region};
    }};
  return {scene: {visibility, drawBuffers: {records: {name: 'records'}, origins: {name: 'origins'}, instances: {name: 'inst'}}},
    bundles};
}

function recorder() {
  const calls = [];
  return {calls, api: new Proxy({}, {get: (own, name) => own[name] ?? ((...a) => calls.push([name, ...a]))})};
}

test('pass draws BIN_FOLIAGE early and late from bundles, and casts rigid shadows per shadow slot', async () => {
  const device = fakeDevice();
  const {scene, bundles} = fakeScene();
  const pools = {geometry: {banks: {VT36: [{buffer: {name: 'vt36'}}], index: [{buffer: {name: 'idx'}}]}},
    sky: {sampler: {}, transmittance: {}, skyView: {}, aerial: {}}};
  const ctx = {device, pools, scene, targets: {shadowCascades: {format: 'depth32float'}},
    shaders: createShaderLib({read: readShader})};
  const pass = await createPass(ctx);
  assert.equal(pass.name, 'foliage');
  assert.equal(pass.shadowDynamic, undefined, 'static cascade cache: no wind in shadows');
  assert.equal(pools.foliage, pass);
  const pipes = device.log.filter((e) => e.type === 'pipeline');
  assert.deepEqual(pipes.map((p) => [p.d.vertex.entryPoint, p.d.fragment.entryPoint]),
    [['foliageCoreVs', 'foliageCoreFs'], ['foliageDepthVs', 'foliageDepthFs'], ['foliageVs', 'foliageFs'],
      ['foliageShadowVs', 'foliageShadowFs']]);
  // Core and prepass write depth only; shading tests 'equal' without writing, so it runs once per pixel.
  for (const p of pipes.slice(0, 2)) {
    assert.deepEqual([p.d.depthStencil.depthCompare, p.d.depthStencil.depthWriteEnabled], ['greater', true]);
    assert.ok(p.d.fragment.targets.every((t) => t.writeMask === 0));
  }
  assert.deepEqual([pipes[2].d.depthStencil.depthCompare, pipes[2].d.depthStencil.depthWriteEnabled], ['equal', false]);
  for (const p of pipes.slice(0, 3)) {
    assert.deepEqual(p.d.fragment.targets.map((t) => t.format), ['rgba16float', 'rg16float', 'rgba8unorm']);
  }

  const attached = [];
  const frame = {index: 0, time: 50, uniforms: {name: 'frame'}, stats: {calls: 0},
    attach: (name) => { attached.push(name); return {name}; }};
  pass.prepare(frame);
  const enc = recorder();
  const rp = recorder();
  enc.api.beginRenderPass = (d) => { enc.calls.push(['beginRenderPass', d]); return rp.api; };
  pass.encode(enc.api, frame);
  pass.encodeLate(enc.api, frame);
  assert.deepEqual(bundles.map((b) => [b.region, b.bin, b.key.split(':')[0]]), [
    ['early', BIN.FOLIAGE, 'foliage-core'], ['early', BIN.FOLIAGE, 'foliage-depth'], ['early', BIN.FOLIAGE, 'foliage'],
    ['late', BIN.FOLIAGE, 'foliage-core'], ['late', BIN.FOLIAGE, 'foliage-depth'], ['late', BIN.FOLIAGE, 'foliage'],
  ]);
  assert.ok(!bundles[0].calls.some((c) => c[0] === 'setBindGroup' && c[1] === 2), 'core layout has no group 2');
  assert.ok(!bundles[1].calls.some((c) => c[0] === 'setBindGroup' && c[1] === 2), 'prepass layout has no group 2');
  assert.deepEqual(attached, ['hdr', 'motion', 'normal', 'depth', 'hdr', 'motion', 'normal', 'depth']);
  assert.equal(rp.calls.filter((c) => c[0] === 'executeBundles').length, 2);
  assert.ok(bundles[0].calls.some((c) => c[0] === 'setIndexBuffer' && c[2] === 'uint32'));
  assert.equal(frame.stats.calls, 30);

  const sp = recorder();
  pass.encodeShadow(sp.api, 1, new Float32Array(16));
  const draws = sp.calls.filter((c) => c[0] === 'drawIndexedIndirect');
  assert.equal(draws.length, 5);
  assert.deepEqual(draws.map((c) => c[2]), [23, 24, 25, 26, 27].map((s) => s * INDIRECT_ARGS_BYTES), 'shadow region slots');
  assert.ok(sp.calls.some((c) => c[0] === 'setBindGroup' && c[1] === 1));
  assert.ok(!sp.calls.some((c) => c[0] === 'setBindGroup' && c[1] !== 1), 'groups 0, 2, 3 stay the shadow pass\'s');

  // Wind clock: the next frame carries the previous time; a camera cut drops it.
  const clocks = () => device.log.filter((e) => e.type === 'write').map((e) => [e.data[12], e.data[13]]);
  pass.prepare({...frame, time: 50.02});
  pass.prepare({...frame, time: 60, historyReset: true});
  const [, second, cut] = clocks();
  assert.ok(Math.abs(second[0] - second[1] - 0.02) < 1e-4);
  assert.equal(cut[0], cut[1]);
  pass.dispose();
  assert.equal(pools.foliage, undefined);
});

test('pass skips drawing until cull publishes visibility', async () => {
  const device = fakeDevice();
  const ctx = {device, pools: {}, scene: {}, targets: {}, shaders: createShaderLib({read: readShader})};
  const pass = await createPass(ctx);
  const frame = {index: 0, time: 1, uniforms: {}, stats: {calls: 0}, attach: () => assert.fail('no attach')};
  pass.prepare(frame);
  pass.encode({beginRenderPass: () => assert.fail('no render pass')}, frame);
  pass.encodeShadow({setPipeline: () => assert.fail('no shadow pipeline without cascades')}, 0, null);
  assert.equal(frame.stats.calls, 0);
});

test('baked leaf masks: opaque leaf middles, clear corners, a full mip chain whose coverage holds', () => {
  const levels = bakeLeafMasks(64);
  assert.equal(levels.length, 7);
  assert.deepEqual(levels.map((l) => l.length), Array(7).fill(2));
  assert.equal(levels.at(-1)[0].length, 4);
  const alpha = (px, size, x, y) => px[(y * size + x) * 4 + 3];
  for (const layer of levels[0]) {
    assert.equal(alpha(layer, 64, 32, 32), 255, 'twig core or tuft centre is solid');
    for (const [x, y] of [[0, 0], [63, 0], [0, 63], [63, 63], [32, 0], [0, 32]]) assert.equal(alpha(layer, 64, x, y), 0, 'edges stay clear');
  }
  // Box-filtered mips keep the mean coverage, which the shader's mip compensation then gives back.
  const mean = (px) => px.filter((_, k) => k % 4 === 3).reduce((a, b) => a + b, 0) / (px.length / 4);
  for (let layer = 0; layer < 2; layer++) {
    const c0 = mean(levels[0][layer]);
    assert.ok(c0 > 60 && c0 < 200, `layer ${layer} coverage ${c0}`);
    assert.ok(Math.abs(mean(levels[3][layer]) - c0) < 3);
  }
});

test('foliage uses single-pass folLocalLights, branches sunShadow, culls shadow cascades, and yields to crowns', async () => {
  const code = stripComments(await readShader('foliage'));
  assert.match(code, /fn folLocalLights\(/);
  assert.doesNotMatch(code, /localLights\(/, 'double GGX localLights replaced by single-pass folLocalLights');
  assert.match(code, /if \(fol\.sun\.w > 0\.0\)/, 'night branches past sunShadow PCF');

  const device = fakeDevice();
  const {scene} = fakeScene(10);
  // Build CPU record + origin arrays for the 5 BIN_FOLIAGE records (indices 3..7): only record 4 lies inside x >= 0.
  const recordsCpu = new ArrayBuffer(10 * 64);
  const dv = new DataView(recordsCpu);
  const originsCpu = new Float32Array(10 * 8);
  for (let r = 3; r < 8; r++) {
    const off = r * 64;
    dv.setFloat32(off + 0, r === 4 ? 10 : -50, true); // sphere.x
    dv.setFloat32(off + 12, 5, true);                  // sphere.w (radius)
    dv.setUint32(off + 16, r, true);                   // originIndex
  }
  scene.drawBuffers.recordsCpu = recordsCpu;
  scene.drawBuffers.originsCpu = originsCpu;

  const pools = {
    geometry: {banks: {VT36: [{buffer: {name: 'vt36'}}], index: [{buffer: {name: 'idx'}}]}},
    sky: {sampler: {}, transmittance: {}, skyView: {}, aerial: {}},
    renderAssets: {},
  };
  const ctx = {device, pools, scene, targets: {shadowCascades: {format: 'depth32float'}},
    shaders: createShaderLib({read: readShader})};
  const pass = await createPass(ctx);
  const frame = {index: 0, time: 10, camera: {position: [100, 50, 100], cameraWorldHi: [100, 50, 100], cameraWorldLo: [0, 0, 0]},
    uniforms: {name: 'frame'}, stats: {calls: 0}, attach: (name) => ({name})};
  pass.prepare(frame);

  // Cascade 2 skips foliage shadow casting completely.
  const sp2 = recorder();
  pass.encodeShadow(sp2.api, 2, new Float32Array(16), {cull: {planes: [[1, 0, 0, 0]]}, texel: 1.0});
  assert.equal(sp2.calls.length, 0, 'cascade 2 skips foliage shadows');

  // Cascade 0 with plane x >= 0 draws ONLY record 4 (slot 20 + 4 = 24).
  const sp0 = recorder();
  pass.encodeShadow(sp0.api, 0, new Float32Array(16), {cull: {planes: [[1, 0, 0, 0]]}, texel: 0.1});
  const draws = sp0.calls.filter((c) => c[0] === 'drawIndexedIndirect');
  assert.deepEqual(draws.map((c) => c[2]), [24 * INDIRECT_ARGS_BYTES]);

  // Without terrainHeight or scene.crownsActive, resident crowns alone do not hide Tyaicoon trees on hills.
  pools.renderAssets.crowns = {getResidentChunks: () => [{count: 5000, bounds: [0, 0, 2000, 2000]}]};
  pass.prepare(frame);
  const spNoTerrain = recorder();
  pass.encodeShadow(spNoTerrain.api, 0, new Float32Array(16), {cull: {planes: [[1, 0, 0, 0]]}, texel: 0.1});
  assert.equal(spNoTerrain.calls.filter((c) => c[0] === 'drawIndexedIndirect').length, 1, 'keeps foliage until crowns have terrain');

  // Once terrainHeight (or scene.crownsActive) is wired and crowns cover the camera, foliage yields cleanly.
  scene.terrainHeight = {kind: 'grid'};
  pass.prepare(frame);
  const enc = recorder();
  pass.encode(enc.api, frame);
  pass.encodeLate(enc.api, frame);
  const spCrowns = recorder();
  pass.encodeShadow(spCrowns.api, 0, new Float32Array(16), {cull: {planes: [[1, 0, 0, 0]]}, texel: 0.1});
  assert.equal(enc.calls.length, 0, 'eye pass yields to active crowns');
  assert.equal(spCrowns.calls.length, 0, 'shadow pass yields to active crowns');
  pass.dispose();
});
