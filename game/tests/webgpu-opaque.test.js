// Opaque pass & engine integration tests (beads P2-10 / vilnius-yxl.20 & vilnius-yxl.65).
// Covers WGSL composition and binding stage rules, octahedral normal parity with convert.js & ao.wgsl,
// massing owner-leaf collapse (massing.js:124-142), Pastatai_3D hidden-feature bitset & roof swap,
// indirect (record, instance) pair layout, texture-version Group 0 rebuild, encode/encodeLate/encodeShadow/
// encodeReflection execution, and synchronous pre-release upload draining in engine.js.
import test from 'node:test';
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import {
  BoxGeometry, BufferAttribute, BufferGeometry, Color, DirectionalLight,
  InstancedMesh, Matrix4, Mesh, MeshLambertMaterial, PerspectiveCamera, Scene,
} from 'three';

import {BIN, DRAW_RECORD_BYTES, SLOT, WGSL_CONSTANTS} from '../src/webgpu/engine/contract.js';
import {octDecode, octEncode} from '../src/webgpu/engine/convert.js';
import {createShaderLib, stripComments} from '../src/webgpu/engine/shader-lib.js';
import {createTargets} from '../src/webgpu/engine/targets.js';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {createEngine, crc32, decodeBaseHeights, featureKeysFor, sceneFrameCenter, timeAndSeasonFrom} from '../src/webgpu/engine/engine.js';
import {createPresenter} from '../src/webgpu/bridge/facade.js';
import {LOD_KIND, LOD_KIND_SHIFT} from '../src/webgpu/passes/foliage.js';
import {
  createPass, isLeafDrawn, isMassingOwnerCollapsed, lookupRoofActive, octDecodeZ, octEncodeZ,
  packDirectPairs, packOpaqueAux, packOwnerBits, packRoofActiveTable,
} from '../src/webgpu/passes/opaque.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};

function mockDevice({bundles = true, indirectFirstInstance = true} = {}) {
  const log = [];
  const textures = [];
  const buffers = [];
  const recPass = (type, desc) => {
    const entry = {type, desc, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {
      setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'),
      setVertexBuffer: rec('setVertexBuffer'), setIndexBuffer: rec('setIndexBuffer'),
      setScissorRect: rec('setScissorRect'),
      draw: rec('draw'), drawIndexed: rec('drawIndexed'),
      drawIndexedIndirect: rec('drawIndexedIndirect'),
      executeBundles: rec('executeBundles'),
      dispatchWorkgroups: rec('dispatch'),
      end: () => { entry.ended = true; },
    };
  };
  const features = new Set(['timestamp-query']);
  if (indirectFirstInstance) features.add('indirect-first-instance');
  const device = {
    log, textures, buffers, features,
    limits: {maxTextureDimension2D: 8192, maxBufferSize: 1 << 30},
    createBuffer(desc) {
      const b = {
        ...desc, destroyed: false, destroy() { this.destroyed = true; },
        mapAsync: () => Promise.resolve(), getMappedRange: () => new ArrayBuffer(desc.size), unmap() {},
      };
      buffers.push(b);
      return b;
    },
    createQuerySet: (d) => ({...d}),
    createTexture(desc) {
      const t = {desc, destroyed: false, destroy() { this.destroyed = true; }, createView: (d) => ({texture: t, desc: d})};
      textures.push(t);
      return t;
    },
    createSampler: (d) => ({...d}),
    createBindGroupLayout: (d) => ({...d}),
    createPipelineLayout: (d) => ({...d}),
    createBindGroup: (d) => { log.push({type: 'bindGroup', d}); return {d}; },
    createShaderModule: (d) => { log.push({type: 'shader', d}); return {d}; },
    createRenderPipeline: (d) => { log.push({type: 'renderPipeline', d}); return {d, getBindGroupLayout: (i) => ({i})}; },
    createComputePipeline: (d) => { log.push({type: 'computePipeline', d}); return {d, getBindGroupLayout: (i) => ({i})}; },
    createCommandEncoder: (d) => ({
      label: d?.label,
      beginRenderPass: (desc) => recPass('render', desc),
      beginComputePass: (desc) => recPass('compute', desc),
      clearBuffer: (...a) => log.push({type: 'clearBuffer', a}),
      resolveQuerySet: (...a) => log.push({type: 'resolve', a}),
      copyBufferToBuffer: (...a) => log.push({type: 'copyBuffer', a}),
      copyTextureToTexture: (...a) => log.push({type: 'copyTexture', a}),
      finish: () => { log.push({type: 'finish'}); return {label: d?.label}; },
    }),
    queue: {
      submit: (list) => log.push({type: 'submit', list}),
      writeBuffer: (...a) => log.push({type: 'writeBuffer', a}),
      writeTexture: (...a) => log.push({type: 'writeTexture', a}),
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  if (bundles) {
    device.createRenderBundleEncoder = (desc) => {
      const bundleCalls = [];
      const rec = (name) => (...args) => bundleCalls.push([name, ...args]);
      return {
        setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'),
        setVertexBuffer: rec('setVertexBuffer'), setIndexBuffer: rec('setIndexBuffer'),
        drawIndexedIndirect: rec('drawIndexedIndirect'),
        finish: (f) => ({label: f?.label ?? desc?.label, calls: bundleCalls}),
      };
    };
  }
  return device;
}

function mockContext() {
  return {
    configured: null,
    configure(c) { this.configured = c; },
    unconfigure() { this.configured = null; },
    getCurrentTexture: () => ({createView: () => ({swapChain: true})}),
  };
}

// --- 1. Octahedral normal parity (vilnius-yxl.65) ----------------------------------------------------------

test('octEncodeZ / octDecodeZ match engine/convert.js octEncode and shaders/ao.wgsl z-fold across all octants', async () => {
  const dirs = [
    [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1],
    [1, 1, 1], [-1, 1, 1], [1, -1, 1], [-1, -1, 1],
    [1, 1, -1], [-1, 1, -1], [1, -1, -1], [-1, -1, -1],
    [0.37, 0.81, -0.45], [-0.91, -0.12, -0.39], [0.15, -0.97, 0.19],
  ];
  for (const raw of dirs) {
    const l = Math.hypot(...raw);
    const n = raw.map((v) => v / l);
    const [ox, oy] = octEncodeZ(n[0], n[1], n[2]);
    const [cx, cy] = octEncode(n[0], n[1], n[2]);
    assert.ok(Math.abs(ox - cx / 32767) < 2e-4 && Math.abs(oy - cy / 32767) < 2e-4,
      `octEncodeZ matches convert.js octEncode for ${n}`);
    // Round-trip through rgba8unorm (normal.rg = octEncodeZ(n) * 0.5 + 0.5, read by ao.wgsl as * 2.0 - 1.0).
    const qx = Math.round((ox * 0.5 + 0.5) * 255) / 255;
    const qy = Math.round((oy * 0.5 + 0.5) * 255) / 255;
    const dec = octDecodeZ(qx * 2 - 1, qy * 2 - 1);
    const dot = dec[0] * n[0] + dec[1] * n[1] + dec[2] * n[2];
    assert.ok(dot > 0.999, `rgba8unorm round-trip dot=${dot} for ${n}`);
    // Also confirm convert.js octDecode agrees with octDecodeZ.
    const cdec = octDecode(cx, cy);
    const cdot = cdec[0] * n[0] + cdec[1] * n[1] + cdec[2] * n[2];
    assert.ok(cdot > 0.99999);
  }
  // Confirm opaque.wgsl and ao.wgsl use the exact same z-fold encoding and 0.5 + 0.5 / * 2 - 1 packing.
  const [opaqueSrc, aoSrc] = await Promise.all([readShader('opaque'), readShader('ao')]);
  assert.match(opaqueSrc, /out\.normal\s*=\s*vec4f\(octEncodeZ\(surf\.normal\)\s*\*\s*0\.5\s*\+\s*0\.5,\s*surf\.roughness,\s*1\.0\)/);
  assert.match(aoSrc, /octDecodeZ\(textureLoad\(normalTex,\s*vec2i\(centre\),\s*0\)\.xy\s*\*\s*2\.0\s*-\s*1\.0\)/);
});

// --- 2. WGSL composition and binding stage safety ----------------------------------------------------------

test('opaque.wgsl composes cleanly after common + sample + lighting/material/ground with no duplicate symbols or stage violations', async () => {
  const lib = createShaderLib({read: readShader});
  const include = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample', 'lighting', 'material', 'ground'];
  await lib.load([...include, 'opaque']);
  const composed = lib.compose({name: 'opaque'}, {include});
  const stripped = stripComments(composed.code);
  const fns = [...stripped.matchAll(/\bfn\s+(\w+)\s*\(/g)].map((m) => m[1]);
  assert.equal(new Set(fns).size, fns.length, `no duplicate WGSL functions: ${fns.filter((f, i) => fns.indexOf(f) !== i)}`);
  for (const ep of ['opaqueVt36Vs', 'opaqueVm16Vs', 'opaqueRoofVs', 'opaqueFs',
    'opaqueReflectVt36Vs', 'opaqueReflectVm16Vs', 'opaqueReflectFs',
    'opaqueShadowVt36Vs', 'opaqueShadowVm16Vs', 'opaqueShadowRoofVs']) {
    assert.ok(fns.includes(ep), `entry point ${ep} defined`);
  }
  // visibleIds read as (record, instance) pairs (P3-01 handoff).
  const opaqueSrc = stripComments(await readShader('opaque'));
  assert.match(opaqueSrc, /visibleIds\[2u\s*\*\s*ii\]/);
  assert.match(opaqueSrc, /visibleIds\[2u\s*\*\s*ii\s*\+\s*1u\]/);
  // hiddenFeatureBits only touched in fragment (group 1 binding 5 has FRAGMENT visibility);
  // ownerBits only touched in vertex (group 1 binding 4 has VERTEX visibility).
  const fsStart = opaqueSrc.indexOf('fn opaqueFs');
  const reflectVsStart = opaqueSrc.indexOf('fn opaqueReflectVt36Vs');
  const opaqueFsBody = opaqueSrc.slice(fsStart, reflectVsStart);
  assert.ok(!opaqueFsBody.includes('ownerBits'), 'ownerBits must not be read in fragment stage');
  assert.ok(!opaqueFsBody.includes('massDrawn'), 'massDrawn must not be called in fragment stage');
  assert.ok(opaqueFsBody.includes('surfaceAt(si)'), 'evaluates P3-04 material.wgsl surfaceAt');
  assert.ok(opaqueFsBody.includes('groundInput(') && opaqueFsBody.includes('sampleGround(gi)'), 'evaluates P4-06 ground.wgsl');
  assert.ok(opaqueFsBody.includes('shadeSurface(surf'), 'evaluates P3-04 lighting.wgsl shadeSurface');
  assert.ok(opaqueFsBody.includes('featureHidden(in.featureKey)'), 'classic roofs check featureHidden in fragment stage');
  assert.ok(opaqueFsBody.includes('isClassicRoof(in.slot, in.flags)'), 'walls are never hidden by roof bitset');
  // surfaceAt and groundInput must execute before any discard (uniform control flow for dpdx/dpdy).
  const firstDiscard = opaqueFsBody.indexOf('discard;');
  assert.ok(opaqueFsBody.indexOf('surfaceAt(si)') < firstDiscard, 'surfaceAt runs before discard');
  assert.ok(opaqueFsBody.indexOf('groundInput(') < firstDiscard, 'groundInput runs before discard');
});

// --- 2b. IEEE CRC-32 featureKey extraction (Pastatai_3D roof handoff) --------------------------------------

test('crc32 and featureKeysFor match Python zlib.crc32 and populate per-vertex batchMesh keys', () => {
  // Exact IEEE 802.3 CRC-32 test vectors verified against Python zlib.crc32(s.encode("utf-8")) & 0xffffffff.
  assert.equal(crc32('123456789'), 0xcbf43926);
  assert.equal(crc32('way/123456'), 0x8e5dd27c);
  assert.equal(crc32('Šnipiškės'), 0x4ed00359);

  // Non-indexed batchMesh with 2 buildings (2 triangles = 6 vertices total).
  const g = new BufferGeometry();
  g.setAttribute('position', new BufferAttribute(new Float32Array(6 * 3), 3));
  const batch = new Mesh(g, new MeshLambertMaterial());
  batch.userData = {
    entries: [{feature: {id: 'way/123456'}}, {feature: {id: 'Šnipiškės'}}],
    ends: [1, 2],
  };
  const opts = featureKeysFor(g, batch);
  assert.ok(opts?.attributes?.featureKey);
  const arr = opts.attributes.featureKey.array;
  assert.equal(arr.length, 6);
  assert.deepEqual([...arr], [0x8e5dd27c, 0x8e5dd27c, 0x8e5dd27c, 0x4ed00359, 0x4ed00359, 0x4ed00359]);

  // Single-building mesh with userData.feature.id.
  const single = new Mesh(g, new MeshLambertMaterial());
  single.userData = {feature: {id: '123456789'}};
  assert.deepEqual(featureKeysFor(g, single), {featureKey: 0xcbf43926});
});

// --- 3. Massing owner-leaf collapse (massing.js:124-142) ---------------------------------------------------

test('packOwnerBits & isMassingOwnerCollapsed match Tyaicoon massing.js:124-142 for all 36 halo leaf codes', () => {
  const rect = [-4, -4, 16, 16];
  const data = new Uint8Array(rect[2] * rect[3]);
  // Mark leaf (5, 7) as drawn. Chunk (1, 1) owns 4x4 leaves (4..7, 4..7) plus 1-leaf halo (3..8, 3..8).
  const setLeaf = (lx, lz) => { data[(lz - rect[1]) * rect[2] + (lx - rect[0])] = 255; };
  setLeaf(5, 7);
  setLeaf(3, 3); // halo corner (k = 0 -> massCode = 1)
  setLeaf(8, 8); // opposite halo corner (k = 35 -> massCode = 36)

  const words = packOwnerBits({frame: [100, -200], chunkSize: 2000, leafSize: 500, rect, data});
  assert.equal(isLeafDrawn(words, 5, 7), true);
  assert.equal(isLeafDrawn(words, 5, 6), false);
  assert.equal(isLeafDrawn(words, -99, 0), false);

  // Chunk (1, 1) centre in scene coords: (1.5 * 2000 - 100, 1.5 * 2000 - (-200)) = (2900, 3200).
  const cx = 2900, cz = 3200;
  // For chunk (1, 1), leaf (5, 7) has offset (5 - 3, 7 - 3) = (2, 4) -> k = 4*6 + 2 = 26 -> massCode = 27.
  assert.equal(isMassingOwnerCollapsed(words, cx, cz, 0), false, 'massCode 0 never collapses');
  assert.equal(isMassingOwnerCollapsed(words, cx, cz, 27), true, 'drawn leaf (5,7) collapses');
  assert.equal(isMassingOwnerCollapsed(words, cx, cz, 27 | 0x40 | 0x80), true, 'high profile/flag bits masked off');
  assert.equal(isMassingOwnerCollapsed(words, cx, cz, 26), false, 'undrawn neighbour (4,7) stays visible');
  assert.equal(isMassingOwnerCollapsed(words, cx, cz, 1), true, 'halo corner (3,3) collapses');
  assert.equal(isMassingOwnerCollapsed(words, cx, cz, 36), true, 'halo corner (8,8) collapses');
});

// --- 4. Direct (record, instance) pair layout --------------------------------------------------------------

test('packDirectPairs writes (recordId, instanceId) pairs matching cull.wgsl layout', () => {
  const recBuf = new ArrayBuffer(3 * DRAW_RECORD_BYTES);
  const dv = new DataView(recBuf);
  // Record 0: 1 instance at firstInst=0
  dv.setUint32(0 * 64 + 32, 0, true); dv.setUint32(0 * 64 + 36, 1, true);
  // Record 1: 3 instances at firstInst=1
  dv.setUint32(1 * 64 + 32, 1, true); dv.setUint32(1 * 64 + 36, 3, true);
  // Record 2: 1 instance with NO_INSTANCE
  dv.setUint32(2 * 64 + 32, WGSL_CONSTANTS.NO_INSTANCE, true); dv.setUint32(2 * 64 + 36, 1, true);

  const {pairs, offsets, pairCount} = packDirectPairs(3, recBuf);
  assert.equal(pairCount, 5);
  assert.deepEqual([...offsets], [0, 1, 4]);
  assert.deepEqual([...pairs.subarray(0, 10)], [
    0, 0,
    1, 1, 1, 2, 1, 3,
    2, WGSL_CONSTANTS.NO_INSTANCE,
  ]);
});

// --- 5. createPass minimal guard + texture version Group 0 rebuild + roof swap -----------------------------

test('opaque createPass returns null on minimal devices, rebuilds group 0 on textures.version, binds hiddenFeatures', async () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass({device: {createRenderPipeline() {}}}), null);

  const device = mockDevice();
  const shaders = createShaderLib({read: readShader});
  await shaders.load();
  const targets = createTargets({device, vram: createVramTracker()});
  targets.resize(640, 360);

  let texVersion = 0;
  const dummyTexView = () => ({viewId: texVersion});
  const hiddenBuf = device.createBuffer({label: 'hidden', size: 64, usage: 0x80});
  const roofV = device.createBuffer({label: 'roofV', size: 36 * 3, usage: 0x20});
  const roofI = device.createBuffer({label: 'roofI', size: 12, usage: 0x10});
  const roofLeaf = {leaf: 1, origin: [100, 0, -50], radius: 40, vertexBuffer: roofV, indexBuffer: roofI, vertexCount: 3, indexCount: 3};
  const pools = {
    geometry: {banks: {VT36: [], VM16: [], index: []}},
    textures: {
      get version() { return texVersion; },
      arrays: {
        get surf2kAlbedo() { return {view: dummyTexView()}; },
        get surf2kNra() { return {view: dummyTexView()}; },
        get surf1kAlbedo() { return {view: dummyTexView()}; },
        get surf1kNra() { return {view: dummyTexView()}; },
      },
    },
    renderAssets: {
      hiddenFeatures: {buffer: hiddenBuf},
      skyVisibility: {view: {skyVis: true}},
      roofs: {getResidentLeaves: () => [roofLeaf]},
    },
  };
  const pass = await createPass({device, targets, pools, scene: {}, shaders});
  assert.equal(pass.name, 'opaque');
  assert.equal(typeof pass.encodeShadow, 'function');
  assert.equal(typeof pass.encodeReflection, 'function');
  assert.equal(typeof pass.encodeLate, 'function');
  assert.equal(device.log.filter((e) => e.type === 'renderPipeline').length, 8);

  const uniforms = device.createBuffer({label: 'frame', size: 512, usage: 0x40});
  const makeFrame = (index) => ({
    index, uniforms, camera: {position: [0, 20, 0], prevPosition: [0, 20, 0]},
    wrote: new Set(), stats: {calls: 0, triangles: 0},
    attach: (name) => ({view: targets.get(name).view, loadOp: 'clear', storeOp: 'store'}),
  });
  const enc = () => device.createCommandEncoder({label: 'test'});

  const f0 = makeFrame(0);
  pass.prepare(f0);
  pass.encode(enc(), f0);
  const g0After0 = device.log.filter((e) => e.type === 'bindGroup' && e.d.label === 'vt:opaque:g0').length;
  assert.equal(g0After0, 1);
  // Verify hiddenFeatures buffer bound at group 1 binding 5.
  const g1Roof = device.log.find((e) => e.type === 'bindGroup' && e.d.label === 'vt:opaque:g1:roof');
  assert.equal(g1Roof.d.entries.find((x) => x.binding === 5).resource.buffer, hiddenBuf);
  // Verify frame 0 used 1x1 AO fallback, frame 1 switches to live targets.get('ao').view.
  const g2Frame0 = device.log.filter((e) => e.type === 'bindGroup' && e.d.label === 'vt:opaque:g2').pop();
  assert.notEqual(g2Frame0.d.entries.find((x) => x.binding === 6).resource, targets.get('ao').view);

  // Bump textures.version (P3-05 handoff): group 0 MUST rebuild.
  texVersion = 1;
  const f1 = makeFrame(1);
  pass.prepare(f1);
  pass.encode(enc(), f1);
  const g0After1 = device.log.filter((e) => e.type === 'bindGroup' && e.d.label === 'vt:opaque:g0').length;
  assert.equal(g0After1, 2, 'group 0 rebuilt after textures.version increment');
  const g2Frame1 = device.log.filter((e) => e.type === 'bindGroup' && e.d.label === 'vt:opaque:g2').pop();
  assert.equal(g2Frame1.d.entries.find((x) => x.binding === 6).resource, targets.get('ao').view, 'frame 1 binds live AO');

  // Verify resident Pastatai_3D roof leaf was drawn.
  const renders = device.log.filter((e) => e.type === 'render' && e.desc.label === 'vt:opaque');
  assert.ok(renders[0].calls.some((c) => c[0] === 'drawIndexed' && c[1] === 3));

  pass.dispose();
  targets.dispose();
});

// --- 6. Full engine.js integration: upload drain, VT36 + VM16 draw, shadow & reflection culling ------------

test('createEngine syncs VT36 detail + VM16 massing, drains onUploadCallback before release, runs cull + opaque + shadows', async () => {
  const device = mockDevice();
  const context = mockContext();
  const canvas = {width: 640, height: 360, style: {}};
  let t = 0;
  const engine = await createEngine({
    adapter: {}, device, canvas, context, format: 'bgra8unorm', shaderRead: readShader, now: () => (t += 0.001),
  });
  assert.ok(engine.graph.order.includes('cull'));
  assert.ok(engine.graph.order.includes('shadows'));
  assert.ok(engine.graph.order.includes('opaque'));
  assert.ok(engine.graph.order.includes('post'));

  const presenter = createPresenter({
    canvas, engine, helper: () => { throw new Error('no helper'); }, raf: () => 1, caf: () => {},
  });
  const renderer = presenter.facade();

  // Detail VT36 building with custom onUploadCallback that frees CPU arrays (as Tyaicoon tile-build.js does).
  const scene = new Scene();
  const sun = new DirectionalLight(0xfff4e0, 2.2);
  sun.position.set(100, 180, 60);
  scene.add(sun);

  const boxGeo = new BoxGeometry(10, 20, 10);
  boxGeo.attributes.normal.onUpload(function () { this.array = null; });
  const boxMat = new MeshLambertMaterial({color: new Color(0xd8c8b0)});
  boxMat.userData.vtKey = 'fabric:wall';
  const building = new Mesh(boxGeo, boxMat);
  building.position.set(0, 10, -40);
  scene.add(building);

  // VM16 massing chunk (Int16Array positions + Uint8Array rgba with owner code).
  const mGeo = new BufferGeometry();
  const mPos = new BufferAttribute(new Int16Array([0, 0, 0, 100, 0, 0, 0, 100, 0]), 3);
  const mCol = new BufferAttribute(new Uint8Array([200, 180, 160, 1, 200, 180, 160, 1, 200, 180, 160, 1]), 4, true);
  mPos.onUpload(function () { this.array = null; });
  mGeo.setAttribute('position', mPos);
  mGeo.setAttribute('color', mCol);
  mGeo.setIndex(new BufferAttribute(new Uint16Array([0, 1, 2]), 1));
  const mMat = new MeshLambertMaterial({vertexColors: true});
  mMat.name = 'massing owner';
  const massMesh = new Mesh(mGeo, mMat);
  massMesh.position.set(0, 0, -80);
  massMesh.scale.setScalar(0.1);
  scene.add(massMesh);

  const camera = new PerspectiveCamera(55, 640 / 360, 0.5, 50000);
  camera.position.set(0, 25, 20);
  camera.lookAt(0, 10, -40);
  camera.updateMatrixWorld();

  // Render frame 0 through the facade: upload() drains both geometries BEFORE onUploadCallback nulls their arrays!
  renderer.render(scene, camera);
  assert.equal(boxGeo.attributes.normal.array, null, 'Tyaicoon onUploadCallback freed normal array');
  assert.equal(mPos.array, null, 'Tyaicoon onUploadCallback freed massing Int16 position array');
  assert.equal(engine.pools.geometry.get(boxGeo).state, 'resident');
  assert.equal(engine.pools.geometry.get(mGeo).state, 'resident');
  assert.equal(engine.scene.drawBuffers.recordCount, 2);
  assert.equal(engine.scene.drawBuffers.binStart[BIN.VT36_OPAQUE + 1] - engine.scene.drawBuffers.binStart[BIN.VT36_OPAQUE], 1);
  assert.equal(engine.scene.drawBuffers.binStart[BIN.VM16_MASSING + 1] - engine.scene.drawBuffers.binStart[BIN.VM16_MASSING], 1);

  // Confirm opaque pass executed bundles and shadow cascades drew casters.
  const opaquePass = device.log.find((e) => e.type === 'render' && e.desc.label === 'vt:opaque');
  assert.ok(opaquePass, 'opaque render pass executed');
  assert.equal(opaquePass.desc.colorAttachments.length, 3, 'writes hdr, motion, normal');
  assert.ok(opaquePass.desc.depthStencilAttachment, 'writes reverse-Z depth');
  assert.ok(opaquePass.calls.some((c) => c[0] === 'executeBundles'), 'uses GPURenderBundle indirect draws');

  const shadowPass = device.log.find((e) => e.type === 'render' && e.desc.label === 'vt:shadows:static0');
  assert.ok(shadowPass, 'shadow cascade 0 rendered');
  assert.ok(shadowPass.calls.some((c) => c[0] === 'drawIndexed'), 'opaque cast shadows into cascade 0');

  // Render frame 1 (stationary camera -> Hi-Z active -> opaque:late runs).
  renderer.render(scene, camera);
  const latePass = device.log.find((e) => e.type === 'render' && e.desc.label === 'vt:opaque:late');
  assert.ok(latePass, 'opaque phase-2 late pass executed once Hi-Z became valid');

  // Test encodeReflection directly with an identity/mirror viewProj.
  const opaqueObj = engine.graph.passes.find((p) => p.name === 'opaque');
  const mirrorEnc = device.createCommandEncoder({label: 'mirror'});
  const mrp = mirrorEnc.beginRenderPass({label: 'vt:test:mirror', colorAttachments: []});
  opaqueObj.encodeReflection(mrp, {viewProj: Float32Array.from(engine.camera.previous.viewProjNoJitter), planeY: -10});
  mrp.end();
  const mirrorEntry = device.log.find((e) => e.type === 'render' && e.desc.label === 'vt:test:mirror');
  assert.ok(mirrorEntry.calls.some((c) => c[0] === 'drawIndexed'), 'encodeReflection drew above-plane buildings');

  // URL time/season parsing.
  const winter = timeAndSeasonFrom('?time=19:45&date=2026-12-18&season=winter');
  assert.equal(winter.minute, 19 * 60 + 45);
  assert.equal(winter.snow, 1);

  // Foliage LOD_KIND tagging (P4-02 handoff): impostors -> 2, leaf sprays -> 1.
  const vegGroup = new Scene();
  vegGroup.name = 'Vegetation';
  const cardMesh = new Mesh(new BoxGeometry(2, 2, 2), new MeshLambertMaterial());
  cardMesh.name = 'birch leaf sprays';
  cardMesh.position.set(0, 5, -35);
  const impMesh = new Mesh(new BoxGeometry(2, 2, 2), new MeshLambertMaterial());
  impMesh.name = 'birch impostors';
  impMesh.position.set(5, 5, -35);
  vegGroup.add(cardMesh, impMesh);
  scene.add(vegGroup);
  renderer.render(scene, camera); // queues newly added geometries in pool
  renderer.render(scene, camera); // now resident and emitted into BIN.FOLIAGE
  const dv = new DataView(engine.scene.drawBuffers.recordsCpu);
  const folStart = engine.scene.drawBuffers.binStart[BIN.FOLIAGE];
  const folEnd = engine.scene.drawBuffers.binStart[BIN.FOLIAGE + 1];
  assert.equal(folEnd - folStart, 2);
  const kinds = [];
  for (let i = folStart; i < folEnd; i++) {
    kinds.push((dv.getUint32(i * DRAW_RECORD_BYTES + 44, true) >>> LOD_KIND_SHIFT) & 3);
  }
  assert.deepEqual(kinds.sort(), [LOD_KIND.CARDS, LOD_KIND.IMPOSTOR]);

  // Large static InstancedMesh cache + Tile edge skirt filtering + BIN.WATER river tagging.
  const treeInst = new InstancedMesh(new BoxGeometry(1, 2, 1), new MeshLambertMaterial(), 24);
  treeInst.name = 'birch leaf sprays';
  const m4 = new Matrix4();
  for (let i = 0; i < 24; i++) treeInst.setMatrixAt(i, m4.makeTranslation(i * 2 - 20, 4, -30));
  treeInst.instanceMatrix.needsUpdate = true;
  vegGroup.add(treeInst);

  const skirt = new Mesh(new BoxGeometry(10, 1, 1), new MeshLambertMaterial());
  skirt.name = 'Tile edge skirt';
  skirt.position.set(0, 0, -30);
  scene.add(skirt);

  const riverGeo = new BoxGeometry(40, 0.2, 40);
  riverGeo.setAttribute('current', new BufferAttribute(new Float32Array(riverGeo.attributes.position.count * 2), 2));
  const river = new Mesh(riverGeo, new MeshLambertMaterial());
  river.name = 'Neris';
  river.position.set(0, 0, -35);
  scene.add(river);

  renderer.render(scene, camera); // upload new geometries
  renderer.render(scene, camera); // cache miss + full upload
  const instBefore = device.log.filter((e) => e.type === 'writeBuffer' && e.a[0]?.label === 'vt:drawlists/instances');
  renderer.render(scene, camera); // steady frame: static 24 instances skipped, only dynamic tail uploaded
  const instAfter = device.log.filter((e) => e.type === 'writeBuffer' && e.a[0]?.label === 'vt:drawlists/instances');
  const lastWrite = instAfter[instAfter.length - 1];
  assert.equal(instAfter.length, instBefore.length + 1);
  assert.equal(lastWrite.a[1], 24 * 64, 'steady frame skips static InstancedMesh bytes and writes only dynamic tail');
  assert.equal(river.bin, BIN.WATER, 'hydrography river tagged BIN.WATER for passes/water.js');
  assert.ok(!engine.scene.drawBuffers.draws.some((d) => d.object === skirt), 'Tile edge skirt filtered out');

  renderer.dispose();
  assert.ok(device.textures.every((tex) => tex.destroyed), 'every texture destroyed on dispose');
});

// --- 7. P5-03: Floating-roof active-building guard, cached roof RenderBundle, terrain heightfield & crowns suppression ---

test('packRoofActiveTable & lookupRoofActive filter unloaded leaves and reject floating/sunk roof vertices', () => {
  const kNear = crc32('bldg-near');
  const kFar = crc32('bldg-far');
  const activeBuildings = {
    version: 1,
    count: 1,
    map: new Map([[kNear, [6.0, 14.0, 1]]]), // wallBaseY = 6 m, wallTopY = 14 m
  };
  const leafNear = {leaf: 1, origin: [0, 12, 0], radius: 50, indexCount: 12, buildings: [{featureKey: kNear, riseM: 4.0}]};
  const leafFar = {leaf: 2, origin: [1500, 30, 0], radius: 50, indexCount: 12, buildings: [{featureKey: kFar, riseM: 3.0}]};

  const {activeLeaves, table, activeCount} = packRoofActiveTable(activeBuildings, [leafNear, leafFar]);
  assert.equal(activeCount, 1);
  assert.deepEqual(activeLeaves.map((l) => l.leaf), [1], 'unloaded distant roof leaf filtered out');
  assert.equal(lookupRoofActive(table, kNear, 9.0), true, 'lower gable eave within wall envelope passes (no hollow courtyard)');
  assert.equal(lookupRoofActive(table, kNear, 12.5), true, 'roof seated on eave passes');
  assert.equal(lookupRoofActive(table, kNear, 17.5), true, 'gable ridge within wallTop + rise passes');
  assert.equal(lookupRoofActive(table, kNear, 24.0), false, 'floating +10 m slab above roof rejected');
  assert.equal(lookupRoofActive(table, kNear, 42.0), false, 'floating +30 m roof rejected');
  assert.equal(lookupRoofActive(table, kNear, 2.0), false, 'deeply sunk below foundation rejected');
  assert.equal(lookupRoofActive(table, kFar, 12.0), false, 'building not in active detail draws rejected');
  assert.equal(lookupRoofActive(table, 0, 12.0), false, 'zero featureKey rejected when guard active');
  // Passthrough when table mask === 0 (unit test / no activeBuildings).
  assert.equal(lookupRoofActive(new Uint32Array(8), kFar, 999), true);
});

test('decodeBaseHeights & sceneFrameCenter match Tyaicoon base terrain decoding', () => {
  // 3x2 row-major delta-encoded decimetres: row 0 -> [100, 110, 105] = [10.0, 11.0, 10.5], row 1 -> [-50, -30, 0] = [-5.0, -3.0, 0.0]
  const h = decodeBaseHeights({columns: 3, rows: 2, heights: [100, 10, -5, -50, 20, 30]});
  assert.deepEqual([...h].map((v) => Math.round(v * 10) / 10), [10, 11, 10.5, -5, -3, 0]);
  const [cx, cz] = sceneFrameCenter({bbox: [25.02, 54.56, 25.49, 54.84], origin: [25.255, 54.7]});
  assert.ok(Math.abs(cx) < 1e-6 && Math.abs(cz) < 1e-6, 'symmetric Vilnius bbox centres at [0, 0]');
});

test('opaque caches GPURenderBundle for resident roofs and rebuilds only on roofs/activeBuildings version change', async () => {
  const device = mockDevice();
  // Add drawIndexed to bundle encoder mock (matching real WebGPU GPURenderBundleEncoder).
  const origEnc = device.createRenderBundleEncoder;
  let bundlesRecorded = 0;
  device.createRenderBundleEncoder = (desc) => {
    const e = origEnc(desc);
    const baseFinish = e.finish;
    e.drawIndexed = (...a) => { e._di = (e._di ?? 0) + 1; };
    e.finish = (f) => { bundlesRecorded++; return baseFinish(f); };
    return e;
  };
  const shaders = createShaderLib({read: readShader});
  await shaders.load();
  const targets = createTargets({device, vram: createVramTracker()});
  targets.resize(320, 180);

  let roofsVer = 1;
  const roofV = device.createBuffer({label: 'roofV', size: 36 * 3, usage: 0x20});
  const roofI = device.createBuffer({label: 'roofI', size: 12, usage: 0x10});
  const roofLeaf = {leaf: 7, origin: [0, 10, -20], radius: 30, vertexBuffer: roofV, indexBuffer: roofI, vertexCount: 3, indexCount: 3};
  const pools = {
    geometry: {banks: {VT36: [], VM16: [], index: []}},
    renderAssets: {
      roofs: {get version() { return roofsVer; }, getResidentLeaves: () => [roofLeaf]},
    },
  };
  const pass = await createPass({device, targets, pools, scene: {}, shaders});
  const uniforms = device.createBuffer({label: 'frame', size: 512, usage: 0x40});
  const makeFrame = (index) => ({
    index, uniforms, camera: {position: [0, 20, 0], prevPosition: [0, 20, 0]},
    wrote: new Set(), stats: {calls: 0, triangles: 0},
    attach: (name) => ({view: targets.get(name).view, loadOp: 'clear', storeOp: 'store'}),
  });
  // Frame 0 (AO fallback) -> Frame 1 (AO live -> g2Rev bumps) -> Frame 2 & 3 (steady -> bundle reused!).
  for (let i = 0; i < 4; i++) {
    const f = makeFrame(i);
    pass.prepare(f);
    pass.encode(device.createCommandEncoder({label: `f${i}`}), f);
  }
  const afterSteady = bundlesRecorded;
  assert.equal(afterSteady, 2, 'roof bundle recorded on frame 0 and AO-ready frame 1, then reused on frames 2 & 3');

  roofsVer = 2;
  const f4 = makeFrame(4);
  pass.prepare(f4);
  pass.encode(device.createCommandEncoder({label: 'f4'}), f4);
  assert.equal(bundlesRecorded, 3, 'roof bundle rebuilt after roofs.version increment');

  pass.dispose();
  targets.dispose();
});

test('engine extracts Base terrain heightfield for crowns, exposes scene.crownsResident, and suppresses overlapping Tyaicoon foliage', async () => {
  const device = mockDevice();
  const context = mockContext();
  const canvas = {width: 320, height: 180, style: {}};
  let t = 0;
  let capturedTerrain = null;
  let crownsArchReady = false;
  const fakeCrownsPass = {
    name: 'crowns',
    budgetMs: {laptop: 1.2, rtx5090: 0.45},
    get archetypesReady() { return crownsArchReady; },
    setTerrainHeight(h) { capturedTerrain = h; },
    resize() {}, prepare() {}, encode() {}, dispose() {},
  };
  const engine = await createEngine({
    adapter: {}, device, canvas, context, format: 'bgra8unorm', shaderRead: readShader,
    passes: [{name: 'crowns', createPass: () => fakeCrownsPass}],
    now: () => (t += 0.01),
  });
  const presenter = createPresenter({
    canvas, engine, helper: () => { throw new Error('no helper'); }, raf: () => 1, caf: () => {},
  });
  const renderer = presenter.facade();

  // Build a 3x3 Base terrain mesh covering [-100..100, -100..100].
  const scene = new Scene();
  const baseGeo = new BufferGeometry();
  const verts = [];
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) verts.push(-100 + c * 100, 15 + r * 5 - 0.08, -100 + r * 100);
  baseGeo.setAttribute('position', new BufferAttribute(new Float32Array(verts), 3));
  baseGeo.setIndex([0, 3, 1, 1, 3, 4, 1, 4, 2, 2, 4, 5, 3, 6, 4, 4, 6, 7, 4, 7, 5, 5, 7, 8]);
  const baseMesh = new Mesh(baseGeo, new MeshLambertMaterial());
  baseMesh.name = 'Base terrain';
  baseMesh.userData.baseLayer = true;
  scene.add(baseMesh);

  // Add a Tyaicoon synthetic tree inside chunk (0, 0) [0..2000, 0..2000].
  const veg = new Scene();
  veg.name = 'Vegetation';
  const tree = new Mesh(new BoxGeometry(2, 6, 2), new MeshLambertMaterial());
  tree.name = 'birch leaf sprays';
  tree.position.set(10, 15, 10);
  veg.add(tree);
  scene.add(veg);

  const camera = new PerspectiveCamera(55, 320 / 180, 0.5, 5000);
  camera.position.set(10, 30, 50);
  camera.lookAt(10, 15, 10);
  camera.updateMatrixWorld();

  // Frame 0: Base terrain extracted into GPU heightfield and handed to crowns.setTerrainHeight!
  renderer.render(scene, camera);
  assert.ok(engine.scene.terrainHeight, 'scene.terrainHeight populated from Base terrain');
  assert.equal(capturedTerrain, engine.scene.terrainHeight, 'crowns.setTerrainHeight wired automatically');
  assert.deepEqual(capturedTerrain.bounds, [-100, -100, 100, 100]);
  assert.equal(engine.scene.crownsResident, false);

  // Frame 1: tree is resident and drawn in BIN.FOLIAGE while crowns are dormant.
  renderer.render(scene, camera);
  const folBefore = engine.scene.drawBuffers.binStart[BIN.FOLIAGE + 1] - engine.scene.drawBuffers.binStart[BIN.FOLIAGE];
  assert.equal(folBefore, 1, 'Tyaicoon tree draws when crowns are not resident');

  // Now simulate resident Medziu_lajos chunk (0, 0) + loaded archetypes: tree suppressed!
  engine.pools.renderAssets.crowns = {
    version: 1, chunkSizeM: 2000,
    getResidentChunks: () => [{column: 0, row: 0, count: 5000}],
  };
  crownsArchReady = true;
  renderer.render(scene, camera);
  assert.equal(engine.scene.crownsResident, true, 'scene.crownsResident flips true when crown chunks are resident');
  const folAfter = engine.scene.drawBuffers.binStart[BIN.FOLIAGE + 1] - engine.scene.drawBuffers.binStart[BIN.FOLIAGE];
  assert.equal(folAfter, 0, 'overlapping synthetic Tyaicoon tree suppressed once Medziu_lajos crowns cover chunk (0,0)');

  renderer.dispose();
  assert.ok(device.textures.every((tex) => tex.destroyed), 'terrain heightfield texture destroyed on dispose');
});
