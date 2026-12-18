// GPU runtime for 6,517,922 Medziu_lajos tree crowns (bead P4-04 / vilnius-yxl.31).
// Unit tests for 16-byte CrownRecord decoding, 125 m cell culling math, LOD distance bands,
// 8x8 octahedral impostor math, terrain elevation sampling, VT36 128-byte archetype parsing,
// WGSL composition, mock-device pass lifecycle (dormant -> active -> shadow/reflect), and VRAM accounting.
import test from 'node:test';
import assert from 'node:assert/strict';
import {access, readFile} from 'node:fs/promises';

import {
  ARCHETYPE_TABLE_BYTES, CHUNK_PARAMS_BYTES, CROWN_BIAS, CROWN_FLAG_GROUND_UNRESOLVED,
  CROWN_LOD, CROWN_PARAMS_BYTES, CROWN_RECORD_BYTES, SPECIES_COUNT, VARIANT_COUNT,
  VIEW_OVERRIDE_BYTES, VT36_ARCHETYPE_HEADER_BYTES, VT36_STRIDE,
  aabbInPlanes, cellWorldBounds, classifyCrownLod, createPass, decodeCrownRecord,
  impostorTriBlend, mapCrownSpecies, octDecodeY, octEncodeY, packArchetypeTable,
  packChunkParams, packCrownParams, packViewOverride, parseArchetypeVt36, sampleTerrainGrid,
} from '../src/webgpu/passes/crowns.js';
import {crownRecord, parseCrownChunk} from '../src/webgpu/engine/render-assets.js';
import {createCamera} from '../src/webgpu/engine/camera.js';
import {frustumPlanes} from '../src/webgpu/passes/cull.js';
import {createShaderLib, stripComments} from '../src/webgpu/engine/shader-lib.js';
import {vram} from '../src/webgpu/engine/device.js';

const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};

function makeSyntheticVt36({vertexCount = 6, indices = [0, 1, 2, 3, 4, 5], indexBits = 16, submeshes = [{slot: 54, firstIndex: 0, indexCount: 3}, {slot: 52, firstIndex: 3, indexCount: 3}]} = {}) {
  const iBytes = indices.length * (indexBits / 8);
  const pad = (4 - (iBytes % 4)) % 4;
  const total = VT36_ARCHETYPE_HEADER_BYTES + vertexCount * VT36_STRIDE + iBytes + pad;
  const buf = new ArrayBuffer(total);
  const bytes = new Uint8Array(buf);
  const dv = new DataView(buf);
  bytes.set([0x56, 0x54, 0x33, 0x36], 0); // "VT36"
  dv.setUint32(4, 1, true);
  dv.setUint32(8, vertexCount, true);
  dv.setUint32(12, indices.length, true);
  dv.setUint32(16, VT36_STRIDE, true);
  dv.setUint32(20, indexBits, true);
  dv.setFloat32(24, -3.5, true); dv.setFloat32(28, 0.0, true); dv.setFloat32(32, -3.5, true);
  dv.setFloat32(36, 3.5, true); dv.setFloat32(40, 20.0, true); dv.setFloat32(44, 3.5, true);
  dv.setUint32(48, submeshes.length, true);
  submeshes.forEach((s, i) => {
    dv.setUint32(52 + i * 12, s.slot, true);
    dv.setUint32(56 + i * 12, s.firstIndex, true);
    dv.setUint32(60 + i * 12, s.indexCount, true);
  });
  const iAt = VT36_ARCHETYPE_HEADER_BYTES + vertexCount * VT36_STRIDE;
  indices.forEach((idx, i) => {
    if (indexBits === 32) dv.setUint32(iAt + i * 4, idx, true);
    else dv.setUint16(iAt + i * 2, idx, true);
  });
  return buf;
}

function makeCrownChunkBuffer(column, row, crowns) {
  const total = 16 + crowns.length * CROWN_RECORD_BYTES;
  const buf = new ArrayBuffer(total);
  const bytes = new Uint8Array(buf);
  const dv = new DataView(buf);
  bytes.set([0x56, 0x43, 0x52, 0x4e], 0); // "VCRN"
  dv.setUint16(4, 1, true);
  dv.setUint16(6, 16, true);
  dv.setInt16(8, column, true);
  dv.setInt16(10, row, true);
  dv.setUint32(12, crowns.length, true);
  const cx = (column + 0.5) * 2000, cz = (row + 0.5) * 2000;
  crowns.forEach((c, i) => {
    const o = 16 + i * 16;
    dv.setUint16(o, Math.round((c.x - cx) * 10) + CROWN_BIAS, true);
    dv.setUint16(o + 2, Math.round((c.z - cz) * 10) + CROWN_BIAS, true);
    dv.setUint16(o + 4, Math.round((c.groundM ?? 0) * 10), true);
    dv.setUint8(o + 6, Math.round((c.heightM ?? 18) / 0.25));
    dv.setUint8(o + 7, Math.round((c.radiusM ?? 4) / 0.1));
    dv.setUint8(o + 8, c.archetype ?? 1);
    dv.setUint8(o + 9, c.condition ?? 2);
    dv.setUint16(o + 10, c.seed ?? 1234, true);
    dv.setUint16(o + 12, c.flags ?? CROWN_FLAG_GROUND_UNRESOLVED, true);
    dv.setUint16(o + 14, 0, true);
  });
  return buf;
}

function mockDevice() {
  const log = [];
  const buffers = [];
  const textures = [];
  const recPass = (type, desc) => {
    const entry = {type, desc, calls: []};
    log.push(entry);
    const rec = (name) => (...args) => entry.calls.push([name, ...args]);
    return {
      setPipeline: rec('setPipeline'), setBindGroup: rec('setBindGroup'),
      setVertexBuffer: rec('setVertexBuffer'), setIndexBuffer: rec('setIndexBuffer'),
      draw: rec('draw'), drawIndirect: rec('drawIndirect'), drawIndexedIndirect: rec('drawIndexedIndirect'),
      dispatchWorkgroups: rec('dispatchWorkgroups'), dispatchWorkgroupsIndirect: rec('dispatchWorkgroupsIndirect'),
      end: () => { entry.ended = true; },
    };
  };
  return {
    log, buffers, textures,
    features: new Set(['timestamp-query', 'indirect-first-instance']),
    limits: {maxTextureDimension2D: 8192, maxBufferSize: 1 << 30},
    createShaderModule: (d) => ({d}),
    createBindGroupLayout: (d) => ({d}),
    createPipelineLayout: (d) => ({d}),
    createComputePipeline: (d) => ({d}),
    createRenderPipeline: (d) => ({d}),
    createSampler: (d) => ({d}),
    createBindGroup: (d) => ({d}),
    createBuffer(d) {
      const b = {
        ...d, destroyed: false, destroy() { this.destroyed = true; },
        mapAsync: () => Promise.resolve(), getMappedRange: () => new ArrayBuffer(d.size), unmap() {},
      };
      buffers.push(b);
      return b;
    },
    createTexture(d) {
      const t = {...d, destroyed: false, destroy() { this.destroyed = true; }, createView: (v) => ({texture: t, v})};
      textures.push(t);
      return t;
    },
    createCommandEncoder: (d) => ({
      clearBuffer: (...a) => log.push({type: 'clearBuffer', a}),
      copyBufferToBuffer: (...a) => log.push({type: 'copyBuffer', a}),
      beginComputePass: (desc) => recPass('compute', desc),
      beginRenderPass: (desc) => recPass('render', desc),
      finish: () => ({label: d?.label}),
    }),
    queue: {
      writeBuffer: (...a) => log.push({type: 'writeBuffer', a}),
      writeTexture: (...a) => log.push({type: 'writeTexture', a}),
      submit: (list) => log.push({type: 'submit', list}),
    },
  };
}

// --- 1. Minimal mock safety ---

test('createPass({}) returns null so webgpu-graph stub checks pass', () => {
  assert.equal(createPass({}), null);
  assert.equal(createPass(null), null);
  assert.equal(createPass({device: {createBuffer: () => ({})}}), null);
});

// --- 2. 16-byte CrownRecord decoding & species mapping ---

test('decodeCrownRecord matches render-assets crownRecord and maps all 12 Vilnius archetypes into 8 baked species', () => {
  const buf = makeCrownChunkBuffer(-1, 2, [
    {x: -1234.5, z: 4567.8, groundM: 0, heightM: 22.5, radiusM: 3.4, archetype: 1, condition: 2, seed: 421, flags: 1},
    {x: -500.2, z: 5100.4, groundM: 124.6, heightM: 18.0, radiusM: 6.2, archetype: 5, condition: 1, seed: 900, flags: 2},
    {x: -100.0, z: 4200.0, groundM: 0, heightM: 3.0, radiusM: 1.8, archetype: 0, condition: 3, seed: 77, flags: 17},
  ]);
  const chunk = parseCrownChunk(buf);
  for (let i = 0; i < 3; i++) {
    const a = decodeCrownRecord(chunk.records, i, chunk.header);
    const b = crownRecord(chunk.records, i, chunk.header);
    assert.ok(Math.abs(a.x - b.x) < 1e-6);
    assert.ok(Math.abs(a.z - b.z) < 1e-6);
    assert.ok(Math.abs(a.groundM - b.groundM) < 1e-6);
    assert.ok(Math.abs(a.heightM - b.heightM) < 1e-6);
    assert.ok(Math.abs(a.radiusM - b.radiusM) < 1e-6);
    assert.equal(a.rawArchetype, b.archetype);
    assert.equal(a.seed, b.seed);
  }
  const r0 = decodeCrownRecord(chunk.records, 0, chunk.header);
  assert.equal(r0.groundUnresolved, true, 'groundM=0 with flag 1 triggers terrain heightfield lookup');
  assert.equal(r0.species, 0, 'archetype 1 = pine -> species 0');
  assert.equal(r0.variant, 1, 'odd seed picks v1');

  const r1 = decodeCrownRecord(chunk.records, 1, chunk.header);
  assert.equal(r1.groundUnresolved, false, 'non-zero groundM without flag 1 uses record elevation');
  assert.equal(r1.species, 4, 'archetype 5 = oak -> species 4');
  assert.equal(r1.variant, 8, 'even seed picks v0');

  for (let arch = 0; arch <= 11; arch++) {
    for (let seed = 0; seed < 16; seed++) {
      const s = mapCrownSpecies(arch, seed);
      assert.ok(s >= 0 && s < SPECIES_COUNT, `arch=${arch} seed=${seed} -> species ${s}`);
    }
  }
});

// --- 3. 125 m cull cell AABB & frustum test ---

test('cellWorldBounds and aabbInPlanes cull off-frustum 125 m cells and keep visible ones', () => {
  const cam = createCamera().update({
    position: [0, 30, 0],
    world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], // looking toward -Z
    fovY: Math.PI / 3, aspect: 16 / 9, near: 0.5, width: 1920, height: 1080,
  });
  const planes = frustumPlanes(cam.viewProjNoJitter);
  // Cell in chunk (0, -1), row 15, col 0 -> x in [0, 125], z in [-125, 0] (in front of camera!)
  const frontCell = cellWorldBounds(0, -1, 15 * 16 + 0, {minY: 0, maxY: 60});
  const relMin = [frontCell.min[0], frontCell.min[1] - 30, frontCell.min[2]];
  const relMax = [frontCell.max[0], frontCell.max[1] - 30, frontCell.max[2]];
  assert.equal(aabbInPlanes(relMin, relMax, planes), true, 'front 125 m cell is inside frustum');

  // Cell behind camera: chunk (0, 1), z in [2000, 2125] (+Z is behind camera!)
  const backCell = cellWorldBounds(0, 1, 0, {minY: 0, maxY: 60});
  assert.equal(aabbInPlanes([backCell.min[0], backCell.min[1] - 30, backCell.min[2]],
    [backCell.max[0], backCell.max[1] - 30, backCell.max[2]], planes), false, 'rear 125 m cell is culled');
});

// --- 4. Distance-band LOD classification ---

test('classifyCrownLod transitions smoothly LOD0 -> LOD1 -> Impostor -> culled with zero gaps', () => {
  const near = classifyCrownLod(10, 20, 42);
  assert.equal(near.lod0, 1);
  assert.equal(near.lod1, 0);
  assert.equal(near.impostor, 0);

  const mid = classifyCrownLod(36, 20, 42);
  assert.equal(mid.lod0, 0);
  assert.equal(mid.lod1, 1);
  assert.equal(mid.impostor, 0);

  const far = classifyCrownLod(600, 20, 42);
  assert.equal(far.lod0, 0);
  assert.equal(far.lod1, 0);
  assert.equal(far.impostor, 1);

  const beyond = classifyCrownLod(CROWN_LOD.maxDist + 100, 20, 42);
  assert.deepEqual(beyond, {lod0: 0, lod1: 0, impostor: 0});

  // Verify no distance before the far horizon fade has zero total coverage (zero popping gaps!).
  for (let d = 5; d <= Math.floor(CROWN_LOD.maxDist * 0.85); d += 3) {
    const b = classifyCrownLod(d, 18, 123);
    assert.ok(b.lod0 + b.lod1 + b.impostor >= 0.99, `gap at d=${d}m: ${JSON.stringify(b)}`);
  }
});

// --- 5. Octahedral +Y-pole impostor projection & 3-view barycentrics ---

test('octEncodeY / octDecodeY invert accurately and impostorTriBlend weights sum to 1', () => {
  const dirs = [
    [0, 1, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 1], [0, 0, -1],
    [0.57735, 0.57735, 0.57735], [-0.4, 0.2, 0.8944], [0.6, -0.2, -0.7746],
  ];
  for (const d of dirs) {
    const l = Math.hypot(...d);
    const n = d.map((x) => x / l);
    const [u, v] = octEncodeY(n);
    assert.ok(u >= -1.0001 && u <= 1.0001 && v >= -1.0001 && v <= 1.0001);
    const back = octDecodeY(u, v);
    const dot = n[0] * back[0] + n[1] * back[1] + n[2] * back[2];
    assert.ok(dot > 0.99999, `oct round-trip dot=${dot} for ${n}`);

    const tri = impostorTriBlend(n, 8);
    const sum = tri.weights[0] + tri.weights[1] + tri.weights[2];
    assert.ok(Math.abs(sum - 1) < 1e-6, `weights sum=${sum}`);
    for (const w of tri.weights) assert.ok(w >= -1e-6 && w <= 1.000001);
    for (const [cx, cy] of tri.cells) {
      assert.ok(cx >= 0 && cx < 8 && cy >= 0 && cy < 8, `cell out of bounds: [${cx},${cy}]`);
    }
  }
});

// --- 6. Terrain heightfield sampling ---

test('sampleTerrainGrid bilinearly resolves Vilnius elevation when groundM == 0', () => {
  // 2x2 heightfield: SW=90m (Neris valley), SE=110m, NW=140m (Gediminas Hill), NE=160m
  const grid = {
    width: 2, height: 2, bounds: [-1000, -1000, 1000, 1000],
    data: new Float32Array([90, 110, 140, 160]),
  };
  assert.ok(Math.abs(sampleTerrainGrid(grid, -1000, -1000) - 90) < 1e-5);
  assert.ok(Math.abs(sampleTerrainGrid(grid, 1000, 1000) - 160) < 1e-5);
  assert.ok(Math.abs(sampleTerrainGrid(grid, 0, 0) - 125) < 1e-5);
  assert.ok(Math.abs(sampleTerrainGrid(grid, -500, 0) - 120) < 1e-5);
});

// --- 7. VT36 128-byte archetype parser (synthetic + real staged asset smoke test) ---

test('parseArchetypeVt36 parses 16-bit and 32-bit VT36 headers, promotes to uint32, and validates errors', () => {
  const p16 = parseArchetypeVt36(makeSyntheticVt36({indexBits: 16, indices: [0, 1, 2, 3, 4, 5]}));
  assert.equal(p16.vertexCount, 6);
  assert.equal(p16.indexCount, 6);
  assert.equal(p16.indexBits, 16);
  assert.ok(p16.indices instanceof Uint32Array);
  assert.deepEqual([...p16.indices], [0, 1, 2, 3, 4, 5]);
  assert.equal(p16.submeshes.length, 2);
  assert.equal(p16.submeshes[0].slot, 54);
  assert.equal(p16.submeshes[1].slot, 52);

  const p32 = parseArchetypeVt36(makeSyntheticVt36({indexBits: 32, indices: [0, 1, 2, 3, 4, 5]}));
  assert.equal(p32.indexBits, 32);
  assert.deepEqual([...p32.indices], [0, 1, 2, 3, 4, 5]);

  assert.throws(() => parseArchetypeVt36(new ArrayBuffer(32)), /too short/);
  const badMagic = new Uint8Array(makeSyntheticVt36());
  badMagic[0] = 0x58;
  assert.throws(() => parseArchetypeVt36(badMagic), /bad magic/);
});

test('parseArchetypeVt36 smoke test on real staged Vilnius birch & pine archetypes (if present)', async () => {
  const base = '/srv/agent-shared/vilnius-data/generated/render-assets/trees/';
  try {
    await access(`${base}birch.v0.lod0.vt36`);
  } catch {
    return; // skip cleanly on hosts without staged render-assets
  }
  const birch = parseArchetypeVt36(await readFile(`${base}birch.v0.lod0.vt36`));
  assert.equal(birch.vertexCount, 44712);
  assert.equal(birch.indexCount, 30416 * 3);
  assert.equal(birch.submeshes.length, 2);
  assert.equal(birch.submeshes[0].slot, 54);
  assert.equal(birch.submeshes[1].slot, 52);

  const pine1 = parseArchetypeVt36(await readFile(`${base}pine.v0.lod1.vt36`));
  assert.equal(pine1.vertexCount, 3631);
  assert.equal(pine1.submeshes[1].slot, 53);
});

// --- 8. Struct packers & WGSL composition ---

test('struct packers match exact WGSL byte layouts and crowns.wgsl composes cleanly', async () => {
  const cam = createCamera().update({
    position: [1200, 45, -800],
    world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    fovY: Math.PI / 3, aspect: 16 / 9, near: 0.5, width: 1920, height: 1080,
  });
  const cp = packCrownParams({cam, anchorWorld: [1000, 0, -1000], terrain: {bounds: [-5000, -5000, 5000, 5000], minY: 85, maxY: 220}});
  assert.equal(cp.byteLength, CROWN_PARAMS_BYTES);
  const f32 = new Float32Array(cp);
  assert.equal(f32[80], -200, 'anchorRel.x = 1000 - 1200');
  assert.equal(f32[81], -45, 'anchorRel.y = 0 - 45');
  assert.equal(f32[82], -200, 'anchorRel.z = -1000 - (-800)');
  assert.ok(Math.abs(f32[102] - 1 / 10000) < 1e-8, 'terrainBounds.invSpanX');

  assert.equal(packArchetypeTable(null).byteLength, ARCHETYPE_TABLE_BYTES);
  assert.equal(packChunkParams({column: 1, row: -2, count: 5000, cellsPerSide: 16}, {camPos: cam.position, anchorWorld: [1000, 0, -1000]}).byteLength, CHUNK_PARAMS_BYTES);
  assert.equal(packViewOverride({viewProj: cam.viewProjNoJitter}).byteLength, VIEW_OVERRIDE_BYTES);

  const lib = createShaderLib({read: readShader});
  const include = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample', 'ao-sample'];
  await lib.load([...include, 'crowns']);
  const composed = lib.compose({name: 'crowns'}, {include});
  const stripped = stripComments(composed.code);
  const fns = [...stripped.matchAll(/\bfn\s+(\w+)/g)].map((m) => m[1]);
  assert.equal(new Set(fns).size, fns.length, 'no duplicate WGSL function definitions');
  for (const ep of [
    'crownCullCells', 'crownCullCrowns', 'crownFinalizeIndirect',
    'crownMeshDepthVs', 'crownLeafDepthFs', 'crownImpostorDepthVs', 'crownImpostorDepthFs',
    'crownMeshVs', 'crownWoodFs', 'crownLeafFs', 'crownImpostorVs', 'crownImpostorFs',
    'crownShadowVs', 'crownShadowLeafFs',
    'crownReflectImpostorVs', 'crownReflectImpostorFs', 'crownReflectMeshVs', 'crownReflectMeshFs',
  ]) {
    assert.ok(fns.includes(ep), `missing WGSL entry point ${ep}`);
  }
  // Ensure every @group(3) @binding(N) is unique.
  const g3Bindings = [...stripped.matchAll(/@group\(3\)\s*@binding\((\d+)\)/g)].map((m) => Number(m[1]));
  assert.equal(new Set(g3Bindings).size, g3Bindings.length, 'no duplicate @group(3) bindings');
});

// --- 9. Full pass lifecycle, dormant safety, shadow/reflection hooks, and VRAM zero on dispose ---

test('crowns pass stays dormant without chunks, runs cull/render/shadow/reflect with chunks, and frees 100% VRAM on dispose', async () => {
  const before = vram.snapshot().total;
  const device = mockDevice();
  const shaders = createShaderLib({read: readShader});
  await shaders.load();

  const chunkBuf = makeCrownChunkBuffer(0, -1, [
    {x: 100, z: -80, groundM: 0, heightM: 22, radiusM: 3.5, archetype: 1, seed: 10, flags: 1},
    {x: 150, z: -200, groundM: 0, heightM: 20, radiusM: 4.5, archetype: 3, seed: 21, flags: 1},
    {x: 400, z: -600, groundM: 95, heightM: 24, radiusM: 6.0, archetype: 5, seed: 30, flags: 0},
  ]);
  const parsedChunk = parseCrownChunk(chunkBuf);
  const gpuChunkBuffer = device.createBuffer({label: 'chunk', size: parsedChunk.records.byteLength, usage: 0x80});

  const renderAssets = {crowns: null, trees: null};
  const pass = await createPass({
    device, shaders,
    targets: {width: 1920, height: 1080, shadowCascades: {format: 'depth32float'}},
    pools: {renderAssets},
    scene: {},
  });
  assert.ok(pass);
  assert.equal(pass.name, 'crowns');

  const cam = createCamera().update({
    position: [100, 35, 0],
    world: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    fovY: Math.PI / 3, aspect: 16 / 9, near: 0.5, width: 1920, height: 1080,
  });
  const frameUniforms = device.createBuffer({label: 'frame', size: 512, usage: 0x40});
  const makeFrame = (index) => ({
    index, time: index * 0.016, width: 1920, height: 1080, camera: cam, uniforms: frameUniforms,
    shadows: {active: true}, stats: {calls: 0, triangles: 0},
    attach: (name) => ({view: {name}}),
  });

  // Dormant when crowns is null: 0 GPU work!
  pass.prepare(makeFrame(0));
  assert.equal(pass.active, false);
  device.log.length = 0;
  pass.encode(device.createCommandEncoder(), makeFrame(0));
  assert.equal(device.log.filter((e) => e.type === 'compute' || e.type === 'render').length, 0, 'dormant encodes 0 passes');

  // Attach terrain heightfield and synthetic tree archetypes + resident crown chunk.
  pass.setTerrainHeight({width: 2, height: 2, bounds: [-2000, -2000, 2000, 2000], data: new Float32Array([100, 110, 120, 130])});
  const fakeVt36 = makeSyntheticVt36();
  const fakeManifest = {archetypes: {}};
  for (let s = 1; s <= SPECIES_COUNT; s++) {
    fakeManifest.archetypes[String(s)] = {
      id: s, name: `sp${s}`,
      variants: [0, 1].map((v) => ({
        variant: v, ref_height_m: 20, ref_crown_radius_m: 4,
        lod: {lod0: {path: `s${s}.v${v}.lod0.vt36`}, lod1: {path: `s${s}.v${v}.lod1.vt36`}},
        impostor: {grid: 8, size: 2048, center: [0, 10, 0], radius: 11},
      })),
    };
  }
  await pass.loadArchetypes({manifest: fakeManifest, fetch: async () => fakeVt36});
  assert.equal(pass.archetypesReady, true);

  renderAssets.crowns = {
    version: 1, chunkSizeM: 2000, cullCellM: 125,
    getResidentChunks: () => [{
      column: 0, row: -1, count: 3, buffer: gpuChunkBuffer, byteLength: parsedChunk.records.byteLength,
      header: parsedChunk.header, cells: parsedChunk.cells, cellsPerSide: 16,
      bounds: [0, -2000, 2000, 0], version: 1,
    }],
  };

  device.log.length = 0;
  const f1 = makeFrame(1);
  pass.prepare(f1);
  assert.equal(pass.active, true);
  assert.equal(pass.stats.residentChunks, 1);
  assert.equal(pass.stats.residentCrowns, 3);
  pass.encode(device.createCommandEncoder(), f1);

  const computes = device.log.filter((e) => e.type === 'compute');
  const renders = device.log.filter((e) => e.type === 'render');
  assert.equal(computes.length, 1, 'one combined 2-level cull + finalize compute pass');
  assert.ok(computes[0].calls.some((c) => c[0] === 'dispatchWorkgroupsIndirect'), 'Level 2 uses dispatchWorkgroupsIndirect');
  assert.equal(renders.length, 2, 'depth pre-pass + Early-Z equal shading render pass');
  assert.ok(renders[1].calls.some((c) => c[0] === 'drawIndexedIndirect'), 'LOD0/LOD1 use drawIndexedIndirect');
  assert.ok(renders[1].calls.some((c) => c[0] === 'drawIndirect'), 'impostors use single batched drawIndirect');

  // Shadow caster & river reflection hooks encode cleanly after cull.
  const shadowPass = device.createCommandEncoder().beginRenderPass({label: 'shadow'});
  pass.encodeShadow(shadowPass, 0, cam.viewProjNoJitter, {sunDir: [0.4, 0.8, 0.4], texel: 0.2});
  shadowPass.end();
  const reflectPass = device.createCommandEncoder().beginRenderPass({label: 'reflect'});
  pass.encodeReflection(reflectPass, {viewProj: cam.viewProjNoJitter, planeY: 88, frontFace: 'cw'});
  reflectPass.end();
  const extraRenders = device.log.filter((e) => e.type === 'render' && (e.desc.label === 'shadow' || e.desc.label === 'reflect'));
  assert.equal(extraRenders.length, 2);
  assert.ok(extraRenders[0].calls.some((c) => c[0] === 'drawIndexedIndirect'), 'shadow casts LOD1 wood+leaf');
  assert.ok(extraRenders[1].calls.some((c) => c[0] === 'drawIndirect'), 'reflection draws impostors');

  // Dispose must destroy every resource and return VRAM tracker exactly to `before`!
  pass.dispose();
  assert.equal(vram.snapshot().total, before, 'all crowns VRAM pools untracked back to 0');
  assert.ok(device.textures.every((t) => t.destroyed), 'all textures destroyed on dispose');
});
