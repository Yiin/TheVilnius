import test from 'node:test';
import assert from 'node:assert/strict';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {
  createTextures, parseKtx2Header, surfaceFormat, arrayBytes, planSkipMips, groupPack, arrayNameOf, SURFACE_ARRAYS, SURFACE_VRAM_CAP,
} from '../src/webgpu/engine/textures.js';

const ID = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];

function ktx2({width = 8, height = 8, layers = 1, levels = 1, supercompression = 1, transfer = 2, vkFormat = 0} = {}) {
  const bytes = new Uint8Array(200);
  const dv = new DataView(bytes.buffer);
  bytes.set(ID);
  [vkFormat, 1, width, height, 0, layers, 1, levels, supercompression].forEach((v, i) => dv.setUint32(12 + 4 * i, v, true));
  dv.setUint32(48, 104, true); // dfdByteOffset
  dv.setUint32(52, 44, true); // dfdByteLength
  bytes[104 + 14] = transfer;
  return bytes.buffer;
}

function fakeDevice({bc = true} = {}) {
  const textures = [];
  const writes = [];
  return {
    features: new Set(bc ? ['texture-compression-bc'] : []),
    textures, writes,
    createTexture(d) {
      const t = {...d, destroyed: false, createView: (v) => ({texture: t, ...v}), destroy() { t.destroyed = true; }};
      textures.push(t);
      return t;
    },
    queue: {writeTexture: (dest, data, layout, size) => writes.push({dest, data, layout, size})},
  };
}

// Fake transcoder: one level per mip, each layer filled with (firstByte-of-file marker).
function fakeTranscoder(calls) {
  return () => ({
    async transcode(buffer, options) {
      const h = parseKtx2Header(buffer);
      calls.push({...options, layers: h.layers});
      const levels = [];
      for (let m = options.skipMips; m < h.levels; m++) {
        const w = Math.max(4, h.width >> m);
        const bytesPerRow = options.bc ? (w / 4) * 16 : w * 4;
        const rowsPerImage = options.bc ? w / 4 : w;
        levels.push({width: w, height: w, bytesPerRow, rowsPerImage, data: new Uint8Array(bytesPerRow * rowsPerImage * h.layers)});
      }
      return {layers: h.layers, levels};
    },
  });
}

const LAYERS_2K = Array.from({length: 12}, (_, i) => `l${i}`);
function packFor({split = true} = {}) {
  const arrays = {};
  for (const key of ['surf2k_albedo', 'surf2k_nra', 'surf1k_albedo', 'surf1k_nra']) {
    if (key === 'surf2k_nra' && split) {
      arrays.surf2k_nra_0 = {array: key, first_layer: 0, layers: LAYERS_2K.slice(0, 6)};
      arrays.surf2k_nra_1 = {array: key, first_layer: 6, layers: LAYERS_2K.slice(6)};
    } else arrays[key] = {layers: Array.from({length: key.startsWith('surf1k') ? 16 : 12}, (_, i) => `l${i}`)};
  }
  return {version: 1, arrays};
}

function fakeFetch(files) {
  const urls = [];
  const fn = async (url) => {
    urls.push(url);
    const name = url.split('/').pop();
    if (name === 'pack.json' && files[name]) return {ok: true, json: async () => files[name]};
    const file = files[name];
    if (!file) return {ok: false, status: 404};
    return {ok: true, status: 200, arrayBuffer: async () => file.slice(0)};
  };
  fn.urls = urls;
  return fn;
}

function fixtureFiles({split = true, size = 8, levels = 4} = {}) {
  const files = {'pack.json': packFor({split})};
  const k = (layers, o = {}) => ktx2({width: size, height: size, levels, layers, ...o});
  files['surf2k_albedo.ktx2'] = k(12);
  files['surf1k_albedo.ktx2'] = k(16);
  files['surf1k_nra.ktx2'] = k(16, {transfer: 1, supercompression: 2});
  if (split) { files['surf2k_nra_0.ktx2'] = k(6, {transfer: 1}); files['surf2k_nra_1.ktx2'] = k(6, {transfer: 1}); }
  else files['surf2k_nra.ktx2'] = k(12, {transfer: 1});
  return files;
}

test('parseKtx2Header reads dimensions, mips, supercompression and the DFD transfer', () => {
  const h = parseKtx2Header(ktx2({width: 2048, height: 1024, layers: 6, levels: 12, supercompression: 2, transfer: 1}));
  assert.deepEqual({w: h.width, h: h.height, l: h.layers, m: h.levels, s: h.supercompression, srgb: h.srgb}, {w: 2048, h: 1024, l: 6, m: 12, s: 2, srgb: false});
  assert.equal(parseKtx2Header(ktx2({transfer: 2})).srgb, true);
  assert.throws(() => parseKtx2Header(new ArrayBuffer(100)), /not a KTX2/);
});

test('format is BC7 with texture-compression-bc and RGBA8 without', () => {
  assert.equal(surfaceFormat({bc: true, srgb: true}), 'bc7-rgba-unorm-srgb');
  assert.equal(surfaceFormat({bc: true, srgb: false}), 'bc7-rgba-unorm');
  assert.equal(surfaceFormat({bc: false, srgb: true}), 'rgba8unorm-srgb');
  assert.equal(surfaceFormat({bc: false, srgb: false}), 'rgba8unorm');
});

test('packs: names map to engine arrays and parts sort by first_layer', () => {
  assert.equal(arrayNameOf('surf2k_nra'), 'surf2kNra');
  const g = groupPack(packFor({split: true}));
  assert.deepEqual([...g.keys()].sort(), [...SURFACE_ARRAYS].sort());
  assert.deepEqual(g.get('surf2kNra').parts.map((p) => [p.file, p.firstLayer, p.layers]), [['surf2k_nra_0', 0, 6], ['surf2k_nra_1', 6, 6]]);
  assert.deepEqual(groupPack(packFor({split: false})).get('surf2kNra').parts.map((p) => p.file), ['surf2k_nra']);
});

test('the real 28-surface pack fits 0.25 GB as BC7 and needs dropped mips as RGBA8', () => {
  const infos = [2048, 2048, 1024, 1024].map((s, i) => ({width: s, height: s, levels: Math.log2(s) + 1, layers: i < 2 ? 12 : 16}));
  const bc7 = infos.reduce((n, i) => n + arrayBytes({...i, bc: true}), 0);
  assert.ok(bc7 <= SURFACE_VRAM_CAP, `BC7 ${bc7}`);
  assert.equal(planSkipMips(infos, true), 0);
  const skip = planSkipMips(infos, false);
  assert.ok(skip >= 1);
  assert.ok(infos.reduce((n, i) => n + arrayBytes({...i, skip, bc: false}), 0) <= SURFACE_VRAM_CAP);
});

for (const split of [true, false]) {
  test(`load (${split ? 'two-part' : 'single-file'} surf2k_nra) fills one 12-layer array and tracks exact VRAM`, async () => {
    const device = fakeDevice();
    const vram = createVramTracker();
    const calls = [];
    const t = createTextures({device, vram, fetchFn: fakeFetch(fixtureFiles({split})), createTranscoder: fakeTranscoder(calls)});
    assert.equal(t.proceduralOnly, true);
    assert.equal(await t.load(), true);
    assert.equal(t.proceduralOnly, false);
    const nra = t.arrays.surf2kNra.texture;
    assert.deepEqual([nra.size[2], nra.format, nra.mipLevelCount], [12, 'bc7-rgba-unorm', 4]);
    assert.equal(t.arrays.surf2kAlbedo.texture.format, 'bc7-rgba-unorm-srgb');
    const layersWritten = device.writes.filter((w) => w.dest.texture === nra && w.dest.mipLevel === 0).map((w) => w.dest.origin[2]);
    assert.deepEqual(layersWritten, [...Array(12).keys()]);
    assert.equal(calls.length, split ? 5 : 4);
    const expected = SURFACE_ARRAYS.reduce((n, a) => n + arrayBytes({width: 8, height: 8, levels: 4, layers: t.arrays[a].layers, bc: true}), 0);
    assert.equal(t.bytes, expected);
    assert.equal(vram.snapshot().pools.materials.bytes, expected);
    t.dispose();
    assert.equal(vram.snapshot().pools.materials.bytes, 0);
  });
}

test('without texture-compression-bc the arrays are RGBA8', async () => {
  const device = fakeDevice({bc: false});
  const t = createTextures({device, vram: createVramTracker(), fetchFn: fakeFetch(fixtureFiles()), createTranscoder: fakeTranscoder([])});
  assert.equal(await t.load(), true);
  assert.equal(t.arrays.surf1kNra.texture.format, 'rgba8unorm');
  assert.equal(t.arrays.surf1kAlbedo.texture.format, 'rgba8unorm-srgb');
  assert.equal(t.format, 'rgba8');
});

test('a missing pack keeps the placeholders and procedural flag with no console output', async () => {
  const device = fakeDevice();
  const vram = createVramTracker();
  const logged = [];
  const orig = {warn: console.warn, error: console.error};
  console.warn = console.error = (...a) => logged.push(a);
  try {
    const t = createTextures({device, vram, fetchFn: fakeFetch({}), createTranscoder: () => assert.fail('no transcoder without a pack')});
    assert.equal(await t.load(), false);
    assert.equal(t.proceduralOnly, true);
    assert.equal(t.arrays.surf2kNra.texture.size[2], 1);
    assert.equal(vram.snapshot().pools.materials.bytes, 16);
    const networkDown = createTextures({device, vram, fetchFn: async () => { throw new TypeError('offline'); }});
    assert.equal(await networkDown.load(), false);
  } finally { Object.assign(console, orig); }
  assert.deepEqual(logged, []);
});

test('a corrupt part falls back to procedural and releases the new textures', async () => {
  const device = fakeDevice();
  const files = fixtureFiles();
  files['surf2k_nra_1.ktx2'] = ktx2({width: 8, height: 8, levels: 4, layers: 5});
  const vram = createVramTracker();
  const warn = console.warn;
  const warned = [];
  console.warn = (m) => warned.push(m);
  try {
    const t = createTextures({device, vram, fetchFn: fakeFetch(files), createTranscoder: fakeTranscoder([])});
    assert.equal(await t.load(), false);
    assert.equal(t.proceduralOnly, true);
    assert.equal(t.bytes, 0);
    assert.match(warned[0], /surf2k_nra_1: 5 layers/);
    assert.ok(device.textures.slice(4).every((x) => x.destroyed));
  } finally { console.warn = warn; }
});

test('the 0.25 GB cap drops top mips of RGBA8 arrays', async () => {
  const device = fakeDevice({bc: false});
  const t = createTextures({device, vram: createVramTracker(), cap: 10000, fetchFn: fakeFetch(fixtureFiles()), createTranscoder: fakeTranscoder([])});
  assert.equal(await t.load(), true);
  assert.equal(t.skipMips, 1);
  assert.deepEqual(t.arrays.surf2kAlbedo.texture.size.slice(0, 2), [4, 4]);
});
