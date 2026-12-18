// Render-assets loader (bead P4-08): index.json and SHA-256 checks, sky-visibility pages in the shape passes/ao.js
// reads, roof leaves and the hidden-feature bitset, crown chunks, LRU eviction, VRAM accounting and dispose.
// No GPU: a recording fake device stands in. The last test reads the staged pack when this machine has it.
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {existsSync} from 'node:fs';
import {readFile} from 'node:fs/promises';

import {
  chooseWanted, createHiddenFeatureSet, createRenderAssets, crownRecord, featureId, HIDDEN_FEATURE_MASK,
  HIDDEN_DIRTY_BLOCK_WORDS, HIDDEN_FEATURE_WGSL, HIDDEN_FEATURE_WORDS, parseCrownChunk, parseRoofLeaf, parseSkyvisPage, sha256Hex,
  sha256HexSync, SKYVIS_PAGE_BYTES,
} from '../src/webgpu/engine/render-assets.js';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {pageWindow} from '../src/webgpu/passes/ao.js';

const sha = (bytes) => createHash('sha256').update(bytes).digest('hex');
const tick = () => new Promise((resolve) => setImmediate(resolve));

// --- fake WebGPU ------------------------------------------------------------------------------------------------

function fakeDevice() {
  const log = [];
  const resources = [];
  const make = (kind, desc) => {
    const r = {kind, ...desc, destroyed: false, destroy() { this.destroyed = true; },
      createView: (v) => ({view: true, of: r, ...v})};
    resources.push(r);
    return r;
  };
  return {
    log, resources,
    createTexture: (desc) => make('texture', desc),
    createBuffer: (desc) => make('buffer', desc),
    queue: {
      writeBuffer: (buffer, offset, data, dataOffset = 0, size) => log.push({type: 'writeBuffer', label: buffer.label, offset, dataOffset, size,
        bytes: data.BYTES_PER_ELEMENT ? size * data.BYTES_PER_ELEMENT : size}),
      writeTexture: (dest, data, layout, size) => log.push({type: 'writeTexture', label: dest.texture.label, origin: dest.origin, layout, size,
        first: data[0]}),
    },
  };
}

// --- fixtures ---------------------------------------------------------------------------------------------------

function roofLeaf({leaf = 7, origin = [100, 4, 200], keys = [11, 22]} = {}) {
  const nb = keys.length, nv = 3 * nb, ni = 3 * nb;
  const buf = new ArrayBuffer(56 + nb * 24 + nv * 36 + ni * 4);
  const dv = new DataView(buf);
  'VRFS'.split('').forEach((ch, i) => dv.setUint8(i, ch.charCodeAt(0)));
  dv.setUint16(4, 1, true); dv.setUint16(6, 36, true);
  dv.setUint32(8, nv, true); dv.setUint32(12, ni, true); dv.setUint32(16, nb, true); dv.setUint32(20, leaf, true);
  origin.forEach((v, i) => dv.setFloat64(28 + i * 8, v, true));
  keys.forEach((key, i) => {
    const at = 56 + i * 24;
    dv.setUint32(at, key, true); dv.setUint32(at + 4, i * 3, true); dv.setUint32(at + 8, 3, true);
    dv.setUint16(at + 12, i ? 0xffff : 5, true); dv.setUint16(at + 14, 18, true); dv.setUint8(at + 16, 1);
    dv.setUint8(at + 17, 4); dv.setUint16(at + 18, 35, true); dv.setUint16(at + 20, 777, true);
  });
  const vAt = 56 + nb * 24;
  for (let v = 0; v < nv; v++) { dv.setFloat32(vAt + v * 36, v === 1 ? 3 : 0, true); dv.setFloat32(vAt + v * 36 + 8, v === 2 ? 4 : 0, true); }
  for (let i = 0; i < ni; i++) dv.setUint32(vAt + nv * 36 + i * 4, i, true);
  return new Uint8Array(buf);
}

function crownChunk(column, row, records) {
  const buf = new ArrayBuffer(16 + records.length * 16);
  const dv = new DataView(buf);
  'VCRN'.split('').forEach((ch, i) => dv.setUint8(i, ch.charCodeAt(0)));
  dv.setUint16(4, 1, true); dv.setUint16(6, 16, true); dv.setInt16(8, column, true); dv.setInt16(10, row, true);
  dv.setUint32(12, records.length, true);
  records.forEach(([dx, dz], i) => {   // metres from the chunk centre
    const at = 16 + i * 16;
    dv.setUint16(at, 32768 + dx * 10, true); dv.setUint16(at + 2, 32768 + dz * 10, true); dv.setUint16(at + 4, 1065, true);
    dv.setUint8(at + 6, 48); dv.setUint8(at + 7, 35); dv.setUint8(at + 8, 3); dv.setUint8(at + 9, 2);
    dv.setUint16(at + 10, 999, true); dv.setUint16(at + 12, 4, true);
  });
  return new Uint8Array(buf);
}

const page = (value) => new Uint8Array(SKYVIS_PAGE_BYTES).fill(value);
const json = (doc) => new TextEncoder().encode(JSON.stringify(doc));

/**
 * A pack as harness/render_assets.py lays it out: kind folders, manifests and index.json over every file.
 * corrupt: keys whose served bytes differ from the hashed ones.
 */
function buildPack({corrupt = [], skyvis = true, roofs = true, crowns = true, trees = true} = {}) {
  const files = new Map();
  const items = [];
  const add = (key, kind, bytes) => { files.set(key, bytes); items.push({key, kind, bytes: bytes.byteLength, sha256: sha(bytes)}); };
  const kinds = {};
  if (skyvis) {
    const pages = [['10,4', page(200)], ['11,4', page(255)], ['30,30', page(255)], ['12,4', page(90)]];
    const list = pages.map(([key, bytes]) => ({key, file: `skyvis-${key.replace(',', '-')}.bin`, bytes: bytes.byteLength, sha256: sha(bytes)}));
    pages.forEach(([, bytes], i) => add(`skyvis/${list[i].file}`, 'skyvis', bytes));
    add('skyvis/index.json', 'skyvis', json({format: 'RGBA8unorm', width: 257, height: 257, leaf_size_m: 500, items: list}));
    kinds.skyvis = {manifest: 'skyvis/index.json'};
  }
  if (roofs) {
    const leaves = [roofLeaf({leaf: 7, origin: [5200, 4, 2100], keys: [11, 22]}),
      roofLeaf({leaf: 9, origin: [5300, 4, 2150], keys: [33, 44]}),
      roofLeaf({leaf: 12, origin: [20000, 4, 20000], keys: [55]})];
    const roofItems = [];
    leaves.forEach((bin, i) => {
      const leaf = [7, 9, 12][i];
      const meta = json({version: 1, leaf, yMode: 'absolute', datumM: 106.5, buildings: [
        {id: `building-${leaf}`, featureKey: [11, 33, 55][i], wall: 'Plytos', roofCover: 'Skarda', massing: {column: 2, row: 1, index: i}}]});
      for (const [suffix, blob, kind] of [['.bin', bin, 'roof-mesh'], ['.json', meta, 'roof-meta']]) {
        const key = `roofs/leaf-${String(leaf).padStart(4, '0')}${suffix}`;
        roofItems.push({key, kind, leaf, bytes: blob.byteLength, sha256: sha(blob), buildings: 1});
        add(`roofs/${key}`, 'roofs', blob);
      }
    });
    add('roofs/roofs-index.json', 'roofs', json({y_mode: 'absolute', datum_m: 106.5, items: roofItems}));
    kinds.roofs = {manifest: 'roofs/roofs-index.json'};
  }
  if (crowns) {
    const chunks = [[2, 1, crownChunk(2, 1, [[-999, -999], [0, 0], [10, 0], [999, 999]])], [9, 9, crownChunk(9, 9, [[0, 0]])]];
    const list = chunks.map(([column, row, bytes]) => ({column, row, count: (bytes.byteLength - 16) / 16,
      file: `chunks/crowns_${column}_${row}.bin`, bytes: bytes.byteLength, sha256: sha(bytes)}));
    chunks.forEach(([, , bytes], i) => add(`crowns/${list[i].file}`, 'crowns', bytes));
    add('crowns/manifest.json', 'crowns', json({version: 1, kind: 'tree-crowns', record_bytes: 16, header_bytes: 16,
      chunk_size_m: 2000, cull_cell_m: 125, origin: [25.255, 54.7], chunks: list}));
    kinds.crowns = {manifest: 'crowns/manifest.json'};
  }
  if (trees) {
    const png = new Uint8Array([137, 80, 78, 71]);
    add('trees/birch.leaf-albedo.png', 'trees', png);
    add('trees/manifest.json', 'trees', json({version: 1, kind: 'tree-archetype-bake', archetypes: {}}));
    kinds.trees = {manifest: 'trees/manifest.json'};
  }
  add('index.json.placeholder', 'none', new Uint8Array(1));   // proves unrelated items are harmless
  const index = {version: 1, kind: 'render-assets', kinds, items};
  files.set('index.json', json(index));
  for (const key of corrupt) {
    const bytes = files.get(key).slice();
    bytes[bytes.length - 1] ^= 0xff;
    files.set(key, bytes);
  }
  return {files, index};
}

/** fetch over a Map of key -> bytes under http://pack/ra/. Honours Range and AbortSignal; hang: keys that never answer. */
function packFetch(files, {hang = new Set()} = {}) {
  const calls = [];
  const fn = async (url, init = {}) => {
    const key = decodeURIComponent(new URL(url).pathname.replace(/^\/ra\//, ''));
    calls.push({key, range: init.headers?.Range ?? null});
    if (init.signal?.aborted) throw Object.assign(new Error('aborted'), {name: 'AbortError'});
    if (hang.has(key)) {
      return new Promise((_, rejectFn) => init.signal?.addEventListener('abort',
        () => rejectFn(Object.assign(new Error('aborted'), {name: 'AbortError'}))));
    }
    const bytes = files.get(key);
    if (!bytes) return {ok: false, status: 404, text: async () => 'missing', arrayBuffer: async () => new ArrayBuffer(0)};
    const range = /bytes=(\d+)-(\d+)/.exec(init.headers?.Range ?? '');
    const body = range ? bytes.slice(+range[1], +range[2] + 1) : bytes.slice();
    return {ok: true, status: range ? 206 : 200, text: async () => new TextDecoder().decode(body),
      arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength)};
  };
  fn.calls = calls;
  return fn;
}

async function settle(assets, pos, maxFrames = 400, wait = tick) {
  for (let i = 0; i < maxFrames; i++) {
    assets.update(pos);   // starts every load it can, so idle right after it means settled
    const s = assets.stats();
    if (i > 0 && s.inflight === 0 && s.queuedUploads === 0) return i;
    await wait();
  }
  throw new Error('render-assets did not settle');
}

function setup(packOptions = {}, options = {}) {
  const pack = buildPack(packOptions);
  const device = fakeDevice();
  const vram = createVramTracker();
  const logs = [];
  const fetch = packFetch(pack.files, options.fetch);
  const assets = createRenderAssets({device, vram, fetch, baseUrl: 'http://pack/ra/', log: (m) => logs.push(m), ...options.create});
  return {pack, device, vram, logs, fetch, assets};
}

const OLD_TOWN = [5250, 0, 2125];   // near skyvis leaves (10..12, 4), roof leaves 7 and 9, crown chunk (2, 1)

// --- formats and helpers ----------------------------------------------------------------------------------------

test('SHA-256 fallback matches node:crypto across block boundaries, and sha256Hex agrees', async () => {
  for (const n of [0, 1, 55, 56, 63, 64, 65, 119, 120, 1000, 70000]) {
    const bytes = new Uint8Array(n).map((_, i) => (i * 31 + 7) & 255);
    assert.equal(sha256HexSync(bytes), sha(bytes), `length ${n}`);
  }
  const bytes = page(3);
  assert.equal(await sha256Hex(bytes.buffer), sha(bytes));
});

test('parsers read the producer layouts and reject wrong lengths', () => {
  const leaf = parseRoofLeaf(roofLeaf().buffer);
  assert.deepEqual(leaf.header.origin, [100, 4, 200]);
  assert.equal(leaf.header.leaf, 7);
  assert.equal(leaf.buildings.length, 2);
  assert.deepEqual(leaf.buildings[0], {featureKey: 11, firstIndex: 0, indexCount: 3, wallSlot: 5, roofSlot: 18, roofClass: 1,
    flags: 4, riseM: 3.5, overlap: 0.777});
  assert.equal(leaf.buildings[1].wallSlot, null, '0xFFFF wall slot means no override');
  assert.equal(leaf.vertices.byteLength, 6 * 36);
  assert.equal(leaf.indices.length, 6);
  assert.equal(leaf.radius, 4);
  const bad = roofLeaf();
  assert.throws(() => parseRoofLeaf(bad.buffer.slice(0, bad.byteLength - 4)), /length/);
  assert.throws(() => parseRoofLeaf(new ArrayBuffer(60)), /magic/);

  const chunk = parseCrownChunk(crownChunk(2, 1, [[-999, -999], [0, 0], [10, 0], [999, 999]]).buffer);
  assert.deepEqual(chunk.header, {version: 1, recordBytes: 16, column: 2, row: 1, count: 4});
  assert.equal(chunk.cellsPerSide, 16);
  assert.equal(chunk.cells.length, 257);
  assert.equal(chunk.cells[1], 1, 'cell (0, 0) holds the north-west crown');
  assert.equal(chunk.cells[8 * 16 + 8 + 1] - chunk.cells[8 * 16 + 8], 2, 'two crowns in the centre cell');
  assert.equal(chunk.cells[256], 4);
  const r = crownRecord(chunk.records, 2, chunk.header);
  assert.deepEqual(r, {x: 5010, z: 3000, groundM: 106.5, heightM: 12, radiusM: 3.5, archetype: 3, condition: 2, seed: 999, flags: 4});
  assert.throws(() => parseCrownChunk(new ArrayBuffer(20)), /magic|length/);

  assert.equal(parseSkyvisPage(page(1).buffer).byteLength, 264196);
  assert.throws(() => parseSkyvisPage(new ArrayBuffer(100)), /264196/);
});

test('hidden-feature set: bit featureId & 31 of word featureId >>> 5, reference counted, dirty blocks', () => {
  const set = createHiddenFeatureSet();
  assert.equal(set.bits.length, HIDDEN_FEATURE_WORDS);
  const key = 0xdeadbeef;
  const id = featureId(key);
  assert.equal(id, key & HIDDEN_FEATURE_MASK);
  set.add(key);
  assert.equal(set.bits[id >>> 5], (1 << (id & 31)) >>> 0 | 0);
  assert.ok(set.has(key));
  const alias = (key ^ 0x80000000) >>> 0;   // same low 25 bits, so the same bit
  set.add(alias);
  const block = Math.floor((id >>> 5) / HIDDEN_DIRTY_BLOCK_WORDS) * HIDDEN_DIRTY_BLOCK_WORDS;
  assert.deepEqual(set.takeDirty(), [[block, block + HIDDEN_DIRTY_BLOCK_WORDS]]);
  assert.equal(set.takeDirty(), null);
  set.remove(key);
  assert.ok(set.has(key), 'bit stays while another key still holds it');
  assert.equal(set.takeDirty(), null);
  set.remove(alias);
  assert.ok(!set.has(key));
  assert.deepEqual(set.takeDirty(), [[block, block + HIDDEN_DIRTY_BLOCK_WORDS]]);
  // Far-apart keys upload two small blocks, not the span between them; neighbouring blocks merge.
  set.add(0); set.add(HIDDEN_DIRTY_BLOCK_WORDS * 32); set.add(HIDDEN_FEATURE_MASK);
  assert.deepEqual(set.takeDirty(), [[0, 2 * HIDDEN_DIRTY_BLOCK_WORDS], [HIDDEN_FEATURE_WORDS - HIDDEN_DIRTY_BLOCK_WORDS, HIDDEN_FEATURE_WORDS]]);
  set.remove(0); set.remove(HIDDEN_DIRTY_BLOCK_WORDS * 32); set.remove(HIDDEN_FEATURE_MASK);
  set.takeDirty();
  set.remove(alias);   // extra removes are harmless
  assert.ok(set.bits.every((w) => w === 0));
  assert.match(HIDDEN_FEATURE_WGSL, new RegExp(`featureKey & ${HIDDEN_FEATURE_MASK}u`));
  assert.match(HIDDEN_FEATURE_WGSL, /hiddenFeatureBits\[id >> 5u\] & \(1u << \(id & 31u\)\)/);
});

test('chooseWanted keeps the nearest within the radius and stops when the budget is full', () => {
  const c = (key, x) => ({key, distance: (px) => Math.abs(px - x)});
  const all = [c('a', 300), c('b', 100), c('c', 200), c('d', 5000)];
  assert.deepEqual(chooseWanted(all, 0, 0, 1000), ['b', 'c', 'a']);
  let n = 0;
  assert.deepEqual(chooseWanted(all, 0, 0, 1000, () => ++n <= 2), ['b', 'c']);
});

// --- loader -----------------------------------------------------------------------------------------------------

test('absent index.json: load() resolves false, nothing logged, placeholder and bitset untouched', async () => {
  for (const fetch of [async () => ({ok: false, status: 404}), async () => { throw new TypeError('offline'); },
    async () => ({ok: true, status: 200, text: async () => '<!doctype html>'})]) {
    const device = fakeDevice();
    const vram = createVramTracker();
    const logs = [];
    const assets = createRenderAssets({device, vram, fetch, baseUrl: 'http://pack/ra/', log: (m) => logs.push(m)});
    assert.equal(await assets.load(), false);
    assets.update(OLD_TOWN);
    assert.equal(assets.available, false);
    assert.equal(assets.crowns, null);
    assert.equal(assets.roofs, null);
    assert.equal(assets.trees, null);
    assert.equal(assets.skyVisibility.pages, null);
    assert.deepEqual(assets.skyVisibility.texture.size, [1, 1]);
    assert.ok(assets.skyVisibility.view.view);
    assert.ok(assets.hiddenFeatures.bits.every((w) => w === 0));
    assert.equal(assets.hiddenFeatures.buffer.size, HIDDEN_FEATURE_WORDS * 4);
    assert.deepEqual(logs, []);
    const placeholder = device.log.find((e) => e.type === 'writeTexture');
    assert.equal(placeholder.first, 255, 'open sky');
    assets.dispose();
    assert.equal(vram.status('ground').bytes, 0);
  }
});

test('full pack streams skyvis pages, roofs and crowns around the camera; SHA failures are skipped', async () => {
  const {assets, device, vram, logs, fetch} = setup({corrupt: ['roofs/roofs/leaf-0009.bin']});
  assert.equal(await assets.load(), true);
  assert.equal(assets.available, true);
  assert.equal(assets.skyVisibility.pages.view.dimension, '2d-array');
  await settle(assets, OLD_TOWN);

  // sky visibility: three leaves near the camera, the two identical open-sky pages would share a layer
  const {pages} = assets.skyVisibility;
  const byKey = Object.fromEntries(pages.leaves.map((l) => [`${l.column},${l.row}`, l.layer]));
  assert.deepEqual(Object.keys(byKey).sort(), ['10,4', '11,4', '12,4']);
  assert.equal(new Set(Object.values(byKey)).size, 3);
  assert.ok(pages.version > 0);
  const window = pageWindow(pages.leaves, OLD_TOWN[0], OLD_TOWN[2]);
  assert.equal(window.table[(4 - window.row) * 16 + (10 - window.column)], byKey['10,4'] + 1, 'ao.js page table sees layer + 1');
  const pageWrites = device.log.filter((e) => e.type === 'writeTexture' && e.label === 'vt:render-assets:skyvis-pages');
  assert.equal(pageWrites.length, 3);
  assert.deepEqual(pageWrites[0].layout, {bytesPerRow: 1028, rowsPerImage: 257});
  assert.deepEqual(assets.skyVisibility.texture.size, [1, 1], 'placeholder binding stays');

  // roofs: leaf 7 is resident and hides its buildings; leaf 9 failed its SHA-256 and hides nothing
  const leaves = assets.roofs.getResidentLeaves();
  assert.deepEqual(leaves.map((l) => l.leaf), [7]);
  assert.deepEqual(leaves[0].origin, [5200, 4, 2100]);
  assert.equal(leaves[0].indexCount, 6);
  assert.equal(leaves[0].vertexBuffer.size, 6 * 36);
  assert.equal(leaves[0].buildings[0].id, 'building-7');
  assert.deepEqual(leaves[0].buildings[0].massing, {column: 2, row: 1, index: 0});
  assert.equal(leaves[0].buildings[0].wallSlot, 5);
  assert.ok(assets.hiddenFeatures.has(11) && assets.hiddenFeatures.has(22));
  assert.ok(!assets.hiddenFeatures.has(33) && !assets.hiddenFeatures.has(44), 'rejected leaf keeps classic roofs');
  assert.equal(assets.hiddenFeatures.count, 2);
  assert.ok(device.log.some((e) => e.type === 'writeBuffer' && e.label === 'vt:render-assets:hidden-features'));
  assert.equal(logs.length, 1);
  assert.match(logs[0], /leaf-0009\.bin.*SHA-256/);
  assert.ok(fetch.calls.some((c) => c.range === 'bytes=0-55'), 'positions come from Range header probes');
  assert.equal(assets.roofs.pending, 0);

  // crowns: chunk (2, 1) holds the camera; (9, 9) is out of range
  const chunks = assets.crowns.getResidentChunks();
  assert.deepEqual(chunks.map((c) => [c.column, c.row, c.count]), [[2, 1, 4]]);
  assert.equal(chunks[0].buffer.size, 64);
  assert.equal(chunks[0].buffer.usage, 0x80 | 0x8);
  assert.deepEqual(chunks[0].bounds, [4000, 2000, 6000, 4000]);
  assert.equal(chunks[0].cells[256], 4);

  // trees: verified fetch through the same base
  assert.equal(assets.trees.url('birch.leaf-albedo.png'), 'http://pack/ra/trees/birch.leaf-albedo.png');
  assert.equal((await assets.trees.fetch('birch.leaf-albedo.png')).byteLength, 4);
  await assert.rejects(assets.fetchVerified('trees/unknown.png'), /not in index/);

  const ground = vram.status('ground').bytes;
  assert.equal(ground, 4 + HIDDEN_FEATURE_WORDS * 4 + 96 * SKYVIS_PAGE_BYTES + 6 * 36 + 6 * 4 + 64);
  assets.dispose();
  assert.equal(vram.status('ground').bytes, 0, 'dispose returns the pool to zero');
  assert.ok(device.resources.every((r) => r.destroyed), 'every texture and buffer destroyed');
  assert.equal(assets.skyVisibility.pages, null);
});

test('identical skyvis pages share one layer', async () => {
  const {assets} = setup({roofs: false, crowns: false, trees: false});
  await assets.load();
  await settle(assets, [5750, 0, 2250]);   // leaves 10..12 plus 11,4 (255) only; 30,30 is far
  const near = assets.skyVisibility.pages.leaves;
  assert.equal(near.length, 3);
  // move next to (30, 30): its page is byte-identical to (11, 4), so it reuses that layer
  await settle(assets, [15250, 0, 15250]);
  const far = assets.skyVisibility.pages.leaves.find((l) => l.column === 30);
  const twin = assets.skyVisibility.pages.leaves.find((l) => l.column === 11);
  assert.equal(far.layer, twin.layer);
  assets.dispose();
});

test('LRU: small caps evict the oldest unwanted entries, clear their roof bits and bump versions', async () => {
  const {assets, vram, device} = setup({}, {create: {stream: {skyvisLayers: 1, skyvisRadiusM: 300, roofRadiusM: 120,
    roofBytes: 350, crownRadiusM: 10}}});
  await assets.load();
  const roofAt = [5200, 0, 2100];
  await settle(assets, roofAt);
  assert.deepEqual(assets.roofs.getResidentLeaves().map((l) => l.leaf), [7]);
  assert.ok(assets.hiddenFeatures.has(11));
  const sky0 = assets.skyVisibility.pages.version, roofs0 = assets.roofs.version;
  assert.equal(assets.skyVisibility.pages.leaves.length, 1);

  await settle(assets, [20000, 0, 20000]);
  assert.deepEqual(assets.roofs.getResidentLeaves().map((l) => l.leaf), [12], 'leaf 7 evicted to fit leaf 12');
  assert.ok(!assets.hiddenFeatures.has(11) && !assets.hiddenFeatures.has(22), 'evicted roof shows the classic roof again');
  assert.ok(assets.hiddenFeatures.has(55));
  assert.ok(assets.roofs.version > roofs0);
  assert.ok(device.resources.filter((r) => r.label?.startsWith('vt:roofs:7')).every((r) => r.destroyed));
  assert.ok(vram.status('ground').bytes > 0);

  await settle(assets, [6250, 0, 2250]);   // skyvis leaf (12, 4) replaces (10, 4) in the single layer
  assert.deepEqual(assets.skyVisibility.pages.leaves.map((l) => [l.column, l.row, l.layer]), [[12, 4, 0]]);
  assert.ok(assets.skyVisibility.pages.version > sky0);
  assets.dispose();
  assert.equal(vram.status('ground').bytes, 0);
});

test('large crown and roof uploads slice across frames within uploadBytesPerFrame', async () => {
  // 64-byte crown chunk + 240-byte roof leaf with a 32-byte per-frame budget must spread writeBuffer calls.
  const {assets, device, vram} = setup({skyvis: false, trees: false},
    {create: {stream: {uploadBytesPerFrame: 32}}});
  await assets.load();
  await settle(assets, OLD_TOWN);
  const crownWrites = device.log.filter((e) => e.type === 'writeBuffer' && e.label === 'vt:crowns:2,1');
  assert.equal(crownWrites.length, 2, '64-byte crown chunk slices into two 32-byte writeBuffer calls');
  assert.deepEqual(crownWrites.map((w) => [w.offset, w.size]), [[0, 32], [32, 32]]);
  const roofWrites = device.log.filter((e) => e.type === 'writeBuffer' && e.label.startsWith('vt:roofs:7:'));
  assert.ok(roofWrites.length >= 8, `roof leaf sliced across frames (${roofWrites.length} writes)`);
  assert.ok(roofWrites.every((w) => w.size <= 32), 'no single write exceeds uploadBytesPerFrame');
  assert.equal(assets.crowns.getResidentChunks().length, 1);
  assert.equal(assets.roofs.getResidentLeaves().length, 2);
  assets.dispose();
  assert.equal(vram.status('ground').bytes, 0);
});

test('loads that leave the wanted set are aborted; dispose aborts the rest', async () => {
  const {assets, fetch} = setup({roofs: false, skyvis: false, trees: false},
    {fetch: {hang: new Set(['crowns/chunks/crowns_2_1.bin', 'crowns/chunks/crowns_9_9.bin'])}});
  await assets.load();
  for (let i = 0; i < 5; i++) { assets.update(OLD_TOWN); await tick(); }
  assert.equal(assets.stats().inflight, 1);
  for (let i = 0; i < 5; i++) { assets.update([19000, 0, 19000]); await tick(); }   // only chunk (9, 9) is wanted now
  assert.equal(assets.stats().inflight, 1);
  assert.equal(fetch.calls.filter((c) => c.key.endsWith('crowns_9_9.bin')).length, 1);
  assert.equal(assets.stats().failed, 0, 'aborts are not failures');
  assets.dispose();
  assert.equal(assets.stats().inflight, 0);
  assets.update(OLD_TOWN);   // no-op after dispose
});

test('a kind manifest that disagrees with index.json is rejected; other kinds still load', async () => {
  const {pack} = setup();
  const files = new Map(pack.files);
  const skyIndex = JSON.parse(new TextDecoder().decode(files.get('skyvis/index.json')));
  skyIndex.items[0].sha256 = '0'.repeat(64);
  const bytes = json(skyIndex);
  files.set('skyvis/index.json', bytes);
  const index = JSON.parse(new TextDecoder().decode(files.get('index.json')));
  index.items.find((i) => i.key === 'skyvis/index.json').sha256 = sha(bytes);
  index.items.find((i) => i.key === 'skyvis/index.json').bytes = bytes.byteLength;
  files.set('index.json', json(index));
  const logs = [];
  const assets = createRenderAssets({device: fakeDevice(), vram: createVramTracker(), fetch: packFetch(files),
    baseUrl: 'http://pack/ra/', log: (m) => logs.push(m)});
  await assets.load();
  await settle(assets, OLD_TOWN);
  assert.equal(assets.skyVisibility.pages.leaves.length, 2);
  assert.equal(logs.length, 1);
  assert.ok(logs.some((m) => /skyvis-10-4\.bin: index\.json and the kind manifest disagree/.test(m)));
  assets.dispose();
});

// --- staged pack ------------------------------------------------------------------------------------------------

const STAGED = '/srv/agent-shared/vilnius-data/generated/render-assets/';

test('staged pack: real index, manifests and one binary of each kind parse and stream', {skip: !existsSync(`${STAGED}index.json`)}, async () => {
  const index = JSON.parse(await readFile(`${STAGED}index.json`, 'utf8'));
  const byKey = new Map(index.items.map((i) => [i.key, i]));
  const read = async (key) => {
    const bytes = await readFile(STAGED + key);
    assert.equal(sha(bytes), byKey.get(key).sha256, key);
    return bytes;
  };
  const sky = JSON.parse(await read('skyvis/index.json'));
  assert.equal(parseSkyvisPage((await read(`skyvis/${sky.items[0].file}`)).buffer.slice(0)).byteLength, SKYVIS_PAGE_BYTES);
  const roofs = JSON.parse(await read('roofs/roofs-index.json'));
  const mesh = roofs.items.find((i) => i.kind === 'roof-mesh');
  const leafBytes = await read(`roofs/${mesh.key}`);
  const leaf = parseRoofLeaf(leafBytes.buffer.slice(leafBytes.byteOffset, leafBytes.byteOffset + leafBytes.byteLength));
  assert.equal(leaf.header.leaf, mesh.leaf);
  assert.equal(leaf.indices.length, mesh.triangles * 3);
  const crowns = JSON.parse(await read('crowns/manifest.json'));
  const ch = crowns.chunks[0];
  const chunkBytes = await read(`crowns/${ch.file}`);
  const chunk = parseCrownChunk(chunkBytes.buffer.slice(chunkBytes.byteOffset, chunkBytes.byteOffset + chunkBytes.byteLength));
  assert.deepEqual([chunk.header.column, chunk.header.row, chunk.header.count], [ch.column, ch.row, ch.count]);
  assert.equal(chunk.cells[256], ch.count);
  const trees = JSON.parse(await read('trees/manifest.json'));
  assert.equal(trees.kind, 'tree-archetype-bake');

  // stream around the old town from disk (Gediminas Avenue, massing frame) with the real loader
  const fetch = async (url, init = {}) => {
    const key = decodeURIComponent(new URL(url).pathname.replace(/^\/ra\//, ''));
    let bytes;
    try { bytes = await readFile(STAGED + key); } catch { return {ok: false, status: 404}; }
    const range = /bytes=(\d+)-(\d+)/.exec(init.headers?.Range ?? '');
    const body = range ? bytes.subarray(+range[1], +range[2] + 1) : bytes;
    return {ok: true, status: range ? 206 : 200, text: async () => body.toString('utf8'),
      arrayBuffer: async () => body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength)};
  };
  const vram = createVramTracker();
  const assets = createRenderAssets({device: fakeDevice(), vram, fetch, baseUrl: 'http://pack/ra/',
    stream: {concurrency: 16, probeConcurrency: 12, uploadBytesPerFrame: 64 * 1024 * 1024}});
  assert.equal(await assets.load(), true);
  await settle(assets, [2000, 60, 1700], 6000, () => new Promise((resolve) => setTimeout(resolve, 2)));
  const s = assets.stats();
  assert.equal(s.failed, 0);
  assert.ok(s.skyvis.leaves >= 50, `skyvis leaves ${s.skyvis.leaves}`);
  assert.ok(s.roofs.leaves > 0 && s.roofs.unplaced === 0, `roof leaves ${s.roofs.leaves}`);
  assert.ok(s.crowns.chunks > 0);
  assert.ok(s.hidden.features > 1000);
  assert.ok(vram.status('ground').bytes < 0.75e9);
  assets.dispose();
  assert.equal(vram.status('ground').bytes, 0);
});
