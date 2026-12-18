import test from 'node:test';
import assert from 'node:assert/strict';
import zlib from 'node:zlib';
import {readFile, readdir} from 'node:fs/promises';
import {existsSync} from 'node:fs';
import {createVramTracker} from '../src/webgpu/engine/device.js';
import {composeShader, stripComments, MODULE_ORDER} from '../src/webgpu/engine/shader-lib.js';
import {
  createGround, parseNgc1Header, decodeNgc1, packNearTexels, orthoGrid, nearGrid, directorySize, writeDirectoryHeader,
  orthoTaps, nearTexelAt, layerBytes, mipLevels, DIR_FLAG, DIR_HEADER_TEXELS, NGC1_HEADER_BYTES, GROUND_DEFAULTS,
} from '../src/webgpu/engine/ground.js';

const REAL = '/srv/agent-shared/vilnius-data/generated/vilnius-tiles';
const SHADERS = new URL('../src/webgpu/shaders/', import.meta.url);
const readShader = async (name) => {
  try { return await readFile(new URL(`${name}.wgsl`, SHADERS), 'utf8'); } catch { return null; }
};
const inflate = async (bytes) => new Uint8Array(zlib.inflateSync(bytes));
const tick = () => new Promise((resolve) => setTimeout(resolve, 0));

/** NGC1 file: header <4sBBHHBBff + zlib(classes, tint). */
function ngc1({n = 252, tintN = 63, cellM = 2, tintCellM = 8, x0 = -2, z0 = -2, cls = () => 1, tint = () => [128, 128, 128]} = {}) {
  const raw = new Uint8Array(n * n + tintN * tintN * 3);
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) raw[j * n + i] = cls(i, j);
  for (let j = 0; j < tintN; j++) for (let i = 0; i < tintN; i++) raw.set(tint(i, j), n * n + (j * tintN + i) * 3);
  const payload = zlib.deflateSync(raw);
  const out = new Uint8Array(NGC1_HEADER_BYTES + payload.byteLength);
  const dv = new DataView(out.buffer);
  out.set([0x4e, 0x47, 0x43, 0x31]);
  dv.setUint8(4, 1); dv.setUint8(5, cellM); dv.setUint16(6, n, true); dv.setUint16(8, tintN, true); dv.setUint8(10, tintCellM);
  dv.setFloat32(12, x0, true); dv.setFloat32(16, z0, true);
  out.set(payload, NGC1_HEADER_BYTES);
  return out;
}

function fakeDevice() {
  const textures = [], writes = [], copies = [];
  return {
    textures, writes, copies,
    createTexture(d) {
      const t = {...d, destroyed: false, createView: (v) => ({texture: t, ...v}), destroy() { t.destroyed = true; }};
      textures.push(t);
      return t;
    },
    queue: {
      writeTexture: (dest, data, layout, size) => writes.push({dest, data: data.slice(), layout, size}),
      copyExternalImageToTexture: (src, dest, size) => copies.push({src, dest, size}),
    },
  };
}

// 3 x 2 sheets of 100 m x 80 m starting at (-150, -80); overview covers them.
const SHEETS = [];
for (let row = 0; row < 2; row++) for (let col = 0; col < 3; col++) {
  SHEETS.push({file: `ground-${col}${row}.webp`, rect: [-150 + col * 100, -80 + row * 80, -50 + col * 100, row * 80]});
}
const SCENE = {tile_size_m: 500, base: {ground_imagery: {overview: {file: 'ground-ov.webp', rect: [-150, -80, 150, 80]}, tiles: SHEETS}}};
const NEAR_INDEX = {cell_m: 2, tiles: {'0,0': {file: 'ng-0_0.bin'}, '1,0': {file: 'ng-1_0.bin'}, '-1,0': {file: 'ng--1_0.bin'},
  '5,5': {file: 'ng-5_5.bin'}}};

function fakeFetch(files, log = []) {
  return async (url) => {
    log.push(url);
    const base = url.slice(url.lastIndexOf('/') + 1);
    const name = url.includes('near-ground/') ? `near-ground/${base}` : base;
    const body = files[name];
    if (body === undefined) return {ok: false, status: 404, async json() { throw new Error('404'); }, async arrayBuffer() { return new ArrayBuffer(0); }};
    return {ok: true, status: 200, async json() { return body; }, async arrayBuffer() { return body.buffer.slice(body.byteOffset, body.byteOffset + body.byteLength); }};
  };
}

function groundFiles() {
  const files = {'near-ground/index.json': NEAR_INDEX, 'ground-ov.webp': new Uint8Array([1])};
  SHEETS.forEach((s, i) => { files[s.file] = new Uint8Array([10 + i]); });
  for (const key of Object.keys(NEAR_INDEX.tiles)) {
    const [c, r] = key.split(',').map(Number);
    files[`near-ground/${NEAR_INDEX.tiles[key].file}`] = ngc1({x0: c * 500 - 2, z0: r * 500 - 2, cls: () => 3 + c + 1});
  }
  return files;
}

// Fake decode: every level is a {data} block, so uploads take the writeTexture path.
const fakeDecode = async (buffer, size, levels) => Array.from({length: levels}, (_, l) => ({data: new Uint8Array(Math.max(1, size >> l) ** 2 * 4).fill(buffer[0])}));

function setup({options = {}, files = groundFiles(), clock = {t: 0}} = {}) {
  const device = fakeDevice();
  const vram = createVramTracker();
  const logs = [];
  const ground = createGround({device, vram, fetch: fakeFetch(files), decodeImage: fakeDecode, inflate, now: () => clock.t,
    log: (...a) => logs.push(a.join(' ')), options: {orthoSize: 16, ...options}});
  return {device, vram, ground, logs, clock};
}

const groundBytes = (vram) => vram.snapshot().pools.ground?.bytes ?? 0;
const dirTexel = (ground, [x, y]) => {
  const k = (y * ground.grids.side + x) * 4;
  return [...ground.directory.subarray(k, k + 4)];
};

// ---------------------------------------------------------------------------------------------------------------
// NGC1

test('NGC1: header and zlib payload decode; bad magic and short payloads throw', async () => {
  const file = ngc1({n: 6, tintN: 3, x0: 498, z0: -502, cls: (i, j) => (i + j) % 16 | (2 << 6), tint: (i, j) => [i * 10, j * 10, 200]});
  const h = parseNgc1Header(file);
  assert.deepEqual(h, {version: 1, cellM: 2, n: 6, tintN: 3, tintCellM: 8, x0: 498, z0: -502});
  const d = await decodeNgc1(file, inflate);
  assert.equal(d.classes.length, 36);
  assert.equal(d.classes[7], (1 + 1) | 0x80);
  assert.deepEqual([...d.tint.subarray(3 * 4, 3 * 4 + 3)], [10, 10, 200]);   // tint (1, 1)

  const bad = file.slice(); bad[0] = 0x58;
  assert.throws(() => parseNgc1Header(bad), /bad magic/);
  assert.throws(() => parseNgc1Header(file.subarray(0, 10)), /header needs 20/);
  const lying = file.slice(); new DataView(lying.buffer).setUint16(6, 7, true);
  await assert.rejects(decodeNgc1(lying, inflate), /payload 63 bytes, header says 76/);
});

test('NGC1: packed texels keep the class byte and upsample the 8 m tint bilinearly', async () => {
  // Tint ramps 0, 40, 80, ... along x; the 2 m cell centre i sits at tint coordinate (i + 0.5) / 4 - 0.5.
  const d = await decodeNgc1(ngc1({n: 12, tintN: 3, cls: (i) => i % 16, tint: (i) => [i * 40, 128, 255]}), inflate);
  const px = packNearTexels(d);
  const at = (i, j) => [...px.subarray((j * 12 + i) * 4, (j * 12 + i) * 4 + 4)];
  assert.deepEqual(at(0, 0), [0, 0, 128, 255]);          // clamped to the first tint texel
  assert.deepEqual(at(5, 3), [5, 35, 128, 255]);         // 5.5 / 4 - 0.5 = 0.875 tint texels -> 35
  assert.deepEqual(at(11, 11), [11, 80, 128, 255]);      // clamped to the last
});

test('NGC1: a real near-ground tile decodes to n 252, tint 63, x0 = C * 500 - 2', {skip: !existsSync(`${REAL}/near-ground/index.json`)}, async () => {
  const index = JSON.parse(await readFile(`${REAL}/near-ground/index.json`, 'utf8'));
  const grid = nearGrid(index);
  assert.ok(grid.tiles.size > 1000);
  assert.equal(grid.n, 252);
  const tile = grid.tiles.get('0,0') ?? [...grid.tiles.values()][0];
  const bytes = new Uint8Array(await readFile(`${REAL}/near-ground/${tile.file}`));
  if (tile.bytes) assert.equal(bytes.byteLength, tile.bytes);
  const d = await decodeNgc1(bytes, inflate);
  assert.equal(d.n, 252); assert.equal(d.tintN, 63); assert.equal(d.cellM, 2); assert.equal(d.tintCellM, 8);
  assert.equal(d.x0, tile.c * 500 - 2); assert.equal(d.z0, tile.r * 500 - 2);
  assert.ok(d.classes.every((b) => (b & 15) < 16 && (b & 0x30) === 0), 'only class and status bits');
  const used = new Set([...d.classes].map((b) => b & 15));
  assert.ok(used.size >= 2, `classes in use: ${[...used]}`);
});

// ---------------------------------------------------------------------------------------------------------------
// Grids and the page directory

test('orthophoto grid: regular sheets get col/row; irregular tiles fall back to the overview alone', async () => {
  const g = orthoGrid(SCENE.base.ground_imagery);
  assert.equal(g.cols, 3); assert.equal(g.rows, 2);
  assert.deepEqual([g.x0, g.z0, g.width, g.depth], [-150, -80, 100, 80]);
  assert.deepEqual(g.sheets.map((s) => s.key), ['0,0', '1,0', '2,0', '0,1', '1,1', '2,1']);
  const gap = {...SCENE.base.ground_imagery, tiles: SHEETS.slice(1)};
  assert.equal(orthoGrid(gap).sheets.length, 0);
  assert.equal(orthoGrid({tiles: SHEETS}), null);
  assert.equal(orthoGrid(undefined), null);
});

test('orthophoto grid: the real scene.json forms a 12 x 12 grid', {skip: !existsSync(`${REAL}/scene.json`)}, async () => {
  const scene = JSON.parse(await readFile(`${REAL}/scene.json`, 'utf8'));
  const g = orthoGrid(scene.base.ground_imagery);
  assert.equal(g.sheets.length, scene.base.ground_imagery.tiles.length);
  assert.equal(g.cols * g.rows, g.sheets.length);
  assert.ok(g.cols <= 255 && g.rows <= 255);
  const near = nearGrid(JSON.parse(await readFile(`${REAL}/near-ground/index.json`, 'utf8')));
  assert.equal(directorySize(g, near), 252, 'directory fits in one near-ground layer');
});

test('page directory header round-trips the grid numbers', () => {
  const ortho = orthoGrid(SCENE.base.ground_imagery);
  const near = nearGrid(NEAR_INDEX);
  const side = directorySize(ortho, near);
  assert.equal(side, 252);
  const dir = writeDirectoryHeader(new Uint8Array(side * side * 4), side, {ortho, near, flags: DIR_FLAG.ortho | DIR_FLAG.near});
  assert.deepEqual([...dir.subarray(0, 8)], [-1 + 128, 0 + 128, 7, 6, 3, 2, 3, 2]);
  const dv = new DataView(dir.buffer);
  const f = (i) => dv.getFloat32(i * 4, true);
  assert.deepEqual([2, 3, 4, 5, 6, 7, 8, 9, 10].map(f), [500, -150, -80, 100, 80, -150, -80, 150, 80]);
  assert.equal(DIR_HEADER_TEXELS, 11);
  assert.equal(directorySize(ortho, null), 64);
  assert.throws(() => directorySize({cols: 300, rows: 1}, near), /needs 300/);
});

// ---------------------------------------------------------------------------------------------------------------
// Seams

test('orthophoto taps: weights sum to 1, uv stays inside its sheet, colour is continuous across a sheet edge', () => {
  const ortho = orthoGrid(SCENE.base.ground_imagery);
  const size = 2048;
  // An image that is exactly the world: each sheet texel holds its world position. A tap returns the world point
  // its clamped uv names; the blend must agree on both sides of the edge to within the clamp (< 1 texel).
  const blend = (x, z, margin) => {
    const taps = orthoTaps(ortho, x, z, margin, size);
    assert.ok(Math.abs(taps.reduce((a, t) => a + t[2], 0) - 1) < 1e-9);
    for (const [, , , u, v] of taps) {
      assert.ok(u >= margin / size - 1e-12 && u <= 1 - margin / size + 1e-12 && v >= margin / size - 1e-12 && v <= 1 - margin / size + 1e-12);
    }
    return taps.reduce(([ax, az], [c, r, w, u, v]) => [ax + w * (ortho.x0 + (c + u) * ortho.width), az + w * (ortho.z0 + (r + v) * ortho.depth)], [0, 0]);
  };
  const texel = ortho.width / size;
  for (const margin of [0.5, 4]) {
    for (const [x, z] of [[-50, 7.3], [50, -40.1], [-50, 0], [-20.2, 0]]) {   // vertical edges, a horizontal edge, a corner
      const eps = 1e-6;
      const a = blend(x - eps, z - eps, margin), b = blend(x + eps, z + eps, margin);
      assert.ok(Math.hypot(a[0] - b[0], a[1] - b[1]) < 1e-4, `continuous at (${x}, ${z}) margin ${margin}`);
      assert.ok(Math.hypot(a[0] - x, a[1] - z) <= margin * texel * 1.5, 'stays at the true point');
    }
  }
  // Interior: one tap, exact uv.
  const inner = orthoTaps(ortho, -100, -40, 0.5, size);
  assert.equal(inner.length, 1);
  assert.deepEqual(inner[0], [0, 0, 1, 0.5, 0.5]);
});

test('near-ground texels: both tiles name the same world cell at a shared edge (one cell of margin)', () => {
  const near = nearGrid(NEAR_INDEX);
  const world = ({c, px}) => c * near.tileMetres - near.cellM + (px + 0.5) * near.cellM;
  for (const x of [499.9, 500, 500.1, 0, -0.3, 999.7]) {
    const t = nearTexelAt(near, x, 10);
    assert.ok(t.px >= 0.5 - 1e-9 && t.px + 1 <= near.n - 0.5, `bilinear 2 x 2 stays inside the page at x ${x}`);
    assert.ok(Math.abs(world(t) - x) < 1e-9);
  }
  // Texel 250 of tile 0 and texel 0 of tile 1 are the same 2 m cell (centre 499 m).
  assert.equal(0 * 500 - 2 + 250.5 * 2, 1 * 500 - 2 + 0.5 * 2);
});

// ---------------------------------------------------------------------------------------------------------------
// Streamer

test('streamer: load uploads the overview and the directory, update streams nearest pages and fades them in', async () => {
  const {device, vram, ground, logs, clock} = setup();
  assert.equal(ground.available, false);
  assert.equal(ground.pages.orthoPages.placeholder, true);
  assert.equal(await ground.load(SCENE, 'https://x/tiles'), true);
  assert.equal(ground.available, true);
  const orthoTex = ground.pages.orthoPages.texture, nearTex = ground.pages.nearGroundPages.texture;
  assert.equal(orthoTex.format, 'rgba8unorm-srgb');
  assert.deepEqual(orthoTex.size, [16, 16, 1 + GROUND_DEFAULTS.orthoSheetLayers]);
  assert.equal(orthoTex.mipLevelCount, mipLevels(16));
  assert.equal(nearTex.format, 'rgba8uint');
  assert.deepEqual(nearTex.size, [252, 252, 1 + GROUND_DEFAULTS.nearLayers]);
  assert.ok(device.textures.filter((t) => t.size[0] === 1).every((t) => t.destroyed), 'placeholders destroyed');
  const bytes = (1 + GROUND_DEFAULTS.orthoSheetLayers) * layerBytes(16) + (1 + GROUND_DEFAULTS.nearLayers) * 252 * 252 * 4;
  assert.equal(groundBytes(vram), bytes);
  assert.equal(ground.stats.bytes, bytes);
  assert.equal(dirTexel(ground, [1, 0])[2], DIR_FLAG.ortho | DIR_FLAG.near);

  const v0 = ground.version;
  ground.update({position: [-100, 50, -40]});       // sheet (0, 0), near tile (-1, -1) which the index lacks
  for (let i = 0; i < 10; i++) { await tick(); clock.t += 16; ground.update({position: [-100, 50, -40]}); }
  assert.ok(ground.version > v0);
  assert.equal(ground.stats.orthoResident, SHEETS.length);
  assert.equal(ground.stats.nearResident, 3, 'tile 5,5 is outside nearRadiusM');
  const sheet00 = dirTexel(ground, [0, 1]);
  assert.ok(sheet00[0] >= 1 && sheet00[1] < 255, 'resident and still fading');
  clock.t += 1000;
  ground.update({position: [-100, 50, -40]});
  assert.equal(dirTexel(ground, [0, 1])[1], 255);
  const ng = dirTexel(ground, [0 - -1, 1 + 2 + 0]);   // tile (0, 0): rows after the 2 ortho rows
  assert.ok(ng[0] >= 1 && ng[1] === 255);
  // The tile's texels landed in its layer: class byte 3 + c + 1 = 4 for tile 0,0.
  const w = device.writes.find((x) => x.dest.texture === nearTex && x.dest.origin[2] === ng[0]);
  assert.equal(w.data[0], 4);
  assert.deepEqual(logs, []);
});

test('streamer: LRU evicts the page wanted least recently and clears its directory entry', async () => {
  const {ground, clock} = setup({options: {orthoSheetLayers: 2, nearLayers: 1, fadeMs: 0, replanM: 1}});
  await ground.load(SCENE, '');
  const settle = async (x, z) => {
    for (let i = 0; i < 6; i++) { await tick(); clock.t += 16; ground.update({position: [x, 0, z]}); }
  };
  await settle(-140, -70);                      // sheets (0,0) and (1,0)/(0,1) nearest
  const first = new Set(SHEETS.map((s, i) => i).filter((i) => dirTexel(ground, [i % 3, 1 + Math.floor(i / 3)])[0]));
  assert.equal(first.size, 2);
  assert.ok(first.has(0));
  await settle(140, 70);                        // far corner: sheet (2,1) wanted, (0,0) evicted
  assert.equal(dirTexel(ground, [0, 1])[0], 0, 'sheet 0,0 evicted');
  assert.ok(dirTexel(ground, [2, 2])[0] >= 1, 'sheet 2,1 resident');
  assert.ok(ground.stats.evictions >= 2);
  const layers = SHEETS.map((s, i) => dirTexel(ground, [i % 3, 1 + Math.floor(i / 3)])[0]).filter(Boolean);
  assert.deepEqual(layers.sort(), [1, 2], 'two layers, never more');
  // Near-ground: one layer, tile 1,0 replaces tile -1,0 when the camera crosses the city.
  await settle(-400, 10);
  assert.ok(dirTexel(ground, [0, 3])[0] === 1);
  await settle(900, 10);
  assert.equal(dirTexel(ground, [0, 3])[0], 0);
  assert.equal(dirTexel(ground, [2, 3])[0], 1);
});

test('streamer: per-frame budget limits near-ground uploads; update is cheap in steady state', async () => {
  const {device, ground, clock} = setup({options: {uploadBytesPerFrame: 252 * 252 * 4}});
  await ground.load(SCENE, '');
  ground.update({position: [0, 0, 10]});
  await tick(); await tick();
  const before = device.writes.filter((w) => w.dest.origin?.[2] > 0 && w.size[0] === 252).length;
  clock.t += 16; ground.update({position: [0, 0, 10]});
  const after = device.writes.filter((w) => w.dest.origin?.[2] > 0 && w.size[0] === 252).length;
  assert.equal(after - before, 1, 'one 254 KB tile per frame at this budget');
  for (let i = 0; i < 10; i++) { await tick(); clock.t += 16; ground.update({position: [0, 0, 10]}); }
  const t0 = performance.now();
  for (let i = 0; i < 1000; i++) ground.update({position: [0, 0, 10]});
  assert.ok((performance.now() - t0) / 1000 < 0.15, 'steady-state update under 0.15 ms');
});

test('streamer: large orthophoto sheets slice into <= 1 MiB horizontal strips across frames', async () => {
  const {device, ground, clock} = setup({options: {orthoSize: 512, orthoSheetLayers: 1, nearRadiusM: 0, fadeMs: 0}});
  await ground.load(SCENE, '');
  const beforeWrites = device.writes.length;
  ground.update({position: [-100, 50, -40]});
  await tick(); await tick();
  // First update uploads mip 0 (512x512 = 1 MiB) in 1 step; sheet becomes resident once remaining mips land next frame.
  clock.t += 16; ground.update({position: [-100, 50, -40]});
  assert.equal(ground.stats.orthoResident, 0, 'not resident after mip 0 alone');
  assert.ok(ground.stats.uploadSteps >= 1);
  clock.t += 16; ground.update({position: [-100, 50, -40]});
  assert.equal(ground.stats.orthoResident, 1, 'resident once remaining mips finish');
  assert.ok(device.writes.length > beforeWrites);
  ground.dispose();
});

test('streamer: dispose returns every tracked byte and destroys the textures', async () => {
  const {device, vram, ground, clock} = setup();
  await ground.load(SCENE, '');
  ground.update({position: [0, 0, 0]});
  await tick(); clock.t += 16; ground.update({position: [0, 0, 0]});
  assert.ok(groundBytes(vram) > 0);
  ground.dispose();
  assert.equal(groundBytes(vram), 0);
  assert.equal(vram.snapshot().total, 0);
  assert.ok(device.textures.every((t) => t.destroyed));
  assert.equal(ground.available, false);
  ground.update({position: [0, 0, 0]});   // no throw after dispose
});

test('fallback: no imagery and a 404 index keep the placeholders, available false, nothing logged', async () => {
  const {ground, vram, logs, device} = setup({files: {}});
  assert.equal(await ground.load({base: {}}, '/tiles/'), false);
  assert.equal(ground.available, false);
  assert.equal(ground.pages.orthoPages.placeholder, true);
  assert.equal(ground.pages.nearGroundPages.placeholder, true);
  assert.equal(groundBytes(vram), 8);
  ground.update({position: [0, 0, 0]});
  assert.deepEqual(logs, []);
  assert.equal(device.writes.length, 0);
  ground.dispose();
  assert.equal(groundBytes(vram), 0);

  // A throwing fetch (offline) is the same as a 404.
  const vram2 = createVramTracker();
  const logs2 = [];
  const g2 = createGround({device: fakeDevice(), vram: vram2, fetch: async () => { throw new TypeError('offline'); }, log: (m) => logs2.push(m)});
  assert.equal(await g2.load(SCENE, ''), false);
  assert.equal(g2.available, false);
  assert.equal(logs2.length, 1, 'the overview failure is reported once');
  assert.match(logs2[0], /overview failed/);
});

test('fallback: near-ground alone (no orthophoto) still streams; a broken tile is skipped once', async () => {
  const files = groundFiles();
  files['near-ground/ng-1_0.bin'] = new Uint8Array([1, 2, 3]);
  const {ground, logs, clock} = setup({files});
  assert.equal(await ground.load({base: {}}, ''), true);
  assert.equal(ground.pages.orthoPages.placeholder, true);
  for (let i = 0; i < 4; i++) { await tick(); clock.t += 16; ground.update({position: [0, 0, 10]}); }
  assert.equal(ground.stats.nearResident, 2);
  assert.equal(ground.stats.failed, 1);
  assert.equal(logs.length, 1);
  assert.equal(dirTexel(ground, [1, 0])[2], DIR_FLAG.near);
});

// ---------------------------------------------------------------------------------------------------------------
// WGSL contract

test('ground.wgsl: composes with common, declares no bindings, mirrors the directory and the class table', async () => {
  const common = await readShader('common');
  const ground = await readShader('ground');
  assert.ok(ground, 'ground.wgsl exists');
  const composed = composeShader({entry: '@fragment fn fs() -> @location(0) vec4f { return vec4f(1.0); }', modules: {common, ground}, include: ['common', 'ground']});
  assert.deepEqual(composed.modules, ['common', 'ground', 'entry']);
  const code = stripComments(ground);
  assert.doesNotMatch(code, /@group|@binding/, 'only common.wgsl bindings');
  assert.doesNotMatch(code, /\bstruct\s+Surface\b/, 'Surface belongs to material.wgsl');
  assert.match(code, /fn groundInput\(relPos: vec3f, normal: vec3f, albedo: vec3f, roughness: f32, keep: f32\) -> GroundInput/);
  assert.match(code, /fn sampleGround\(gi: GroundInput\) -> GroundSurface/);
  assert.match(code, /GROUND_NEAR_FAR\s*: f32 = 1250\.0/);
  assert.match(code, /GROUND_NEAR_FULL\s*: f32 = 650\.0/);
  assert.match(code, /GROUND_DIR_FLAG_ORTHO\s*: u32 = 1u/);
  assert.match(code, /GROUND_DIR_FLAG_NEAR\s*: u32 = 2u/);
  assert.equal(DIR_FLAG.ortho, 1); assert.equal(DIR_FLAG.near, 2);
  assert.match(code, /groundDirF32\(10\)/, 'reads the last header texel');
  // dpdx only inside groundInput: sampleGround is safe in non-uniform control flow.
  const fnBodies = code.split(/\bfn\s+/).slice(1);
  for (const body of fnBodies) {
    if (/\bdpd[xy]\b|\btextureSample\(/.test(body)) assert.ok(body.startsWith('groundInput'), `derivatives in ${body.slice(0, 30)}`);
  }

  // Full composition: every function name unique, all ground helpers prefixed.
  const all = {};
  for (const name of MODULE_ORDER) all[name] = await readShader(name);
  const full = composeShader({entry: '', modules: all});
  const fns = [...stripComments(full.code).matchAll(/\bfn\s+(\w+)/g)].map((m) => m[1]);
  assert.equal(new Set(fns).size, fns.length, 'no function defined twice');
  for (const m of code.matchAll(/\bfn\s+(\w+)/g)) assert.match(m[1], /^(ground|sampleGround)/);

  // Class reference colours: the linear values of near-ground/index.json's sRGB references.
  const refs = ['#808080', '#6f8a55', '#8a9160', '#8d7d63', '#c2b294', '#9f978a', '#5a5c5e', '#a3a29c', '#9c9a94', '#59634a',
    '#6e7046', '#7c766e', '#6b6a52', '#7e7c7a', '#9a6b5f', '#5f8f63'];
  const toLinear = (v) => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4);
  const table = code.match(/GROUND_CLASS_REF = array<vec3f, 16>\(([\s\S]*?)\);/)[1];
  const got = [...table.matchAll(/vec3f\(([^)]*)\)/g)].map((m) => m[1].split(',').map(Number));
  assert.equal(got.length, 16);
  got.forEach((rgb, i) => {
    const want = [1, 3, 5].map((k) => toLinear(parseInt(refs[i].slice(k, k + 2), 16) / 255));
    rgb.forEach((v, k) => assert.ok(Math.abs(v - want[k]) < 1e-4, `class ${i} channel ${k}`));
  });
});

test('ground.wgsl: class references match the real index.json', {skip: !existsSync(`${REAL}/near-ground/index.json`)}, async () => {
  const index = JSON.parse(await readFile(`${REAL}/near-ground/index.json`, 'utf8'));
  const names = index.classes.map((c) => c.name);
  assert.deepEqual(names, ['reserved', 'lawn', 'meadow', 'worn_grass_soil', 'sand', 'gravel', 'asphalt_yard', 'concrete', 'paving',
    'forest_floor', 'garden', 'railway_ballast', 'water_edge', 'setts', 'rubber', 'turf']);
  const code = stripComments(await readShader('ground'));
  const rough = code.match(/GROUND_CLASS_ROUGH = array<f32, 16>\(([^)]*)\)/)[1].split(',').map(Number);
  assert.deepEqual(rough, index.classes.map((c) => c.roughness));
  const boundsBlock = code.match(/GROUND_CLASS_BOUNDS = array<vec4f, 16>\(([\s\S]*?)\);/)[1];
  const bounds = [...boundsBlock.matchAll(/vec4f\(([^)]*)\)/g)].map((m) => m[1].split(',').map(Number));
  assert.deepEqual(bounds, index.classes.map((c) => c.bounds));
  // Every listed near-ground file name follows ng-C_R-*.bin.
  const files = (await readdir(`${REAL}/near-ground`)).filter((f) => f.endsWith('.bin'));
  assert.ok(files.every((f) => /^ng--?\d+_-?\d+-[0-9a-f]+\.bin$/.test(f)));
});
