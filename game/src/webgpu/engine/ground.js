// Ground pages (ARCH1 3.3, 4.1, 5 item 6; pool "ground", cap 0.75 GB shared with render-assets).
//
// Streams two texture arrays around the camera, each with a fixed layer count and an LRU:
//
//   orthoPages (group 0 binding 11, rgba8unorm-srgb, 2048² per layer, full mip chain)
//     layer 0      the city overview (scene.json base.ground_imagery.overview), always resident after load()
//     layers 1..N  orthophoto sheets (base.ground_imagery.tiles, a regular 12 x 12 grid in Vilnius), each
//                  resampled to fill the whole layer, so uv = (world - sheet corner) / sheet size exactly.
//   nearGroundPages (group 0 binding 12, rgba8uint, n² per layer, n from the NGC1 header: 252 in Vilnius)
//     layer 0      the page directory (below): the shader's page table. No extra binding.
//     layers 1..M  near-ground tiles (near-ground/ng-C_R-*.bin), one texel per 2 m cell:
//                  r = class | status << 6 (the file's byte), g b a = 8 m log2 tint, bilinearly upsampled.
//
// Page directory, layer 0 of nearGroundPages (ground.wgsl reads it with textureLoad):
//   row 0 header texels (u32 little-endian from rgba bytes, floats bitcast):
//     t0 [ngColMin + 128, ngRowMin + 128, ngCols, ngRows]   t1 [orthoCols, orthoRows, flags, cellMetres]
//     t2 tileMetres  t3 orthoX0  t4 orthoZ0  t5 sheetWidth  t6 sheetDepth  t7..t10 overview rect x0 z0 x1 z1
//     flags: bit 0 overview resident (DIR_FLAG.ortho), bit 1 near-ground pages exist (DIR_FLAG.near)
//   rows 1 .. orthoRows: texel (col, 1 + row) = [ortho layer (0 = not resident), fade 0..255, 0, 0]
//   rows 1 + orthoRows ..: texel (C - ngColMin, 1 + orthoRows + R - ngRowMin) = [near layer, fade, 0, 0]
// Fades ramp 0 -> 255 over fadeMs after an upload, so new pages blend in instead of popping.
//
// API (engine.js and passes/opaque.js):
//   const ground = createGround({device});
//   await ground.load(sceneMeta, baseUrl);   // scene.json object + the URL of its directory; false = no imagery
//   ground.update(camera);                   // each frame, {position: [x, y, z]} world metres; <= 0.15 ms
//   ground.pages.orthoPages.view, ground.pages.nearGroundPages.view   // bind at group 0 bindings 11 and 12
//   ground.version                           // bumps whenever page content or views change
//   ground.dispose();                        // every tracked byte back to zero
// The views change only inside load(): rebuild group 0 when a view object differs from the bound one.
import {track, untrack} from './device.js';
import {TEXTURE_USAGE} from './targets.js';
import {TEXTURES} from './contract.js';

const PAGES = Object.freeze({orthoPages: TEXTURES.orthoPages.format, nearGroundPages: TEXTURES.nearGroundPages.format});
const PLACEHOLDER_BYTES = 4;

export const GROUND_DEFAULTS = Object.freeze({
  orthoSize: TEXTURES.orthoPages.size[0],   // 2048: one layer per sheet
  orthoSheetLayers: 11,                     // + overview = 12 layers x 22.4 MB with mips = 268 MB
  orthoRadiusM: 6000,                       // sheets closer than this (rect distance), nearest first
  nearLayers: 96,                           // 96 x 252² x 4 B = 24.4 MB
  nearRadiusM: 1400,                        // near-ground fades out at 1,250 m; keep a 150 m lead
  replanM: 25,                              // re-rank wanted pages after the camera moves this far
  fadeMs: 350,
  maxOrthoInflight: 1,
  maxNearInflight: 6,
  uploadBytesPerFrame: 256 << 10,           // near-ground bytes per frame; at most one ortho strip per frame
  tileMetres: 500,
});

export const DIR_FLAG = Object.freeze({ortho: 1, near: 2});
export const DIR_HEADER_TEXELS = 11;
const DIR_MIN = 64;

// ---------------------------------------------------------------------------------------------------------------
// NGC1 near-ground class maps (harness/near_ground.py, docs/NEAR-GROUND.md)

export const NGC1_HEADER_BYTES = 20;

/** Header `<4sBBHHBBff`: magic, version, cell_m, n, tint_n, tint_cell_m, reserved, x0, z0. Throws when not NGC1 v1. */
export function parseNgc1Header(buffer) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  if (bytes.byteLength < NGC1_HEADER_BYTES) throw new Error(`NGC1: ${bytes.byteLength} bytes, header needs ${NGC1_HEADER_BYTES}`);
  const dv = new DataView(bytes.buffer, bytes.byteOffset, NGC1_HEADER_BYTES);
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  const version = dv.getUint8(4);
  if (magic !== 'NGC1' || version !== 1) throw new Error(`NGC1: bad magic ${JSON.stringify(magic)} or version ${version}`);
  return {version, cellM: dv.getUint8(5), n: dv.getUint16(6, true), tintN: dv.getUint16(8, true), tintCellM: dv.getUint8(10),
    x0: dv.getFloat32(12, true), z0: dv.getFloat32(16, true)};
}

/** zlib (RFC 1950) inflate through the platform DecompressionStream ('deflate' is the zlib format). */
export async function inflateZlib(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

/** Decode a whole NGC1 file. Returns the header fields plus classes (n² bytes) and tint (tintN² x 3 bytes). */
export async function decodeNgc1(buffer, inflate = inflateZlib) {
  const bytes = buffer instanceof Uint8Array ? buffer : new Uint8Array(buffer);
  const header = parseNgc1Header(bytes);
  const {n, tintN} = header;
  const raw = await inflate(bytes.subarray(NGC1_HEADER_BYTES));
  const want = n * n + tintN * tintN * 3;
  if (raw.byteLength !== want) throw new Error(`NGC1: payload ${raw.byteLength} bytes, header says ${want}`);
  return {...header, classes: raw.subarray(0, n * n), tint: raw.subarray(n * n)};
}

/**
 * One rgba8uint texel per class cell: r = the class byte (class bits 0-3, status bits 6-7), g b a = the tint grid
 * bilinearly resampled to the cell centre (both grids share the north-west corner x0, z0; rows north to south).
 */
export function packNearTexels({n, tintN, cellM, tintCellM, classes, tint}, out = new Uint8Array(n * n * 4)) {
  const ratio = cellM / tintCellM;
  const at = (v) => Math.min(tintN - 1, Math.max(0, v));
  const top = Math.max(0, tintN - 2);
  for (let j = 0; j < n; j++) {
    const v = at((j + 0.5) * ratio - 0.5), j0 = Math.min(top, Math.floor(v)), fv = v - j0, j1 = Math.min(tintN - 1, j0 + 1);
    for (let i = 0; i < n; i++) {
      const u = at((i + 0.5) * ratio - 0.5), i0 = Math.min(top, Math.floor(u)), fu = u - i0, i1 = Math.min(tintN - 1, i0 + 1);
      const k = (j * n + i) * 4;
      out[k] = classes[j * n + i];
      const a = (j0 * tintN + i0) * 3, b = (j0 * tintN + i1) * 3, c = (j1 * tintN + i0) * 3, d = (j1 * tintN + i1) * 3;
      for (let ch = 0; ch < 3; ch++) {
        const top0 = tint[a + ch] + (tint[b + ch] - tint[a + ch]) * fu;
        const bot0 = tint[c + ch] + (tint[d + ch] - tint[c + ch]) * fu;
        out[k + 1 + ch] = Math.round(top0 + (bot0 - top0) * fv);
      }
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------------------------
// Grids

/**
 * Orthophoto sheet grid from scene.json base.ground_imagery. Null without imagery. sheets is [] when the tiles do
 * not form a regular grid (then only the overview draws).
 */
export function orthoGrid(imagery) {
  const overview = imagery?.overview;
  if (!overview?.file || !Array.isArray(overview.rect) || overview.rect.length !== 4) return null;
  const tiles = Array.isArray(imagery.tiles) ? imagery.tiles.filter((t) => t?.file && t.rect?.length === 4) : [];
  const empty = {overview, x0: 0, z0: 0, width: 1, depth: 1, cols: 0, rows: 0, sheets: []};
  if (!tiles.length) return empty;
  const x0 = Math.min(...tiles.map((t) => t.rect[0])), z0 = Math.min(...tiles.map((t) => t.rect[1]));
  const x1 = Math.max(...tiles.map((t) => t.rect[2])), z1 = Math.max(...tiles.map((t) => t.rect[3]));
  const width = tiles[0].rect[2] - tiles[0].rect[0], depth = tiles[0].rect[3] - tiles[0].rect[1];
  const cols = Math.round((x1 - x0) / width), rows = Math.round((z1 - z0) / depth);
  if (!(width > 0 && depth > 0) || cols * rows !== tiles.length || cols > 255 || rows > 255) return empty;
  const eps = 1e-3 * Math.max(width, depth);
  const sheets = [];
  const seen = new Set();
  for (const t of tiles) {
    const col = Math.round((t.rect[0] - x0) / width), row = Math.round((t.rect[1] - z0) / depth);
    const fits = [x0 + col * width, z0 + row * depth, x0 + (col + 1) * width, z0 + (row + 1) * depth]
      .every((v, i) => Math.abs(v - t.rect[i]) <= eps);
    if (!fits || seen.has(`${col},${row}`)) return empty;
    seen.add(`${col},${row}`);
    sheets.push({key: `${col},${row}`, file: t.file, col, row, rect: t.rect});
  }
  return {overview, x0, z0, width, depth, cols, rows, sheets};
}

/** Near-ground tile grid from near-ground/index.json ("C,R" keys, tile C covers x in [C t, (C + 1) t)). */
export function nearGrid(index, tileMetres = GROUND_DEFAULTS.tileMetres) {
  const entries = Object.entries(index?.tiles ?? {}).map(([key, e]) => {
    const [c, r] = key.split(',').map(Number);
    return {key, file: e?.file, bytes: e?.bytes, c, r};
  }).filter((t) => t.file && Number.isInteger(t.c) && Number.isInteger(t.r));
  const cellM = Number(index?.cell_m);
  if (!entries.length || !(cellM > 0)) return null;
  const cMin = Math.min(...entries.map((t) => t.c)), rMin = Math.min(...entries.map((t) => t.r));
  const cols = Math.max(...entries.map((t) => t.c)) - cMin + 1, rows = Math.max(...entries.map((t) => t.r)) - rMin + 1;
  if (cMin < -128 || rMin < -128 || cols > 255 || rows > 255) return null;
  const n = Math.round(tileMetres / cellM) + 2;   // one cell of margin each side
  return {cMin, rMin, cols, rows, cellM, tileMetres, n, tiles: new Map(entries.map((t) => [t.key, t]))};
}

/** Directory side: n of the near-ground pages, or the smallest square that holds the ortho entries. */
export function directorySize(ortho, near) {
  const need = Math.max(DIR_HEADER_TEXELS, ortho?.cols ?? 0, near?.cols ?? 0, 1 + (ortho?.rows ?? 0) + (near?.rows ?? 0));
  const side = near ? near.n : Math.max(DIR_MIN, need);
  if (need > side) throw new Error(`ground: page directory needs ${need} texels, pages are ${side}`);
  return side;
}

/** Fill directory row 0. dir is the whole layer (side² x 4 bytes). */
export function writeDirectoryHeader(dir, side, {ortho, near, flags}) {
  const dv = new DataView(dir.buffer, dir.byteOffset, side * 4);
  dir.set([near ? near.cMin + 128 : 0, near ? near.rMin + 128 : 0, near?.cols ?? 0, near?.rows ?? 0], 0);
  dir.set([ortho?.cols ?? 0, ortho?.rows ?? 0, flags, near?.cellM ?? 0], 4);
  const ov = ortho?.overview.rect ?? [0, 0, 0, 0];
  const floats = [near?.tileMetres ?? 0, ortho?.x0 ?? 0, ortho?.z0 ?? 0, ortho?.width ?? 1, ortho?.depth ?? 1, ...ov];
  floats.forEach((v, i) => dv.setFloat32((2 + i) * 4, v, true));
  return dir;
}

/** Directory texel (x, y) of an ortho sheet or a near-ground tile. */
export const orthoEntryTexel = (ortho, col, row) => [col, 1 + row];
export const nearEntryTexel = (ortho, near, c, r) => [c - near.cMin, 1 + (ortho?.rows ?? 0) + r - near.rMin];

// ---------------------------------------------------------------------------------------------------------------
// Shader mirrors (ground.wgsl). The tests check seams and page addressing on these.

/** Sheet cell and its texel position (0..size) of world (x, z). */
export function orthoSheetAt(ortho, x, z, size = GROUND_DEFAULTS.orthoSize) {
  const gx = (x - ortho.x0) / ortho.width, gz = (z - ortho.z0) / ortho.depth;
  const col = Math.floor(gx), row = Math.floor(gz);
  return {col, row, tx: (gx - col) * size, tz: (gz - row) * size};
}

/**
 * Bilinear sheet weights at world (x, z): up to four [col, row, weight, u, v] taps whose weights sum to 1.
 * Within `margin` texels of a sheet edge the tap of the neighbour joins, so the colour is continuous across
 * the boundary; each tap's uv is clamped to `margin` texels inside its own sheet (no wrap, no foreign texels).
 */
export function orthoTaps(ortho, x, z, margin = 0.5, size = GROUND_DEFAULTS.orthoSize) {
  const {col, row, tx, tz} = orthoSheetAt(ortho, x, z, size);
  const axis = (t) => (t < margin ? [-1, 0.5 + 0.5 * t / margin] : t > size - margin ? [1, 0.5 + 0.5 * (size - t) / margin] : [0, 1]);
  const [nx, wx] = axis(tx), [nz, wz] = axis(tz);
  const taps = [];
  const tap = (c, r, w) => {
    if (w <= 0) return;
    const lx = ((x - ortho.x0) / ortho.width - c) * size, lz = ((z - ortho.z0) / ortho.depth - r) * size;
    const clamp = (t) => Math.min(size - margin, Math.max(margin, t)) / size;
    taps.push([c, r, w, clamp(lx), clamp(lz)]);
  };
  tap(col, row, wx * wz);
  if (nx) tap(col + nx, row, (1 - wx) * wz);
  if (nz) tap(col, row + nz, wx * (1 - wz));
  if (nx && nz) tap(col + nx, row + nz, (1 - wx) * (1 - wz));
  return taps;
}

/** Near-ground page and continuous texel position (texel centres at i + 0.5) of world (x, z). */
export function nearTexelAt(near, x, z) {
  const c = Math.floor(x / near.tileMetres), r = Math.floor(z / near.tileMetres);
  const ox = c * near.tileMetres - near.cellM, oz = r * near.tileMetres - near.cellM;
  return {c, r, px: (x - ox) / near.cellM - 0.5, pz: (z - oz) / near.cellM - 0.5};
}

export const mipLevels = (size) => Math.floor(Math.log2(size)) + 1;
export function layerBytes(size, levels = mipLevels(size), texelBytes = 4) {
  let bytes = 0;
  for (let l = 0; l < levels; l++) bytes += Math.max(1, size >> l) ** 2 * texelBytes;
  return bytes;
}

// ---------------------------------------------------------------------------------------------------------------
// Image decoding (browser): WebP -> ImageBitmap off the main thread, one resample per mip level.

async function decodeSheetImage(buffer, size, levels) {
  const base = await createImageBitmap(new Blob([buffer], {type: 'image/webp'}), {colorSpaceConversion: 'none', premultiplyAlpha: 'none'});
  const out = [];
  let reusedBase = false;
  try {
    for (let l = 0; l < levels; l++) {
      const s = Math.max(1, size >> l);
      if (l === 0 && base.width === s && base.height === s) {
        out.push(base);
        reusedBase = true;
      } else {
        out.push(await createImageBitmap(base, {resizeWidth: s, resizeHeight: s, resizeQuality: 'medium'}));
      }
    }
  } catch (error) {
    for (const b of out) if (b !== base) b?.close?.();
    base.close?.();
    throw error;
  } finally {
    if (!reusedBase) base.close?.();
  }
  return out;
}

const closeLevels = (levels) => { for (const l of levels ?? []) l?.close?.(); };

// ---------------------------------------------------------------------------------------------------------------

export function createGround({device, vram = {track, untrack}, fetch: fetchFn = globalThis.fetch?.bind(globalThis),
  decodeImage = decodeSheetImage, inflate = inflateZlib, now = () => globalThis.performance?.now?.() ?? Date.now(),
  log = (...a) => console.warn(...a), options = {}} = {}) {
  const opts = {...GROUND_DEFAULTS, ...options};
  if (opts.nearLayers > 255 || opts.orthoSheetLayers > 255) throw new Error('ground: layer indices are 8-bit');
  const tracked = new Map();
  const trackBytes = (label, bytes) => { vram.track(label, bytes); tracked.set(label, (tracked.get(label) ?? 0) + bytes); };
  const untrackAll = () => { for (const [label, bytes] of tracked) if (bytes) vram.untrack(label, bytes); tracked.clear(); };

  const pages = {};
  for (const [name, format] of Object.entries(PAGES)) {
    const texture = device.createTexture({label: `vt:ground:${name}`, size: [1, 1, 1], format,
      usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
    trackBytes('ground/placeholder', PLACEHOLDER_BYTES);
    pages[name] = {texture, view: texture.createView({dimension: '2d-array'}), placeholder: true};
  }

  const state = {available: false, version: 0, disposed: false, flags: 0};
  const stats = {orthoResident: 0, nearResident: 0, fetched: 0, fetchedBytes: 0, failed: 0, uploads: 0, uploadSteps: 0, evictions: 0,
    lastUpdateMs: 0, bytes: 0};
  const useWorker = typeof Worker === 'function' && decodeImage === decodeSheetImage && inflate === inflateZlib;
  let decodeWorker = null, workerNextId = 1;
  const workerJobs = new Map();
  function getWorker() {
    if (!useWorker || state.disposed) return null;
    if (!decodeWorker) {
      try {
        decodeWorker = new Worker(new URL('./ground-decode-worker.js', import.meta.url), {type: 'module'});
        decodeWorker.onmessage = (e) => {
          const {id, ok, levels, texels, error} = e.data;
          const job = workerJobs.get(id);
          if (!job) { if (levels) closeLevels(levels); return; }
          workerJobs.delete(id);
          if (ok) job.resolve(levels ?? texels);
          else job.reject(new Error(error || 'ground decode worker failed'));
        };
        decodeWorker.onerror = (err) => {
          const msg = err?.message || 'ground decode worker error';
          for (const [, job] of workerJobs) job.reject(new Error(msg));
          workerJobs.clear();
          decodeWorker?.terminate?.();
          decodeWorker = null;
        };
      } catch {
        decodeWorker = null;
      }
    }
    return decodeWorker;
  }
  function decodeSheetOffThread(bytes, size, levels) {
    const w = getWorker();
    if (!w) return decodeImage(bytes, size, levels);
    const id = workerNextId++;
    const buf = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? bytes.buffer : bytes.slice().buffer;
    return new Promise((resolve, reject) => {
      workerJobs.set(id, {resolve, reject});
      w.postMessage({id, type: 'sheet', buffer: buf, size, levels}, [buf]);
    });
  }
  function decodeNearOffThread(bytes, n, ox, oz) {
    const w = getWorker();
    if (!w) return null;
    const id = workerNextId++;
    const buf = bytes.byteOffset === 0 && bytes.byteLength === bytes.buffer.byteLength
      ? bytes.buffer : bytes.slice().buffer;
    return new Promise((resolve, reject) => {
      workerJobs.set(id, {resolve, reject});
      w.postMessage({id, type: 'near', buffer: buf, n, ox, oz}, [buf]);
    });
  }

  let loading = null;
  let ortho = null, near = null, side = 0, dir = null;
  let dirty = null;          // [y0, y1) directory rows to upload
  let lastPlan = null, frameNo = 0, base = '';
  const streams = [];

  const markDirty = (y) => { dirty = dirty ? [Math.min(dirty[0], y), Math.max(dirty[1], y + 1)] : [y, y + 1]; };
  function setEntry([x, y], layer, fade) {
    const k = (y * side + x) * 4;
    if (dir[k] === layer && dir[k + 1] === fade) return;
    dir[k] = layer; dir[k + 1] = fade;
    markDirty(y);
  }

  function replace(name, desc, label, bytes) {
    const old = pages[name];
    const texture = device.createTexture(desc);
    trackBytes(label, bytes);
    if (old.placeholder) {
      old.texture.destroy?.();
      vram.untrack('ground/placeholder', PLACEHOLDER_BYTES);
      tracked.set('ground/placeholder', tracked.get('ground/placeholder') - PLACEHOLDER_BYTES);
    }
    pages[name] = {texture, view: texture.createView({dimension: '2d-array'}), placeholder: false};
  }

  async function fetchBytes(url, expected) {
    const res = await fetchFn(url);
    if (!res?.ok) throw new Error(`${url}: HTTP ${res?.status}`);
    const buffer = new Uint8Array(await res.arrayBuffer());
    if (expected && buffer.byteLength !== expected) throw new Error(`${url}: ${buffer.byteLength} bytes, index says ${expected}`);
    stats.fetched++; stats.fetchedBytes += buffer.byteLength;
    return buffer;
  }

  function uploadLevelStrip(texture, layer, level, mip, row, rows) {
    const s = Math.max(1, opts.orthoSize >> mip);
    if (level?.data) {
      const byteOff = row * s * 4;
      const view = level.data.subarray(byteOff, byteOff + rows * s * 4);
      device.queue.writeTexture({texture, mipLevel: mip, origin: [0, row, layer]}, view, {bytesPerRow: s * 4, rowsPerImage: rows}, [s, rows, 1]);
    } else {
      device.queue.copyExternalImageToTexture({source: level, origin: [0, row]}, {texture, mipLevel: mip, origin: [0, row, layer]}, [s, rows]);
    }
  }

  function uploadLevels(texture, layer, levels) {
    levels.forEach((level, mip) => {
      const s = Math.max(1, opts.orthoSize >> mip);
      uploadLevelStrip(texture, layer, level, mip, 0, s);
    });
    closeLevels(levels);
  }

  // One LRU page streamer. A page is wanted (ranked nearest first), loading, ready (payload decoded, waiting for an
  // upload slot) or resident in a layer. Layers of pages no longer wanted are reused least-recently-wanted first.
  function createStream({name, firstLayer, capacity, maxInflight, entryTexel, load, upload, uploadStep = null, release, bytesOf, perFrame}) {
    const s = {name, wanted: [], wantedSet: new Set(), resident: new Map(), loading: new Set(), ready: [], failed: new Set(),
      free: Array.from({length: capacity}, (_, i) => firstLayer + capacity - 1 - i), lastWanted: new Map(), fading: new Set(), active: null};
    s.plan = (ranked) => {
      s.wanted = ranked.slice(0, capacity);
      s.wantedSet = new Set(s.wanted.map((p) => p.key));
      for (const p of s.wanted) s.lastWanted.set(p.key, frameNo);
    };
    s.pump = () => {
      const inflightCap = globalThis.__vtLivePacing ? 1 : maxInflight;
      for (const p of s.wanted) {
        if (s.loading.size >= inflightCap) break;
        if (s.resident.has(p.key) || s.loading.has(p.key) || s.failed.has(p.key) || s.active?.page.key === p.key || s.ready.some((r) => r.page.key === p.key)) continue;
        s.loading.add(p.key);
        load(p).then((payload) => {
          s.loading.delete(p.key);
          if (state.disposed) { release(payload); return; }
          s.ready.push({page: p, payload});
        }, (error) => {
          s.loading.delete(p.key);
          if (state.disposed) return;
          s.failed.add(p.key);
          stats.failed++;
          if (s.failed.size <= 3) log(`ground: ${name} ${p.key} failed (${error.message})`);
        });
      }
    };
    const evictOne = () => {
      let victim = null, oldest = Infinity;
      for (const key of s.resident.keys()) {
        if (s.wantedSet.has(key)) continue;
        const t = s.lastWanted.get(key) ?? -1;
        if (t < oldest) { oldest = t; victim = key; }
      }
      if (victim === null) return null;
      const {layer, page} = s.resident.get(victim);
      s.resident.delete(victim);
      s.fading.delete(victim);
      setEntry(entryTexel(page), 0, 0);
      stats.evictions++;
      return layer;
    };
    s.upload = (t, budget) => {
      if (uploadStep) {
        if (!s.active && s.ready.length) {
          const {page, payload} = s.ready.shift();
          const layer = s.free.pop() ?? (s.wantedSet.has(page.key) ? evictOne() : null);
          if (layer == null) { release(payload); return 0; }
          s.active = {page, payload, layer, mip: 0, row: 0};
        }
        if (!s.active) return 0;
        const {bytes, done} = uploadStep(s.active);
        stats.uploadSteps++;
        if (done) {
          const {page, payload, layer} = s.active;
          release(payload);
          s.active = null;
          stats.uploads++;
          s.resident.set(page.key, {layer, page, start: t});
          s.fading.add(page.key);
          setEntry(entryTexel(page), layer, 0);
        }
        return bytes;
      }
      let used = 0, count = 0;
      while (s.ready.length && count < perFrame && (count === 0 || used + bytesOf(s.ready[0].payload) <= budget)) {
        const {page, payload} = s.ready.shift();
        const layer = s.free.pop() ?? (s.wantedSet.has(page.key) ? evictOne() : null);
        if (layer == null) { release(payload); continue; }
        upload(layer, payload);
        used += bytesOf(payload); count++;
        stats.uploads++;
        stats.uploadSteps++;
        s.resident.set(page.key, {layer, page, start: t});
        s.fading.add(page.key);
        setEntry(entryTexel(page), layer, 0);
      }
      return used;
    };
    s.fade = (t) => {
      for (const key of s.fading) {
        const r = s.resident.get(key);
        const f = opts.fadeMs > 0 ? Math.min(255, Math.round(((t - r.start) / opts.fadeMs) * 255)) : 255;
        setEntry(entryTexel(r.page), r.layer, f);
        if (f >= 255) s.fading.delete(key);
      }
    };
    s.dispose = () => {
      if (s.active) { release(s.active.payload); s.free.push(s.active.layer); s.active = null; }
      for (const r of s.ready) release(r.payload); s.ready.length = 0;
    };
    return s;
  }

  async function loadScene(sceneMeta, baseUrl) {
    base = String(baseUrl ?? '');
    if (base && !base.endsWith('/')) base += '/';
    ortho = orthoGrid(sceneMeta?.base?.ground_imagery);
    const tileMetres = Number(sceneMeta?.tile_size_m) > 0 ? Number(sceneMeta.tile_size_m) : opts.tileMetres;
    let index = null;
    try {
      const res = await fetchFn(`${base}near-ground/index.json`);
      if (res?.ok) index = await res.json();
    } catch { index = null; }
    near = index ? nearGrid(index, tileMetres) : null;
    if (state.disposed || (!ortho && !near)) return false;

    // Overview first: without it the ortho array is not worth its memory.
    let overviewLevels = null;
    const orthoLevels = mipLevels(opts.orthoSize);
    if (ortho) {
      try {
        overviewLevels = await decodeImage(await fetchBytes(`${base}${ortho.overview.file}`), opts.orthoSize, orthoLevels);
      } catch (error) {
        log(`ground: orthophoto overview failed, no orthophoto (${error.message})`);
        ortho = null;
      }
    }
    if (state.disposed) { closeLevels(overviewLevels); return false; }
    if (!ortho && !near) return false;

    side = directorySize(ortho, near);
    dir = new Uint8Array(side * side * 4);
    if (ortho) {
      const layers = 1 + (ortho.sheets.length ? opts.orthoSheetLayers : 0);
      replace('orthoPages', {label: 'vt:ground:orthoPages', size: [opts.orthoSize, opts.orthoSize, layers], mipLevelCount: orthoLevels,
        format: PAGES.orthoPages, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST | TEXTURE_USAGE.RENDER_ATTACHMENT},
      'ground/ortho', layers * layerBytes(opts.orthoSize, orthoLevels));
      uploadLevels(pages.orthoPages.texture, 0, overviewLevels);
      state.flags |= DIR_FLAG.ortho;
    }
    const nearLayers = 1 + (near ? opts.nearLayers : 0);
    replace('nearGroundPages', {label: 'vt:ground:nearGroundPages', size: [side, side, nearLayers], format: PAGES.nearGroundPages,
      usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST}, 'ground/near-ground', nearLayers * side * side * 4);
    if (near) state.flags |= DIR_FLAG.near;
    writeDirectoryHeader(dir, side, {ortho, near, flags: state.flags});
    markDirty(0);
    stats.bytes = [...tracked.entries()].filter(([l]) => l !== 'ground/placeholder').reduce((a, [, b]) => a + b, 0);

    if (ortho?.sheets.length) {
      const sheetBytes = layerBytes(opts.orthoSize, orthoLevels);
      // Slice large (2048px) ortho sheets into <= 32 KiB horizontal strips per frame so DawnWire never stalls.
      const orthoStep = opts.orthoSize >= 512 ? (job) => {
        const levels = job.payload;
        const stripCap = opts.orthoSize > 512 ? (32 << 10) : (1 << 20);
        let bytes = 0;
        while (job.mip < levels.length) {
          const s = Math.max(1, opts.orthoSize >> job.mip);
          const mipBytes = s * s * 4;
          if (mipBytes > stripCap) {
            const maxRows = Math.max(4, Math.floor(stripCap / (s * 4)));
            const rows = Math.min(s - job.row, maxRows);
            uploadLevelStrip(pages.orthoPages.texture, job.layer, levels[job.mip], job.mip, job.row, rows);
            bytes += rows * s * 4;
            job.row += rows;
            if (job.row >= s) { job.mip++; job.row = 0; }
            break;
          }
          uploadLevelStrip(pages.orthoPages.texture, job.layer, levels[job.mip], job.mip, 0, s);
          bytes += mipBytes;
          job.mip++;
          job.row = 0;
          if (bytes >= stripCap) break;
        }
        return {bytes, done: job.mip >= levels.length};
      } : null;
      streams.push(Object.assign(createStream({name: 'orthophoto', firstLayer: 1, capacity: opts.orthoSheetLayers,
        maxInflight: opts.maxOrthoInflight, perFrame: 1, entryTexel: (p) => orthoEntryTexel(ortho, p.col, p.row),
        load: async (p) => decodeSheetOffThread(await fetchBytes(`${base}${p.file}`), opts.orthoSize, orthoLevels),
        upload: (layer, levels) => uploadLevels(pages.orthoPages.texture, layer, levels),
        uploadStep: orthoStep,
        release: closeLevels, bytesOf: () => sheetBytes}), {kind: 'ortho'}));
    }
    if (near) {
      const tileBytes = side * side * 4;
      const nearStep = opts.sliceNear && side > 64 ? (job) => {
        const rowBytes = side * 4;
        const maxRows = Math.max(16, Math.floor((32 << 10) / rowBytes));
        const rows = Math.min(side - job.row, maxRows);
        const startByte = job.row * rowBytes;
        const sliceBytes = rows * rowBytes;
        const texels = job.payload;
        device.queue.writeTexture(
          {texture: pages.nearGroundPages.texture, origin: [0, job.row, job.layer]},
          job.row === 0 && rows === side ? texels : texels.subarray(startByte, startByte + sliceBytes),
          {bytesPerRow: rowBytes, rowsPerImage: rows},
          [side, rows, 1],
        );
        job.row += rows;
        return {done: job.row >= side, bytes: sliceBytes};
      } : null;
      streams.push(Object.assign(createStream({name: 'near-ground', firstLayer: 1, capacity: opts.nearLayers,
        maxInflight: opts.maxNearInflight, perFrame: nearStep ? 1 : Infinity, entryTexel: (p) => nearEntryTexel(ortho, near, p.c, p.r),
        load: async (p) => {
          const rawBytes = await fetchBytes(`${base}near-ground/${p.file}`, p.bytes);
          const ox = p.c * near.tileMetres - near.cellM, oz = p.r * near.tileMetres - near.cellM;
          const workerPromise = decodeNearOffThread(rawBytes, near.n, ox, oz);
          if (workerPromise) return workerPromise;
          const decoded = await decodeNgc1(rawBytes, inflate);
          if (decoded.n !== near.n || decoded.cellM !== near.cellM || Math.abs(decoded.x0 - ox) > 0.01 || Math.abs(decoded.z0 - oz) > 0.01) {
            throw new Error(`header n ${decoded.n} cell ${decoded.cellM} at (${decoded.x0}, ${decoded.z0}), expected ${near.n} ${near.cellM} at (${ox}, ${oz})`);
          }
          return packNearTexels(decoded);
        },
        upload: (layer, texels) => device.queue.writeTexture({texture: pages.nearGroundPages.texture, origin: [0, 0, layer]}, texels,
          {bytesPerRow: side * 4, rowsPerImage: side}, [side, side, 1]),
        uploadStep: nearStep,
        release: () => {}, bytesOf: () => tileBytes}), {kind: 'near'}));
    }
    state.available = true;
    state.version++;
    flush();
    return true;
  }

  function plan(x, z) {
    for (const s of streams) {
      if (s.kind === 'ortho') {
        const ranked = [];
        for (const sh of ortho.sheets) {
          const [x0, z0, x1, z1] = sh.rect;
          const d = Math.hypot(Math.max(x0 - x, 0, x - x1), Math.max(z0 - z, 0, z - z1));
          if (d <= opts.orthoRadiusM) ranked.push({...sh, d});
        }
        s.plan(ranked.sort((a, b) => a.d - b.d));
      } else {
        const t = near.tileMetres, R = opts.nearRadiusM;
        const ranked = [];
        for (let c = Math.floor((x - R) / t); c <= Math.floor((x + R) / t); c++) {
          for (let r = Math.floor((z - R) / t); r <= Math.floor((z + R) / t); r++) {
            const tile = near.tiles.get(`${c},${r}`);
            if (!tile) continue;
            const d = Math.hypot(Math.max(c * t - x, 0, x - (c + 1) * t), Math.max(r * t - z, 0, z - (r + 1) * t));
            if (d <= R) ranked.push({...tile, d});
          }
        }
        s.plan(ranked.sort((a, b) => a.d - b.d));
      }
    }
  }

  function flush() {
    if (!dirty) return;
    const [y0, y1] = dirty;
    device.queue.writeTexture({texture: pages.nearGroundPages.texture, origin: [0, y0, 0]}, dir.subarray(y0 * side * 4, y1 * side * 4),
      {bytesPerRow: side * 4, rowsPerImage: y1 - y0}, [side, y1 - y0, 1]);
    dirty = null;
    state.version++;
  }

  return {
    get available() { return state.available; },
    get version() { return state.version; },
    pages,
    stats,
    /** CPU copy of the page directory (layer 0 of nearGroundPages); null before load(). */
    get directory() { return dir; },
    get grids() { return {ortho, near, side}; },
    /** Read scene.json ground imagery and near-ground/index.json. Resolves false (placeholders stay) without either. */
    load(sceneMeta, baseUrl) {
      loading ??= loadScene(sceneMeta, baseUrl).catch((error) => {
        log(`ground: load failed, no ground pages (${error.message})`);
        return false;
      });
      return loading;
    },
    /** Rank, fetch, upload and fade pages toward the camera within the per-frame budget. Never blocks. */
    update(frame, {skipUploads = false} = {}) {
      if (!state.available || state.disposed) return;
      const t0 = now();
      const pos = frame?.position ?? frame?.camera?.position;
      if (!pos) return;
      frameNo++;
      const [x, , z] = pos;
      if (!lastPlan || Math.hypot(x - lastPlan[0], z - lastPlan[1]) >= opts.replanM) {
        plan(x, z);
        lastPlan = [x, z];
      }
      let budget = skipUploads ? 0 : opts.uploadBytesPerFrame;
      let uploadedOrtho = false;
      for (const s of streams) {
        s.pump();
        if (!skipUploads) {
          if (s.kind === 'ortho') {
            if (s.upload(t0, Infinity) >= (opts.sliceNear ? 1 : (64 << 10))) uploadedOrtho = true;
          } else if (!uploadedOrtho) {
            budget -= s.upload(t0, budget);
          }
        }
        s.fade(t0);
      }
      for (const s of streams) stats[s.kind === 'ortho' ? 'orthoResident' : 'nearResident'] = s.resident.size;
      flush();
      stats.lastUpdateMs = now() - t0;
    },
    pendingUploads() {
      if (!state.available || state.disposed) return 0;
      let n = 0;
      for (const s of streams) n += (s.active ? 1 : 0) + s.ready.length + s.loading.size;
      return n;
    },
    hasPending() {
      if (!state.available || state.disposed) return false;
      for (const s of streams) {
        if (s.active || s.ready.length > 0 || s.loading.size > 0) return true;
      }
      return false;
    },
    dispose() {
      state.disposed = true;
      state.available = false;
      if (decodeWorker) {
        for (const [, job] of workerJobs) job.reject(new Error('disposed'));
        workerJobs.clear();
        decodeWorker.terminate?.();
        decodeWorker = null;
      }
      for (const s of streams) s.dispose();
      for (const p of Object.values(pages)) p.texture.destroy?.();
      untrackAll();
      stats.bytes = 0;
    },
  };
}
