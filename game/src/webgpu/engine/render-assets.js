// Enhanced render-assets (ARCH1 3.8, 3.9, 5 item 7; pool "ground"). Optional, content-addressed assets built by
// `./city render-assets` (harness/render_assets.py): sky-visibility pages, Pastatai_3D roof leaves, tree crown chunks
// and the species tree archetypes. Nothing here is required: a missing index or item leaves the classic content.
//
//   const assets = createRenderAssets({device});
//   await assets.load();          // reads <baseUrl>index.json and the kind manifests; false when there is no pack
//   assets.update(camera);        // each frame: camera-centred streaming, budgeted GPU uploads, never blocks
//   assets.dispose();
//
// Every fetched file is checked against the SHA-256 in index.json (or its kind manifest) before use. A file that
// fails is logged once and skipped, so its classic content stays.
//
// Members other passes read (all coordinates in the massing frame, metres, x east, z south):
//   skyVisibility.texture/view  1x1 white placeholder (group 2 binding 7, "open sky"), never replaced
//   skyVisibility.pages         null, or {view, leaves: [{column, row, layer}], version} for passes/ao.js: view is a
//                               2d-array of 257x257 rgba8unorm pages, leaf (c, r) covers [500c, 500(c+1)) in x and z.
//                               Leaves with byte-identical pages share a layer.
//   hiddenFeatures              bitset by featureKey for group 1 binding 5: buffer, words, featureId(), has().
//                               A bit is set while an enhanced roof for that building is resident on the GPU.
//   roofs                       null, or {manifest, version, getResidentLeaves()}: VT36 vertex and uint32 index
//                               buffers per leaf, origin (float64), per-building ranges, slots and wall finishes.
//   crowns                      null, or {manifest, version, getResidentChunks()}: one STORAGE buffer of 16-byte
//                               CrownRecords per 2,000 m chunk, plus the 125 m cull-cell offsets.
//   trees                       null, or {manifest, url(path), fetch(path)} for the baked species archetypes.
import {track, untrack} from './device.js';
import {TEXTURE_USAGE} from './targets.js';
import {TEXTURES} from './contract.js';

export const RENDER_ASSETS_URL = '/generated/render-assets/';
const PLACEHOLDER_BYTES = 4;
const BUFFER = Object.freeze({COPY_DST: 0x8, INDEX: 0x10, VERTEX: 0x20, STORAGE: 0x80});
const MiB = 1024 * 1024;

// Streaming defaults. Radii are from the camera to a leaf's centre (roofs, skyvis) or a chunk's nearest edge (crowns).
export const STREAM = Object.freeze({
  concurrency: 4,             // fetches in flight, all kinds together (header probes included)
  probeConcurrency: 2,        // of those, roof header probes
  uploadBytesPerFrame: 32 * 1024,
  moveStepM: 32,              // the wanted sets are recomputed when the camera crosses a step, or a load finishes
  skyvisLayers: 96,           // 2d-array layers: 96 x 264,196 B = 24.2 MiB
  skyvisRadiusM: 2500,
  roofRadiusM: 1800,
  roofBytes: 96 * MiB,        // GPU bytes of resident roof leaves
  crownRadiusM: 2500,
  crownBytes: 96 * MiB,
});

// ---------------------------------------------------------------------------------------------------------------
// Binary formats (harness/sky_visibility.py, harness/roofs_3d.py, harness/tree_crowns.py)

export const SKYVIS_TEXELS = 257;
export const SKYVIS_LEAF_M = 500;
export const SKYVIS_PAGE_BYTES = SKYVIS_TEXELS * SKYVIS_TEXELS * 4;   // 264,196: raw RGBA8 rows, no header

/** One sky-visibility page: RGBA8, row-major, row 0 at the leaf's north edge. Throws on a wrong length. */
export function parseSkyvisPage(buffer) {
  const bytes = new Uint8Array(buffer);
  if (bytes.byteLength !== SKYVIS_PAGE_BYTES) throw new Error(`skyvis page is ${bytes.byteLength} B, want ${SKYVIS_PAGE_BYTES}`);
  return bytes;
}

export const ROOF_HEADER_BYTES = 56;     // <4sHHIIIIIdddI
export const ROOF_BUILDING_BYTES = 24;   // <IIIHHBBHHH
export const VT36_STRIDE = 36;
const NO_SLOT = 0xffff;

/**
 * Roof leaf file: header, building table, VT36 vertices relative to `origin`, uint32 indices.
 * Returns {header, buildings, vertices (Uint8Array view), indices (Uint32Array copy-free when aligned), radius}.
 */
export function parseRoofLeaf(buffer) {
  const dv = new DataView(buffer);
  if (buffer.byteLength < ROOF_HEADER_BYTES || String.fromCharCode(...new Uint8Array(buffer, 0, 4)) !== 'VRFS') {
    throw new Error('roof leaf: bad magic');
  }
  const version = dv.getUint16(4, true), stride = dv.getUint16(6, true);
  if (version !== 1 || stride !== VT36_STRIDE) throw new Error(`roof leaf: version ${version} stride ${stride} unsupported`);
  const vertexCount = dv.getUint32(8, true), indexCount = dv.getUint32(12, true), count = dv.getUint32(16, true);
  const header = {version, stride, vertexCount, indexCount, buildings: count, leaf: dv.getUint32(20, true),
    origin: [dv.getFloat64(28, true), dv.getFloat64(36, true), dv.getFloat64(44, true)]};
  const vAt = ROOF_HEADER_BYTES + count * ROOF_BUILDING_BYTES;
  const iAt = vAt + vertexCount * VT36_STRIDE;
  if (buffer.byteLength !== iAt + indexCount * 4) throw new Error('roof leaf: length does not match its counts');
  const buildings = new Array(count);
  for (let i = 0, at = ROOF_HEADER_BYTES; i < count; i++, at += ROOF_BUILDING_BYTES) {
    const wallSlot = dv.getUint16(at + 12, true);
    buildings[i] = {featureKey: dv.getUint32(at, true), firstIndex: dv.getUint32(at + 4, true),
      indexCount: dv.getUint32(at + 8, true), wallSlot: wallSlot === NO_SLOT ? null : wallSlot,
      roofSlot: dv.getUint16(at + 14, true), roofClass: dv.getUint8(at + 16), flags: dv.getUint8(at + 17),
      riseM: dv.getUint16(at + 18, true) / 10, overlap: dv.getUint16(at + 20, true) / 1000};
  }
  let r2 = 0;   // bounding radius around the origin, from the float32 positions
  for (let i = 0, at = vAt; i < vertexCount; i++, at += VT36_STRIDE) {
    const x = dv.getFloat32(at, true), y = dv.getFloat32(at + 4, true), z = dv.getFloat32(at + 8, true);
    r2 = Math.max(r2, x * x + y * y + z * z);
  }
  return {header, buildings, vertices: new Uint8Array(buffer, vAt, vertexCount * VT36_STRIDE),
    indices: new Uint32Array(buffer, iAt, indexCount), radius: Math.sqrt(r2)};
}

export const CROWN_HEADER_BYTES = 16;   // <4sHHhhI
export const CROWN_RECORD_BYTES = 16;   // <HHHBBBBHHH
const CROWN_BIAS = 32768;

/**
 * Crown chunk: header {version, recordBytes, column, row, count}, the records as a Uint8Array view, and `cells`:
 * prefix offsets (cells^2 + 1 entries) of the records per cull cell, row-major (z then x), as the producer sorts them.
 */
export function parseCrownChunk(buffer, {chunkSizeM = 2000, cullCellM = 125} = {}) {
  const dv = new DataView(buffer);
  if (buffer.byteLength < CROWN_HEADER_BYTES || String.fromCharCode(...new Uint8Array(buffer, 0, 4)) !== 'VCRN') {
    throw new Error('crown chunk: bad magic');
  }
  const header = {version: dv.getUint16(4, true), recordBytes: dv.getUint16(6, true), column: dv.getInt16(8, true),
    row: dv.getInt16(10, true), count: dv.getUint32(12, true)};
  if (header.version !== 1 || header.recordBytes !== CROWN_RECORD_BYTES) throw new Error('crown chunk: unsupported version');
  if (buffer.byteLength !== CROWN_HEADER_BYTES + header.count * CROWN_RECORD_BYTES) throw new Error('crown chunk: length does not match count');
  const side = Math.round(chunkSizeM / cullCellM);
  const counts = new Uint32Array(side * side + 1);
  const half = chunkSizeM / 2;
  const cellOf = (v) => Math.min(side - 1, Math.max(0, Math.floor(((v - CROWN_BIAS) / 10 + half) / cullCellM)));
  for (let i = 0, at = CROWN_HEADER_BYTES; i < header.count; i++, at += CROWN_RECORD_BYTES) {
    counts[cellOf(dv.getUint16(at + 2, true)) * side + cellOf(dv.getUint16(at, true)) + 1]++;
  }
  for (let i = 1; i < counts.length; i++) counts[i] += counts[i - 1];
  return {header, records: new Uint8Array(buffer, CROWN_HEADER_BYTES, header.count * CROWN_RECORD_BYTES), cells: counts, cellsPerSide: side};
}

/** Decode record i of a crown chunk into metres in the massing frame (mirrors tree_crowns.unpack_record). */
export function crownRecord(records, i, {column, row}, {chunkSizeM = 2000, heightStepM = 0.25, radiusStepM = 0.1} = {}) {
  const dv = new DataView(records.buffer, records.byteOffset + i * CROWN_RECORD_BYTES, CROWN_RECORD_BYTES);
  const cx = (column + 0.5) * chunkSizeM, cz = (row + 0.5) * chunkSizeM;
  return {x: cx + (dv.getUint16(0, true) - CROWN_BIAS) / 10, z: cz + (dv.getUint16(2, true) - CROWN_BIAS) / 10,
    groundM: dv.getUint16(4, true) / 10, heightM: dv.getUint8(6) * heightStepM, radiusM: dv.getUint8(7) * radiusStepM,
    archetype: dv.getUint8(8), condition: dv.getUint8(9), seed: dv.getUint16(10, true), flags: dv.getUint16(12, true)};
}

// ---------------------------------------------------------------------------------------------------------------
// Hidden-feature bitset (group 1 binding 5). featureKey is a CRC-32, so the bitset is indexed by its low 25 bits.
// shortcut: two buildings whose keys share the low 25 bits share a bit; with ~15k resident roofs a classic roof is
// wrongly hidden with probability ~0.05%. Upgrade to an exact open-addressed key table if that shows on screen.

export const HIDDEN_FEATURE_BITS = 1 << 25;
export const HIDDEN_FEATURE_MASK = HIDDEN_FEATURE_BITS - 1;
export const HIDDEN_FEATURE_WORDS = HIDDEN_FEATURE_BITS >>> 5;   // 1 Mi words, 4 MiB
/** featureKey -> bit index: bit (featureId & 31) of word (featureId >>> 5). */
export const featureId = (featureKey) => (featureKey & HIDDEN_FEATURE_MASK) >>> 0;
/** WGSL for shaders that bind hiddenFeatureBits (common.wgsl, group 1 binding 5). */
export const HIDDEN_FEATURE_WGSL = `fn featureHidden(featureKey : u32) -> bool {
  let id = featureKey & ${HIDDEN_FEATURE_MASK}u;
  return (hiddenFeatureBits[id >> 5u] & (1u << (id & 31u))) != 0u;
}`;

/** Words per dirty block: a change uploads 256 B, not the span between the lowest and highest changed word. */
export const HIDDEN_DIRTY_BLOCK_WORDS = 64;

/** CPU side of the bitset: reference-counted per bit, with the dirty blocks to upload. */
export function createHiddenFeatureSet(words = HIDDEN_FEATURE_WORDS) {
  const bits = new Uint32Array(words);
  const refs = new Map();   // featureId -> holders; a bit clears only when its last holder leaves
  const mask = words * 32 - 1;
  const dirty = new Set();   // block indices
  let version = 0;
  const idOf = (key) => (key & mask) >>> 0;
  const touch = (w) => { dirty.add(Math.floor(w / HIDDEN_DIRTY_BLOCK_WORDS)); version++; };
  return {
    bits,
    get version() { return version; },
    get count() { return refs.size; },
    featureId: idOf,
    has(key) { const id = idOf(key); return (bits[id >>> 5] & (1 << (id & 31))) !== 0; },
    add(key) {
      const id = idOf(key), n = refs.get(id) ?? 0;
      refs.set(id, n + 1);
      if (n === 0) { bits[id >>> 5] |= 1 << (id & 31); touch(id >>> 5); }
    },
    remove(key) {
      const id = idOf(key), n = refs.get(id) ?? 0;
      if (n > 1) { refs.set(id, n - 1); return; }
      if (n === 0) return;
      refs.delete(id);
      bits[id >>> 5] &= ~(1 << (id & 31));
      touch(id >>> 5);
    },
    /** Dirty word ranges [[first, end), ...] since the last call, adjacent blocks merged, or null. */
    takeDirty() {
      if (!dirty.size) return null;
      const ranges = [];
      for (const b of [...dirty].sort((x, y) => x - y)) {
        const first = b * HIDDEN_DIRTY_BLOCK_WORDS, end = Math.min(words, first + HIDDEN_DIRTY_BLOCK_WORDS);
        const last = ranges[ranges.length - 1];
        if (last && last[1] === first) last[1] = end;
        else ranges.push([first, end]);
      }
      dirty.clear();
      return ranges;
    },
  };
}

// ---------------------------------------------------------------------------------------------------------------
// SHA-256. crypto.subtle is missing outside secure contexts (plain http on the LAN), so a small JS version backs it.

const K256 = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01,
  0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc,
  0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
  0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08,
  0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]);

/** Plain-JS SHA-256 of bytes, as lowercase hex. */
export function sha256HexSync(input) {
  const bytes = input instanceof Uint8Array ? input : new Uint8Array(input);
  const n = bytes.length, total = Math.ceil((n + 9) / 64) * 64;
  const msg = new Uint8Array(total);
  msg.set(bytes);
  msg[n] = 0x80;
  const dv = new DataView(msg.buffer);
  dv.setUint32(total - 8, Math.floor(n / 0x20000000), false);
  dv.setUint32(total - 4, (n << 3) >>> 0, false);
  const h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  const w = new Uint32Array(64);
  const rotr = (x, r) => (x >>> r) | (x << (32 - r));
  for (let at = 0; at < total; at += 64) {
    for (let i = 0; i < 16; i++) w[i] = dv.getUint32(at + i * 4, false);
    for (let i = 16; i < 64; i++) {
      const a = w[i - 15], b = w[i - 2];
      w[i] = w[i - 16] + (rotr(a, 7) ^ rotr(a, 18) ^ (a >>> 3)) + w[i - 7] + (rotr(b, 17) ^ rotr(b, 19) ^ (b >>> 10));
    }
    let [a, b, c, d, e, f, g, k] = h;
    for (let i = 0; i < 64; i++) {
      const t1 = (k + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K256[i] + w[i]) >>> 0;
      const t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) >>> 0;
      k = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += k;
  }
  return Array.from(h, (x) => x.toString(16).padStart(8, '0')).join('');
}

/** SHA-256 hex through crypto.subtle when present, else the JS fallback. */
export async function sha256Hex(buffer) {
  const subtle = globalThis.crypto?.subtle;
  if (!subtle) return sha256HexSync(buffer);
  const hash = new Uint8Array(await subtle.digest('SHA-256', buffer));
  return Array.from(hash, (x) => x.toString(16).padStart(2, '0')).join('');
}

// ---------------------------------------------------------------------------------------------------------------
// Loader

const isAbort = (error) => error?.name === 'AbortError';
const leafKey = (column, row) => `${column},${row}`;

/**
 * Pick what should be resident: candidates within `radius` of (x, z), nearest first, until `fits` says no.
 * Returns the candidate keys in priority order. Pure, for tests.
 */
export function chooseWanted(candidates, x, z, radius, fits = () => true) {
  const near = [];
  for (const c of candidates) {
    const d = c.distance(x, z);
    if (d <= radius) near.push([d, c]);
  }
  near.sort((a, b) => a[0] - b[0] || (a[1].key < b[1].key ? -1 : 1));
  const out = [];
  for (const [, c] of near) { if (!fits(c)) break; out.push(c.key); }
  return out;
}

export function createRenderAssets({device, vram = {track, untrack}, baseUrl = RENDER_ASSETS_URL,
  fetch: fetchFn = globalThis.fetch?.bind(globalThis), digest = sha256Hex, log = (...a) => console.warn(...a),
  now = () => globalThis.performance?.now?.() ?? Date.now(), stream = {}} = {}) {
  const opts = {...STREAM, ...stream};
  const base = String(baseUrl).endsWith('/') ? String(baseUrl) : `${baseUrl}/`;
  const tracked = new Map();   // label -> bytes, so dispose() returns every pool to zero
  const trackBytes = (label, bytes) => { vram.track(label, bytes); tracked.set(label, (tracked.get(label) ?? 0) + bytes); };
  const untrackBytes = (label, bytes) => { vram.untrack(label, bytes); tracked.set(label, tracked.get(label) - bytes); };

  const texture = device.createTexture({label: 'vt:render-assets:sky-visibility', size: [1, 1],
    format: TEXTURES.skyVisibilityAtlas.format, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
  trackBytes('ground/placeholder', PLACEHOLDER_BYTES);
  device.queue?.writeTexture?.({texture}, new Uint8Array([255, 255, 255, 255]), {bytesPerRow: 4}, [1, 1]);

  const hidden = createHiddenFeatureSet();
  const hiddenBuffer = device.createBuffer({label: 'vt:render-assets:hidden-features', size: hidden.bits.byteLength,
    usage: BUFFER.STORAGE | BUFFER.COPY_DST});
  trackBytes('ground/hidden-features', hidden.bits.byteLength);

  const index = new Map();       // top-level key -> {key, kind, bytes, sha256}
  const failed = new Set();      // keys rejected once: never retried, logged once
  const inflight = new Map();    // job id -> AbortController
  const uploads = [];            // finished, verified loads waiting for GPU upload: {layer, key, bytes, apply}
  const stats = {fetched: 0, fetchedBytes: 0, rejected: 0, uploadedBytes: 0, lastUpdateMs: 0, lastUploadMs: 0};
  const dirty = new Set();       // layers whose wanted set must be recomputed
  let disposed = false, lastStep = null, lastPos = null, slotsFreed = false;

  const url = (key) => new URL(key, new URL(base, globalThis.location?.href ?? 'http://localhost/')).href;
  const reject = (key, why) => {
    if (failed.has(key)) return;
    failed.add(key);
    stats.rejected++;
    log(`render-assets: skipped ${key}: ${why}`);
  };

  async function fetchBytes(key, signal, init = {}) {
    const res = await fetchFn(url(key), {...init, signal});
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.arrayBuffer();
  }

  /** Fetch `key` and check its size and SHA-256 against the index (and the kind manifest's entry, if given). */
  async function fetchVerified(key, {signal, sha256, bytes} = {}) {
    const entry = index.get(key);
    const want = entry?.sha256 ?? sha256;
    if (!want) throw new Error('not in index.json');
    if (entry && sha256 && entry.sha256 !== sha256) throw new Error('index.json and the kind manifest disagree');
    const buffer = await fetchBytes(key, signal);
    const size = entry?.bytes ?? bytes;
    if (size != null && buffer.byteLength !== size) throw new Error(`${buffer.byteLength} B, index says ${size}`);
    const got = await digest(buffer);
    if (got !== want) throw new Error(`SHA-256 ${got.slice(0, 12)} != ${want.slice(0, 12)}`);
    stats.fetched++;
    stats.fetchedBytes += buffer.byteLength;
    return buffer;
  }

  async function fetchJson(key) {
    return JSON.parse(new TextDecoder().decode(await fetchVerified(key)));
  }

  // -- streaming layers ---------------------------------------------------------------------------------------
  // A layer owns candidates {key, distance(x, z), ...}, a resident LRU (Map in use order) and its in-flight loads.
  // update() asks each layer for its wanted keys, aborts loads no longer wanted, starts loads nearest first within
  // the shared concurrency, and evicts residents outside the wanted set when room is needed.

  function createLayer(name, {radius, fits, load, evict}) {
    return {name, candidates: new Map(), resident: new Map(), loading: new Map(), wanted: [], wantedSet: new Set(),
      radius, fits, load, evict, version: 0};
  }
  const layers = [];

  function abortJob(layer, key) {
    const job = layer.loading.get(key);
    if (!job) return;
    job.abort();
    layer.loading.delete(key);
    inflight.delete(`${layer.name}:${key}`);
  }

  function startJob(layer, key) {
    const controller = new AbortController();
    layer.loading.set(key, controller);
    inflight.set(`${layer.name}:${key}`, controller);
    layer.load(layer.candidates.get(key), controller.signal).then((upload) => {
      if (layer.loading.get(key) !== controller) return;   // aborted or disposed meanwhile
      uploads.push({layer, key, ...upload});
    }, (error) => {
      if (layer.loading.get(key) !== controller) return;
      layer.loading.delete(key);
      if (!isAbort(error)) reject(layer.candidates.get(key)?.file ?? key, error.message ?? String(error));
    }).finally(() => {
      inflight.delete(`${layer.name}:${key}`);
      slotsFreed = true;
    });
  }

  function retarget(layer, x, z) {
    const candidates = [...layer.candidates.values()].filter((c) => !failed.has(c.file));
    const budget = layer.fits ? layer.fits() : null;
    layer.wanted = chooseWanted(candidates, x, z, layer.radius, budget ?? undefined);
    layer.wantedSet = new Set(layer.wanted);
    for (const key of [...layer.loading.keys()]) if (!layer.wantedSet.has(key)) abortJob(layer, key);
    for (const key of layer.wanted) {           // touch: wanted residents become most recently used, nearest last
      const entry = layer.resident.get(key);
      if (entry) { layer.resident.delete(key); layer.resident.set(key, entry); }
    }
  }

  function pump() {
    // Round-robin across layers so one kind does not starve the others; nearest first within a layer.
    const queues = layers.map((layer) => layer.wanted.filter((k) => !layer.resident.has(k) && !layer.loading.has(k)
      && !failed.has(layer.candidates.get(k).file))
      .map((k) => [layer, k]));
    const conc = globalThis.__vtLivePacing ? 1 : opts.concurrency;
    for (let i = 0; inflight.size < conc && queues.some((q) => q.length); i = (i + 1) % queues.length) {
      const next = queues[i].shift();
      if (next) startJob(next[0], next[1]);
    }
  }

  function evictUnwanted(layer, needRoom) {
    // Oldest first; wanted residents were touched last, so they go only when nothing else is left.
    for (const [key, entry] of layer.resident) {
      if (!needRoom()) return true;
      if (layer.wantedSet.has(key)) continue;
      layer.resident.delete(key);
      layer.evict(entry, key);
      layer.version++;
    }
    return !needRoom();
  }

  function cancelUploadJob(job) {
    if (job.cancel) job.cancel();
    job.layer.loading.delete(job.key);
  }

  function drainUploads() {
    const t0 = now();
    let budget = opts.uploadBytesPerFrame, first = true;
    while (uploads.length && budget > 0 && (first || (uploads[0].remaining ?? uploads[0].bytes) <= budget || uploads[0].step)) {
      const job = uploads[0];
      const {layer, key} = job;
      if (layer.loading.get(key) === undefined || !layer.wantedSet.has(key)) {
        uploads.shift();
        cancelUploadJob(job);
        continue;
      }
      if (job.step) {
        const res = job.step(Math.max(4, budget));
        if (res.status === 'retry') {
          uploads.shift();
          cancelUploadJob(job);
          dirty.add(layer);
          continue;
        }
        budget -= res.bytes;
        stats.uploadedBytes += res.bytes;
        first = false;
        if (res.status === 'done') {
          uploads.shift();
          layer.loading.delete(key);
          layer.version++;
        } else {
          break;
        }
      } else {
        uploads.shift();
        layer.loading.delete(key);
        if (!job.apply()) { dirty.add(layer); continue; }   // no room even after evicting unwanted residents: retry later
        budget -= job.bytes;
        stats.uploadedBytes += job.bytes;
        first = false;
        layer.version++;
      }
    }
    for (const [first, end] of hidden.takeDirty() ?? []) {
      device.queue.writeBuffer(hiddenBuffer, first * 4, hidden.bits, first, end - first);
    }
    stats.lastUploadMs = now() - t0;
  }

  // -- sky-visibility pages ------------------------------------------------------------------------------------
  let skyTexture = null, skyView = null;
  const layerBySha = new Map();   // page sha -> {layer, refs}
  let freeLayers = [];
  const skyPages = {view: null, leaves: [], version: 0};

  const skyLayer = createLayer('skyvis', {
    radius: opts.skyvisRadiusM,
    // wanted leaves capped so distinct pages fit the array; identical pages share a layer
    fits() {
      const shas = new Set();
      return (c) => { shas.add(c.sha256); return shas.size <= opts.skyvisLayers; };
    },
    async load(c, signal) {
      const page = parseSkyvisPage(await fetchVerified(c.file, {signal, sha256: c.sha256, bytes: c.bytes}));
      return createSkyvisUploadJob(c, page);
    },
    evict(entry) { releasePage(entry.sha256); rebuildLeaves(); },
  });

  function createSkyvisUploadJob(c, page) {
    const rowBytes = SKYVIS_TEXELS * 4;
    let slot = null, row = 0, allocated = false;
    const cancel = () => {
      if (allocated && slot) {
        layerBySha.delete(c.sha256);
        freeLayers.push(slot.layer);
        slot = null;
        allocated = false;
      }
    };
    return {
      bytes: SKYVIS_PAGE_BYTES,
      get remaining() { return (SKYVIS_TEXELS - row) * rowBytes; },
      cancel,
      step(maxBytes) {
        if (!slot) {
          const existing = layerBySha.get(c.sha256);
          if (existing) {
            existing.refs++;
            skyLayer.resident.set(c.key, {column: c.column, row: c.row, sha256: c.sha256});
            rebuildLeaves();
            row = SKYVIS_TEXELS;
            return {status: 'done', bytes: 0};
          }
          if (!freeLayers.length && !evictUnwanted(skyLayer, () => !freeLayers.length)) {
            return {status: 'retry', bytes: 0};
          }
          slot = {layer: freeLayers.shift(), refs: 0};
          layerBySha.set(c.sha256, slot);
          allocated = true;
        }
        const maxRows = opts.sliceSkyvis ? Math.max(16, Math.floor(maxBytes / rowBytes)) : SKYVIS_TEXELS;
        const rows = Math.min(SKYVIS_TEXELS - row, maxRows);
        const startByte = row * rowBytes;
        const sliceBytes = rows * rowBytes;
        device.queue.writeTexture(
          {texture: skyTexture, origin: [0, row, slot.layer]},
          row === 0 && rows === SKYVIS_TEXELS ? page : page.subarray(startByte, startByte + sliceBytes),
          {bytesPerRow: rowBytes, rowsPerImage: rows},
          [SKYVIS_TEXELS, rows, 1],
        );
        row += rows;
        if (row < SKYVIS_TEXELS) return {status: 'more', bytes: sliceBytes};
        slot.refs++;
        allocated = false;
        skyLayer.resident.set(c.key, {column: c.column, row: c.row, sha256: c.sha256});
        rebuildLeaves();
        return {status: 'done', bytes: sliceBytes};
      },
    };
  }

  function releasePage(sha) {
    const slot = layerBySha.get(sha);
    if (!slot || --slot.refs > 0) return;
    layerBySha.delete(sha);
    freeLayers.push(slot.layer);
  }

  function rebuildLeaves() {
    skyPages.leaves = [...skyLayer.resident.values()].map((e) => ({column: e.column, row: e.row, layer: layerBySha.get(e.sha256).layer}));
    skyPages.version++;
  }

  function setupSkyvis(manifest) {
    const size = manifest.width ?? SKYVIS_TEXELS;
    if (size !== SKYVIS_TEXELS || (manifest.height ?? size) !== SKYVIS_TEXELS) throw new Error(`skyvis pages are ${size} texels`);
    const leafM = manifest.leaf_size_m ?? SKYVIS_LEAF_M;
    for (const item of manifest.items ?? []) {
      const [column, row] = String(item.key).split(',').map(Number);
      if (!Number.isInteger(column) || !Number.isInteger(row)) continue;
      const cx = (column + 0.5) * leafM, cz = (row + 0.5) * leafM;
      skyLayer.candidates.set(item.key, {key: item.key, column, row, file: `skyvis/${item.file}`, sha256: item.sha256,
        bytes: item.bytes, distance: (x, z) => Math.hypot(x - cx, z - cz)});
    }
    const layersN = opts.skyvisLayers;
    skyTexture = device.createTexture({label: 'vt:render-assets:skyvis-pages', size: [SKYVIS_TEXELS, SKYVIS_TEXELS, layersN],
      format: TEXTURES.skyVisibilityAtlas.format, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
    trackBytes('ground/skyvis', layersN * SKYVIS_PAGE_BYTES);
    skyView = skyTexture.createView({dimension: '2d-array'});
    freeLayers = Array.from({length: layersN}, (_, i) => i);
    skyPages.view = skyView;
    skyVisibility.pages = skyPages;
    skyVisibility.manifest = manifest;
    layers.push(skyLayer);
  }

  // -- roofs -------------------------------------------------------------------------------------------------
  // roofs-index.json lists leaves without positions, so each leaf's 56-byte header is read first with a Range
  // request (an item's `origin`, when a later producer adds it, skips that). Position hints are not verified; the
  // whole file is, before anything reaches the GPU.
  let roofBytes = 0;
  const roofProbe = [];          // candidates still without an origin
  let roofsApi = null;

  const roofLayer = createLayer('roofs', {
    radius: opts.roofRadiusM,
    fits() {   // file bytes bound the GPU bytes (header and building table stay on the CPU)
      let sum = 0;
      return (c) => { sum += c.bytes; return sum <= opts.roofBytes; };
    },
    async load(c, signal) {
      const [bin, metaBuf] = await Promise.all([
        fetchVerified(c.file, {signal, sha256: c.sha256, bytes: c.bytes}),
        c.meta ? fetchVerified(c.meta.file, {signal, sha256: c.meta.sha256, bytes: c.meta.bytes}) : null]);
      const leaf = parseRoofLeaf(bin);
      const meta = metaBuf ? JSON.parse(new TextDecoder().decode(metaBuf)) : null;
      const vBytes = leaf.vertices.byteLength, iBytes = leaf.indices.byteLength;   // 36 B and 4 B units: 4-aligned
      return createRoofUploadJob(c, leaf, meta, vBytes, iBytes);
    },
    evict(entry) {
      for (const b of entry.buildings) hidden.remove(b.featureKey);
      entry.vertexBuffer.destroy?.();
      entry.indexBuffer.destroy?.();
      untrackBytes('ground/roofs', entry.byteLength);
      roofBytes -= entry.byteLength;
      if (roofsApi) roofsApi.version++;
    },
  });

  function createRoofUploadJob(c, leaf, meta, vBytes, iBytes) {
    const need = vBytes + iBytes;
    let vertexBuffer = null, indexBuffer = null, vOff = 0, iOff = 0, reserved = false;
    const cancel = () => {
      if (!reserved) return;
      vertexBuffer?.destroy?.();
      indexBuffer?.destroy?.();
      untrackBytes('ground/roofs', need);
      roofBytes -= need;
      vertexBuffer = indexBuffer = null;
      reserved = false;
    };
    return {
      bytes: need,
      get remaining() { return (vBytes - vOff) + (iBytes - iOff); },
      cancel,
      step(maxBytes) {
        if (!reserved) {
          if (roofBytes + need > opts.roofBytes && !evictUnwanted(roofLayer, () => roofBytes + need > opts.roofBytes)) {
            return {status: 'retry', bytes: 0};
          }
          vertexBuffer = device.createBuffer({label: `vt:roofs:${c.leaf}:v`, size: Math.max(4, vBytes), usage: BUFFER.VERTEX | BUFFER.COPY_DST});
          indexBuffer = device.createBuffer({label: `vt:roofs:${c.leaf}:i`, size: Math.max(4, iBytes), usage: BUFFER.INDEX | BUFFER.COPY_DST});
          trackBytes('ground/roofs', need);
          roofBytes += need;
          reserved = true;
        }
        let rem = Math.max(4, maxBytes & ~3), written = 0;
        if (vOff < vBytes && rem > 0) {
          const n = Math.min(vBytes - vOff, rem);
          device.queue.writeBuffer(vertexBuffer, vOff, leaf.vertices.buffer, leaf.vertices.byteOffset + vOff, n);
          vOff += n; rem -= n; written += n;
        }
        if (vOff >= vBytes && iOff < iBytes && rem > 0) {
          const n = Math.min(iBytes - iOff, rem);
          device.queue.writeBuffer(indexBuffer, iOff, leaf.indices.buffer, leaf.indices.byteOffset + iOff, n);
          iOff += n; rem -= n; written += n;
        }
        if (vOff < vBytes || iOff < iBytes) return {status: 'more', bytes: written};
        const byKey = new Map((meta?.buildings ?? []).map((b) => [b.featureKey >>> 0, b]));
        const buildings = leaf.buildings.map((b) => {
          const m = byKey.get(b.featureKey);
          return {...b, id: m?.id ?? null, massing: m?.massing ?? null, wall: m?.wall ?? null, roofCover: m?.roofCover ?? null};
        });
        for (const b of buildings) hidden.add(b.featureKey);
        roofLayer.resident.set(c.key, {leaf: c.leaf, key: c.file, origin: leaf.header.origin, radius: leaf.radius,
          vertexBuffer, indexBuffer, vertexCount: leaf.header.vertexCount, indexCount: leaf.header.indexCount,
          byteLength: need, buildings, yMode: meta?.yMode ?? roofsApi?.manifest?.y_mode ?? 'absolute',
          datumM: meta?.datumM ?? roofsApi?.manifest?.datum_m ?? null});
        roofsApi.version++;
        reserved = false;
        return {status: 'done', bytes: written};
      },
    };
  }

  const placeRoofCandidate = (c, origin) => {
    c.origin = origin;
    c.distance = (x, z) => Math.hypot(x - origin[0], z - origin[2]);
    roofLayer.candidates.set(c.key, c);
    if (lastPos && c.distance(lastPos[0], lastPos[1]) <= roofLayer.radius) dirty.add(roofLayer);
  };

  let probing = 0;
  const probeLayer = {   // not a residency layer: reads the headers of unplaced roof leaves in index order
    pump() {
      const conc = globalThis.__vtLivePacing ? 1 : opts.concurrency;
      const pConc = globalThis.__vtLivePacing ? 1 : opts.probeConcurrency;
      while (inflight.size < conc && probing < pConc && roofProbe.length) {
        const c = roofProbe.shift();
        if (failed.has(c.file)) continue;
        const controller = new AbortController();
        const id = `probe:${c.key}`;
        inflight.set(id, controller);
        probing++;
        readHeader(c.file, controller.signal).then((buf) => {
          const dv = new DataView(buf);
          placeRoofCandidate(c, [dv.getFloat64(28, true), dv.getFloat64(36, true), dv.getFloat64(44, true)]);
        }, (error) => { if (!isAbort(error)) reject(c.file, `header: ${error.message ?? error}`); })
          .finally(() => { inflight.delete(id); probing--; slotsFreed = true; });
      }
    },
  };

  async function readHeader(key, signal) {
    const res = await fetchFn(url(key), {signal, headers: {Range: `bytes=0-${ROOF_HEADER_BYTES - 1}`}});
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    let buf;
    if (res.status === 206 || !res.body?.getReader) buf = await res.arrayBuffer();
    else {   // the server ignored Range: read the first bytes, then drop the stream
      const reader = res.body.getReader(), parts = [];
      let got = 0;
      while (got < ROOF_HEADER_BYTES) {
        const {value, done} = await reader.read();
        if (done) break;
        parts.push(value);
        got += value.byteLength;
      }
      reader.cancel().catch(() => {});
      const all = new Uint8Array(got);
      parts.reduce((at, p) => (all.set(p, at), at + p.byteLength), 0);
      buf = all.buffer;
    }
    if (buf.byteLength < ROOF_HEADER_BYTES) throw new Error('short header');
    if (String.fromCharCode(...new Uint8Array(buf, 0, 4)) !== 'VRFS') throw new Error('bad magic');
    return buf.slice(0, ROOF_HEADER_BYTES);
  }

  function setupRoofs(manifest) {
    const metas = new Map();
    for (const item of manifest.items ?? []) if (item.kind === 'roof-meta') metas.set(item.leaf, item);
    for (const item of manifest.items ?? []) {
      if (item.kind !== 'roof-mesh') continue;
      const meta = metas.get(item.leaf);
      const c = {key: String(item.leaf), leaf: item.leaf, file: `roofs/${item.key}`, sha256: item.sha256, bytes: item.bytes,
        buildings: item.buildings, meta: meta ? {file: `roofs/${meta.key}`, sha256: meta.sha256, bytes: meta.bytes} : null};
      if (Array.isArray(item.origin) && item.origin.length === 3) placeRoofCandidate(c, item.origin);
      else roofProbe.push(c);
    }
    roofsApi = {manifest, version: 0,
      get pending() { return roofProbe.length; },
      /** Resident leaves: {leaf, key, origin, radius, vertexBuffer, indexBuffer, vertexCount, indexCount, byteLength, buildings, yMode, datumM}. */
      getResidentLeaves: () => [...roofLayer.resident.values()]};
    layers.push(roofLayer);
  }

  // -- crowns ------------------------------------------------------------------------------------------------
  let crownBytes = 0;
  let crownsApi = null;

  const crownLayer = createLayer('crowns', {
    radius: opts.crownRadiusM,
    fits() {
      let sum = 0;
      return (c) => { sum += c.bytes; return sum <= opts.crownBytes; };
    },
    async load(c, signal) {
      const chunk = parseCrownChunk(await fetchVerified(c.file, {signal, sha256: c.sha256, bytes: c.bytes}),
        {chunkSizeM: crownsApi.chunkSizeM, cullCellM: crownsApi.cullCellM});
      if (chunk.header.column !== c.column || chunk.header.row !== c.row) throw new Error('chunk header names another chunk');
      return createCrownUploadJob(c, chunk);
    },
    evict(entry) {
      entry.buffer.destroy?.();
      untrackBytes('ground/crowns', entry.byteLength);
      crownBytes -= entry.byteLength;
      crownsApi.version++;
    },
  });

  function createCrownUploadJob(c, chunk) {
    const recBytes = chunk.records.byteLength;
    const need = Math.max(16, recBytes);
    let buffer = null, offset = 0, reserved = false;
    const cancel = () => {
      if (!reserved) return;
      buffer?.destroy?.();
      untrackBytes('ground/crowns', need);
      crownBytes -= need;
      buffer = null;
      reserved = false;
    };
    return {
      bytes: recBytes,
      get remaining() { return recBytes - offset; },
      cancel,
      step(maxBytes) {
        if (!reserved) {
          if (crownBytes + need > opts.crownBytes && !evictUnwanted(crownLayer, () => crownBytes + need > opts.crownBytes)) {
            return {status: 'retry', bytes: 0};
          }
          buffer = device.createBuffer({label: `vt:crowns:${c.key}`, size: need, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
          trackBytes('ground/crowns', need);
          crownBytes += need;
          reserved = true;
        }
        let written = 0;
        if (offset < recBytes) {
          const n = Math.min(recBytes - offset, Math.max(4, maxBytes & ~3));
          device.queue.writeBuffer(buffer, offset, chunk.records.buffer, chunk.records.byteOffset + offset, n);
          offset += n;
          written = n;
        }
        if (offset < recBytes) return {status: 'more', bytes: written};
        const size = crownsApi.chunkSizeM;
        crownLayer.resident.set(c.key, {column: c.column, row: c.row, count: chunk.header.count, buffer, byteLength: need,
          header: chunk.header, cells: chunk.cells, cellsPerSide: chunk.cellsPerSide,
          bounds: [c.column * size, c.row * size, (c.column + 1) * size, (c.row + 1) * size], version: ++crownsApi.version});
        reserved = false;
        return {status: 'done', bytes: written};
      },
    };
  }

  function setupCrowns(manifest) {
    const size = manifest.chunk_size_m ?? 2000;
    if ((manifest.record_bytes ?? CROWN_RECORD_BYTES) !== CROWN_RECORD_BYTES) throw new Error('crown record size changed');
    for (const ch of manifest.chunks ?? []) {
      const key = leafKey(ch.column, ch.row);
      const x0 = ch.column * size, z0 = ch.row * size;
      crownLayer.candidates.set(key, {key, column: ch.column, row: ch.row, file: `crowns/${ch.file}`, sha256: ch.sha256,
        bytes: ch.bytes, count: ch.count, distance: (x, z) => Math.hypot(Math.max(x0 - x, 0, x - x0 - size), Math.max(z0 - z, 0, z - z0 - size))});
    }
    crownsApi = {manifest, chunkSizeM: size, cullCellM: manifest.cull_cell_m ?? 125, origin: manifest.origin,
      recordBytes: CROWN_RECORD_BYTES, version: 0,
      get pages() { return crownLayer.resident; },
      /** Resident chunks: {column, row, count, buffer (STORAGE, records only), byteLength, header, cells, bounds, version}. */
      getResidentChunks: () => [...crownLayer.resident.values()]};
    layers.push(crownLayer);
  }

  // -- public object -----------------------------------------------------------------------------------------
  const skyVisibility = {texture, view: texture.createView(), pages: null, manifest: null};
  const hiddenFeatures = {
    buffer: hiddenBuffer, words: hidden.bits.length, bits: hidden.bits, featureId: hidden.featureId,
    has: (key) => hidden.has(key),
    get count() { return hidden.count; },
    get version() { return hidden.version; },
  };

  const kindLoaders = [['skyvis', 'skyvis/index.json', setupSkyvis], ['roofs', 'roofs/roofs-index.json', setupRoofs],
    ['crowns', 'crowns/manifest.json', setupCrowns]];

  const api = {
    available: false,
    baseUrl: base,
    index: null,
    crowns: null,
    roofs: null,
    trees: null,
    skyVisibility,
    hiddenFeatures,
    url,
    fetchVerified,

    /** Read index.json and the kind manifests. Resolves false (and changes nothing) when there is no pack. */
    async load() {
      if (!fetchFn) return false;
      let doc;
      try {
        const res = await fetchFn(url('index.json'));
        if (!res.ok) return false;
        doc = JSON.parse(await res.text());
      } catch {
        return false;   // no pack, or not JSON (a dev server's HTML fallback): classic content only
      }
      if (disposed || !Array.isArray(doc?.items)) return false;
      for (const item of doc.items) if (item?.key && item.sha256) index.set(item.key, item);
      api.index = doc;
      const manifests = doc.kinds ?? {};
      await Promise.all(kindLoaders.map(async ([kind, fallback, setup]) => {
        const key = manifests[kind]?.manifest ?? fallback;
        if (!index.has(key)) return;
        try {
          const manifest = await fetchJson(key);
          if (!disposed) setup(manifest);
        } catch (error) { reject(key, error.message ?? String(error)); }
      }));
      if (index.has('trees/manifest.json')) {
        try {
          const manifest = await fetchJson('trees/manifest.json');
          api.trees = {manifest, url: (path) => url(`trees/${path}`),
            fetch: (path, init) => fetchVerified(`trees/${path}`, init)};
        } catch (error) { reject('trees/manifest.json', error.message ?? String(error)); }
      }
      api.crowns = crownsApi;
      api.roofs = roofsApi;
      api.available = !disposed && layers.length + (api.trees ? 1 : 0) > 0;
      for (const layer of layers) dirty.add(layer);
      return api.available;
    },

    /**
     * Per frame: camera-centred streaming. Accepts the engine camera ({position: [x, y, z]}), an [x, y, z] array
     * or {x, z}. Recomputes the wanted sets only after the camera moves a step or a load finishes; uploads finished
     * loads within uploadBytesPerFrame. Fetching and hashing run off this call.
     */
    update(cameraOrPos, {skipUploads = false} = {}) {
      if (disposed) return;
      const t0 = now();
      const p = cameraOrPos?.position ?? cameraOrPos;
      const x = p?.x ?? p?.[0], z = p?.z ?? p?.[2];
      if (Number.isFinite(x) && Number.isFinite(z)) lastPos = [x, z];
      if (lastPos) {
        const step = `${Math.floor(lastPos[0] / opts.moveStepM)},${Math.floor(lastPos[1] / opts.moveStepM)}`;
        if (step !== lastStep) { lastStep = step; for (const layer of layers) dirty.add(layer); }
        if (dirty.size || slotsFreed) {
          for (const layer of dirty) retarget(layer, lastPos[0], lastPos[1]);
          dirty.clear();
          slotsFreed = false;
          pump();                 // residency loads first, then header probes take what is left
          probeLayer.pump();
        }
      }
      if (!skipUploads && uploads.length) drainUploads();
      stats.lastUpdateMs = now() - t0;
    },

    pendingUploads() { return disposed ? 0 : uploads.length + inflight.size; },
    hasPending() { return !disposed && (uploads.length > 0 || inflight.size > 0); },

    stats() {
      return {...stats, inflight: inflight.size, queuedUploads: uploads.length, failed: failed.size,
        skyvis: {leaves: skyPages.leaves.length, layers: layerBySha.size, version: skyPages.version},
        roofs: {leaves: roofLayer.resident.size, bytes: roofBytes, unplaced: roofProbe.length, placed: roofLayer.candidates.size},
        crowns: {chunks: crownLayer.resident.size, bytes: crownBytes},
        hidden: {features: hidden.count},
        vram: Object.fromEntries([...tracked].filter(([, b]) => b > 0))};
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      for (const controller of inflight.values()) controller.abort();
      inflight.clear();
      for (const job of uploads) job.cancel?.();
      uploads.length = 0;
      for (const layer of layers) {
        layer.loading.clear();
        for (const [key, entry] of layer.resident) { layer.resident.delete(key); layer.evict(entry, key); }
      }
      skyTexture?.destroy?.();
      if (skyTexture) untrackBytes('ground/skyvis', opts.skyvisLayers * SKYVIS_PAGE_BYTES);
      skyVisibility.pages = null;
      hiddenBuffer.destroy?.();
      untrackBytes('ground/hidden-features', hidden.bits.byteLength);
      texture.destroy?.();
      untrackBytes('ground/placeholder', PLACEHOLDER_BYTES);
      api.available = false;
    },
  };
  return api;
}
