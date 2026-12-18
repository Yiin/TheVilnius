// Material texture arrays (ARCH1 3.3, 4.1; pool "materials", cap 2.20 GB, surface arrays <= 0.25 GB).
// Loads the Vilnius PBR pack (generated/render-assets/materials/pack.json) into four texture_2d_array views.
// Basis (ETC1S / UASTC) is transcoded in ktx2-worker.js to BC7, or to RGBA8 when the device lacks
// texture-compression-bc. An array may be one file, or several parts placed by "first_layer" (MAT_RDO1).
// Without a pack the 1x1 placeholder arrays stay bound and proceduralOnly stays true
// (FRAME_FLAG_PROCEDURAL_ONLY), so shaders take the procedural path.
// Consumers must read arrays[name].view after load(); a successful load replaces texture and view and bumps version.
import {track, untrack} from './device.js';
import {TEXTURE_USAGE} from './targets.js';

export const SURFACE_ARRAYS = Object.freeze(['surf2kAlbedo', 'surf2kNra', 'surf1kAlbedo', 'surf1kNra']);
export const SURFACE_VRAM_CAP = 0.25e9;
export const MATERIALS_URL = '/generated/render-assets/materials/';
const PLACEHOLDER_BYTES = 4;
const POOL = 'materials';
const KTX2_ID = [0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A];
const SUPERCOMPRESSION = Object.freeze({none: 0, basisLz: 1, zstd: 2, zlib: 3});
const DFD_TRANSFER_SRGB = 2;

/** pack.json key ("surf2k_nra") to engine array name ("surf2kNra"). */
export const arrayNameOf = (key) => key.replace(/_([a-z])/g, (_, c) => c.toUpperCase());

/** Parse a KTX2 container header and the DFD transfer function. Throws on a bad identifier or a short buffer. */
export function parseKtx2Header(buffer) {
  const bytes = buffer instanceof ArrayBuffer ? new Uint8Array(buffer) : new Uint8Array(buffer.buffer, buffer.byteOffset, buffer.byteLength);
  if (bytes.byteLength < 80 || KTX2_ID.some((b, i) => bytes[i] !== b)) throw new Error('not a KTX2 file');
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const u32 = (o) => dv.getUint32(o, true);
  const dfdOffset = u32(48);
  const dfdLength = u32(52);
  // Basic block: 4 B total size, 8 B vendor/type/version/block size, then model, primaries, transfer, flags.
  const transfer = dfdLength >= 28 && dfdOffset + 16 <= bytes.byteLength ? bytes[dfdOffset + 14] : 0;
  return {
    vkFormat: u32(12), width: u32(20), height: u32(24), depth: u32(28),
    layers: Math.max(1, u32(32)), faces: u32(36), levels: Math.max(1, u32(40)),
    supercompression: u32(44), srgb: transfer === DFD_TRANSFER_SRGB,
  };
}

/** Texture format for a device and a color space. BC7 needs texture-compression-bc. */
export function surfaceFormat({bc, srgb}) {
  return bc ? (srgb ? 'bc7-rgba-unorm-srgb' : 'bc7-rgba-unorm') : (srgb ? 'rgba8unorm-srgb' : 'rgba8unorm');
}

/** Copy-extent size of one mip in texels. BC7 copies are whole 4x4 blocks. */
export function mipExtent(width, height, mip, bc) {
  const w = Math.max(1, width >> mip);
  const h = Math.max(1, height >> mip);
  return bc ? {width: Math.ceil(w / 4) * 4, height: Math.ceil(h / 4) * 4} : {width: w, height: h};
}

/** Exact bytes of a layered texture with `levels` mips starting at mip `skip`. */
export function arrayBytes({width, height, layers, levels, skip = 0, bc}) {
  let bytes = 0;
  for (let m = skip; m < levels; m++) {
    const e = mipExtent(width, height, m, bc);
    bytes += (bc ? (e.width / 4) * (e.height / 4) * 16 : e.width * e.height * 4) * layers;
  }
  return bytes;
}

/** Smallest number of top mips to drop so the total of all arrays fits the cap. Never drops the last mip. */
export function planSkipMips(infos, bc, cap = SURFACE_VRAM_CAP) {
  const maxSkip = Math.min(...infos.map((i) => i.levels)) - 1;
  for (let skip = 0; skip <= maxSkip; skip++) {
    const total = infos.reduce((sum, i) => sum + arrayBytes({...i, skip, bc}), 0);
    if (total <= cap) return skip;
  }
  return maxSkip;
}

/** Group pack.json entries by array. Entries without "array" are legacy single files at first_layer 0. */
export function groupPack(pack) {
  const groups = new Map();
  for (const [file, entry] of Object.entries(pack?.arrays ?? {})) {
    const key = entry.array ?? file;
    const name = arrayNameOf(key);
    if (!SURFACE_ARRAYS.includes(name)) continue;
    const group = groups.get(name) ?? {name, parts: []};
    groups.set(name, group);
    group.parts.push({file, firstLayer: entry.first_layer ?? 0, layers: entry.layers?.length ?? 0, bytes: entry.bytes});
  }
  for (const g of groups.values()) g.parts.sort((a, b) => a.firstLayer - b.firstLayer);
  return groups;
}

function defaultTranscoder() {
  const worker = new Worker(new URL('./ktx2-worker.js', import.meta.url), {type: 'module'});
  const pending = new Map();
  let nextId = 1;
  worker.onmessage = ({data}) => {
    const p = pending.get(data.id);
    pending.delete(data.id);
    if (data.error) p?.reject(new Error(data.error)); else p?.resolve(data.result);
  };
  worker.onerror = (e) => { for (const p of pending.values()) p.reject(new Error(e.message || 'ktx2 worker failed')); pending.clear(); };
  return {
    transcode(buffer, options) {
      return new Promise((resolve, reject) => {
        const id = nextId++;
        pending.set(id, {resolve, reject});
        worker.postMessage({id, buffer, ...options}, [buffer]);
      });
    },
    dispose() { worker.terminate(); },
  };
}

export function createTextures({device, vram = {track, untrack}, baseUrl = MATERIALS_URL, fetchFn = globalThis.fetch?.bind(globalThis),
  createTranscoder = defaultTranscoder, cap = SURFACE_VRAM_CAP} = {}) {
  const arrays = {};
  const placeholders = [];
  for (const name of SURFACE_ARRAYS) {
    const texture = device.createTexture({label: `vt:textures:${name}`, size: [1, 1, 1], format: 'rgba8unorm',
      usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
    vram.track(`${POOL}/placeholder`, PLACEHOLDER_BYTES);
    arrays[name] = {texture, view: texture.createView({dimension: '2d-array'}), format: 'rgba8unorm', layers: 1, bytes: PLACEHOLDER_BYTES};
    placeholders.push(texture);
  }
  const state = {proceduralOnly: true, version: 0, format: null, skipMips: 0, bytes: 0, loaded: false, placeholdersLive: true};
  let loading = null;

  function releasePlaceholders() {
    if (!state.placeholdersLive) return;
    state.placeholdersLive = false;
    for (const t of placeholders) { t.destroy?.(); vram.untrack(`${POOL}/placeholder`, PLACEHOLDER_BYTES); }
  }

  async function fetchBuffer(url, expectedBytes) {
    const res = await fetchFn(url);
    if (!res.ok) throw new Error(`${url}: HTTP ${res.status}`);
    const buffer = await res.arrayBuffer();
    if (expectedBytes && buffer.byteLength !== expectedBytes) throw new Error(`${url}: ${buffer.byteLength} bytes, pack.json says ${expectedBytes}`);
    return buffer;
  }

  async function loadPack() {
    let pack;
    try {
      const res = await fetchFn(`${baseUrl}pack.json`);
      if (!res.ok) return false;
      pack = await res.json();
    } catch { return false; }
    const groups = groupPack(pack);
    if (groups.size !== SURFACE_ARRAYS.length) throw new Error(`pack.json has ${groups.size} of ${SURFACE_ARRAYS.length} surface arrays`);
    const bc = device.features?.has('texture-compression-bc') === true;

    // Sizes come from the first part's header, so the whole budget is known before any transcode.
    const buffers = new Map();
    const infos = [];
    for (const g of groups.values()) {
      const first = await fetchBuffer(`${baseUrl}${g.parts[0].file}.ktx2`, g.parts[0].bytes);
      buffers.set(g.parts[0].file, first);
      const h = parseKtx2Header(first);
      const last = g.parts[g.parts.length - 1];
      g.layers = last.firstLayer + last.layers;
      g.header = h;
      infos.push({name: g.name, width: h.width, height: h.height, levels: h.levels, layers: g.layers});
    }
    const skip = planSkipMips(infos, bc, cap);
    const transcoder = createTranscoder();
    const built = [];
    try {
      for (const g of groups.values()) {
        const {header: h} = g;
        const levels = h.levels - skip;
        const format = surfaceFormat({bc, srgb: h.srgb});
        const texture = device.createTexture({label: `vt:textures:${g.name}`, size: [Math.max(1, h.width >> skip), Math.max(1, h.height >> skip), g.layers],
          mipLevelCount: levels, format, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
        built.push({name: g.name, texture, format, layers: g.layers, bytes: arrayBytes({...infos.find((i) => i.name === g.name), skip, bc})});
        for (const part of g.parts) {
          const buffer = buffers.get(part.file) ?? await fetchBuffer(`${baseUrl}${part.file}.ktx2`, part.bytes);
          buffers.delete(part.file);
          const ph = parseKtx2Header(buffer);
          if (ph.width !== h.width || ph.height !== h.height || ph.levels !== h.levels) throw new Error(`${part.file}: size or mips differ from the first part`);
          if (part.layers && ph.layers !== part.layers) throw new Error(`${part.file}: ${ph.layers} layers, pack.json says ${part.layers}`);
          const out = await transcoder.transcode(buffer, {bc, skipMips: skip});
          for (let m = 0; m < out.levels.length; m++) {
            const l = out.levels[m];
            const layerBytes = l.data.byteLength / ph.layers;
            for (let layer = 0; layer < ph.layers; layer++) {
              device.queue.writeTexture({texture, mipLevel: m, origin: [0, 0, part.firstLayer + layer]},
                l.data.subarray(layer * layerBytes, (layer + 1) * layerBytes),
                {bytesPerRow: l.bytesPerRow, rowsPerImage: l.rowsPerImage}, [l.width, l.height, 1]);
            }
          }
        }
      }
    } catch (error) {
      for (const b of built) b.texture.destroy?.();
      throw error;
    } finally {
      transcoder.dispose?.();
    }
    releasePlaceholders();
    for (const b of built) {
      vram.track(`${POOL}/${b.name}`, b.bytes);
      Object.assign(arrays[b.name], {texture: b.texture, view: b.texture.createView({dimension: '2d-array'}), format: b.format, layers: b.layers, bytes: b.bytes});
      state.bytes += b.bytes;
    }
    Object.assign(state, {proceduralOnly: false, loaded: true, format: bc ? 'bc7' : 'rgba8', skipMips: skip});
    state.version++;
    return true;
  }

  return {
    get proceduralOnly() { return state.proceduralOnly; },
    get version() { return state.version; },
    get format() { return state.format; },
    get skipMips() { return state.skipMips; },
    /** Exact bytes of the loaded surface arrays. 0 while procedural. */
    get bytes() { return state.bytes; },
    arrays,
    /** Load the pack. Resolves true when the arrays are bound, false when there is no pack or it failed. */
    load() {
      loading ??= state.loaded ? Promise.resolve(true) : loadPack().catch((error) => {
        console.warn(`textures: material pack failed, using procedural surfaces (${error.message})`);
        return false;
      });
      return loading;
    },
    dispose() {
      releasePlaceholders();
      for (const [name, a] of Object.entries(arrays)) {
        if (!state.loaded) continue;
        a.texture.destroy?.();
        vram.untrack(`${POOL}/${name}`, a.bytes);
      }
      state.loaded = false;
      state.bytes = 0;
    },
  };
}
