// The WebGPU engine behind the facade (ARCH1 2.3, 3.9, 4). bootstrap.js calls
// createEngine({adapter, device, canvas, context, format}) and hands the result to createPresenter; the facade
// calls the members documented in bridge/facade.js. Each frame: scene sync (VT36/VM16 draw records, instances,
// camera-relative current/previous origins, massing owner bitset), camera update (float64 position, reverse-Z,
// jitter), Frame uniform upload, geometry/lights/ground/render-assets updates, frame graph (13 passes in order),
// pool fence.

import * as contract from './contract.js';
import {BANK_MAX_BYTES, BIN, DRAW_RECORD_BYTES, FRAME_BYTES, INSTANCE_BYTES, ORIGIN_BYTES, SLOT, STRUCTS, WGSL_CONSTANTS} from './contract.js';
import {track, untrack} from './device.js';
import {createGpuProfiler, installProfiler} from './profiler.js';
import {createGeometryPool} from './pool.js';
import {createSceneSync} from './scene-sync.js';
import {createCamera} from './camera.js';
import {aaOffFrom} from '../passes/post.js';
import {seasonOf} from '../passes/fog.js';
import {OP_FLAG, OWNER_HEADER_WORDS, packOwnerBits} from '../passes/opaque.js';
import {LOD_KIND, LOD_KIND_SHIFT} from '../passes/foliage.js';
import {createTargets, TEXTURE_USAGE} from './targets.js';
import {createFrameGraph} from './frame-graph.js';
import {createShaderLib} from './shader-lib.js';
import {createTextures} from './textures.js';
import {createGround} from './ground.js';
import {createLights, nightFromSun} from './lights.js';
import {createRenderAssets} from './render-assets.js';

// GPUBufferUsage bit values from the WebGPU spec (the global is browser-only).
const BUFFER_COPY_SRC = 0x4, BUFFER_COPY_DST = 0x8, BUFFER_UNIFORM = 0x40, BUFFER_STORAGE = 0x80;
const VT36_PREFERRED_BANK_BYTES = 512 * 1024 * 1024;
const ENGINE_UPLOAD_BYTES_PER_FRAME = 4 * 1024 * 1024;
const TERRAIN_TEX_MAX_SIZE = 2048;
const GROUND_SLOT = SLOT['orthophoto ground'];
// Far end of the light clusters' log depth slices (metres). Lamps beyond it do not light the scene.
export const CLUSTER_FAR_M = 5000;
const DEFAULT_FOV_DEG = 50;

const FIELD = Object.fromEntries(STRUCTS.Frame.fields.map(([name, offset]) => [name, offset]));
const REC_SLOT_FLAGS = Object.fromEntries(STRUCTS.DrawRecord.fields.map(([n, o]) => [n, o])).slotFlags;

const smoothstep = (a, b, x) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/**
 * Pack the Frame uniform (common.wgsl struct Frame, 512 B). cam: camera.update() state. env: {sun, time,
 * city, frameIndex, flags}. Returns the ArrayBuffer (reused when `out` is given).
 */
export function packFrame(cam, env = {}, out = new ArrayBuffer(FRAME_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  const put = (field, values) => f32.set(values, FIELD[field] / 4);
  put('viewProj', cam.viewProj);
  put('viewProjNoJitter', cam.viewProjNoJitter);
  put('prevViewProj', cam.prevViewProj);
  put('invViewProj', cam.invViewProj);
  put('cameraWorldHi', [...cam.cameraWorldHi, 0]);
  put('cameraWorldLo', [...cam.cameraWorldLo, 0]);
  put('jitter', cam.jitter);
  const sun = env.sun ?? {dir: [0, 1, 0], illuminance: 0, color: [1, 1, 1], sky: 1};
  put('sunDir', [...sun.dir, sun.illuminance]);
  put('sunColor', [...sun.color, sun.sky]);
  put('screen', [cam.width, cam.height, 1 / cam.width, 1 / cam.height]);
  put('time', env.time ?? [0, 0, 0, 0]);
  put('city', env.city ?? [0, 0, 0, 1]);
  const slices = WGSL_CONSTANTS.CLUSTER_SLICES, tile = WGSL_CONSTANTS.CLUSTER_TILE_PX;
  u32.set([Math.ceil(cam.width / tile), Math.ceil(cam.height / tile), slices, WGSL_CONSTANTS.CLUSTER_MAX_LIGHTS], FIELD.clusters / 4);
  // slice = log(depth) * scale + bias, so depth `near` maps to slice 0 and CLUSTER_FAR_M to `slices`.
  const logRange = Math.log(CLUSTER_FAR_M / cam.near);
  put('clusterZ', [slices / logRange, -slices * Math.log(cam.near) / logRange, cam.near, CLUSTER_FAR_M]);
  u32[FIELD.frameIndex / 4] = env.frameIndex ?? 0;
  u32[FIELD.flags / 4] = env.flags ?? 0;
  return out;
}

/** The brightest visible DirectionalLight as {dir (towards the sun), illuminance, color, sky}, or null. */
export function sunFrom(lights = []) {
  let best = null;
  for (const light of lights) {
    if (!light.isDirectionalLight || !(light.intensity > 0)) continue;
    if (!best || light.intensity > best.intensity) best = light;
  }
  if (!best) return null;
  const a = best.matrixWorld.elements, b = best.target?.matrixWorld?.elements ?? [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
  const d = [a[12] - b[12], a[13] - b[13], a[14] - b[14]];
  const len = Math.hypot(...d) || 1;
  return {dir: d.map((v) => v / len), illuminance: best.intensity, color: [best.color.r, best.color.g, best.color.b], sky: 1};
}

/** Camera view input for camera.update() from a three camera and the render size. */
export function viewFromThree(camera, width, height) {
  const e = camera.matrixWorld.elements;
  const perspective = camera.isPerspectiveCamera;
  const zoom = camera.zoom ?? 1;
  const fovY = 2 * Math.atan(Math.tan(((perspective ? camera.fov : DEFAULT_FOV_DEG) * Math.PI) / 360) / zoom);
  return {
    position: [e[12], e[13], e[14]], world: e, fovY,
    aspect: perspective && camera.aspect > 0 ? camera.aspect : width / height,
    near: camera.near > 0 ? camera.near : 0.1, width, height,
  };
}

/** Parse time-of-day (sim minute) and season snow factor (0..1) from URL search / clock input. */
export function timeAndSeasonFrom(search = '', clockValue = '') {
  const params = new URLSearchParams(search);
  const raw = clockValue || params.get('time') || '';
  let minute = 720;
  const tm = /^(\d{1,2}):(\d{2})$/.exec(raw.trim());
  if (tm) minute = Number(tm[1]) * 60 + Number(tm[2]);
  let dayOfYear = 172;
  const dm = /^(\d{4})-(\d{2})-(\d{2})$/.exec(params.get('date') ?? '');
  if (dm) {
    const dt = Date.UTC(Number(dm[1]), Number(dm[2]) - 1, Number(dm[3]));
    dayOfYear = Math.floor((dt - Date.UTC(Number(dm[1]), 0, 1)) / 86400000) + 1;
  }
  const rawSeason = params.get('season');
  const season = rawSeason === 'winter' || rawSeason === 'spring' || rawSeason === 'summer' || rawSeason === 'autumn'
    ? rawSeason : seasonOf({search});
  const snow = season === 'winter' ? 1 : season === 'autumn' ? 0.15 : 0;
  return {minute, dayOfYear, snow, season};
}

// IEEE 802.3 CRC-32 matching Python `zlib.crc32(s.encode('utf-8')) & 0xffffffff` (harness/roofs_3d.py).
const CRC32_TABLE = (() => {
  const t = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    t[i] = c >>> 0;
  }
  return t;
})();
const UTF8_ENC = typeof TextEncoder === 'function' ? new TextEncoder() : null;

export function crc32(str) {
  let c = 0xffffffff;
  const s = String(str);
  let ascii = true;
  for (let i = 0; i < s.length; i++) {
    const ch = s.charCodeAt(i);
    if (ch > 0x7f) { ascii = false; break; }
    c = CRC32_TABLE[(c ^ ch) & 0xff] ^ (c >>> 8);
  }
  if (!ascii) {
    c = 0xffffffff;
    if (UTF8_ENC) {
      const bytes = UTF8_ENC.encode(s);
      for (let i = 0; i < bytes.length; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
    } else {
      for (let i = 0; i < s.length; i++) c = CRC32_TABLE[(c ^ s.charCodeAt(i)) & 0xff] ^ (c >>> 8);
    }
  }
  return (c ^ 0xffffffff) >>> 0;
}

/** Decode Tyaicoon base-layer delta-encoded decimetre terrain rows into float32 metres above datum. */
export function decodeBaseHeights(terrain) {
  const {heights, columns, rows} = terrain ?? {};
  if (!heights || !(columns > 0) || !(rows > 0) || heights.length < columns * rows) return null;
  const out = new Float32Array(columns * rows);
  for (let r = 0; r < rows; r++) {
    let value = 0;
    const base = r * columns;
    for (let c = 0; c < columns; c++) {
      value += heights[base + c];
      out[base + c] = value / 10;
    }
  }
  return out;
}

/** Scene frame centre [cx, cz] matching Tyaicoon tiles.js sceneFrame(manifest). */
export function sceneFrameCenter(manifest) {
  const bbox = manifest?.bbox;
  if (!Array.isArray(bbox) || bbox.length !== 4) return [0, 0];
  const [west, south, east, north] = bbox;
  const origin = Array.isArray(manifest.origin) && manifest.origin.length === 2
    ? manifest.origin : [(west + east) / 2, (south + north) / 2];
  const metresLon = 111320 * Math.cos((origin[1] * Math.PI) / 180);
  return [(((west + east) / 2) - origin[0]) * metresLon, (origin[1] - ((south + north) / 2)) * 111132];
}

/**
 * Extract per-vertex or per-mesh IEEE CRC-32 featureKey packer options from Tyaicoon mesh userData.
 * Matches harness/roofs_3d.py so Pastatai_3D hiddenFeatureBits suppresses classic roofs cleanly and
 * material.wgsl gets per-building variation/window seeds.
 * Also records compact per-building local Y bounds when `metaOut` is supplied (for floating-roof guards).
 */
export function featureKeysFor(geometry, object, metaOut = null) {
  const u = object?.userData;
  if (!u) return undefined;
  const pos = geometry?.attributes?.position;
  const vCount = pos?.count ?? 0;
  const posArr = pos ? (pos.isInterleavedBufferAttribute ? null : pos.array) : null;
  const posStride = pos?.itemSize ?? 3;
  const isRoofMesh = isRoofMaterial(object?.material);

  if (Array.isArray(u.entries) && u.ends && u.entries.length > 0 && u.entries.length === u.ends.length && vCount > 0) {
    const keys = new Uint32Array(vCount);
    const idx = geometry.index;
    const idxArr = idx ? (idx.isInterleavedBufferAttribute ? null : idx.array) : null;
    const bKeys = metaOut ? new Uint32Array(u.entries.length) : null;
    const bMinY = metaOut ? new Float32Array(u.entries.length) : null;
    const bMaxY = metaOut ? new Float32Array(u.entries.length) : null;
    let bCount = 0;
    let prevTri = 0;
    for (let i = 0; i < u.entries.length; i++) {
      const endTri = u.ends[i] | 0;
      const id = u.entries[i]?.feature?.id;
      if (id != null && endTri > prevTri) {
        const key = crc32(id);
        const start = prevTri * 3;
        const end = endTri * 3;
        let minY = Infinity, maxY = -Infinity;
        if (idx) {
          const lim = Math.min(idx.count, end);
          if (idxArr) {
            for (let k = start; k < lim; k++) {
              const v = idxArr[k];
              if (v < vCount) {
                keys[v] = key;
                if (bKeys) {
                  const y = posArr ? posArr[v * posStride + 1] : pos.getY(v);
                  if (y < minY) minY = y;
                  if (y > maxY) maxY = y;
                }
              }
            }
          } else {
            for (let k = start; k < lim; k++) {
              const v = idx.getX(k);
              if (v < vCount) {
                keys[v] = key;
                if (bKeys) {
                  const y = posArr ? posArr[v * posStride + 1] : pos.getY(v);
                  if (y < minY) minY = y;
                  if (y > maxY) maxY = y;
                }
              }
            }
          }
        } else {
          const s0 = Math.min(start, vCount), e0 = Math.min(end, vCount);
          keys.fill(key, s0, e0);
          if (bKeys) {
            if (posArr) {
              for (let v = s0; v < e0; v++) {
                const y = posArr[v * posStride + 1];
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
              }
            } else {
              for (let v = s0; v < e0; v++) {
                const y = pos.getY(v);
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
              }
            }
          }
        }
        if (bKeys && Number.isFinite(minY)) {
          bKeys[bCount] = key;
          bMinY[bCount] = minY;
          bMaxY[bCount] = maxY;
          bCount++;
        }
      }
      prevTri = endTri;
    }
    if (metaOut && bCount > 0) {
      metaOut.meta = {
        keys: bCount === bKeys.length ? bKeys : bKeys.subarray(0, bCount),
        minY: bCount === bMinY.length ? bMinY : bMinY.subarray(0, bCount),
        maxY: bCount === bMaxY.length ? bMaxY : bMaxY.subarray(0, bCount),
        isRoof: isRoofMesh,
      };
    }
    return {attributes: {featureKey: {array: keys, itemSize: 1}}};
  }
  if (u.feature?.id != null) {
    const key = crc32(u.feature.id);
    if (metaOut && vCount > 0) {
      let minY = Infinity, maxY = -Infinity;
      if (geometry.boundingBox) {
        minY = geometry.boundingBox.min.y;
        maxY = geometry.boundingBox.max.y;
      } else if (posArr) {
        for (let v = 0; v < vCount; v++) {
          const y = posArr[v * posStride + 1];
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      } else {
        for (let v = 0; v < vCount; v++) {
          const y = pos.getY(v);
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
      if (Number.isFinite(minY)) {
        metaOut.meta = {
          keys: new Uint32Array([key]),
          minY: new Float32Array([minY]),
          maxY: new Float32Array([maxY]),
          isRoof: isRoofMesh,
        };
      }
    }
    return {featureKey: key};
  }
  return undefined;
}

function isRoofMaterial(material) {
  if (!material) return false;
  if (Array.isArray(material)) return material.every((m) => isRoofMaterial(m));
  const key = material.userData?.vtKey ?? material.name ?? '';
  return key === 'fabric:roof' || key.startsWith('shell:');
}

// Capture a lightweight attribute snapshot holding strong refs to the live TypedArrays before Tyaicoon's
// releaseArray() replaces attr.array with a 1-element stub. Allows incremental 0.55 ms/frame GPU packing!
function cloneAttrSnapshot(attr) {
  if (!attr) return null;
  if (attr.isInterleavedBufferAttribute) {
    const arr = attr.data?.array;
    if (!arr) return null;
    const stride = attr.data.stride;
    const offset = attr.offset;
    const itemSize = attr.itemSize;
    const normalized = Boolean(attr.normalized);
    const count = attr.count;
    const div = normalized ? (arr instanceof Int8Array ? 127 : arr instanceof Uint8Array || arr instanceof Uint8ClampedArray ? 255
      : arr instanceof Int16Array ? 32767 : arr instanceof Uint16Array ? 65535 : 1) : 0;
    return {
      isInterleavedBufferAttribute: true,
      count, itemSize, normalized, offset,
      data: {array: arr, stride},
      getComponent(i, c) {
        const v = arr[i * stride + offset + c];
        return div ? Math.max(v / div, -1) : v;
      },
      getX(i) { return this.getComponent(i, 0); },
      getY(i) { return this.getComponent(i, 1); },
      getZ(i) { return this.getComponent(i, 2); },
    };
  }
  const arr = attr.array;
  if (!arr) return null;
  return {
    array: arr,
    count: attr.count,
    itemSize: attr.itemSize,
    normalized: Boolean(attr.normalized),
    isInterleavedBufferAttribute: false,
    getX(i) { return arr[i * attr.itemSize]; },
    getY(i) { return arr[i * attr.itemSize + 1]; },
    getZ(i) { return arr[i * attr.itemSize + 2]; },
  };
}

function snapshotGeometry(geometry) {
  const attrs = geometry?.attributes;
  if (!attrs?.position) return null;
  const pos = cloneAttrSnapshot(attrs.position);
  if (!pos || !(pos.count > 0)) return null;
  const idx = geometry.index ? cloneAttrSnapshot(geometry.index) : null;
  if (geometry.index && (!idx || !(idx.count > 0))) return null;
  return {
    attributes: {
      position: pos,
      normal: cloneAttrSnapshot(attrs.normal),
      uv: cloneAttrSnapshot(attrs.uv),
      color: cloneAttrSnapshot(attrs.color),
    },
    index: idx,
    groups: geometry.groups?.length ? geometry.groups.slice() : [],
    boundingBox: geometry.boundingBox ? geometry.boundingBox.clone() : null,
    boundingSphere: geometry.boundingSphere ? geometry.boundingSphere.clone() : null,
  };
}

// Detect Tyaicoon attributes whose onUploadCallback releases CPU typed arrays (e.g. `this.array = null` or stub).
function customUploadAttrs(geometry) {
  const attrs = geometry.attributes ?? {};
  const list = [geometry.index, attrs.position, attrs.normal, attrs.uv, attrs.color];
  const out = [];
  for (const attr of list) {
    if (!attr) continue;
    const src = attr.isInterleavedBufferAttribute ? attr.data : attr;
    const cb = src?.onUploadCallback;
    if (typeof cb !== 'function') continue;
    if (cb.name !== 'onUploadCallback' || cb.toString().length > 35) out.push(src);
  }
  return out;
}

function hasCustomOnUpload(geometry) {
  return customUploadAttrs(geometry).length > 0;
}

/**
 * Build the engine. Async: it loads the shared WGSL modules and lets passes load theirs.
 * Options beyond the bootstrap contract are for tests: passes, shaderRead, now, win, doc.
 */
export async function createEngine({adapter, device, canvas, context, format, passes, shaderRead, now = () => performance.now(),
  win = globalThis.window, doc = globalThis.document}) {
  context.configure({device, format, alphaMode: 'opaque'});
  const profiler = createGpuProfiler({device});
  const prof = installProfiler(profiler, {win, doc});
  const shaders = createShaderLib(shaderRead ? {read: shaderRead} : undefined);
  await shaders.load();

  // Controllable clock for geometry pool: normal per-frame uploads respect 0.55 ms; synchronous pre-release
  // drains inside engine.upload() hold the clock so Tyaicoon's onUploadCallback never frees unpacked arrays.
  let poolFreezeTime = null;
  const poolNow = () => (poolFreezeTime !== null ? poolFreezeTime : now());

  const maxBufSize = device.limits?.maxBufferSize ?? BANK_MAX_BYTES;
  const pools = {
    geometry: createGeometryPool({
      device,
      now: poolNow,
      uploadBytes: ENGINE_UPLOAD_BYTES_PER_FRAME,
      bankBytesByKind: {VT36: Math.min(maxBufSize, VT36_PREFERRED_BANK_BYTES)},
    }),
    textures: createTextures({device}),
    ground: createGround({device, options: {sliceNear: true}}),
    lights: createLights(),
    renderAssets: createRenderAssets({device, stream: {sliceSkyvis: true}}),
  };
  const sceneSync = createSceneSync({pool: pools.geometry});
  const camera = createCamera();
  const targets = createTargets({device});
  const scene = {
    three: null, camera: null, draws: [], lights: [], sun: null, shadowRefresh: new Set(),
    drawBuffers: null, terrainHeight: null, crownsResident: false, crownsCoverage: null, activeBuildings: null,
  };
  const uniforms = device.createBuffer({
    label: 'vt:frame', size: FRAME_BYTES,
    usage: BUFFER_UNIFORM | BUFFER_COPY_DST | BUFFER_COPY_SRC,
  });
  track('drawlists/frame', FRAME_BYTES);
  const frameData = new ArrayBuffer(FRAME_BYTES);

  // GPU draw-record / instance / origin / massing-owner buffers fed to cull, opaque, shadows, water.
  const gpu = {
    records: null, recordsCap: 0, recordsBytes: 0,
    instances: null, instancesCap: 0, instancesBytes: 0,
    origins: null, originsCap: 0, originsBytes: 0, originsCpu: new Float32Array(0),
    ownerBits: null, ownerBytes: 0,
  };
  let drawGen = 0, lastSynced = null;
  let lastSigRecs = -1, lastSigInsts = -1, lastSigResident = -1, lastSigFirstBV = -1, lastSigLastBV = -1;
  const lastSigBinStart = new Int32Array(BIN.COUNT + 1).fill(-1);
  const prevOriginWorld = new WeakMap(); // Three Object3D -> Float64Array(3) world origin on previous frame

  // Terrain heightfield for 6.5M Medziu_lajos crowns (base.terrain 100 m + live 9.5 m detail tile splatting).
  const terrainState = {
    tex: null, view: null, bytes: 0, width: 0, height: 0,
    bounds: null, minY: -20, maxY: 260,
    baseCols: 0, baseRows: 0, baseHeights: null, // compact 335x343 fallback grid (~450 KB)
    splattedGeos: new WeakSet(),
    frameCenter: [0, 0],
  };

  function sampleBaseFallback(wx, wz) {
    const h = terrainState.baseHeights;
    if (!h || !terrainState.bounds) return 0;
    const [x0, z0, x1, z1] = terrainState.bounds;
    const u = Math.min(1, Math.max(0, (wx - x0) / Math.max(1e-6, x1 - x0)));
    const v = Math.min(1, Math.max(0, (wz - z0) / Math.max(1e-6, z1 - z0)));
    const fx = u * (terrainState.baseCols - 1);
    const fy = v * (terrainState.baseRows - 1);
    const cx0 = Math.floor(fx), cy0 = Math.floor(fy);
    const cx1 = Math.min(cx0 + 1, terrainState.baseCols - 1);
    const cy1 = Math.min(cy0 + 1, terrainState.baseRows - 1);
    const tx = fx - cx0, ty = fy - cy0;
    const r0 = cy0 * terrainState.baseCols, r1 = cy1 * terrainState.baseCols;
    const a = h[r0 + cx0] * (1 - tx) + h[r0 + cx1] * tx;
    const b = h[r1 + cx0] * (1 - tx) + h[r1 + cx1] * tx;
    return a * (1 - ty) + b * ty;
  }

  function installTerrainGrid(baseHeights, cols, rows, bounds) {
    if (!baseHeights || !(cols > 1) || !(rows > 1) || !bounds || typeof device.createTexture !== 'function') return false;
    const spanX = bounds[2] - bounds[0], spanZ = bounds[3] - bounds[1];
    if (!(spanX > 0) || !(spanZ > 0)) return false;

    terrainState.baseCols = cols;
    terrainState.baseRows = rows;
    terrainState.baseHeights = baseHeights;
    terrainState.bounds = bounds;

    // Choose 2048x2048 (~16 m/texel) for city-wide terrain so 9.5 m detail tile splats stay sharp on Gediminas Hill.
    const wantLarge = Math.max(spanX, spanZ) >= 8000 && typeof device.queue?.writeTexture === 'function';
    const maxDim = Math.min(TERRAIN_TEX_MAX_SIZE, device.limits?.maxTextureDimension2D ?? TERRAIN_TEX_MAX_SIZE);
    const texW = wantLarge ? maxDim : cols;
    const texH = wantLarge ? maxDim : rows;

    let uploadData;
    let minY = Infinity, maxY = -Infinity;
    if (texW === cols && texH === rows) {
      uploadData = baseHeights;
      for (let i = 0; i < baseHeights.length; i++) {
        const v = baseHeights[i];
        if (v < minY) minY = v;
        if (v > maxY) maxY = v;
      }
    } else {
      uploadData = new Float32Array(texW * texH);
      const sx = (cols - 1) / (texW - 1);
      const sy = (rows - 1) / (texH - 1);
      for (let y = 0; y < texH; y++) {
        const fy = y * sy;
        const y0 = Math.floor(fy), y1 = y0 < rows - 1 ? y0 + 1 : y0;
        const ty = fy - y0, ity = 1 - ty;
        const r0 = y0 * cols, r1 = y1 * cols, dst = y * texW;
        for (let x = 0; x < texW; x++) {
          const fx = x * sx;
          const x0 = Math.floor(fx), x1 = x0 < cols - 1 ? x0 + 1 : x0;
          const tx = fx - x0;
          const a = baseHeights[r0 + x0] * (1 - tx) + baseHeights[r0 + x1] * tx;
          const b = baseHeights[r1 + x0] * (1 - tx) + baseHeights[r1 + x1] * tx;
          const v = a * ity + b * ty;
          uploadData[dst + x] = v;
          if (v < minY) minY = v;
          if (v > maxY) maxY = v;
        }
      }
    }
    if (!Number.isFinite(minY)) { minY = -20; maxY = 260; }

    if (terrainState.tex) {
      terrainState.tex.destroy?.();
      untrack('ground/terrain-height', terrainState.bytes);
    }
    const tex = device.createTexture({
      label: 'vt:engine:terrain-height',
      size: [texW, texH],
      format: 'r32float',
      usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST,
    });
    const bytes = texW * texH * 4;
    device.queue.writeTexture?.({texture: tex}, uploadData, {bytesPerRow: texW * 4, rowsPerImage: texH}, [texW, texH]);
    track('ground/terrain-height', bytes);

    terrainState.tex = tex;
    terrainState.view = tex.createView();
    terrainState.bytes = bytes;
    terrainState.width = texW;
    terrainState.height = texH;
    terrainState.minY = minY;
    terrainState.maxY = maxY;

    const info = {
      texture: tex, view: terrainState.view, bounds, width: texW, height: texH,
      scaleY: 1, offsetY: 0, minY, maxY,
    };
    scene.terrainHeight = info;
    if (pools.ground) pools.ground.terrainHeight = info;
    crownsPassRef?.setTerrainHeight?.(info);
    return true;
  }

  function extractTerrainFromBaseMesh(mesh) {
    if (terrainState.tex || !mesh?.geometry?.attributes?.position) return false;
    const pos = mesh.geometry.attributes.position;
    const arr = pos.isInterleavedBufferAttribute ? null : pos.array;
    const n = pos.count ?? 0;
    if (!arr || n < 4) return false;
    // Detect row width from first x-wrap (Base terrain is laid out row-major along +X then +Z).
    const z0 = arr[2];
    let cols = 1;
    while (cols < n && Math.abs(arr[cols * 3 + 2] - z0) < 1e-3) cols++;
    if (cols < 2 || (n % cols) !== 0) return false;
    const rows = n / cols;
    if (rows < 2) return false;
    const e = mesh.matrixWorld?.elements;
    const ox = e ? e[12] : 0, oy = e ? e[13] : 0, oz = e ? e[14] : 0;
    const minX = arr[0] + ox, minZ = arr[2] + oz;
    const last = (n - 1) * 3;
    const maxX = arr[last] + ox, maxZ = arr[last + 2] + oz;
    if (!(maxX > minX) || !(maxZ > minZ)) return false;
    const heights = new Float32Array(n);
    // Base terrain vertices are sunk by SINK (~0.08 m) in base-layer.js; add +0.08 to match surface height.
    for (let i = 0; i < n; i++) heights[i] = arr[i * 3 + 1] + oy + 0.08;
    return installTerrainGrid(heights, cols, rows, [minX, minZ, maxX, maxZ]);
  }

  // Refine a ~32x32 sub-rectangle of the GPU heightfield from a detail tile's 9.5 m city_lattice terrain mesh.
  function splatDetailTerrain(geometry, snapshot, object) {
    if (!terrainState.tex || !terrainState.bounds || terrainState.splattedGeos.has(geometry)) return;
    if (!object || object.name === 'Base terrain' || object.userData?.baseLayer) return;
    const matKey = Array.isArray(object.material) ? '' : (object.material?.userData?.vtKey ?? '');
    if (matKey !== 'tile:landcover') return;
    const pos = (snapshot ?? geometry)?.attributes?.position;
    const arr = pos && !pos.isInterleavedBufferAttribute ? pos.array : null;
    const n = pos?.count ?? 0;
    if (!arr || n < 16) return;
    terrainState.splattedGeos.add(geometry);

    const [minX, minZ, maxX, maxZ] = terrainState.bounds;
    const invX = (terrainState.width - 1) / (maxX - minX);
    const invZ = (terrainState.height - 1) / (maxZ - minZ);
    const e = object.matrixWorld?.elements;
    const ox = e ? e[12] : 0, oy = e ? e[13] : 0, oz = e ? e[14] : 0;

    let tx0 = terrainState.width, ty0 = terrainState.height, tx1 = -1, ty1 = -1;
    for (let i = 0; i < n; i++) {
      const ix = Math.round((arr[i * 3] + ox - minX) * invX);
      const iz = Math.round((arr[i * 3 + 2] + oz - minZ) * invZ);
      if (ix < 0 || ix >= terrainState.width || iz < 0 || iz >= terrainState.height) continue;
      if (ix < tx0) tx0 = ix; if (ix > tx1) tx1 = ix;
      if (iz < ty0) ty0 = iz; if (iz > ty1) ty1 = iz;
    }
    if (tx1 < tx0 || ty1 < ty0) return;
    const w = tx1 - tx0 + 1, h = ty1 - ty0 + 1;
    if (w > 128 || h > 128) return; // guard against abnormally huge non-tile meshes

    const sum = new Float32Array(w * h);
    const cnt = new Uint16Array(w * h);
    for (let i = 0; i < n; i++) {
      const ix = Math.round((arr[i * 3] + ox - minX) * invX) - tx0;
      const iz = Math.round((arr[i * 3 + 2] + oz - minZ) * invZ) - ty0;
      if (ix < 0 || ix >= w || iz < 0 || iz >= h) continue;
      const k = iz * w + ix;
      sum[k] += arr[i * 3 + 1] + oy;
      cnt[k]++;
    }
    const stepX = (maxX - minX) / (terrainState.width - 1);
    const stepZ = (maxZ - minZ) / (terrainState.height - 1);
    for (let iz = 0; iz < h; iz++) {
      for (let ix = 0; ix < w; ix++) {
        const k = iz * w + ix;
        if (cnt[k] > 0) sum[k] /= cnt[k];
        else sum[k] = sampleBaseFallback(minX + (tx0 + ix) * stepX, minZ + (ty0 + iz) * stepZ);
      }
    }
    device.queue.writeTexture?.(
      {texture: terrainState.tex, origin: [tx0, ty0, 0]},
      sum,
      {bytesPerRow: w * 4, rowsPerImage: h},
      [w, h],
    );
  }

  const MIN_BUF_CAP = {records: 2048 * DRAW_RECORD_BYTES, instances: 32768 * INSTANCE_BYTES, origins: 512 * ORIGIN_BYTES};
  function growBuf(key, label, needBytes) {
    const capKey = `${key}Cap`, bytesKey = `${key}Bytes`;
    if (gpu[key] && needBytes <= gpu[capKey]) return false;
    if (gpu[key]) { gpu[key].destroy?.(); untrack(label, gpu[bytesKey]); }
    const floor = MIN_BUF_CAP[key] ?? 256;
    const cap = Math.max(floor, 2 ** Math.ceil(Math.log2(Math.max(1, needBytes))));
    gpu[key] = device.createBuffer({label: `vt:${label}`, size: cap, usage: BUFFER_STORAGE | BUFFER_COPY_DST});
    gpu[capKey] = cap;
    gpu[bytesKey] = cap;
    track(label, cap);
    return true;
  }

  function ensureOwnerBuf(words) {
    const need = Math.max((OWNER_HEADER_WORDS + 1) * 4, words.byteLength);
    if (!gpu.ownerBits || need > gpu.ownerBytes) {
      if (gpu.ownerBits) { gpu.ownerBits.destroy?.(); untrack('drawlists/owner-bits', gpu.ownerBytes); }
      const size = Math.max(64, 2 ** Math.ceil(Math.log2(need)));
      gpu.ownerBits = device.createBuffer({label: 'vt:owner-bits', size, usage: BUFFER_STORAGE | BUFFER_COPY_DST});
      gpu.ownerBytes = size;
      track('drawlists/owner-bits', size);
      drawGen++;
    }
    device.queue.writeBuffer(gpu.ownerBits, 0, words);
  }

  // Massing live-uniform probe (owner leaf mask & night state), cached group refs (ZERO per-frame scene walk!).
  let massUniforms = null, massThree = null, massGroup = null, lastLeafVersion = -1;
  let distantLampsLoaded = false, skyDomeSun = null, skyThree = null, baseTerrainMesh = null;

  function findDirectChild(parent, name) {
    const ch = parent?.children;
    if (!ch) return null;
    for (let i = 0; i < ch.length; i++) if (ch[i]?.name === name) return ch[i];
    return null;
  }

  function probeSceneExtras(threeScene) {
    if (!threeScene) return;
    if (skyThree !== threeScene) {
      skyThree = threeScene;
      const dome = findDirectChild(threeScene, 'Sky dome') ?? threeScene.getObjectByName?.('Sky dome');
      skyDomeSun = dome?.material?.uniforms?.sunDirection ?? null;
      baseTerrainMesh = null;
    }
    if (massThree !== threeScene) {
      massThree = threeScene;
      massGroup = null;
      massUniforms = null;
      lastLeafVersion = -1;
      distantLampsLoaded = false;
    }
    if (!terrainState.tex && !baseTerrainMesh) {
      const baseGroup = findDirectChild(threeScene, 'Base layer (L0)');
      const bm = baseGroup ? findDirectChild(baseGroup, 'Base terrain') : findDirectChild(threeScene, 'Base terrain');
      if (bm) {
        baseTerrainMesh = bm;
        extractTerrainFromBaseMesh(bm);
      }
    }
    if (!massGroup || massGroup.parent !== threeScene) {
      massGroup = findDirectChild(threeScene, 'City massing (M)');
      if (!massGroup) return;
    }
    if (!massUniforms) {
      const ch = massGroup.children ?? [];
      for (let i = 0; i < ch.length; i++) {
        const child = ch[i];
        const mat = child.material;
        if (mat?.uniforms?.massLeaves) { massUniforms = mat.uniforms; break; }
        if (typeof mat?.onBeforeCompile === 'function' && (mat.name?.startsWith?.('massing') || child.userData?.massing)) {
          try {
            const probe = {uniforms: {}, vertexShader: '', fragmentShader: ''};
            mat.onBeforeCompile(probe, null);
            if (probe.uniforms.massLeaves) { massUniforms = probe.uniforms; break; }
          } catch {}
        }
      }
    }
    if (!distantLampsLoaded) {
      const pts = findDirectChild(massGroup, 'Distant street lights');
      const posAttr = pts?.geometry?.attributes?.position;
      const arr = posAttr?.data?.array ?? posAttr?.array;
      if (arr instanceof Int16Array && arr.length >= 4 && (arr.length % 4) === 0) {
        try {
          const count = arr.length / 4;
          const bytes = arr.byteOffset === 0 && arr.byteLength === arr.buffer.byteLength
            ? arr.buffer : arr.buffer.slice(arr.byteOffset, arr.byteOffset + arr.byteLength);
          const leafSize = massUniforms?.massLeaf?.value ?? 500;
          pools.lights.loadDistantLamps(bytes, count, {leafSize});
          distantLampsLoaded = true;
        } catch {}
      }
    }
    const leafTex = massUniforms?.massLeaves?.value;
    const leafData = leafTex?.image?.data;
    if (leafData && leafTex.version !== lastLeafVersion) {
      lastLeafVersion = leafTex.version;
      const r = massUniforms.massLeafRect?.value;
      const f = massUniforms.massFrame?.value;
      if (f) terrainState.frameCenter = [f.x, f.y];
      const words = packOwnerBits({
        frame: f ? [f.x, f.y] : [0, 0],
        chunkSize: massUniforms.massChunk?.value ?? 2000,
        leafSize: massUniforms.massLeaf?.value ?? 500,
        rect: r ? [r.x, r.y, r.z, r.w] : [0, 0, leafTex.image.width ?? 0, leafTex.image.height ?? 0],
        data: leafData,
      });
      ensureOwnerBuf(words);
    }
  }

  // Captured CPU attribute snapshots for geometries with Tyaicoon custom onUploadCallback (releaseArray).
  // After frame 0, geometries NEVER stall with synchronous drainEntry() — they queue with `sourceGeometry`
  // under a strict <= 0.8 ms/frame budget and upload incrementally inside pool.update() (<= 0.55 ms / 4 MiB).
  const deferredSnapshots = new WeakMap(); // BufferGeometry -> snapshotGeometry
  const rejectedGeos = new WeakSet();      // geometries that cannot be enqueued (avoid infinite per-frame retries)
  const buildingMetaByGeo = new WeakMap(); // BufferGeometry -> {keys: Uint32Array, minY, maxY, isRoof}

  // Drain a geometry to resident (used ONLY on cold-start frame 0 when custom onUploadCallback would free arrays).
  function drainEntry(entry) {
    poolFreezeTime = now();
    try {
      for (let guard = 0; guard < 256 && entry.state !== 'resident' && entry.state !== 'released' && entry.state !== 'retiring'; guard++) {
        const res = pools.geometry.update({camera: entry.center, uploadMs: 1000, uploadBytes: 256 * 1024 * 1024});
        if (!res.steps && !res.completed) break;
      }
    } finally {
      poolFreezeTime = null;
    }
  }

  function stashDeferredSnapshot(geometry) {
    if (deferredSnapshots.has(geometry)) return true;
    const snap = snapshotGeometry(geometry);
    if (!snap) return false;
    deferredSnapshots.set(geometry, snap);
    const drop = () => { deferredSnapshots.delete(geometry); geometry.removeEventListener?.('dispose', drop); };
    geometry.addEventListener?.('dispose', drop);
    return true;
  }

  function enqueueGeometry(geometry, object) {
    const existing = pools.geometry.get(geometry);
    if (existing) return existing;
    if (rejectedGeos.has(geometry)) return null;
    const snap = deferredSnapshots.get(geometry) ?? null;
    const src = snap ?? geometry;
    const pos = src?.attributes?.position;
    if (!pos || !(pos.count > 0)) { rejectedGeos.add(geometry); return null; }
    const posArr = pos.isInterleavedBufferAttribute ? pos.data?.array : pos.array;
    if (!posArr) { rejectedGeos.add(geometry); return null; }
    const idx = src.index;
    if (idx) {
      const idxArr = idx.isInterleavedBufferAttribute ? idx.data?.array : idx.array;
      if (!idxArr || !(idx.count > 0)) { rejectedGeos.add(geometry); return null; }
    }
    const metaBox = {meta: null};
    const keyOpts = featureKeysFor(src, object, metaBox);
    if (metaBox.meta) {
      buildingMetaByGeo.set(geometry, metaBox.meta);
      registerBuildingMesh(geometry, object, metaBox.meta);
    }
    splatDetailTerrain(geometry, snap, object);

    const opts = snap ? {...(keyOpts ?? {}), sourceGeometry: snap} : (keyOpts ?? {});
    if (snap) deferredSnapshots.delete(geometry);
    try {
      const res = pools.geometry.request(geometry, opts);
      if (!res) rejectedGeos.add(geometry);
      return res;
    } catch {
      rejectedGeos.add(geometry);
      return null;
    }
  }

  function uploadGeometry(geometry, object) {
    if (!geometry?.attributes?.position || object?.isPoints) return;
    if (pools.geometry.get(geometry)) return;

    const custom = hasCustomOnUpload(geometry);
    // Proxy pre-uploads (gpu-upload.js: drawRange.count === 0 or unparented dummy Mesh without userData)
    // lack userData.entries/ends and material keys; live frames (frameIndex > 0) must NEVER stall with
    // synchronous drainEntry. Capture the live TypedArrays before Tyaicoon's releaseArray() replaces
    // attr.array with a 1-element stub, then enqueue with the real Mesh inside syncDraws.
    const isProxy = !object?.parent || geometry.drawRange?.count === 0;
    if (custom && (isProxy || frameIndex > 0)) {
      stashDeferredSnapshot(geometry);
      return;
    }
    if (isProxy || frameIndex > 0) {
      return;
    }
    // Cold-start frame 0 with a real scene Mesh: pack immediately; drain only if custom onUploadCallback frees arrays.
    const entry = enqueueGeometry(geometry, object);
    if (entry && entry.state !== 'resident' && custom) drainEntry(entry);
  }

  // Persistent static arena for large static InstancedMeshes (> 16 instances: trees, crowns, leaf sprays, poles),
  // plus static non-instanced tile/massing meshes (buildings, roads, ground) so their instances upload ONCE.
  const MAX_STATIC_INSTANCES = 750_000;
  const MAX_DEFER_MS_PER_FRAME = 0.7;
  const MAX_ENQUEUE_PER_FRAME = 6;
  const EMPTY_SYNC_SCENE = {children: [], add() {}};
  let instCache = new WeakMap();
  let staticMeshCache = new WeakMap();
  let staticInstNext = 0, staticOrigNext = 0;
  let staticOriginMap = new Map();

  const dynamicCache = new WeakMap();
  function isDynamicObject(obj) {
    let hit = dynamicCache.get(obj);
    if (hit !== undefined) return hit;
    hit = false;
    for (let o = obj; o; o = o.parent) {
      const n = o.name;
      if (!n) continue;
      if (n.startsWith('Road traffic') || n.startsWith('Far road traffic') || n.startsWith('Far traffic')
          || n.startsWith('Scheduled ') || n === 'Pedestrians on crossings'
          || n === 'transit shadow stand-ins' || n === 'Fountains') {
        hit = true;
        break;
      }
    }
    dynamicCache.set(obj, hit);
    return hit;
  }

  const vegCache = new WeakMap();
  function isVegetationObject(obj) {
    let hit = vegCache.get(obj);
    if (hit !== undefined) return hit;
    hit = false;
    for (let o = obj; o; o = o.parent) {
      if (o.name === 'Vegetation') { hit = true; break; }
    }
    vegCache.set(obj, hit);
    return hit;
  }

  let staticOriginsWorld = new Float64Array(3 * 256);
  let staticDirtyUploads = [];
  let mergeRecBuf = new ArrayBuffer(DRAW_RECORD_BYTES * 256);
  let mergeInstBuf = new ArrayBuffer(INSTANCE_BYTES * 256);
  let mergeOrigins = new Float64Array(3 * 256);
  const ensureBuf = (buf, need) => {
    if (need <= buf.byteLength) return buf;
    let sz = buf.byteLength;
    while (sz < need) sz *= 2;
    const next = new ArrayBuffer(sz);
    new Uint8Array(next).set(new Uint8Array(buf));
    return next;
  };
  const ensureOrig = (arr, needFloats) => {
    if (needFloats <= arr.length) return arr;
    let len = arr.length;
    while (len < needFloats) len *= 2;
    const next = new Float64Array(len);
    next.set(arr);
    return next;
  };
  function allocStaticOrigin(ox, oy, oz) {
    const key = `${ox},${oy},${oz}`;
    const existing = staticOriginMap.get(key);
    if (existing !== undefined) return existing;
    const idx = staticOrigNext++;
    staticOriginsWorld = ensureOrig(staticOriginsWorld, staticOrigNext * 3);
    staticOriginsWorld[idx * 3] = ox;
    staticOriginsWorld[idx * 3 + 1] = oy;
    staticOriginsWorld[idx * 3 + 2] = oz;
    staticOriginMap.set(key, idx);
    return idx;
  }

  function resetStaticArena() {
    instCache = new WeakMap();
    staticMeshCache = new WeakMap();
    staticInstNext = 0;
    staticOrigNext = 0;
    staticOriginMap = new Map();
    staticDirtyUploads = [];
    lastDynInstWords = 0;
    lastDynInstBase = -1;
  }

  function materialVisMask(mat) {
    if (!Array.isArray(mat)) return mat?.visible !== false ? 1 : 0;
    let mask = 0;
    for (let i = 0; i < mat.length && i < 30; i++) {
      if (mat[i]?.visible !== false) mask |= (1 << i);
    }
    return mask;
  }

  function computeExtraFlag(d) {
    if (d.bin === BIN.VM16_MASSING) {
      const mn = d.material?.name ?? '';
      if (mn === 'massing ground' || mn === 'massing canopy' || d.material?.defines?.MASS_GROUND !== undefined) {
        return OP_FLAG.MASS_GROUND;
      }
    } else if (d.bin === BIN.FOLIAGE) {
      const on = d.object?.name ?? '';
      if (on.endsWith(' impostors')) return LOD_KIND.IMPOSTOR << LOD_KIND_SHIFT;
      if (on.endsWith(' leaf sprays')) return LOD_KIND.CARDS << LOD_KIND_SHIFT;
    } else if (d.bin === BIN.WATER) {
      if (d.object && d.object.bin !== BIN.WATER) d.object.bin = BIN.WATER;
    } else if (d.object?.name === 'Base terrain' || d.object?.userData?.baseLayer) {
      return OP_FLAG.BASE_TERRAIN;
    }
    return 0;
  }

  const singleDrawArg = [null];

  function getCachedInstanced(obj, entry, threeCamera, facade) {
    const e = obj.matrixWorld.elements;
    const imVer = obj.instanceMatrix?.version ?? 0;
    const icVer = obj.instanceColor?.version ?? -1;
    const matVis = materialVisMask(obj.material);
    const hit = instCache.get(obj);
    if (hit && hit.count === obj.count && hit.imVer === imVer && hit.icVer === icVer
        && hit.baseVertex === entry.baseVertex && hit.firstIndex === entry.firstIndex && hit.matVis === matVis
        && hit.e12 === e[12] && hit.e13 === e[13] && hit.e14 === e[14]
        && hit.e0 === e[0] && hit.e5 === e[5] && hit.e10 === e[10]) {
      return hit;
    }
    // Self-learning dynamic demotion: if an InstancedMesh mutates count/matrix > 2 times (e.g. Vegetation LOD),
    // promote it to fastDraws so it never leaks static arena slots or triggers rebuild spikes.
    if (hit && hit.baseVertex === entry.baseVertex && hit.firstIndex === entry.firstIndex) {
      hit.misses = (hit.misses ?? 0) + 1;
      if (hit.misses >= 2) {
        dynamicCache.set(obj, true);
        instCache.delete(obj);
        return null;
      }
    }

    singleDrawArg[0] = obj;
    const s = sceneSync.frame(EMPTY_SYNC_SCENE, threeCamera, {draws: singleDrawArg, renderer: facade ?? null});
    const recCount = s.recordCount, instCount = s.instanceCount;
    let instBase, instCap;
    if (hit && instCount <= hit.instCap) {
      instBase = hit.instBase; instCap = hit.instCap;
    } else {
      instBase = staticInstNext; instCap = instCount; staticInstNext += instCount;
    }

    const records = new Uint8Array(s.records.slice(0, recCount * DRAW_RECORD_BYTES));
    const instances = new Uint8Array(s.instances.slice(0, instCount * INSTANCE_BYTES));
    const recU32 = new Uint32Array(records.buffer);
    const instU32 = new Uint32Array(instances.buffer);
    const NO_INST = WGSL_CONSTANTS.NO_INSTANCE;

    // Pre-patch permanent deduplicated originIndex, prevOrigin, firstInst, and extra slotFlags once per mesh load.
    for (let r = 0; r < recCount; r++) {
      const localFirst = recU32[r * 16 + 8];
      const localCount = recU32[r * 16 + 9];
      const origIdx = allocStaticOrigin(s.origins[r * 3], s.origins[r * 3 + 1], s.origins[r * 3 + 2]);
      recU32[r * 16 + 4] = origIdx;
      recU32[r * 16 + 8] = localFirst === NO_INST ? NO_INST : instBase + localFirst;
      recU32[r * 16 + 14] = origIdx;
      const extra = computeExtraFlag(s.draws[r]);
      if (extra) recU32[r * 16 + 11] = (recU32[r * 16 + 11] | extra) >>> 0;
      if (localFirst !== NO_INST) {
        for (let k = 0; k < localCount; k++) instU32[(localFirst + k) * 16 + 12] = origIdx;
      }
    }

    if (instCount > 0) {
      mergeInstBuf = ensureBuf(mergeInstBuf, (instBase + instCount) * INSTANCE_BYTES);
      new Uint8Array(mergeInstBuf).set(instances, instBase * INSTANCE_BYTES);
    }

    const entryObj = {
      count: obj.count, imVer, icVer, baseVertex: entry.baseVertex, firstIndex: entry.firstIndex, matVis,
      e0: e[0], e5: e[5], e10: e[10], e12: e[12], e13: e[13], e14: e[14],
      instBase, instCap, misses: hit?.misses ?? 0,
      recordCount: recCount, instanceCount: instCount,
      isFoliage: recCount > 0 && s.binStart[BIN.FOLIAGE + 1] > s.binStart[BIN.FOLIAGE],
      cx: recCount > 0 ? s.origins[0] + (obj.boundingSphere?.center?.x ?? 0) : e[12],
      cz: recCount > 0 ? s.origins[2] + (obj.boundingSphere?.center?.z ?? 0) : e[14],
      records, instances, draws: s.draws.slice(), binStart: new Uint32Array(s.binStart),
    };
    instCache.set(obj, entryObj);
    if (instCount > 0) staticDirtyUploads.push(entryObj);
    return entryObj;
  }

  // Zero-alloc per-object cache for static non-instanced meshes (buildings, roads, plazas, massing, terrain).
  function getCachedStaticMesh(obj, entry, threeCamera, facade) {
    const e = obj.matrixWorld.elements;
    const matVis = materialVisMask(obj.material);
    const dr = obj.geometry.drawRange;
    const drStart = dr?.start ?? 0, drCount = dr?.count ?? -1;
    const matColor = !Array.isArray(obj.material) && obj.material?.color ? obj.material.color.getHex() : -1;
    const hit = staticMeshCache.get(obj);
    if (hit && hit.baseVertex === entry.baseVertex && hit.firstIndex === entry.firstIndex && hit.matVis === matVis
        && hit.drStart === drStart && hit.drCount === drCount && hit.matColor === matColor
        && hit.e12 === e[12] && hit.e13 === e[13] && hit.e14 === e[14]
        && hit.e0 === e[0] && hit.e5 === e[5] && hit.e10 === e[10]) {
      return hit;
    }
    if (hit && hit.baseVertex === entry.baseVertex && hit.firstIndex === entry.firstIndex) {
      hit.misses = (hit.misses ?? 0) + 1;
      if (hit.misses >= 2) {
        dynamicCache.set(obj, true);
        staticMeshCache.delete(obj);
        return null;
      }
    }

    singleDrawArg[0] = obj;
    const s = sceneSync.frame(EMPTY_SYNC_SCENE, threeCamera, {draws: singleDrawArg, renderer: facade ?? null});
    const recCount = s.recordCount, instCount = s.instanceCount;
    const hasWire = recCount > 0 && s.draws.some((d) => d.slot === SLOT['wire']);
    const records = recCount ? new Uint8Array(s.records.slice(0, recCount * DRAW_RECORD_BYTES)) : null;
    const instances = instCount ? new Uint8Array(s.instances.slice(0, instCount * INSTANCE_BYTES)) : null;
    const recU32 = records ? new Uint32Array(records.buffer) : null;
    const instU32 = instances ? new Uint32Array(instances.buffer) : null;
    const NO_INST = WGSL_CONSTANTS.NO_INSTANCE;

    let instBase = 0, instCap = 0;
    if (!hasWire && recCount > 0) {
      if (hit && instCount <= hit.instCap && hit.inArena) {
        instBase = hit.instBase; instCap = hit.instCap;
      } else {
        instBase = staticInstNext; instCap = instCount; staticInstNext += instCount;
      }
      for (let r = 0; r < recCount; r++) {
        const localFirst = recU32[r * 16 + 8];
        const localCount = recU32[r * 16 + 9];
        const origIdx = allocStaticOrigin(s.origins[r * 3], s.origins[r * 3 + 1], s.origins[r * 3 + 2]);
        recU32[r * 16 + 4] = origIdx;
        recU32[r * 16 + 8] = localFirst === NO_INST ? NO_INST : instBase + localFirst;
        recU32[r * 16 + 14] = origIdx;
        const extra = computeExtraFlag(s.draws[r]);
        if (extra) recU32[r * 16 + 11] = (recU32[r * 16 + 11] | extra) >>> 0;
        if (localFirst !== NO_INST && instU32) {
          for (let k = 0; k < localCount; k++) instU32[(localFirst + k) * 16 + 12] = origIdx;
        }
      }
      if (instCount > 0) {
        mergeInstBuf = ensureBuf(mergeInstBuf, (instBase + instCount) * INSTANCE_BYTES);
        new Uint8Array(mergeInstBuf).set(instances, instBase * INSTANCE_BYTES);
      }
    }
    const bs = obj.geometry.boundingSphere;
    const entryObj = {
      baseVertex: entry.baseVertex, firstIndex: entry.firstIndex, matVis, drStart, drCount, matColor,
      e0: e[0], e5: e[5], e10: e[10], e12: e[12], e13: e[13], e14: e[14], misses: hit?.misses ?? 0,
      instBase, instCap, inArena: !hasWire && recCount > 0,
      recordCount: recCount, instanceCount: instCount,
      isFoliage: recCount > 0 && s.binStart[BIN.FOLIAGE + 1] > s.binStart[BIN.FOLIAGE],
      hasWire,
      cx: e[12] + (bs?.center?.x ?? 0),
      cz: e[14] + (bs?.center?.z ?? 0),
      records, instances, recU32, draws: s.draws.slice(), binStart: new Uint32Array(s.binStart),
    };
    staticMeshCache.set(obj, entryObj);
    if (!hasWire && instCount > 0) staticDirtyUploads.push(entryObj);
    return entryObj;
  }

  // Crowns resident chunk coverage (exposes scene.crownsResident & suppresses overlapping Tyaicoon blob trees).
  let crownsPassRef = null;
  let lastCrownsVer = -1, lastCrownsArch = false;
  const crownChunkSet = new Set();
  let crownChunkSizeM = 2000;

  function syncCrownsCoverage() {
    const crownsApi = pools.renderAssets?.crowns ?? null;
    const ver = crownsApi?.version ?? -1;
    const archReady = Boolean(crownsPassRef?.archetypesReady);
    if (ver === lastCrownsVer && archReady === lastCrownsArch && scene.crownsCoverage) return;
    lastCrownsVer = ver;
    lastCrownsArch = archReady;
    crownChunkSet.clear();
    const chunks = crownsApi?.getResidentChunks?.() ?? [];
    crownChunkSizeM = crownsApi?.chunkSizeM ?? 2000;
    for (let i = 0; i < chunks.length; i++) {
      crownChunkSet.add(`${chunks[i].column},${chunks[i].row}`);
    }
    const resident = chunks.length > 0;
    scene.crownsResident = resident;
    scene.crownsCoverage = {
      version: ver,
      count: chunks.length,
      chunkSizeM: crownChunkSizeM,
      archetypesReady: archReady,
      contains(x, z) {
        if (!crownChunkSet.size) return false;
        const col = Math.floor(x / crownChunkSizeM);
        const row = Math.floor(z / crownChunkSizeM);
        return crownChunkSet.has(`${col},${row}`);
      },
    };
  }

  // Incremental resident detail-building elevation registry (updated ONLY on tile load/dispose — ZERO per-frame work!).
  const registeredBuildingGeos = new Map(); // BufferGeometry -> {wy, meta}
  let activeBuildingsVer = 0;
  let activeBuildingsDirty = false;
  const activeBuildingsMap = new Map();

  function registerBuildingMesh(geometry, object, meta) {
    if (registeredBuildingGeos.has(geometry)) return;
    const wy = object?.matrixWorld?.elements?.[13] ?? 0;
    registeredBuildingGeos.set(geometry, {wy, meta});
    const {keys, minY, maxY, isRoof} = meta;
    for (let k = 0; k < keys.length; k++) {
      const fkey = keys[k];
      const lo = minY[k] + wy;
      const hi = maxY[k] + wy;
      // rec = [wallBaseY (lowest vertex), wallTopY (highest wall/building vertex), hasWall]
      let rec = activeBuildingsMap.get(fkey);
      if (!rec) {
        rec = [lo, hi, isRoof ? 0 : 1];
        activeBuildingsMap.set(fkey, rec);
      } else {
        if (lo < rec[0]) rec[0] = lo;
        if (hi > rec[1]) rec[1] = hi;
        if (!isRoof) rec[2] = 1;
      }
    }
    activeBuildingsVer++;
    scene.activeBuildings = {version: activeBuildingsVer, count: activeBuildingsMap.size, map: activeBuildingsMap};
    const onDispose = () => {
      geometry.removeEventListener?.('dispose', onDispose);
      if (registeredBuildingGeos.delete(geometry)) activeBuildingsDirty = true;
    };
    geometry.addEventListener?.('dispose', onDispose);
  }

  let lastBuildingFlushFrame = -100;
  function flushDisposedBuildings(idle = false) {
    if (!activeBuildingsDirty) return;
    if (!idle && frameIndex - lastBuildingFlushFrame < 30) return;
    lastBuildingFlushFrame = frameIndex;
    activeBuildingsDirty = false;
    activeBuildingsMap.clear();
    for (const {wy, meta} of registeredBuildingGeos.values()) {
      const {keys, minY, maxY, isRoof} = meta;
      for (let k = 0; k < keys.length; k++) {
        const fkey = keys[k];
        const lo = minY[k] + wy;
        const hi = maxY[k] + wy;
        let rec = activeBuildingsMap.get(fkey);
        if (!rec) {
          rec = [lo, hi, isRoof ? 0 : 1];
          activeBuildingsMap.set(fkey, rec);
        } else {
          if (lo < rec[0]) rec[0] = lo;
          if (hi > rec[1]) rec[1] = hi;
          if (!isRoof) rec[2] = 1;
        }
      }
    }
    activeBuildingsVer++;
    scene.activeBuildings = {version: activeBuildingsVer, count: activeBuildingsMap.size, map: activeBuildingsMap};
  }

  // Reusable per-frame scratch arrays (zero GC churn inside syncDraws).
  const fastDraws = [];
  const cachedInstList = [];
  const cachedStaticByBin = Array.from({length: BIN.COUNT}, () => []);
  const mergedDrawsScratch = [];
  const mergedFastDrawsScratch = [];
  const mergedBinStart = new Uint32Array(BIN.COUNT + 1);
  const EMPTY_ORIGINS = new Float64Array(0);
  const EMPTY_BIN_START = new Uint32Array(BIN.COUNT + 1);
  let deferredDrawsPending = 0;

  function syncDraws(threeScene, threeCamera, draws, facade, {idle = false} = {}) {
    syncCrownsCoverage();
    flushDisposedBuildings();
    deferredDrawsPending = 0;
    if (!draws.length) {
      return sceneSync.frame(threeScene, threeCamera, {renderer: facade ?? null});
    }
    if (staticInstNext > MAX_STATIC_INSTANCES) resetStaticArena();

    let enqueueMs = 0;
    const coldStart = !lastSynced || lastSynced.recordCount === 0;
    const maxEnq = idle ? 16 : MAX_ENQUEUE_PER_FRAME;
    const maxDeferMs = idle ? 1.5 : MAX_DEFER_MS_PER_FRAME;
    const suppressTrees = Boolean(scene.crownsResident && scene.crownsCoverage?.archetypesReady);
    fastDraws.length = 0;
    cachedInstList.length = 0;
    let staticRecs = 0, staticInsts = 0, enqueuedThisFrame = 0;
    for (let b = 0; b < BIN.COUNT; b++) cachedStaticByBin[b].length = 0;

    for (let i = 0; i < draws.length; i++) {
      const obj = draws[i];
      if (!obj || obj.name === 'Tile edge skirt') continue;
      const geo = obj.geometry;
      if (!geo) continue;

      // Early skip covered synthetic Tyaicoon vegetation (including synthetic Tree pits) BEFORE enqueueing/packing!
      if (suppressTrees && isVegetationObject(obj)) {
        if (scene.crownsCoverage.count >= 4) continue;
        const e = obj.matrixWorld.elements;
        const bs = (obj.isInstancedMesh ? obj.boundingSphere : null) ?? geo.boundingSphere;
        const cx = e[12] + (bs?.center?.x ?? 0);
        const cz = e[14] + (bs?.center?.z ?? 0);
        if (scene.crownsCoverage.contains(cx, cz)) continue;
      }

      let entry = pools.geometry.get(geo);
      if (!entry) {
        if (rejectedGeos.has(geo)) continue;
        if (coldStart || (enqueuedThisFrame < maxEnq && enqueueMs < maxDeferMs)) {
          const tE = now();
          entry = enqueueGeometry(geo, obj);
          if (entry && coldStart && entry.state !== 'resident' && hasCustomOnUpload(geo)) drainEntry(entry);
          enqueueMs += now() - tE;
          enqueuedThisFrame++;
        } else {
          deferredDrawsPending++;
          continue;
        }
      } else if (!registeredBuildingGeos.has(geo) && (obj.userData?.entries || obj.userData?.feature?.id != null)) {
        const metaBox = {meta: null};
        featureKeysFor(deferredSnapshots.get(geo) ?? geo, obj, metaBox);
        if (metaBox.meta) {
          buildingMetaByGeo.set(geo, metaBox.meta);
          registerBuildingMesh(geo, obj, metaBox.meta);
        }
      }
      if (!entry || entry.state !== 'resident') {
        if (entry) deferredDrawsPending++;
        if (coldStart) fastDraws.push(obj);
        continue;
      }

      if (obj.isInstancedMesh && obj.count > 0 && !isDynamicObject(obj)) {
        const cached = getCachedInstanced(obj, entry, threeCamera, facade);
        if (!cached) { fastDraws.push(obj); continue; }
        if (cached.recordCount > 0) cachedInstList.push(cached);
        continue;
      }
      if (!obj.isInstancedMesh && !isDynamicObject(obj)) {
        const cached = getCachedStaticMesh(obj, entry, threeCamera, facade);
        if (!cached) { fastDraws.push(obj); continue; }
        if (cached.recordCount > 0) {
          if (cached.hasWire) {
            fastDraws.push(obj); // let sceneSync keep overhead trolley wire polylines updated
            continue;
          }
          staticRecs += cached.recordCount;
          staticInsts += cached.instanceCount;
          // Fast single-bin bucketing (99.9% of static meshes have 1 bin) avoids 6xN inner scans!
          for (let b = 0; b < BIN.COUNT; b++) {
            if (cached.binStart[b + 1] > cached.binStart[b]) cachedStaticByBin[b].push(cached);
          }
        }
        continue;
      }
      fastDraws.push(obj);
    }

    const fast = fastDraws.length
      ? sceneSync.frame(EMPTY_SYNC_SCENE, threeCamera, {draws: fastDraws, renderer: facade ?? null})
      : {
          records: mergeRecBuf, recordCount: 0, instances: mergeInstBuf, instanceCount: 0,
          origins: EMPTY_ORIGINS, binStart: EMPTY_BIN_START, draws: [], skipped: {}, transit: null,
        };

    if (!cachedInstList.length && staticRecs === 0) {
      patchRecordFlags(fast);
      return fast;
    }

    // Patch flags only on the small dynamic `fast` subset (cached entries already have flags pre-patched!).
    if (fast.recordCount > 0) patchRecordFlags(fast);

    let instArenaRecs = 0;
    for (let c = 0; c < cachedInstList.length; c++) instArenaRecs += cachedInstList[c].recordCount;
    const tailRecs = fast.recordCount;
    const totalRecs = instArenaRecs + staticRecs + tailRecs;
    const totalInsts = staticInstNext + fast.instanceCount;
    mergeRecBuf = ensureBuf(mergeRecBuf, Math.max(1, totalRecs) * DRAW_RECORD_BYTES);
    mergeInstBuf = ensureBuf(mergeInstBuf, Math.max(1, totalInsts) * INSTANCE_BYTES);
    mergeOrigins = ensureOrig(mergeOrigins, Math.max(1, tailRecs) * 3);

    const recU8 = new Uint8Array(mergeRecBuf);
    const recU32 = new Uint32Array(mergeRecBuf);
    const instU32 = new Uint32Array(mergeInstBuf);
    const fastRecU32 = fast.recordCount ? new Uint32Array(fast.records, 0, fast.recordCount * 16) : null;
    const fastInstU32 = fast.instanceCount ? new Uint32Array(fast.instances, 0, fast.instanceCount * 16) : null;

    mergedDrawsScratch.length = totalRecs;
    mergedFastDrawsScratch.length = tailRecs;
    const NO_INST = WGSL_CONSTANTS.NO_INSTANCE;

    let at = 0;
    let tailOrigAt = 0;
    let tailInstAt = staticInstNext;
    for (let b = 0; b < BIN.COUNT; b++) {
      mergedBinStart[b] = at;
      // 1. Static large InstancedMeshes (already patched with permanent static arena indices).
      for (let ci = 0; ci < cachedInstList.length; ci++) {
        const c = cachedInstList[ci];
        const s0 = c.binStart[b], s1 = c.binStart[b + 1];
        if (s1 <= s0) continue;
        recU8.set(c.records.subarray(s0 * DRAW_RECORD_BYTES, s1 * DRAW_RECORD_BYTES), at * DRAW_RECORD_BYTES);
        for (let r = s0; r < s1; r++) mergedDrawsScratch[at++] = c.draws[r];
      }
      // 2. Cached static non-instanced meshes (already patched with permanent static arena indices — zero per-frame instance upload!).
      const sList = cachedStaticByBin[b];
      for (let ci = 0; ci < sList.length; ci++) {
        const c = sList[ci];
        const s0 = c.binStart[b], s1 = c.binStart[b + 1];
        const cRec = c.recU32;
        for (let r = s0; r < s1; r++) {
          const srcR = r * 16, dstR = at * 16;
          for (let w = 0; w < 16; w++) recU32[dstR + w] = cRec[srcR + w];
          mergedDrawsScratch[at++] = c.draws[r];
        }
      }
      // 3. Dynamic draws from sceneSync.
      const fs0 = fast.binStart[b], fs1 = fast.binStart[b + 1];
      for (let r = fs0; r < fs1; r++) {
        const srcR = r * 16, dstR = at * 16;
        for (let w = 0; w < 16; w++) recU32[dstR + w] = fastRecU32[srcR + w];
        const localFirst = fastRecU32[srcR + 8];
        const localCount = fastRecU32[srcR + 9];
        const origIdx = staticOrigNext + tailOrigAt;
        recU32[dstR + 4] = origIdx;
        recU32[dstR + 14] = origIdx;
        mergeOrigins[tailOrigAt * 3] = fast.origins[r * 3];
        mergeOrigins[tailOrigAt * 3 + 1] = fast.origins[r * 3 + 1];
        mergeOrigins[tailOrigAt * 3 + 2] = fast.origins[r * 3 + 2];
        mergedFastDrawsScratch[tailOrigAt] = fast.draws[r];
        tailOrigAt++;
        if (localFirst === NO_INST) {
          recU32[dstR + 8] = NO_INST;
        } else {
          recU32[dstR + 8] = tailInstAt;
          if (localCount > 1) {
            instU32.set(fastInstU32.subarray(localFirst * 16, (localFirst + localCount) * 16), tailInstAt * 16);
            for (let k = 0; k < localCount; k++) instU32[(tailInstAt + k) * 16 + 12] = origIdx;
          } else if (localCount === 1) {
            const sI = localFirst * 16, dI = tailInstAt * 16;
            for (let w = 0; w < 16; w++) instU32[dI + w] = fastInstU32[sI + w];
            instU32[dI + 12] = origIdx;
          }
          tailInstAt += localCount;
        }
        mergedDrawsScratch[at++] = fast.draws[r];
      }
    }
    mergedBinStart[BIN.COUNT] = at;

    return {
      records: mergeRecBuf, recordCount: totalRecs,
      instances: mergeInstBuf, instanceCount: tailInstAt,
      origins: mergeOrigins, fastRecordCount: tailOrigAt, fastDraws: mergedFastDrawsScratch,
      binStart: mergedBinStart, draws: mergedDrawsScratch, skipped: fast.skipped, transit: fast.transit,
      staticInstCount: staticInstNext, staticOrigCount: staticOrigNext,
      flagsPatched: true,
    };
  }

  function patchRecordFlags(synced) {
    if (!synced?.recordCount || synced.flagsPatched) return;
    const recU32 = new Uint32Array(synced.records, 0, synced.recordCount * 16);
    for (let i = 0; i < synced.recordCount; i++) {
      const extra = computeExtraFlag(synced.draws[i]);
      if (extra) recU32[i * 16 + 11] = (recU32[i * 16 + 11] | extra) >>> 0;
    }
    synced.flagsPatched = true;
  }

  function uploadOrigins(synced, cam) {
    const staticN = synced.staticOrigCount ?? 0;
    const dynN = staticN > 0 ? (synced.fastRecordCount ?? 0) : synced.recordCount;
    const totalN = staticN + dynN;
    if (!totalN) return false;
    const needBytes = totalN * ORIGIN_BYTES;
    const grown = growBuf('origins', 'drawlists/origins', needBytes);
    if (gpu.originsCpu.length < totalN * 8) gpu.originsCpu = new Float32Array(Math.max(totalN * 8, gpu.originsCap / 4));
    const out = gpu.originsCpu;
    const pos = cam.position;
    const prevPos = cam.prevPosition ?? pos;
    const reset = Boolean(cam.historyReset);

    // Static arena origins (world position constant across frames -> prevWorld === curWorld).
    const px = pos[0], py = pos[1], pz = pos[2];
    const ppx = prevPos[0], ppy = prevPos[1], ppz = prevPos[2];
    for (let i = 0; i < staticN; i++) {
      const ox = staticOriginsWorld[i * 3], oy = staticOriginsWorld[i * 3 + 1], oz = staticOriginsWorld[i * 3 + 2];
      const b = i * 8;
      out[b] = ox - px;
      out[b + 1] = oy - py;
      out[b + 2] = oz - pz;
      out[b + 3] = 0;
      out[b + 4] = ox - ppx;
      out[b + 5] = oy - ppy;
      out[b + 6] = oz - ppz;
      out[b + 7] = 0;
    }

    // Dynamic / non-arena origins (in-place Float64Array(3) updates: zero per-frame allocations).
    const src = synced.origins;
    const dynDraws = staticN > 0 ? synced.fastDraws : synced.draws;
    for (let i = 0; i < dynN; i++) {
      const ox = src[i * 3], oy = src[i * 3 + 1], oz = src[i * 3 + 2];
      const obj = dynDraws?.[i]?.object;
      let prev = obj ? prevOriginWorld.get(obj) : null;
      const b = (staticN + i) * 8;
      out[b] = ox - px;
      out[b + 1] = oy - py;
      out[b + 2] = oz - pz;
      out[b + 3] = 0;
      if (!reset && prev) {
        out[b + 4] = prev[0] - ppx;
        out[b + 5] = prev[1] - ppy;
        out[b + 6] = prev[2] - ppz;
      } else {
        out[b + 4] = ox - ppx;
        out[b + 5] = oy - ppy;
        out[b + 6] = oz - ppz;
      }
      out[b + 7] = 0;
      if (obj) {
        if (!prev) { prev = new Float64Array(3); prevOriginWorld.set(obj, prev); }
        prev[0] = ox; prev[1] = oy; prev[2] = oz;
      }
    }
    device.queue.writeBuffer(gpu.origins, 0, out, 0, totalN * 8);
    return grown;
  }

  let lastRecShadow = new Uint32Array(0);
  let lastRecShadowWords = 0;
  let lastDynInstShadow = new Uint32Array(0);
  let lastDynInstBase = -1;
  let lastDynInstWords = 0;

  function uploadSyncedBuffers(synced, cam) {
    if (synced?.transit) scene.transit = synced.transit;
    const n = synced.recordCount;
    if (!n) {
      scene.drawBuffers = null;
      return;
    }
    if (!synced.flagsPatched) patchRecordFlags(synced);
    const recBytes = n * DRAW_RECORD_BYTES;
    const instBytes = Math.max(1, synced.instanceCount) * INSTANCE_BYTES;
    const recGrown = growBuf('records', 'drawlists/records', recBytes);
    const instGrown = growBuf('instances', 'drawlists/instances', instBytes);
    const origGrown = uploadOrigins(synced, cam);
    if (!gpu.ownerBits) ensureOwnerBuf(packOwnerBits());

    // Exact dirty-range upload for gpu.records: avoids resending 12-65 KB/frame when 1-2 records change or append.
    const words = n * 16;
    const srcU32 = new Uint32Array(synced.records, 0, words);
    if (recGrown || lastRecShadowWords === 0) {
      if (lastRecShadow.length < words) lastRecShadow = new Uint32Array(Math.max(words, 1024));
      lastRecShadow.set(srcU32);
      lastRecShadowWords = words;
      device.queue.writeBuffer(gpu.records, 0, synced.records, 0, recBytes);
    } else {
      if (lastRecShadow.length < words) {
        const grown = new Uint32Array(Math.max(words, lastRecShadow.length * 2));
        grown.set(lastRecShadow.subarray(0, lastRecShadowWords));
        lastRecShadow = grown;
      }
      const common = Math.min(words, lastRecShadowWords);
      let firstW = words, lastW = -1;
      for (let i = 0; i < common; i++) {
        if (srcU32[i] !== lastRecShadow[i]) {
          if (firstW === words) firstW = i;
          lastW = i;
        }
      }
      if (words > lastRecShadowWords) {
        if (firstW === words) firstW = lastRecShadowWords;
        lastW = words - 1;
      }
      lastRecShadowWords = words;
      if (firstW <= lastW) {
        for (let i = firstW; i <= lastW; i++) lastRecShadow[i] = srcU32[i];
        device.queue.writeBuffer(gpu.records, firstW * 4, synced.records, firstW * 4, (lastW - firstW + 1) * 4);
      }
    }
    if (synced.instanceCount > 0) {
      const staticCnt = synced.staticInstCount ?? 0;
      if (instGrown || staticCnt === 0) {
        device.queue.writeBuffer(gpu.instances, 0, synced.instances, 0, synced.instanceCount * INSTANCE_BYTES);
        staticDirtyUploads.length = 0;
        lastDynInstWords = 0;
        lastDynInstBase = -1;
      } else {
        for (let i = 0; i < staticDirtyUploads.length; i++) {
          const u = staticDirtyUploads[i];
          device.queue.writeBuffer(gpu.instances, u.instBase * INSTANCE_BYTES, u.instances);
        }
        staticDirtyUploads.length = 0;
        if (synced.instanceCount > staticCnt) {
          const dynCount = synced.instanceCount - staticCnt;
          const dynWords = dynCount * 16;
          const byteOff = staticCnt * INSTANCE_BYTES;
          const dynU32 = new Uint32Array(synced.instances, byteOff, dynWords);
          if (staticCnt !== lastDynInstBase || lastDynInstWords === 0) {
            if (lastDynInstShadow.length < dynWords) lastDynInstShadow = new Uint32Array(Math.max(dynWords, 1024));
            lastDynInstShadow.set(dynU32);
            lastDynInstBase = staticCnt;
            lastDynInstWords = dynWords;
            device.queue.writeBuffer(gpu.instances, byteOff, synced.instances, byteOff, dynCount * INSTANCE_BYTES);
          } else {
            if (lastDynInstShadow.length < dynWords) {
              const grown = new Uint32Array(Math.max(dynWords, lastDynInstShadow.length * 2));
              grown.set(lastDynInstShadow.subarray(0, lastDynInstWords));
              lastDynInstShadow = grown;
            }
            const common = Math.min(dynWords, lastDynInstWords);
            let firstW = dynWords, lastW = -1;
            for (let i = 0; i < common; i++) {
              if (dynU32[i] !== lastDynInstShadow[i]) {
                if (firstW === dynWords) firstW = i;
                lastW = i;
              }
            }
            if (dynWords > lastDynInstWords) {
              if (firstW === dynWords) firstW = lastDynInstWords;
              lastW = dynWords - 1;
            }
            lastDynInstWords = dynWords;
            if (firstW <= lastW) {
              for (let i = firstW; i <= lastW; i++) lastDynInstShadow[i] = dynU32[i];
              const subOff = byteOff + firstW * 4;
              device.queue.writeBuffer(gpu.instances, subOff, synced.instances, subOff, (lastW - firstW + 1) * 4);
            }
          }
        } else {
          lastDynInstWords = 0;
        }
      }
    }

    const firstBV = synced.draws[0]?.entry?.baseVertex ?? 0;
    const lastBV = synced.draws[n - 1]?.entry?.baseVertex ?? 0;
    const resident = pools.geometry.stats().resident;
    let layoutChanged = recGrown || instGrown || origGrown
      || n !== lastSigRecs || synced.instanceCount !== lastSigInsts
      || resident !== lastSigResident || firstBV !== lastSigFirstBV || lastBV !== lastSigLastBV;
    if (!layoutChanged) {
      for (let b = 0; b <= BIN.COUNT; b++) {
        if (synced.binStart[b] !== lastSigBinStart[b]) { layoutChanged = true; break; }
      }
    }
    if (layoutChanged) {
      lastSigRecs = n;
      lastSigInsts = synced.instanceCount;
      lastSigResident = resident;
      lastSigFirstBV = firstBV;
      lastSigLastBV = lastBV;
      for (let b = 0; b <= BIN.COUNT; b++) lastSigBinStart[b] = synced.binStart[b];
      drawGen++;
    }
    scene.drawBuffers = {
      records: gpu.records,
      instances: gpu.instances,
      origins: gpu.origins,
      ownerBits: gpu.ownerBits,
      recordsCpu: synced.records,
      originsCpu: gpu.originsCpu,
      draws: synced.draws,
      recordCount: n,
      instanceCount: synced.instanceCount,
      binStart: synced.binStart,
      generation: drawGen,
    };
  }

  const ctx = {device, adapter, contract, targets, pools, profiler, scene, shaders, format};
  const graph = await createFrameGraph({ctx, passes, format, now});
  crownsPassRef = graph.passes.find((p) => p.name === 'crowns') ?? null;
  const waterPassRef = graph.passes.find((p) => p.name === 'water') ?? null;

  // Non-blocking startup fetches of optional material/render-asset/ground packs + base terrain heightfield.
  let renderAssetsReady = Promise.resolve(false);
  if (win?.location?.protocol?.startsWith?.('http')) {
    pools.textures.load?.().catch?.(() => {});
    renderAssetsReady = Promise.resolve(pools.renderAssets.load?.()).catch(() => false);
    if (typeof globalThis.fetch === 'function') {
      const sceneParam = new URLSearchParams(win.location.search ?? '').get('scene') || '/generated/vilnius-tiles/scene.json';
      const sceneUrl = new URL(sceneParam, win.location.href);
      const baseUrl = new URL('.', sceneUrl).href;
      globalThis.fetch(sceneUrl.href)
        .then((res) => (res?.ok ? res.json() : null))
        .then((meta) => {
          if (!meta) return false;
          if (typeof pools.ground.load === 'function') pools.ground.load(meta, baseUrl).catch?.(() => {});
          // Load base.terrain heightfield for 6.5M Medziu_lajos crowns (exact Vilnius elevation grid).
          const baseFile = meta.base?.file;
          if (baseFile) {
            const [cx, cz] = sceneFrameCenter(meta);
            terrainState.frameCenter = [cx, cz];
            const baseFileUrl = new URL(baseFile, baseUrl).href;
            globalThis.fetch(baseFileUrl)
              .then((r) => (r?.ok ? r.json() : null))
              .then((baseDoc) => {
                if (!baseDoc?.terrain || !Array.isArray(baseDoc.rect) || baseDoc.rect.length !== 4) return;
                const decoded = decodeBaseHeights(baseDoc.terrain);
                if (!decoded) return;
                const [x0, z0, x1, z1] = baseDoc.rect;
                installTerrainGrid(decoded, baseDoc.terrain.columns, baseDoc.terrain.rows, [x0 - cx, z0 - cz, x1 - cx, z1 - cz]);
              })
              .catch(() => {});
          }
          return true;
        })
        .catch(() => {});
    }
  }

  graph.resize(canvas.width, canvas.height);
  let frameIndex = 0;
  let initialWarmupDone = false;
  let firstFrameMs = null;
  globalThis.__vtLivePacing = false;
  let exposure = 1;
  const aaOff = aaOffFrom(globalThis.location?.search ?? '');   // ?aa=off: no sub-pixel jitter (post.js drops history)
  let last = null;   // last three camera rendered, for settle frames
  let cachedSearch = null, cachedClockVal = null, cachedTimeSeason = {minute: 720, dayOfYear: 172, snow: 0, season: 'summer'};

  function resolveNight(sun, hasSceneExtras) {
    if (massUniforms?.massNight?.value != null) return massUniforms.massNight.value;
    const dome = skyDomeSun?.value;
    if (dome && Math.hypot(dome.x, dome.y, dome.z) > 1e-6) {
      const len = Math.hypot(dome.x, dome.y, dome.z);
      const el = Math.asin(Math.min(Math.max(dome.y / len, -1), 1)) * 180 / Math.PI;
      return 1 - smoothstep(-6, 2, el);
    }
    if (hasSceneExtras) return nightFromSun(sun);
    return 0;
  }

  function draw(threeCamera, {synced = null, isSettle = false} = {}) {
    const frameStartMs = now();
    if (firstFrameMs === null) firstFrameMs = frameStartMs;
    profiler.frame(frameStartMs);
    const cam = camera.update({...viewFromThree(threeCamera, targets.width, targets.height), jitter: !aaOff});
    const t = now() / 1000;
    const search = win?.location?.search ?? globalThis.location?.search ?? '';
    const clockVal = doc?.getElementById?.('city-time')?.value ?? '';
    if (search !== cachedSearch || clockVal !== cachedClockVal) {
      cachedSearch = search;
      cachedClockVal = clockVal;
      cachedTimeSeason = timeAndSeasonFrom(search, clockVal);
    }
    const {minute, dayOfYear, snow} = cachedTimeSeason;
    const hasSceneExtras = Boolean(massUniforms || skyDomeSun || scene.lights?.length);
    const night = resolveNight(scene.sun, hasSceneExtras);
    if (hasSceneExtras) pools.lights.setNight?.(night);

    const flags = pools.textures.proceduralOnly ? WGSL_CONSTANTS.FRAME_FLAG_PROCEDURAL_ONLY : 0;
    packFrame(cam, {
      sun: scene.sun ?? undefined,
      time: [t, minute, dayOfYear, snow],
      city: [night, night, night, exposure],
      frameIndex,
      flags,
    }, frameData);
    device.queue.writeBuffer(uniforms, 0, frameData);

    const tPools0 = now();
    // Fast drain during initial scene load or settle frames (2 MiB / 2.0 ms) so warmup finishes in ~2-3s;
    // once live motion starts (initialWarmupDone && !isSettle), cap writeBuffer to 32 KiB / 0.35 ms.
    const fastDrain = isSettle || !initialWarmupDone;
    const firstUp = frameIndex > 0
      ? pools.geometry.update({
        camera: cam.position,
        uploadBytes: fastDrain ? 2097152 : 32768,
        uploadMs: fastDrain ? 2.0 : 0.35,
      })
      : pools.geometry.update({camera: cam.position});
    if (synced) {
      // Cold-start frame only: if zero records were resident yet and uploads just finished, sync once to pick them up.
      if (synced.recordCount === 0 && synced.skipped?.pending > 0 && (firstUp.completed > 0 || pools.geometry.stats().queued > 0)) {
        const extra = pools.geometry.stats().queued > 0 ? pools.geometry.update({camera: cam.position}) : firstUp;
        if ((firstUp.completed > 0 || extra.completed > 0) && scene.three) {
          const drawList = scene.draws?.length ? scene.draws : null;
          synced = sceneSync.frame(scene.three, threeCamera, {draws: drawList, renderer: scene.facade ?? null});
        }
      }
      lastSynced = synced;
      const tUp0 = now();
      uploadSyncedBuffers(synced, cam);
      profiler.recordCpu('engine:uploadBufs', now() - tUp0);
    } else if (isSettle && lastSynced && lastSynced.recordCount > 0) {
      // Refresh camera-relative origins on settle frames so TAA motion is exact zero.
      const grown = uploadOrigins(lastSynced, cam);
      if (grown && scene.drawBuffers) {
        drawGen++;
        scene.drawBuffers.origins = gpu.origins;
        scene.drawBuffers.generation = drawGen;
      }
    }

    const tP2 = now();
    pools.lights.update(cam);
    // Pace GPU streaming pools across frames on live frames so geometry, ground and renderAssets never
    // stack onto the same frame's DawnWire IPC ring after warmup.
    const skipAuxUploads = frameIndex > 0 && !fastDrain && firstUp.bytes > 0;
    const prevGroundUp = pools.ground.stats?.uploadSteps ?? pools.ground.stats?.uploads ?? 0;
    pools.ground.update(cam, skipAuxUploads ? {skipUploads: true} : undefined);
    const groundUploaded = (pools.ground.stats?.uploadSteps ?? pools.ground.stats?.uploads ?? 0) !== prevGroundUp;
    const prevRaPending = pools.renderAssets.pendingUploads?.() ?? 0;
    const skipRa = skipAuxUploads || (frameIndex > 0 && !fastDrain && groundUploaded);
    pools.renderAssets.update?.(cam, skipRa ? {skipUploads: true} : undefined);
    const raUploaded = !skipRa && prevRaPending > 0;
    profiler.recordCpu('engine:pools', (now() - tP2) + firstUp.ms);

    const curFrame = frameIndex++;
    const frame = {
      index: curFrame, time: t, width: targets.width, height: targets.height, camera: cam, uniforms,
      output: context.getCurrentTexture().createView(), format, targets, scene, historyReset: cam.historyReset,
      warmup: !initialWarmupDone,
      skipAuxUploads: skipAuxUploads || (curFrame > 0 && !fastDrain && (groundUploaded || raUploaded)),
      stats: {calls: 0, triangles: 0},
    };
    const stats = graph.run(frame);
    pools.geometry.afterSubmit();
    scene.shadowRefresh.clear();
    profiler.setCounter('passes', graph.order.length);
    profiler.setCounter('scene.records', scene.drawBuffers?.recordCount ?? 0);
    const geoQueued = pools.geometry.stats().queued;
    profiler.setCounter('geometry.queued', geoQueued);
    const uploadBacklog = geoQueued + deferredDrawsPending
      + (pools.ground.pendingUploads?.() ?? 0)
      + (pools.renderAssets.pendingUploads?.() ?? 0)
      + (waterPassRef?.pendingUploads?.() ?? 0);
    if (!initialWarmupDone && (scene.drawBuffers?.recordCount ?? 0) > 0 && ((curFrame > 90 && uploadBacklog === 0) || (frameStartMs - firstFrameMs) >= 6000)) {
      initialWarmupDone = true;
      globalThis.__vtLivePacing = true;
    }
    profiler.setCounter('uploadBacklog', uploadBacklog);
    return stats;
  }

  return {
    graph, camera, targets, pools, profiler, shaders, scene, renderAssetsReady,

    hasPendingWork() {
      return pools.geometry.stats().queued > 0
        || deferredDrawsPending > 0
        || Boolean(pools.ground.hasPending?.())
        || Boolean(pools.renderAssets.hasPending?.());
    },

    frame(threeScene, threeCamera, {draws = [], lights = [], facade} = {}) {
      Object.assign(scene, {three: threeScene, camera: threeCamera, draws, lights, sun: sunFrom(lights), facade: facade ?? null});
      if (facade) exposure = facade.toneMappingExposure ?? 1;
      last = threeCamera;
      const syncStart = now();
      probeSceneExtras(threeScene);
      const synced = threeScene ? syncDraws(threeScene, threeCamera, draws, facade) : null;
      profiler.recordCpu('engine:sync', now() - syncStart);
      return draw(threeCamera, {synced});
    },

    /** Settle frame: same scene, next jitter sample, and drains deferred streaming uploads while idle. */
    present() {
      if (!last) return;
      if (deferredDrawsPending > 0 && scene.three && scene.draws?.length) {
        const synced = syncDraws(scene.three, last, scene.draws, scene.facade, {idle: true});
        draw(last, {synced, isSettle: true});
        return;
      }
      draw(last, {isSettle: true});
    },

    /** Geometry conversion runs before Tyaicoon's onUploadCallback frees the CPU arrays. */
    upload(geometry, object) {
      uploadGeometry(geometry, object);
    },

    /** A shadow refresh three would have rendered: shadows.js (P3-03) reads scene.shadowRefresh. */
    shadow(light) { scene.shadowRefresh.add(light); },

    /** Drawing-buffer size; targets reallocate and the camera resets TAA history on the size change. */
    resize(w, h, pixelRatio = 1) {
      graph.resize(Math.floor(w * pixelRatio), Math.floor(h * pixelRatio));
    },

    /** The frame graph clears targets itself (frame.attach); a facade clear has nothing to do. */
    clear() {},

    /** Cut TAA history on the next frame (URL jumps, intro cuts). */
    cut() { camera.cut(); },

    get memory() {
      return {geometries: pools.geometry.stats().resident, textures: 0};
    },

    dispose() {
      globalThis.__vtLivePacing = false;
      sceneSync.dispose?.();
      graph.dispose();
      targets.dispose();
      for (const pool of Object.values(pools)) (pool.destroy ?? pool.dispose)?.call(pool);
      for (const [k, label, bytesKey] of [
        ['records', 'drawlists/records', 'recordsBytes'],
        ['instances', 'drawlists/instances', 'instancesBytes'],
        ['origins', 'drawlists/origins', 'originsBytes'],
        ['ownerBits', 'drawlists/owner-bits', 'ownerBytes'],
      ]) {
        if (gpu[k]) { gpu[k].destroy?.(); untrack(label, gpu[bytesKey]); gpu[k] = null; }
      }
      if (terrainState.tex) {
        terrainState.tex.destroy?.();
        untrack('ground/terrain-height', terrainState.bytes);
        terrainState.tex = null;
        terrainState.view = null;
        scene.terrainHeight = null;
      }
      uniforms.destroy?.();
      untrack('drawlists/frame', FRAME_BYTES);
      prof?.dispose?.();
      context.unconfigure?.();
    },
  };
}
