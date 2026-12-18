// The WebGPU engine behind the facade (ARCH1 2.3, 3.9, 4). bootstrap.js calls
// createEngine({adapter, device, canvas, context, format}) and hands the result to createPresenter; the facade
// calls the members documented in bridge/facade.js. Each frame: scene sync (VT36/VM16 draw records, instances,
// camera-relative current/previous origins, massing owner bitset), camera update (float64 position, reverse-Z,
// jitter), Frame uniform upload, geometry/lights/ground/render-assets updates, frame graph (13 passes in order),
// pool fence.

import * as contract from './contract.js';
import {BIN, DRAW_RECORD_BYTES, FRAME_BYTES, INSTANCE_BYTES, ORIGIN_BYTES, STRUCTS, WGSL_CONSTANTS} from './contract.js';
import {track, untrack} from './device.js';
import {createGpuProfiler, installProfiler} from './profiler.js';
import {createGeometryPool} from './pool.js';
import {createSceneSync} from './scene-sync.js';
import {createCamera} from './camera.js';
import {aaOffFrom} from '../passes/post.js';
import {seasonOf} from '../passes/fog.js';
import {OP_FLAG, OWNER_HEADER_WORDS, packOwnerBits} from '../passes/opaque.js';
import {LOD_KIND, LOD_KIND_SHIFT} from '../passes/foliage.js';
import {createTargets} from './targets.js';
import {createFrameGraph} from './frame-graph.js';
import {createShaderLib} from './shader-lib.js';
import {createTextures} from './textures.js';
import {createGround} from './ground.js';
import {createLights, nightFromSun} from './lights.js';
import {createRenderAssets} from './render-assets.js';

// GPUBufferUsage bit values from the WebGPU spec (the global is browser-only).
const BUFFER_COPY_SRC = 0x4, BUFFER_COPY_DST = 0x8, BUFFER_UNIFORM = 0x40, BUFFER_STORAGE = 0x80;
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
  if (UTF8_ENC) {
    const bytes = UTF8_ENC.encode(String(str));
    for (let i = 0; i < bytes.length; i++) c = CRC32_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  } else {
    const s = String(str);
    for (let i = 0; i < s.length; i++) c = CRC32_TABLE[(c ^ s.charCodeAt(i)) & 0xff] ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

/**
 * Extract per-vertex or per-mesh IEEE CRC-32 featureKey packer options from Tyaicoon mesh userData.
 * Matches harness/roofs_3d.py so Pastatai_3D hiddenFeatureBits suppresses classic roofs cleanly and
 * material.wgsl gets per-building variation/window seeds.
 */
export function featureKeysFor(geometry, object) {
  const u = object?.userData;
  if (!u) return undefined;
  const pos = geometry?.attributes?.position;
  const vCount = pos?.count ?? 0;
  if (Array.isArray(u.entries) && u.ends && u.entries.length > 0 && u.entries.length === u.ends.length && vCount > 0) {
    const keys = new Uint32Array(vCount);
    const idx = geometry.index;
    const idxArr = idx ? (idx.isInterleavedBufferAttribute ? null : idx.array) : null;
    let prevTri = 0;
    for (let i = 0; i < u.entries.length; i++) {
      const endTri = u.ends[i] | 0;
      const id = u.entries[i]?.feature?.id;
      if (id != null && endTri > prevTri) {
        const key = crc32(id);
        const start = prevTri * 3;
        const end = endTri * 3;
        if (idx) {
          const lim = Math.min(idx.count, end);
          if (idxArr) {
            for (let k = start; k < lim; k++) {
              const v = idxArr[k];
              if (v < vCount) keys[v] = key;
            }
          } else {
            for (let k = start; k < lim; k++) {
              const v = idx.getX(k);
              if (v < vCount) keys[v] = key;
            }
          }
        } else {
          keys.fill(key, Math.min(start, vCount), Math.min(end, vCount));
        }
      }
      prevTri = endTri;
    }
    return {attributes: {featureKey: {array: keys, itemSize: 1}}};
  }
  if (u.feature?.id != null) return {featureKey: crc32(u.feature.id)};
  return undefined;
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

  const pools = {
    geometry: createGeometryPool({device, now: poolNow}),
    textures: createTextures({device}),
    ground: createGround({device}),
    lights: createLights(),
    renderAssets: createRenderAssets({device}),
  };
  const sceneSync = createSceneSync({pool: pools.geometry});
  const camera = createCamera();
  const targets = createTargets({device});
  const scene = {three: null, camera: null, draws: [], lights: [], sun: null, shadowRefresh: new Set(), drawBuffers: null};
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
  let drawGen = 0, lastLayoutSig = '', lastSynced = null;
  const prevOriginWorld = new WeakMap(); // Three Object3D -> [x, y, z] world origin on previous frame

  function growBuf(key, label, needBytes) {
    const capKey = `${key}Cap`, bytesKey = `${key}Bytes`;
    if (gpu[key] && needBytes <= gpu[capKey]) return false;
    if (gpu[key]) { gpu[key].destroy?.(); untrack(label, gpu[bytesKey]); }
    const cap = Math.max(256, 2 ** Math.ceil(Math.log2(Math.max(1, needBytes))));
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

  // Massing live-uniform probe (owner leaf mask & night state) and distant street lamp loader.
  let massUniforms = null, massThree = null, lastLeafVersion = -1;
  let distantLampsLoaded = false, skyDomeSun = null, skyThree = null;

  function probeSceneExtras(threeScene) {
    if (!threeScene) return;
    if (skyThree !== threeScene) {
      skyThree = threeScene;
      skyDomeSun = threeScene.getObjectByName?.('Sky dome')?.material?.uniforms?.sunDirection ?? null;
    }
    if (massThree !== threeScene) {
      massThree = threeScene;
      massUniforms = null;
      lastLeafVersion = -1;
      distantLampsLoaded = false;
    }
    const group = threeScene.getObjectByName?.('City massing (M)');
    if (!group) return;
    if (!massUniforms) {
      for (const child of group.children ?? []) {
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
      const pts = group.getObjectByName?.('Distant street lights');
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

  // Saved attribute typed arrays for VT36 geometries pre-uploaded via gpu-upload.js proxy meshes
  // (which lack userData.entries/ends). Deferred until the real mesh enters draws so CRC-32 featureKeys pack once.
  const deferredProxyAttrs = new WeakMap(); // BufferGeometry -> Array<[attrSource, TypedArray]>

  // Drain a geometry to resident before Tyaicoon's onUploadCallback nulls its CPU typed arrays.
  function drainEntry(entry) {
    poolFreezeTime = now();
    try {
      for (let guard = 0; guard < 256 && entry.state !== 'resident' && entry.state !== 'released' && entry.state !== 'retiring'; guard++) {
        const res = pools.geometry.update({camera: entry.center});
        if (!res.steps && !res.completed) break;
      }
    } finally {
      poolFreezeTime = null;
    }
  }

  function uploadGeometry(geometry, object) {
    if (!geometry?.attributes?.position || object?.isPoints) return;
    const existing = pools.geometry.get(geometry);
    if (existing?.state === 'resident') return;

    const saved = deferredProxyAttrs.get(geometry);
    const keyOpts = featureKeysFor(geometry, object);
    const pos = geometry.attributes.position;
    const posArr = pos.isInterleavedBufferAttribute ? pos.data?.array : pos.array;
    const isVm16 = posArr instanceof Int16Array && !pos.normalized;

    // Pre-upload proxy (drawRange.count === 0) or live streaming VT36 mesh (frameIndex > 0) with custom onUpload:
    // stash typed arrays before Tyaicoon's releaseArray replaces attr.array with a 1-element stub, then pack
    // incrementally under a per-frame time budget inside syncDraws (eliminates tile-arrival frame spikes).
    if (!saved && !existing && !isVm16 && (geometry.drawRange?.count === 0 || frameIndex > 0)) {
      const custom = customUploadAttrs(geometry);
      if (custom.length > 0) {
        deferredProxyAttrs.set(geometry, custom.map((src) => [src, src.array]));
        return;
      }
    }

    if (!saved) {
      if (!posArr || !(pos.count > 0)) return;
      const idx = geometry.index;
      if (idx) {
        const idxArr = idx.isInterleavedBufferAttribute ? idx.data?.array : idx.array;
        if (!idxArr || !(idx.count > 0)) return;
      }
    }

    // Temporarily restore saved arrays (if deferred from proxy pre-upload), pack with real featureKeys, then drop refs.
    const stubs = saved ? saved.map(([src]) => src.array) : null;
    if (saved) for (const [src, arr] of saved) src.array = arr;
    try {
      const entry = existing ?? pools.geometry.request(geometry, keyOpts);
      if (entry && entry.state !== 'resident' && (saved || hasCustomOnUpload(geometry))) drainEntry(entry);
    } catch {} finally {
      if (saved) {
        for (let i = 0; i < saved.length; i++) saved[i][0].array = stubs[i];
        deferredProxyAttrs.delete(geometry);
      }
    }
  }

  // Persistent static arena for large static InstancedMeshes (> 16 instances: trees, crowns, leaf sprays, poles).
  // Moving traffic/transit/pedestrian InstancedMeshes stay in `fastDraws` so they never churn the static arena.
  const MAX_STATIC_INSTANCES = 750_000;
  const MAX_DRAIN_MS_PER_FRAME = 1.8;
  const EMPTY_SYNC_SCENE = {children: [], add() {}};
  let instCache = new WeakMap();
  let staticInstNext = 0, staticOrigNext = 0;

  function isDynamicInstanced(obj) {
    for (let o = obj; o; o = o.parent) {
      const n = o.name;
      if (!n) continue;
      if (n.startsWith('Road traffic') || n.startsWith('Far road traffic') || n.startsWith('Far traffic')
          || n.startsWith('Scheduled ') || n === 'Pedestrians on crossings') return true;
    }
    return false;
  }
  let staticOriginsWorld = new Float64Array(3 * 256);
  let staticDirtyUploads = [];
  let mergeRecBuf = new ArrayBuffer(DRAW_RECORD_BYTES * 256);
  let mergeInstBuf = new ArrayBuffer(INSTANCE_BYTES * 256);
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
  function resetStaticArena() {
    instCache = new WeakMap();
    staticInstNext = 0;
    staticOrigNext = 0;
    staticDirtyUploads = [];
  }

  function getCachedInstanced(obj, entry, threeScene, threeCamera, facade) {
    const e = obj.matrixWorld.elements;
    const matVis = Array.isArray(obj.material)
      ? obj.material.map((m) => (m?.visible !== false ? '1' : '0')).join('')
      : (obj.material?.visible !== false ? '1' : '0');
    const key = `${obj.count}:${obj.instanceMatrix?.version ?? 0}:${obj.instanceColor?.version ?? -1}:${e[12]}:${e[13]}:${e[14]}:${e[0]}:${e[5]}:${e[10]}:${entry.baseVertex}:${entry.firstIndex}:${matVis}`;
    const hit = instCache.get(obj);
    if (hit && hit.key === key) return hit;

    const s = sceneSync.frame(EMPTY_SYNC_SCENE, threeCamera, {draws: [obj], renderer: facade ?? null});
    const recCount = s.recordCount, instCount = s.instanceCount;
    let instBase, instCap, origBase, origCap;
    if (hit && instCount <= hit.instCap && recCount <= hit.origCap) {
      instBase = hit.instBase; instCap = hit.instCap;
      origBase = hit.origBase; origCap = hit.origCap;
    } else {
      instBase = staticInstNext; instCap = instCount; staticInstNext += instCount;
      origBase = staticOrigNext; origCap = recCount; staticOrigNext += recCount;
    }

    const records = new Uint8Array(s.records.slice(0, recCount * DRAW_RECORD_BYTES));
    const instances = new Uint8Array(s.instances.slice(0, instCount * INSTANCE_BYTES));
    const recU32 = new Uint32Array(records.buffer);
    const instU32 = new Uint32Array(instances.buffer);
    const NO_INST = WGSL_CONSTANTS.NO_INSTANCE;

    // Pre-patch permanent originIndex, prevOrigin, and firstInst once per tile/mesh load.
    for (let r = 0; r < recCount; r++) {
      const localFirst = recU32[r * 16 + 8];
      const localCount = recU32[r * 16 + 9];
      const origIdx = origBase + r;
      recU32[r * 16 + 4] = origIdx;
      recU32[r * 16 + 8] = localFirst === NO_INST ? NO_INST : instBase + localFirst;
      recU32[r * 16 + 14] = origIdx;
      if (localFirst !== NO_INST) {
        for (let k = 0; k < localCount; k++) instU32[(localFirst + k) * 16 + 12] = origIdx;
      }
    }

    if (recCount > 0) {
      staticOriginsWorld = ensureOrig(staticOriginsWorld, (origBase + recCount) * 3);
      staticOriginsWorld.set(s.origins, origBase * 3);
    }
    if (instCount > 0) {
      mergeInstBuf = ensureBuf(mergeInstBuf, (instBase + instCount) * INSTANCE_BYTES);
      new Uint8Array(mergeInstBuf).set(instances, instBase * INSTANCE_BYTES);
    }

    const entryObj = {
      key, instBase, instCap, origBase, origCap,
      recordCount: recCount, instanceCount: instCount,
      records, instances, draws: s.draws.slice(), binStart: new Uint32Array(s.binStart),
    };
    instCache.set(obj, entryObj);
    if (instCount > 0) staticDirtyUploads.push(entryObj);
    return entryObj;
  }

  function syncDraws(threeScene, threeCamera, draws, facade) {
    if (!draws.length) {
      return sceneSync.frame(threeScene, threeCamera, {renderer: facade ?? null});
    }
    if (staticInstNext > MAX_STATIC_INSTANCES) resetStaticArena();

    const drainStart = now();
    const coldStart = !lastSynced || lastSynced.recordCount === 0;
    const fastDraws = [];
    const cachedList = [];
    for (let i = 0; i < draws.length; i++) {
      const obj = draws[i];
      if (!obj || obj.name === 'Tile edge skirt') continue;
      if (obj.geometry && !pools.geometry.get(obj.geometry)) {
        if (deferredProxyAttrs.has(obj.geometry)) {
          if (coldStart || (now() - drainStart) < MAX_DRAIN_MS_PER_FRAME) {
            uploadGeometry(obj.geometry, obj);
          } else {
            continue;
          }
        } else {
          uploadGeometry(obj.geometry, obj);
        }
      }
      if (obj.isInstancedMesh && obj.count > 16 && obj.geometry && !isDynamicInstanced(obj)) {
        const entry = pools.geometry.get(obj.geometry);
        if (entry?.state === 'resident') {
          const cached = getCachedInstanced(obj, entry, threeScene, threeCamera, facade);
          if (cached.recordCount > 0) cachedList.push(cached);
          continue;
        }
      }
      fastDraws.push(obj);
    }
    const fast = fastDraws.length
      ? sceneSync.frame(EMPTY_SYNC_SCENE, threeCamera, {draws: fastDraws, renderer: facade ?? null})
      : {
          records: mergeRecBuf, recordCount: 0, instances: mergeInstBuf, instanceCount: 0,
          origins: new Float64Array(0), binStart: new Uint32Array(BIN.COUNT + 1), draws: [], skipped: {},
        };
    if (!cachedList.length) return fast;

    let staticRecs = 0;
    for (let c = 0; c < cachedList.length; c++) staticRecs += cachedList[c].recordCount;
    const totalRecs = staticRecs + fast.recordCount;
    const totalInsts = staticInstNext + fast.instanceCount;
    mergeRecBuf = ensureBuf(mergeRecBuf, totalRecs * DRAW_RECORD_BYTES);
    mergeInstBuf = ensureBuf(mergeInstBuf, Math.max(1, totalInsts) * INSTANCE_BYTES);

    const recU8 = new Uint8Array(mergeRecBuf);
    const recU32 = new Uint32Array(mergeRecBuf);
    const instU8 = new Uint8Array(mergeInstBuf);
    const instU32 = new Uint32Array(mergeInstBuf);
    const fastRecU8 = new Uint8Array(fast.records);
    const fastRecU32 = new Uint32Array(fast.records);
    const fastInstU8 = new Uint8Array(fast.instances);

    const binStart = new Uint32Array(BIN.COUNT + 1);
    const mergedDraws = new Array(totalRecs);
    const NO_INST = WGSL_CONSTANTS.NO_INSTANCE;

    let at = 0;
    for (let b = 0; b < BIN.COUNT; b++) {
      binStart[b] = at;
      for (let ci = 0; ci < cachedList.length; ci++) {
        const c = cachedList[ci];
        const s0 = c.binStart[b], s1 = c.binStart[b + 1];
        if (s1 <= s0) continue;
        recU8.set(c.records.subarray(s0 * DRAW_RECORD_BYTES, s1 * DRAW_RECORD_BYTES), at * DRAW_RECORD_BYTES);
        for (let r = s0; r < s1; r++) mergedDraws[at++] = c.draws[r];
      }
      const fs0 = fast.binStart[b], fs1 = fast.binStart[b + 1];
      for (let r = fs0; r < fs1; r++) {
        recU8.set(fastRecU8.subarray(r * DRAW_RECORD_BYTES, (r + 1) * DRAW_RECORD_BYTES), at * DRAW_RECORD_BYTES);
        const localFirst = fastRecU32[r * 16 + 8];
        const origIdx = staticOrigNext + r;
        recU32[at * 16 + 4] = origIdx;
        recU32[at * 16 + 8] = localFirst === NO_INST ? NO_INST : staticInstNext + localFirst;
        recU32[at * 16 + 14] = origIdx;
        mergedDraws[at++] = fast.draws[r];
      }
    }
    binStart[BIN.COUNT] = at;

    if (fast.instanceCount > 0) {
      instU8.set(fastInstU8.subarray(0, fast.instanceCount * INSTANCE_BYTES), staticInstNext * INSTANCE_BYTES);
      for (let r = 0; r < fast.recordCount; r++) {
        const localFirst = fastRecU32[r * 16 + 8];
        const localCount = fastRecU32[r * 16 + 9];
        if (localFirst === NO_INST) continue;
        const origIdx = staticOrigNext + r;
        for (let k = 0; k < localCount; k++) instU32[(staticInstNext + localFirst + k) * 16 + 12] = origIdx;
      }
    }

    return {
      records: mergeRecBuf, recordCount: totalRecs,
      instances: mergeInstBuf, instanceCount: totalInsts,
      origins: fast.origins, fastRecordCount: fast.recordCount, fastDraws: fast.draws,
      binStart, draws: mergedDraws, skipped: fast.skipped, transit: fast.transit,
      staticInstCount: staticInstNext, staticOrigCount: staticOrigNext,
    };
  }

  function patchRecordFlags(synced) {
    const dv = new DataView(synced.records);
    for (let i = 0; i < synced.recordCount; i++) {
      const d = synced.draws[i];
      let extra = 0;
      if (d.bin === BIN.VM16_MASSING) {
        const mn = d.material?.name ?? '';
        if (mn === 'massing ground' || mn === 'massing canopy' || d.material?.defines?.MASS_GROUND !== undefined) {
          extra |= OP_FLAG.MASS_GROUND;
        }
      } else if (d.bin === BIN.FOLIAGE) {
        const on = d.object?.name ?? '';
        if (on.endsWith(' impostors')) extra |= LOD_KIND.IMPOSTOR << LOD_KIND_SHIFT;
        else if (on.endsWith(' leaf sprays')) extra |= LOD_KIND.CARDS << LOD_KIND_SHIFT;
      } else if (d.bin === BIN.WATER) {
        // Expose BIN.WATER on the Three mesh so passes/water.js isWaterDraw() picks up hydrography rivers too.
        if (d.object && d.object.bin !== BIN.WATER) d.object.bin = BIN.WATER;
      } else if (d.object?.name === 'Base terrain' || d.object?.userData?.baseLayer) {
        extra |= OP_FLAG.BASE_TERRAIN;
      }
      if (extra) {
        const off = i * DRAW_RECORD_BYTES + REC_SLOT_FLAGS;
        dv.setUint32(off, (dv.getUint32(off, true) | extra) >>> 0, true);
      }
    }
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
    for (let i = 0; i < staticN; i++) {
      const ox = staticOriginsWorld[i * 3], oy = staticOriginsWorld[i * 3 + 1], oz = staticOriginsWorld[i * 3 + 2];
      const b = i * 8;
      out[b] = ox - pos[0];
      out[b + 1] = oy - pos[1];
      out[b + 2] = oz - pos[2];
      out[b + 3] = 0;
      out[b + 4] = ox - prevPos[0];
      out[b + 5] = oy - prevPos[1];
      out[b + 6] = oz - prevPos[2];
      out[b + 7] = 0;
    }

    // Dynamic / non-arena origins.
    const src = synced.origins;
    const dynDraws = staticN > 0 ? synced.fastDraws : synced.draws;
    for (let i = 0; i < dynN; i++) {
      const ox = src[i * 3], oy = src[i * 3 + 1], oz = src[i * 3 + 2];
      const obj = dynDraws?.[i]?.object;
      let prev = !reset && obj ? prevOriginWorld.get(obj) : null;
      if (!prev) prev = [ox, oy, oz];
      const b = (staticN + i) * 8;
      out[b] = ox - pos[0];
      out[b + 1] = oy - pos[1];
      out[b + 2] = oz - pos[2];
      out[b + 3] = 0;
      out[b + 4] = prev[0] - prevPos[0];
      out[b + 5] = prev[1] - prevPos[1];
      out[b + 6] = prev[2] - prevPos[2];
      out[b + 7] = 0;
      if (obj) prevOriginWorld.set(obj, [ox, oy, oz]);
    }
    device.queue.writeBuffer(gpu.origins, 0, out, 0, totalN * 8);
    return grown;
  }

  function uploadSyncedBuffers(synced, cam) {
    if (synced?.transit) scene.transit = synced.transit;
    const n = synced.recordCount;
    if (!n) {
      scene.drawBuffers = null;
      return;
    }
    patchRecordFlags(synced);
    const recBytes = n * DRAW_RECORD_BYTES;
    const instBytes = Math.max(1, synced.instanceCount) * INSTANCE_BYTES;
    const recGrown = growBuf('records', 'drawlists/records', recBytes);
    const instGrown = growBuf('instances', 'drawlists/instances', instBytes);
    const origGrown = uploadOrigins(synced, cam);
    if (!gpu.ownerBits) ensureOwnerBuf(packOwnerBits());

    device.queue.writeBuffer(gpu.records, 0, synced.records, 0, recBytes);
    if (synced.instanceCount > 0) {
      const staticCnt = synced.staticInstCount ?? 0;
      if (instGrown || staticCnt === 0) {
        device.queue.writeBuffer(gpu.instances, 0, synced.instances, 0, synced.instanceCount * INSTANCE_BYTES);
        staticDirtyUploads.length = 0;
      } else {
        for (let i = 0; i < staticDirtyUploads.length; i++) {
          const u = staticDirtyUploads[i];
          device.queue.writeBuffer(gpu.instances, u.instBase * INSTANCE_BYTES, u.instances);
        }
        staticDirtyUploads.length = 0;
        if (synced.instanceCount > staticCnt) {
          const byteOff = staticCnt * INSTANCE_BYTES;
          device.queue.writeBuffer(gpu.instances, byteOff, synced.instances, byteOff, (synced.instanceCount - staticCnt) * INSTANCE_BYTES);
        }
      }
    }

    const first = synced.draws[0]?.entry;
    const lastD = synced.draws[n - 1]?.entry;
    const sig = `${n}:${synced.instanceCount}:${synced.binStart.join(',')}:${pools.geometry.stats().resident}:${first?.baseVertex ?? 0}:${lastD?.baseVertex ?? 0}`;
    if (recGrown || instGrown || origGrown || sig !== lastLayoutSig) {
      lastLayoutSig = sig;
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

  // Non-blocking startup fetches of optional material/render-asset/ground packs in browser contexts.
  if (win?.location?.protocol?.startsWith?.('http')) {
    pools.textures.load?.().catch?.(() => {});
    pools.renderAssets.load?.().catch?.(() => {});
    if (typeof pools.ground.load === 'function' && typeof globalThis.fetch === 'function') {
      const sceneParam = new URLSearchParams(win.location.search ?? '').get('scene') || '/generated/vilnius-tiles/scene.json';
      const sceneUrl = new URL(sceneParam, win.location.href);
      const baseUrl = new URL('.', sceneUrl).href;
      globalThis.fetch(sceneUrl.href)
        .then((res) => (res?.ok ? res.json() : null))
        .then((meta) => (meta ? pools.ground.load(meta, baseUrl) : false))
        .catch(() => {});
    }
  }

  graph.resize(canvas.width, canvas.height);
  let frameIndex = 0;
  let exposure = 1;
  const aaOff = aaOffFrom(globalThis.location?.search ?? '');   // ?aa=off: no sub-pixel jitter (post.js drops history)
  let last = null;   // last three camera rendered, for settle frames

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
    profiler.frame(now());
    const cam = camera.update({...viewFromThree(threeCamera, targets.width, targets.height), jitter: !aaOff});
    const t = now() / 1000;
    const search = win?.location?.search ?? globalThis.location?.search ?? '';
    const clockVal = doc?.getElementById?.('city-time')?.value ?? '';
    const {minute, dayOfYear, snow} = timeAndSeasonFrom(search, clockVal);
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

    const firstUp = pools.geometry.update({camera: cam.position});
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
      uploadSyncedBuffers(synced, cam);
    } else if (isSettle && lastSynced && lastSynced.recordCount > 0) {
      // Refresh camera-relative origins on settle frames so TAA motion is exact zero.
      const grown = uploadOrigins(lastSynced, cam);
      if (grown && scene.drawBuffers) {
        drawGen++;
        scene.drawBuffers.origins = gpu.origins;
        scene.drawBuffers.generation = drawGen;
      }
    }

    pools.lights.update(cam);
    pools.ground.update(cam);
    pools.renderAssets.update?.(cam);

    const frame = {
      index: frameIndex++, time: t, width: targets.width, height: targets.height, camera: cam, uniforms,
      output: context.getCurrentTexture().createView(), format, targets, scene, historyReset: cam.historyReset,
      stats: {calls: 0, triangles: 0},
    };
    const stats = graph.run(frame);
    pools.geometry.afterSubmit();
    scene.shadowRefresh.clear();
    profiler.setCounter('passes', graph.order.length);
    profiler.setCounter('scene.records', scene.drawBuffers?.recordCount ?? 0);
    profiler.setCounter('geometry.queued', pools.geometry.stats().queued);
    return stats;
  }

  return {
    graph, camera, targets, pools, profiler, shaders, scene,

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

    /** Settle frame: same scene, next jitter sample, so TAA history converges while the game is idle. */
    present() {
      if (last) draw(last, {isSettle: true});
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
      uniforms.destroy?.();
      untrack('drawlists/frame', FRAME_BYTES);
      prof?.dispose?.();
      context.unconfigure?.();
    },
  };
}
