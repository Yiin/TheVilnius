// Pass "clusters" (ARCH1 3.7, 3.9, 4 row 5): light cull and cluster assign.
// Budget: 1.40 (with shading) ms on RTX 4080 Laptop, 0.55 ms on RTX 5090.
//
// Each night frame it runs one compute pass over every resident light (engine/lights.js) with three dispatches
// (shaders/clusters.wgsl): an importance histogram, the compaction of the strongest culled lights into the
// camera-relative visible list (VISIBLE_LIGHT_CAP), and the assignment of that list to 32 px x 24 slice clusters
// of up to CLUSTER_MAX_LIGHTS lights each. Lit passes bind the results as group 2 bindings 3-5 (common.wgsl
// `lights`, `clusterCells`, `clusterLightIndices`); they read them from pools.lights.clusterBuffers.
// By day (lamp power 0) it encodes nothing after one clear of the cells, so localLights() returns 0.
// Drop counters come back through a small map ring a frame later, never stalling, as profiler counters.

import {CLUSTER, LIGHT_STRIDE} from '../engine/lights.js';
import {track, untrack} from '../engine/device.js';

// WebGPU enum values from the spec (the globals are browser-only).
const BUF = {MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80};
const COMPUTE = 0x4;
const MAP_READ = 0x1;

export const WORKGROUP = 64;
export const PARAMS_BYTES = 96;
export const COUNTER_WORDS = 8 + 256;      // clusters.wgsl CNT_* slots, then the importance histogram
export const READBACK_BYTES = 32;          // the eight CNT_* slots
export const READBACK_RING = 3;
export const MIN_RADIUS_PX = 1.25;         // pools smaller than this on screen are culled
const VRAM_LABEL = 'drawlists/clusters';

/** Cluster grid for a render size (matches engine.js packFrame). */
export function clusterGrid(width, height) {
  const tilesX = Math.max(1, Math.ceil(width / CLUSTER.tilePx)), tilesY = Math.max(1, Math.ceil(height / CLUSTER.tilePx));
  const cells = tilesX * tilesY * CLUSTER.slices;
  return {tilesX, tilesY, slices: CLUSTER.slices, cells,
    cellBytes: cells * 8, indexBytes: cells * CLUSTER.maxLights * 2};
}

/** Frame.clusterZ scale and bias for log depth slices from `near` to `far` (engine.js packFrame). */
export function sliceParams(near, far, slices = CLUSTER.slices) {
  const logRange = Math.log(far / near);
  return [slices / logRange, -slices * Math.log(near) / logRange];
}

/** The depth slice of a view depth, as clusters.wgsl and cluster-sample.wgsl compute it. */
export function depthSlice(depth, [scale, bias], slices = CLUSTER.slices) {
  const s = Math.log(Math.max(depth, 1e-4)) * scale + bias;
  return Math.trunc(Math.min(slices - 1, Math.max(0, s)));
}

/**
 * View-space box of one cluster (x right, y up, depth positive): the tile's pixel rect on the slice's near and far
 * depth planes. Mirrors clusterAssign in clusters.wgsl. Slice 0 starts at depth 0 and the last slice is open-ended.
 */
export function clusterBox(tx, ty, slice, {width, height, projX, projY, near, far}, slices = CLUSTER.slices) {
  const [scale, bias] = sliceParams(near, far, slices);
  const zn = slice > 0 ? Math.exp((slice - bias) / scale) : 0;
  const zf = slice + 1 >= slices ? 1e9 : Math.exp((slice + 1 - bias) / scale);
  const x0 = tx * CLUSTER.tilePx, x1 = Math.min(x0 + CLUSTER.tilePx, width);
  const y0 = ty * CLUSTER.tilePx, y1 = Math.min(y0 + CLUSTER.tilePx, height);
  const nx = [x0 / width * 2 - 1, x1 / width * 2 - 1], ny = [1 - y1 / height * 2, 1 - y0 / height * 2];
  const xs = [nx[0] * zn, nx[0] * zf, nx[1] * zn, nx[1] * zf].map((v) => v / projX);
  const ys = [ny[0] * zn, ny[0] * zf, ny[1] * zn, ny[1] * zf].map((v) => v / projY);
  return {lo: [Math.min(...xs), Math.min(...ys), zn], hi: [Math.max(...xs), Math.max(...ys), zf]};
}

/** Exact sphere vs box test clusterAssign uses: squared distance from the lamp centre (view space) to the box. */
export function sphereTouchesBox(center, radius, {lo, hi}) {
  let d2 = 0;
  for (let i = 0; i < 3; i++) {
    const d = Math.max(lo[i] - center[i], center[i] - hi[i], 0);
    d2 += d * d;
  }
  return d2 <= radius * radius;
}

/** Cluster index of a fragment: tile under (x, y) px, then slice. Same order as both shaders. */
export function clusterIndex(x, y, slice, {tilesX, tilesY}) {
  const tx = Math.floor(x / CLUSTER.tilePx), ty = Math.floor(y / CLUSTER.tilePx);
  return (slice * tilesY + ty) * tilesX + tx;
}

/**
 * CullParams (clusters.wgsl): world-to-view rotation rows from cam.view (column-major), the resident origin minus
 * the camera in float64 rounded once to float32, the projection scales, and the counts.
 */
export function packParams(cam, origin, power, residentCount, out = new ArrayBuffer(PARAMS_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  const v = cam.view;
  for (let r = 0; r < 3; r++) f32.set([v[r], v[4 + r], v[8 + r], 0], r * 4);
  const o = origin ?? [0, 0, 0];
  f32.set([o[0] - cam.position[0], o[1] - cam.position[1], o[2] - cam.position[2], power], 12);
  f32.set([cam.proj[0], cam.proj[5], MIN_RADIUS_PX, 0], 16);
  u32.set([residentCount, CLUSTER.visibleCap, 0, 0], 20);
  return out;
}

/** Profiler counters from the first eight counter words. */
export function counterStats(words) {
  return {visible: Math.min(words[0], CLUSTER.visibleCap), visibleDropped: words[1], clusterOverflow: words[2],
    tileOverflow: words[3], culledIn: words[4]};
}

/** null (feature off) without a compute-capable device, shaders or the lights pool; else a Promise of the pass. */
export function createPass(ctx) {
  const lights = ctx?.pools?.lights;
  if (typeof ctx?.device?.createComputePipeline !== 'function' || !ctx.shaders || typeof lights?.sync !== 'function') return null;
  return build(ctx, lights);
}

async function build(ctx, lights) {
  const {device, profiler, shaders} = ctx;
  await shaders.load(['clusters']);
  const composed = shaders.compose({name: 'clusters'}, {include: ['common']});
  const module = shaders.createModule(device, 'vt:clusters', composed);

  const frameLayout = device.createBindGroupLayout({label: 'vt:clusters:g0', entries: [
    {binding: 0, visibility: COMPUTE, buffer: {type: 'uniform'}}]});
  const storage = (binding, type = 'storage') => ({binding, visibility: COMPUTE, buffer: {type}});
  const passLayout = device.createBindGroupLayout({label: 'vt:clusters:g1', entries: [
    {binding: 0, visibility: COMPUTE, buffer: {type: 'uniform'}}, storage(1, 'read-only-storage'),
    storage(2), storage(3), storage(4), storage(5), storage(6), storage(7)]});
  const layout = device.createPipelineLayout({label: 'vt:clusters', bindGroupLayouts: [frameLayout, passLayout]});
  const pipeline = (entryPoint) => device.createComputePipeline({label: `vt:clusters:${entryPoint}`, layout,
    compute: {module, entryPoint}});
  const pipelines = {histogram: pipeline('lightHistogram'), compact: pipeline('lightCompact'), assign: pipeline('clusterAssign')};

  let tracked = 0;
  const buffer = (label, size, usage) => {
    tracked += size;
    return device.createBuffer({label: `vt:clusters:${label}`, size, usage});
  };
  const cap = CLUSTER.visibleCap;
  const params = buffer('params', PARAMS_BYTES, BUF.UNIFORM | BUF.COPY_DST);
  const visibleLights = buffer('visible-lights', cap * LIGHT_STRIDE, BUF.STORAGE);
  const visibleRects = buffer('visible-rects', cap * 4, BUF.STORAGE);
  const visibleMeta = buffer('visible-meta', cap * 8, BUF.STORAGE);
  const counters = buffer('counters', COUNTER_WORDS * 4, BUF.STORAGE | BUF.COPY_DST | BUF.COPY_SRC);
  const ring = Array.from({length: READBACK_RING}, (_, i) => ({
    buffer: buffer(`readback-${i}`, READBACK_BYTES, BUF.MAP_READ | BUF.COPY_DST), state: 'free'}));
  track(VRAM_LABEL, tracked);

  let grid = null, cells = null, indices = null, gridBytes = 0;
  let passGroup = null, frameGroup = null, frameBuffer = null, residentGeneration = -1;
  let cleared = true;   // the cells hold no lights (new buffers are zero)
  let active = false, count = 0, outputsGeneration = 0, disposed = false;
  const paramsData = new ArrayBuffer(PARAMS_BYTES);

  function publish() {
    outputsGeneration++;
    lights.clusterBuffers = {lights: visibleLights, cells, indices, grid, generation: outputsGeneration};
  }

  function allocate(width, height) {
    const next = clusterGrid(width, height);
    if (grid && next.cells === grid.cells && next.tilesX === grid.tilesX) { grid = next; return; }
    cells?.destroy?.();
    indices?.destroy?.();
    if (gridBytes) untrack(VRAM_LABEL, gridBytes);
    grid = next;
    cells = device.createBuffer({label: 'vt:clusters:cells', size: grid.cellBytes, usage: BUF.STORAGE | BUF.COPY_DST});
    indices = device.createBuffer({label: 'vt:clusters:indices', size: grid.indexBytes, usage: BUF.STORAGE});
    gridBytes = grid.cellBytes + grid.indexBytes;
    track(VRAM_LABEL, gridBytes);
    passGroup = null;
    cleared = true;
    publish();
  }

  function readBack() {
    for (const slot of ring) {
      if (slot.state !== 'pending') continue;
      slot.state = 'mapping';
      slot.buffer.mapAsync(MAP_READ).then(() => {
        if (disposed) return;
        const stats = counterStats(new Uint32Array(slot.buffer.getMappedRange().slice(0)));
        slot.buffer.unmap();
        profiler?.setCounter?.('lights.visible', stats.visible);
        profiler?.setCounter?.('lights.visibleDropped', stats.visibleDropped);
        profiler?.setCounter?.('clusters.overflow', stats.clusterOverflow);
        profiler?.setCounter?.('clusters.tileOverflow', stats.tileOverflow);
      }).catch(() => {}).finally(() => { slot.state = 'free'; });
    }
  }

  allocate(ctx.targets?.width || 1, ctx.targets?.height || 1);

  return {
    name: 'clusters',
    budgetMs: {laptop: 1.40, rtx5090: 0.55},
    /** Live grid and buffers, for tests and debug views. */
    get grid() { return grid; },
    get active() { return active; },

    resize(width, height) { allocate(width, height); },

    prepare(frame) {
      readBack();
      const resident = lights.sync(device);
      count = resident.count;
      if (resident.generation !== residentGeneration) { residentGeneration = resident.generation; passGroup = null; }
      if (!passGroup) {
        passGroup = device.createBindGroup({label: 'vt:clusters:g1', layout: passLayout, entries: [
          params, resident.buffer, visibleLights, visibleRects, visibleMeta, counters, cells, indices,
        ].map((b, binding) => ({binding, resource: {buffer: b}}))});
      }
      if (frame.uniforms !== frameBuffer) {
        frameBuffer = frame.uniforms;
        frameGroup = frameBuffer && device.createBindGroup({label: 'vt:clusters:g0', layout: frameLayout,
          entries: [{binding: 0, resource: {buffer: frameBuffer}}]});
      }
      const power = lights.night(frame.scene?.sun);
      const cam = frame.camera ?? lights.camera;
      active = power > 0 && count > 0 && !!frameGroup && !!cam;
      profiler?.setCounter?.('lights.resident', count);
      profiler?.setCounter?.('lights.power', Math.round(power * 100) / 100);
      if (!active) profiler?.setCounter?.('lights.visible', 0);
      if (active) device.queue.writeBuffer(params, 0, packParams(cam, lights.origin, power, count, paramsData));
    },

    encode(encoder, frame) {
      if (!active) {
        if (!cleared) { encoder.clearBuffer(cells); cleared = true; }
        return;
      }
      encoder.clearBuffer(counters);
      const pass = encoder.beginComputePass({label: 'vt:clusters'});
      pass.setBindGroup(0, frameGroup);
      pass.setBindGroup(1, passGroup);
      const groups = Math.ceil(count / WORKGROUP);
      pass.setPipeline(pipelines.histogram);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(pipelines.compact);
      pass.dispatchWorkgroups(groups);
      pass.setPipeline(pipelines.assign);
      pass.dispatchWorkgroups(grid.tilesX, grid.tilesY);
      pass.end();
      cleared = false;
      if (((frame?.index ?? 0) & 15) === 0) {
        const slot = ring.find((s) => s.state === 'free');
        if (slot) {
          encoder.copyBufferToBuffer(counters, 0, slot.buffer, 0, READBACK_BYTES);
          slot.state = 'pending';
        }
      }
    },

    dispose() {
      disposed = true;
      for (const b of [params, visibleLights, visibleRects, visibleMeta, counters, cells, indices, ...ring.map((s) => s.buffer)]) b?.destroy?.();
      untrack(VRAM_LABEL, tracked + gridBytes);
      lights.clusterBuffers = null;
    },
  };
}
