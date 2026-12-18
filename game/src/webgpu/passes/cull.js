// Pass "cull" (bead P3-01, ARCH1 3.4, 3.9, 4 row 4): GPU visibility with two-phase Hi-Z occlusion.
// Budget: 1.15 (with opaque) ms on RTX 4080 Laptop, 0.45 (with opaque) ms on RTX 5090.
//
//   encode       phase 1 (shaders/cull.wgsl cullEarly): screen-space-error LOD, 6-plane frustum, then the
//                previous frame's Hi-Z with the previous matrices. Survivors fill the early indirect region;
//                records the old pyramid hides become phase 2 candidates. LOD survivors also fill the shadow region.
//   encodeLate   runs after opaque's early draws (the frame graph runs cull's encodeLate first): rebuilds the Hi-Z
//                pyramid from the depth target (shaders/hiz.wgsl), then phase 2 (cullLate) re-tests only the
//                candidates against it and fills the late region, which opaque.encodeLate draws the same frame.
// Frame 0, camera cuts (frame.historyReset), resizes and frames whose depth was never drawn have no usable
// pyramid, so phase 1 skips the occlusion test and draws everything frustum-visible at once.
//
// Input (P2-10 publishes it from engine/scene-sync.js output): ctx.scene.drawBuffers =
//   {records: GPUBuffer of DrawRecord, origins: GPUBuffer of origins (2 x vec4 per origin), recordCount,
//    instanceCount, binStart: BIN_COUNT + 1 record offsets (records sorted by bin), generation}
// Output, on ctx.scene.visibility (null until the first active frame, and after dispose):
//   {indirect, visibleIds, recordCount, pairCap, binStart, generation, firstInstance, regionOffset(region), bundle()}
//   indirect     DrawIndexedIndirectArgs (20 B) in three regions of recordCount slots: early | late | shadow; bin b
//                owns slots binStart[b] .. binStart[b + 1] of each region, survivors first, the rest no-op zeros.
//   visibleIds   (record id, instance id or NO_INSTANCE) pairs; a draw's firstInstance is its first pair, so the
//                vertex stage reads visibleIds[2 * instance_index] and [2 * instance_index + 1]. Bind it as
//                group 1 binding 2. Without 'indirect-first-instance' (firstInstance false) indirect draws with a
//                non-zero firstInstance are invalid, and opaque.js must use its CPU drawIndexed path.
//   bundle({region, bin, key, descriptor, setup})  one cached GPURenderBundle that issues every slot of the bin in
//                that region. setup(encoder) sets the pipeline, bind groups and buffers. Re-recorded only when the
//                key or the generation (residency, buffer reallocation) changes.
// Counters come back through a map ring a frame later, never stalling, as profiler counters "cull.*".

import {BIN, INDIRECT_ARGS_BYTES} from '../engine/contract.js';
import {track, untrack} from '../engine/device.js';

// WebGPU enum values from the spec (the globals are browser-only).
const BUF = {MAP_READ: 0x1, COPY_SRC: 0x4, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80, INDIRECT: 0x100};
const TEX = {TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8};
const COMPUTE = 0x4;
const MAP_READ = 0x1;

export const WORKGROUP = 64;
export const EXPAND_WORKGROUP = 256;
export const MAX_EXPAND_JOBS = 512;
export const EXPAND_MIN_INSTANCES = 64;
export const HIZ_TILE = 8;
export const PARAMS_BYTES = 304;
export const COUNTER_WORDS = 32;
export const READBACK_RING = 3;
export const MAX_ERROR_PX = 1;            // screen-space error a LOD may show
export const FLAG_HIZ = 1;                // cull.wgsl CULL_FLAG_HIZ
export const FLAG_EXPAND = 2;             // cull.wgsl CULL_FLAG_EXPAND
export const FLAG_INST_CULL = 4;          // cull.wgsl CULL_FLAG_INST_CULL
export const EXPAND_JOB_BYTES = 32;
export const REGIONS = Object.freeze(['early', 'late', 'shadow']);
// cull.wgsl CNT_* words.
export const CNT = Object.freeze({EARLY: 0, LATE: 6, SHADOW: 12, CURSOR: 18, SHADOW_CURSOR: 19, CANDIDATES: 20, STATS: 21});
export const STATS = Object.freeze(['submitted', 'lodCulled', 'frustumCulled', 'occluded', 'late', 'hidden', 'overflow', 'triangles']);
const VRAM_LABEL = 'drawlists/cull';
const HIZ_LABEL = 'targets/hiz';

/**
 * Six inward frustum planes [nx, ny, nz, d] (dot(n, p) + d >= 0 inside) from a column-major viewProj with
 * reverse-Z clip depth in [0, 1]: left, right, bottom, top, near (z <= w), far (z >= 0). Normals are unit length;
 * a degenerate plane (the infinite far plane) becomes [0, 0, 0, 1], which every point passes.
 */
export function frustumPlanes(m, out = new Float32Array(24)) {
  const row = (r) => [m[r], m[4 + r], m[8 + r], m[12 + r]];
  const [r0, r1, r2, r3] = [row(0), row(1), row(2), row(3)];
  const planes = [
    r3.map((v, i) => v + r0[i]), r3.map((v, i) => v - r0[i]),
    r3.map((v, i) => v + r1[i]), r3.map((v, i) => v - r1[i]),
    r3.map((v, i) => v - r2[i]), r2,
  ];
  planes.forEach((p, i) => {
    const len = Math.hypot(p[0], p[1], p[2]);
    out.set(len > 1e-9 ? p.map((v) => v / len) : [0, 0, 0, 1], i * 4);
  });
  return out;
}

/** cull.wgsl inFrustum: false when the sphere lies wholly outside one plane. */
export function sphereInFrustum(planes, [x, y, z], r) {
  for (let i = 0; i < 24; i += 4) {
    if (planes[i] * x + planes[i + 1] * y + planes[i + 2] * z + planes[i + 3] < -r) return false;
  }
  return true;
}

/** Pixels per metre at 1 m for a projection and render height (cull.wgsl lod.x). */
export const pixelsPerMetre = (proj, height) => proj[5] * height / 2;

/** cull.wgsl lodVisible, with the DrawRecord.lodError sign convention documented there. */
export function lodVisible(lodError, distance, pxPerMetre, near, maxErrorPx = MAX_ERROR_PX) {
  if (lodError === 0) return true;
  const px = Math.abs(lodError) * pxPerMetre / Math.max(distance, near);
  return lodError > 0 ? px <= maxErrorPx : px > maxErrorPx;
}

/** Hi-Z level 0 size and mip count for a depth target: floor halving, as a WebGPU mip chain. */
export function hizSize(width, height) {
  const w = Math.max(1, Math.floor(width / 2)), h = Math.max(1, Math.floor(height / 2));
  return {width: w, height: h, mips: Math.floor(Math.log2(Math.max(w, h))) + 1};
}

/** Size of mip `level` of a chain whose level 0 is (w, h). */
export const mipSize = (w, h, level) => [Math.max(1, w >> level), Math.max(1, h >> level)];

/** hiz.wgsl footprint on one axis: source texels [first, last] a destination texel reduces (3 taps when odd). */
export function hizFootprint(dst, src) {
  return [Math.min(dst * 2, src - 1), Math.min(dst * 2 + 1 + (src & 1), src - 1)];
}

/** Phase 1 may trust the previous pyramid only after a frame that built one, without a camera cut. */
export function hizUsable({frameIndex, historyReset, hizValid}) {
  return Boolean(hizValid) && !historyReset && frameIndex > 0;
}

/** First slot of a bin inside a region of the indirect buffer, and its slot count. */
export function binSlots(region, bin, recordCount, binStart) {
  const r = REGIONS.indexOf(region);
  if (r < 0) throw new Error(`cull: unknown region ${region}`);
  return {first: r * recordCount + binStart[bin], count: binStart[bin + 1] - binStart[bin]};
}

/** Byte sizes for recordCount records and pairCap visible pairs per view. */
export function bufferSizes(recordCount, pairCap) {
  const slots = Math.max(1, recordCount);
  return {indirect: 3 * slots * INDIRECT_ARGS_BYTES, visibleIds: 2 * Math.max(1, pairCap) * 8, candidates: slots * 4};
}

/** CullParams (cull.wgsl). */
export function packParams(cam, {recordCount, binStart, pairCap, width, height, mips, hiz, expand = false, instCull = false}, out = new ArrayBuffer(PARAMS_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  f32.set(cam.viewProjNoJitter, 0);
  f32.set(cam.prevViewProj ?? cam.viewProjNoJitter, 16);
  frustumPlanes(cam.viewProjNoJitter, f32.subarray(32, 56));
  u32.fill(0, 56, 64);
  u32.set(binStart.slice(0, BIN.COUNT + 1), 56);
  f32.set([width, height, 1 / width, 1 / height], 64);
  f32.set([pixelsPerMetre(cam.proj, height), MAX_ERROR_PX, cam.near, 0], 68);
  const flags = (hiz ? FLAG_HIZ : 0) | (expand ? FLAG_EXPAND : 0) | (instCull ? FLAG_INST_CULL : 0);
  u32.set([recordCount, pairCap, flags, mips], 72);
  return out;
}

/** Profiler stats from the counter words. */
export function counterStats(words) {
  const sum = (from) => { let s = 0; for (let b = 0; b < BIN.COUNT; b++) s += words[from + b]; return s; };
  const stats = Object.fromEntries(STATS.map((name, i) => [name, words[CNT.STATS + i]]));
  return {...stats, visible: sum(CNT.EARLY), lateDraws: sum(CNT.LATE), shadow: sum(CNT.SHADOW), candidates: words[CNT.CANDIDATES]};
}

/** null (feature off) without a compute-capable device or shaders; else a Promise of the pass. */
export function createPass(ctx) {
  if (typeof ctx?.device?.createComputePipeline !== 'function' || !ctx.shaders) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, profiler, shaders, targets} = ctx;
  const scene = ctx.scene ?? {};
  await shaders.load(['cull', 'hiz']);
  const cullModule = shaders.createModule(device, 'vt:cull', shaders.compose({name: 'cull'}, {include: ['common']}));
  const hizModule = shaders.createModule(device, 'vt:cull:hiz', shaders.compose({name: 'hiz'}, {include: []}));

  const entry = (binding, rest) => ({binding, visibility: COMPUTE, ...rest});
  const storage = (binding) => entry(binding, {buffer: {type: 'storage'}});
  const emptyLayout = device.createBindGroupLayout({label: 'vt:cull:empty', entries: []});
  const sceneLayout = device.createBindGroupLayout({label: 'vt:cull:g1', entries: [
    entry(0, {buffer: {type: 'read-only-storage'}}), entry(1, {buffer: {type: 'read-only-storage'}}),
    entry(3, {buffer: {type: 'read-only-storage'}})]});
  const passLayout = device.createBindGroupLayout({label: 'vt:cull:g3', entries: [
    entry(0, {buffer: {type: 'uniform'}}), entry(1, {texture: {sampleType: 'unfilterable-float'}}),
    storage(2), storage(3), storage(4), storage(5), storage(6)]});
  const hizOut = entry(2, {storageTexture: {access: 'write-only', format: 'r32float'}});
  const hizDepthLayout = device.createBindGroupLayout({label: 'vt:cull:hiz-depth', entries: [
    entry(0, {texture: {sampleType: 'depth'}}), hizOut]});
  const hizReduceLayout = device.createBindGroupLayout({label: 'vt:cull:hiz-reduce', entries: [
    entry(1, {texture: {sampleType: 'unfilterable-float'}}), hizOut]});

  const cullLayout = device.createPipelineLayout({label: 'vt:cull', bindGroupLayouts: [emptyLayout, sceneLayout, emptyLayout, passLayout]});
  const compute = (label, layout, module, entryPoint) => device.createComputePipeline({label, layout,
    compute: {module, entryPoint}});
  const pipelines = {
    early: compute('vt:cull:early', cullLayout, cullModule, 'cullEarly'),
    expand: compute('vt:cull:expand', cullLayout, cullModule, 'cullExpand'),
    late: compute('vt:cull:late', cullLayout, cullModule, 'cullLate'),
    hizDepth: compute('vt:cull:hiz-depth', device.createPipelineLayout({label: 'vt:cull:hiz-depth', bindGroupLayouts: [hizDepthLayout]}), hizModule, 'hizFromDepth'),
    hizReduce: compute('vt:cull:hiz-reduce', device.createPipelineLayout({label: 'vt:cull:hiz-reduce', bindGroupLayouts: [hizReduceLayout]}), hizModule, 'hizReduce'),
  };
  const emptyGroup = device.createBindGroup({label: 'vt:cull:empty', layout: emptyLayout, entries: []});

  let fixedBytes = 0;
  const fixed = (label, size, usage) => {
    fixedBytes += size;
    return device.createBuffer({label: `vt:cull:${label}`, size, usage});
  };
  const params = fixed('params', PARAMS_BYTES, BUF.UNIFORM | BUF.COPY_DST);
  const counters = fixed('counters', COUNTER_WORDS * 4, BUF.STORAGE | BUF.COPY_DST | BUF.COPY_SRC);
  const expandJobs = fixed('expand-jobs', MAX_EXPAND_JOBS * EXPAND_JOB_BYTES, BUF.STORAGE);
  const dummyInstances = fixed('dummy-instances', 64, BUF.STORAGE);
  const ring = Array.from({length: READBACK_RING}, (_, i) => ({
    buffer: fixed(`readback-${i}`, COUNTER_WORDS * 4, BUF.MAP_READ | BUF.COPY_DST), state: 'free'}));
  track(VRAM_LABEL, fixedBytes);

  // Growable per-record buffers.
  let capRecords = 0, capPairs = 0, sizedBytes = 0;
  let indirect = null, visibleIds = null, candidates = null;
  // Hi-Z pyramid.
  let hiz = null;           // {texture, size, sampled, mips[] (one-level views), bytes}
  let hizValid = false;
  let hizGroups = null, hizGeneration = -1;

  let input = null, inputGeneration = -1, inputRecords = null, inputInstances = null, inputOrigins = null, generation = 0;
  let sceneGroup = null, passGroup = null;
  let active = false, useHiz = false, useExpand = false, expandGroups = 0, count = 0, disposed = false;
  const bundles = new Map();
  const paramsData = new ArrayBuffer(PARAMS_BYTES);
  const firstInstance = Boolean(device.features?.has?.('indirect-first-instance'));

  function ensureBuffers(recordCount, pairCap) {
    if (recordCount <= capRecords && pairCap <= capPairs) return false;
    capRecords = Math.max(recordCount, Math.ceil(capRecords * 1.5), 1);
    capPairs = Math.max(pairCap, Math.ceil(capPairs * 1.5), 1);
    for (const b of [indirect, visibleIds, candidates]) b?.destroy?.();
    if (sizedBytes) untrack(VRAM_LABEL, sizedBytes);
    const size = bufferSizes(capRecords, capPairs);
    indirect = device.createBuffer({label: 'vt:cull:indirect', size: size.indirect, usage: BUF.STORAGE | BUF.INDIRECT | BUF.COPY_DST});
    visibleIds = device.createBuffer({label: 'vt:cull:visible-ids', size: size.visibleIds, usage: BUF.STORAGE});
    // Twice per-record slots: [0..recordCount) phase-2 candidates, [recordCount..2*recordCount) cached pairBase for cullLate.
    candidates = device.createBuffer({label: 'vt:cull:candidates', size: size.candidates * 2, usage: BUF.STORAGE});
    sizedBytes = size.indirect + size.visibleIds + size.candidates * 2;
    track(VRAM_LABEL, sizedBytes);
    return true;
  }

  function allocateHiz(width, height) {
    const size = hizSize(width, height);
    if (hiz && hiz.size.width === size.width && hiz.size.height === size.height) return;
    freeHiz();
    const texture = device.createTexture({label: 'vt:cull:hiz', size: [size.width, size.height], format: 'r32float',
      mipLevelCount: size.mips, usage: TEX.TEXTURE_BINDING | TEX.STORAGE_BINDING});
    const mip = (baseMipLevel) => ({baseMipLevel, mipLevelCount: 1});
    const levels = Array.from({length: size.mips}, (_, l) => l);
    let bytes = 0;
    for (const l of levels) { const [w, h] = mipSize(size.width, size.height, l); bytes += w * h * 4; }
    hiz = {texture, size, bytes, sampled: texture.createView(), mips: levels.map((l) => texture.createView(mip(l)))};
    track(HIZ_LABEL, bytes);
    hizValid = false;
    hizGroups = null;
    passGroup = null;
  }

  function freeHiz() {
    if (!hiz) return;
    hiz.texture.destroy?.();
    untrack(HIZ_LABEL, hiz.bytes);
    hiz = null;
  }

  function buildHizGroups() {
    if (hizGroups && hizGeneration === targets.generation) return hizGroups;
    const depth = targets.get('depth').view;
    hizGroups = hiz.mips.map((out, l) => (l === 0
      ? device.createBindGroup({label: 'vt:cull:hiz-0', layout: hizDepthLayout, entries: [
        {binding: 0, resource: depth}, {binding: 2, resource: out}]})
      : device.createBindGroup({label: `vt:cull:hiz-${l}`, layout: hizReduceLayout, entries: [
        {binding: 1, resource: hiz.mips[l - 1]}, {binding: 2, resource: out}]})));
    hizGeneration = targets.generation;
    return hizGroups;
  }

  function publish() {
    generation++;
    bundles.clear();
    const view = {indirect, visibleIds, recordCount: count, pairCap: capPairs, binStart: input.binStart.slice(0, BIN.COUNT + 1),
      generation, firstInstance};
    view.regionOffset = (region) => binSlots(region, 0, view.recordCount, view.binStart).first * INDIRECT_ARGS_BYTES;
    view.bundle = bundle;
    scene.visibility = view;
  }

  // Always records against the latest published view; publish() empties the cache.
  function bundle({region = 'early', bin, key = '', descriptor, setup}) {
    const id = `${region}:${bin}:${key}`;
    const hit = bundles.get(id);
    if (hit) return hit;
    const view = scene.visibility;
    const {first, count: slots} = binSlots(region, bin, view.recordCount, view.binStart);
    const encoder = device.createRenderBundleEncoder({label: `vt:cull:${id}`, ...descriptor});
    setup(encoder);
    for (let s = 0; s < slots; s++) encoder.drawIndexedIndirect(view.indirect, (first + s) * INDIRECT_ARGS_BYTES);
    const finished = encoder.finish({label: `vt:cull:${id}`});
    bundles.set(id, finished);
    return finished;
  }

  function readBack() {
    for (const slot of ring) {
      if (slot.state !== 'pending') continue;
      slot.state = 'mapping';
      slot.buffer.mapAsync(MAP_READ).then(() => {
        if (disposed) return;
        const stats = counterStats(new Uint32Array(slot.buffer.getMappedRange().slice(0)));
        slot.buffer.unmap();
        for (const [name, value] of Object.entries(stats)) profiler?.setCounter?.(`cull.${name}`, value);
      }).catch(() => {}).finally(() => { slot.state = 'free'; });
    }
  }

  function queueReadback(encoder) {
    const slot = ring.find((s) => s.state === 'free');
    if (!slot) return;
    encoder.copyBufferToBuffer(counters, 0, slot.buffer, 0, COUNTER_WORDS * 4);
    slot.state = 'pending';
  }

  function dispatch(encoder, label, pipeline, groups) {
    const pass = encoder.beginComputePass({label});
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, emptyGroup);
    pass.setBindGroup(1, sceneGroup);
    pass.setBindGroup(2, emptyGroup);
    pass.setBindGroup(3, passGroup);
    pass.dispatchWorkgroups(groups);
    pass.end();
  }

  allocateHiz(targets?.width || 1, targets?.height || 1);

  return {
    name: 'cull',
    budgetMs: {laptop: 1.15, rtx5090: 0.45},
    get active() { return active; },
    /** Phase 1 uses the previous pyramid this frame. */
    get occlusion() { return useHiz; },
    get hiz() { return hiz; },

    resize(width, height) { allocateHiz(width, height); },

    prepare(frame) {
      readBack();
      input = frame.scene?.drawBuffers ?? scene.drawBuffers ?? null;
      const cam = frame.camera;
      count = input?.records && input.origins ? input.recordCount >>> 0 : 0;
      active = count > 0 && !!cam && !!hiz;
      if (!active) {
        hizValid = false;
        profiler?.setCounter?.('cull.submitted', 0);
        return;
      }
      const pairCap = count + (input.instanceCount >>> 0);
      const grown = ensureBuffers(count, pairCap);
      const instBuf = input.instances ?? dummyInstances;
      const buffersChanged = input.records !== inputRecords || instBuf !== inputInstances || input.origins !== inputOrigins;
      if (buffersChanged || !sceneGroup) {
        inputRecords = input.records;
        inputInstances = instBuf;
        inputOrigins = input.origins;
        sceneGroup = device.createBindGroup({label: 'vt:cull:g1', layout: sceneLayout, entries: [
          {binding: 0, resource: {buffer: input.records}}, {binding: 1, resource: {buffer: instBuf}},
          {binding: 3, resource: {buffer: input.origins}}]});
      }
      if (grown) passGroup = null;
      if (grown || buffersChanged || input.generation !== inputGeneration || scene.visibility?.recordCount !== count) {
        inputGeneration = input.generation;
        publish();
      }
      if (!passGroup) {
        passGroup = device.createBindGroup({label: 'vt:cull:g3', layout: passLayout, entries: [
          {binding: 0, resource: {buffer: params}}, {binding: 1, resource: hiz.sampled},
          ...[indirect, visibleIds, candidates, counters, expandJobs].map((buffer, i) => ({binding: 2 + i, resource: {buffer}}))]});
      }
      useHiz = hizUsable({frameIndex: frame.index ?? 0, historyReset: frame.historyReset ?? cam.historyReset, hizValid});
      const instCount = input.instanceCount >>> 0;
      useExpand = instCount > EXPAND_MIN_INSTANCES;
      const useInstCull = useExpand && Boolean(input.instances);
      expandGroups = useExpand ? Math.min(MAX_EXPAND_JOBS, Math.max(64, count)) : 0;
      profiler?.setCounter?.('cull.hizBypass', useHiz ? 0 : 1);
      device.queue.writeBuffer(params, 0, packParams(cam, {recordCount: count, binStart: input.binStart, pairCap: capPairs,
        width: targets.width, height: targets.height, mips: hiz.size.mips, hiz: useHiz, expand: useExpand, instCull: useInstCull}, paramsData));
    },

    encode(encoder) {
      if (!active) return;
      encoder.clearBuffer(counters);
      encoder.clearBuffer(indirect, 0, 3 * count * INDIRECT_ARGS_BYTES);
      const pass = encoder.beginComputePass({label: 'vt:cull:early'});
      pass.setPipeline(pipelines.early);
      pass.setBindGroup(0, emptyGroup);
      pass.setBindGroup(1, sceneGroup);
      pass.setBindGroup(2, emptyGroup);
      pass.setBindGroup(3, passGroup);
      pass.dispatchWorkgroups(Math.ceil(count / WORKGROUP));
      if (useExpand) {
        pass.setPipeline(pipelines.expand);
        pass.dispatchWorkgroups(expandGroups);
      }
      pass.end();
    },

    encodeLate(encoder, frame) {
      if (!active) return;
      const wantReadback = ((frame?.index ?? 0) & 15) === 0;
      if (!frame.wrote?.has('depth')) {
        hizValid = false;
        if (wantReadback) queueReadback(encoder);
        return;
      }
      const groups = buildHizGroups();
      const pass = encoder.beginComputePass({label: 'vt:cull:hiz'});
      for (let l = 0; l < groups.length; l++) {
        const [w, h] = mipSize(hiz.size.width, hiz.size.height, l);
        pass.setPipeline(l === 0 ? pipelines.hizDepth : pipelines.hizReduce);
        pass.setBindGroup(0, groups[l]);
        pass.dispatchWorkgroups(Math.ceil(w / HIZ_TILE), Math.ceil(h / HIZ_TILE));
      }
      pass.end();
      // Phase 1 only makes candidates when it tested against the old pyramid.
      if (useHiz) dispatch(encoder, 'vt:cull:late', pipelines.late, Math.ceil(count / WORKGROUP));
      hizValid = true;
      if (wantReadback) queueReadback(encoder);
    },

    dispose() {
      disposed = true;
      for (const b of [params, counters, expandJobs, dummyInstances, indirect, visibleIds, candidates, ...ring.map((s) => s.buffer)]) b?.destroy?.();
      untrack(VRAM_LABEL, fixedBytes + sizedBytes);
      freeHiz();
      bundles.clear();
      scene.visibility = null;
    },
  };
}
