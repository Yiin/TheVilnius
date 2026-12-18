// GPU visibility (bead P3-01, P5-04, ARCH1 3.4, 4 row 4). Composed after common.wgsl, which gives DrawRecord,
// DrawIndexedIndirectArgs, NO_INSTANCE, drawRecords (group 1 binding 0), instances (group 1 binding 1)
// and origins (group 1 binding 3).
//
// Two-phase occlusion culling with workgroup-shared atomic compaction + per-instance foliage culling:
//   cullEarly  (encode)      LOD by screen-space error, 6-plane frustum, then the PREVIOUS frame's Hi-Z with the
//                            previous matrices and origins. Workgroup-local atomics compact early survivors and
//                            candidates with a single global atomicAdd per bin/counter per workgroup. Large
//                            instanced records (> EXPAND_THRESHOLD) enqueue a 32-byte ExpandJob for cullExpand.
//   cullExpand (encode)      256-thread parallel expansion of large instanced records into visibleOut. For
//                            BIN_FOLIAGE instanced records, performs per-instance 6-plane frustum + LOD distance
//                            culling (eye: leaf sprays <= 150 m, crowns <= 1600 m, impostors <= 2400 m; shadow:
//                            leaf sprays <= 115 m, crowns <= 280 m, impostors skipped) and compacts surviving
//                            instances directly into visibleOut + DrawIndexedIndirectArgs.instanceCount.
//   cullLate   (encodeLate)  after the early draws and the Hi-Z rebuild (hiz.wgsl), re-tests only the candidates
//                            against the CURRENT pyramid and appends survivors to the late region, reusing the
//                            cached recordPairs[id] with zero visibleOut writes.
//
// Output layout (passes/cull.js mirrors it):
//   args        DrawIndexedIndirectArgs, 3 regions of recordCount slots: early | late | shadow. Records are sorted by
//               bin, so bin b owns slots binStart[b] .. binStart[b + 1] of each region. Early and late survivors are
//               compacted to the front of their bin; shadow records write to their own fixed slot `id` so shadow
//               casters can frustum-cull individual records per cascade by index while keeping cleared zero tails.
//   visibleOut  pairs (record id, instance id or NO_INSTANCE). Camera pairs in [0 .. cap), per-instance culled
//               foliage shadow pairs in [cap .. 2 cap). Draw passes read this as common.wgsl visibleIds.
//   counters    CNT_* words below; passes/cull.js copies them to a readback ring for the profiler.

struct CullParams {
  viewProj     : mat4x4<f32>,      // current, no jitter: pairs with originCurrent
  prevViewProj : mat4x4<f32>,      // previous frame: pairs with originPrevious
  planes       : array<vec4<f32>, 6>,  // inward normals, normalized; a zero normal (infinite far) always passes
  binStart     : array<vec4<u32>, 2>,  // BIN_COUNT + 1 slot offsets
  screen       : vec4<f32>,        // depth width, height, 1/width, 1/height
  lod          : vec4<f32>,        // pixels per metre at 1 m, max error px, near, 0
  counts       : vec4<u32>,        // recordCount, visible pair cap per view, flags (CULL_FLAG_*), Hi-Z mip count
}

struct ExpandJob {
  recId          : u32,
  pairBase       : u32,
  firstInst      : u32,
  instCount      : u32,
  earlySlot      : u32,
  shadowSlot     : u32,
  shadowPairBase : u32,
  kindFlags      : u32,            // bit 0 = foliage per-instance cull, bits 1-2 = LOD kind (0 crown, 1 cards, 2 impostor)
}

const CULL_FLAG_HIZ       : u32 = 1u;  // phase 1 may reject with the previous pyramid
const CULL_FLAG_EXPAND    : u32 = 2u;  // cullExpand runs after cullEarly for large instanced records
const CULL_FLAG_INST_CULL : u32 = 4u;  // instances buffer bound: cull BIN_FOLIAGE per instance

// Counter words (32 total; words 29-31 are internal).
const CNT_EARLY       : u32 = 0u;    // + bin: early survivors per bin
const CNT_LATE        : u32 = 6u;    // + bin
const CNT_SHADOW      : u32 = 12u;   // + bin
const CNT_CURSOR      : u32 = 18u;   // camera visible pairs used
const CNT_SHADOW_CUR  : u32 = 19u;   // shadow visible pairs used (for per-instance culled foliage)
const CNT_CANDIDATES  : u32 = 20u;   // phase 2 candidates
const CNT_STATS       : u32 = 21u;   // first of the STAT_* words
const CNT_EXPAND_JOBS : u32 = 29u;   // large instanced records queued for cullExpand
const STAT_SUBMITTED  : u32 = 0u;
const STAT_LOD        : u32 = 1u;    // rejected by screen-space error
const STAT_FRUSTUM    : u32 = 2u;
const STAT_OCCLUDED   : u32 = 3u;    // rejected by the previous pyramid (phase 2 candidates)
const STAT_LATE       : u32 = 4u;    // candidates the current pyramid shows
const STAT_HIDDEN     : u32 = 5u;    // candidates still hidden
const STAT_OVERFLOW   : u32 = 6u;    // bin or pair capacity exceeded
const STAT_TRIS       : u32 = 7u;    // camera triangles, early + late
const STAT_WORDS      : u32 = 8u;
const COUNTER_WORDS   : u32 = 32u;

const REGION_EARLY     : u32 = 0u;
const REGION_LATE      : u32 = 1u;
const REGION_SHADOW    : u32 = 2u;
const EXPAND_THRESHOLD : u32 = 8u;
const MAX_EXPAND_JOBS  : u32 = 512u;
const NO_SLOT          : u32 = 0xffffffffu;

@group(3) @binding(0) var<uniform> cull : CullParams;
@group(3) @binding(1) var hiz : texture_2d<f32>;
@group(3) @binding(2) var<storage, read_write> args : array<DrawIndexedIndirectArgs>;
@group(3) @binding(3) var<storage, read_write> visibleOut : array<u32>;
@group(3) @binding(4) var<storage, read_write> candidates : array<u32>;   // [0..recordCount) cand ids, [recordCount..2*recordCount) record pairBase
@group(3) @binding(5) var<storage, read_write> counters : array<atomic<u32>, COUNTER_WORDS>;
@group(3) @binding(6) var<storage, read_write> expandJobs : array<ExpandJob>;

var<workgroup> stats : array<atomic<u32>, STAT_WORDS>;
var<workgroup> wgBinCount : array<atomic<u32>, BIN_COUNT>;
var<workgroup> wgShadowCount : array<atomic<u32>, BIN_COUNT>;
var<workgroup> wgCandCount : atomic<u32>;
var<workgroup> wgPairCount : atomic<u32>;
var<workgroup> wgShPairCount : atomic<u32>;
var<workgroup> wgExpandCount : atomic<u32>;
var<workgroup> wgBinBase : array<u32, BIN_COUNT>;
var<workgroup> wgCandBase : u32;
var<workgroup> wgPairBase : u32;
var<workgroup> wgShPairBase : u32;
var<workgroup> wgExpandBase : u32;
var<workgroup> wgExpEarly : atomic<u32>;
var<workgroup> wgExpShadow : atomic<u32>;

fn binStart(bin : u32) -> u32 { return cull.binStart[bin >> 2u][bin & 3u]; }

fn inFrustum(c : vec3f, r : f32) -> bool {
  for (var i = 0u; i < 6u; i++) {
    let p = cull.planes[i];
    if (dot(p.xyz, c) + p.w < -r) { return false; }
  }
  return true;
}

fn lodVisible(c : vec3f, lodError : f32) -> bool {
  if (lodError == 0.0) { return true; }
  let px = abs(lodError) * cull.lod.x / max(length(c), cull.lod.z);
  return select(px > cull.lod.y, px <= cull.lod.y, lodError > 0.0);
}

// True when the sphere is behind the pyramid: its nearest depth is farther than the farthest depth of every
// pyramid texel under its screen rectangle. Conservative: the rectangle bounds the 8 corners of the sphere's
// box, grows by one depth pixel (TAA jitter, raster rounding), and anything crossing the camera plane is visible.
fn occluded(c : vec3f, r : f32, vp : mat4x4<f32>) -> bool {
  var lo = vec2f(1.0);
  var hi = vec2f(-1.0);
  var nearest = 0.0;
  for (var i = 0u; i < 8u; i++) {
    let corner = c + r * vec3f(select(-1.0, 1.0, (i & 1u) != 0u), select(-1.0, 1.0, (i & 2u) != 0u),
                               select(-1.0, 1.0, (i & 4u) != 0u));
    let clip = vp * vec4f(corner, 1.0);
    if (clip.w <= 1e-4) { return false; }
    let ndc = clip.xyz / clip.w;
    lo = min(lo, ndc.xy);
    hi = max(hi, ndc.xy);
    nearest = max(nearest, ndc.z);
  }
  if (nearest >= 1.0) { return false; }
  // NDC y points up, texel rows point down.
  let uvLo = saturate(vec2f(lo.x, -hi.y) * 0.5 + 0.5 - cull.screen.zw);
  let uvHi = saturate(vec2f(hi.x, -lo.y) * 0.5 + 0.5 + cull.screen.zw);
  let base = vec2f(textureDimensions(hiz, 0));
  let extent = (uvHi - uvLo) * base;
  let top = cull.counts.w - 1u;
  var level = min(u32(max(ceil(log2(max(max(extent.x, extent.y), 1.0))), 0.0)), top);
  var a = vec2u(0u);
  var b = vec2u(0u);
  loop {
    let size = textureDimensions(hiz, level);
    a = min(vec2u(uvLo * vec2f(size)), size - 1u);
    b = min(vec2u(uvHi * vec2f(size)), size - 1u);
    if (all(b - a <= vec2u(1u)) || level >= top) { break; }
    level++;
  }
  if (any(b - a > vec2u(1u))) { return false; }
  let lvl = i32(level);
  let farthest = min(min(textureLoad(hiz, a, lvl).r, textureLoad(hiz, vec2u(b.x, a.y), lvl).r),
                     min(textureLoad(hiz, vec2u(a.x, b.y), lvl).r, textureLoad(hiz, b, lvl).r));
  return nearest < farthest;
}

fn countTris(rec : DrawRecord) {
  atomicAdd(&stats[STAT_TRIS], rec.indexCount / 3u * rec.instCount);
}

fn writePairsInline(id : u32, pairBase : u32, firstInst : u32, n : u32) {
  let isNoInst = firstInst == NO_INSTANCE;
  for (var j = 0u; j < n; j++) {
    let p = 2u * (pairBase + j);
    visibleOut[p] = id;
    visibleOut[p + 1u] = select(firstInst + j, NO_INSTANCE, isNoInst);
  }
}

// Workgroup-local stats flush: one global add per word per workgroup.
fn statsEnd(li : u32) {
  workgroupBarrier();
  if (li < STAT_WORDS) {
    let v = atomicLoad(&stats[li]);
    if (v != 0u) { atomicAdd(&counters[CNT_STATS + li], v); }
  }
}

@compute @workgroup_size(64)
fn cullEarly(@builtin(global_invocation_id) gid : vec3u, @builtin(local_invocation_index) li : u32) {
  if (li < STAT_WORDS) { atomicStore(&stats[li], 0u); }
  if (li < BIN_COUNT) {
    atomicStore(&wgBinCount[li], 0u);
    atomicStore(&wgShadowCount[li], 0u);
  }
  if (li == 0u) {
    atomicStore(&wgCandCount, 0u);
    atomicStore(&wgPairCount, 0u);
    atomicStore(&wgShPairCount, 0u);
    atomicStore(&wgExpandCount, 0u);
  }
  workgroupBarrier();

  let id = gid.x;
  var rec : DrawRecord;
  var alive = false;
  var wantEarly = false;
  var wantCand = false;
  var wantExpand = false;
  var wantInstCull = false;
  var wantShPair = false;
  var lodKind = 0u;
  var localEarly = 0u;
  var localCand = 0u;
  var localPair = 0u;
  var localShPair = 0u;
  var localExpand = 0u;

  if (id < cull.counts.x) {
    rec = drawRecords[id];
    if (rec.indexCount != 0u && rec.instCount != 0u && rec.bin < BIN_COUNT) {
      atomicAdd(&stats[STAT_SUBMITTED], 1u);
      let c = originCurrent(rec.originIndex) + rec.sphere.xyz;
      let r = rec.sphere.w;
      if (!lodVisible(c, rec.lodError)) {
        atomicAdd(&stats[STAT_LOD], 1u);
      } else {
        alive = true;
        lodKind = (rec.slotFlags >> 24u) & 3u;
        atomicAdd(&wgShadowCount[rec.bin], 1u);
        if (!inFrustum(c, r)) {
          atomicAdd(&stats[STAT_FRUSTUM], 1u);
        } else {
          var isOccluded = false;
          if ((cull.counts.z & CULL_FLAG_HIZ) != 0u) {
            let prev = originPrevious(rec.prevOrigin) + rec.sphere.xyz;
            isOccluded = occluded(prev, r, cull.prevViewProj);
          }
          if (isOccluded) {
            atomicAdd(&stats[STAT_OCCLUDED], 1u);
            wantCand = true;
            localCand = atomicAdd(&wgCandCount, 1u);
          } else {
            wantEarly = true;
            localEarly = atomicAdd(&wgBinCount[rec.bin], 1u);
          }
        }
        let canExpand = rec.instCount > EXPAND_THRESHOLD && (cull.counts.z & CULL_FLAG_EXPAND) != 0u;
        wantInstCull = canExpand && (cull.counts.z & CULL_FLAG_INST_CULL) != 0u
          && rec.bin == BIN_FOLIAGE && rec.firstInst != NO_INSTANCE && !wantCand;
        if (wantInstCull) {
          wantExpand = true;
          localExpand = atomicAdd(&wgExpandCount, 1u);
          if (wantEarly) { localPair = atomicAdd(&wgPairCount, rec.instCount); }
          if (lodKind != 2u) {
            wantShPair = true;
            localShPair = atomicAdd(&wgShPairCount, rec.instCount);
          }
        } else {
          localPair = atomicAdd(&wgPairCount, rec.instCount);
          if (canExpand) {
            wantExpand = true;
            localExpand = atomicAdd(&wgExpandCount, 1u);
          }
        }
      }
    }
  }

  workgroupBarrier();

  // One global atomicAdd per bin/counter per workgroup instead of up to 64.
  if (li < BIN_COUNT) {
    let ec = atomicLoad(&wgBinCount[li]);
    if (ec != 0u) { wgBinBase[li] = atomicAdd(&counters[CNT_EARLY + li], ec); }
    let sc = atomicLoad(&wgShadowCount[li]);
    if (sc != 0u) { atomicAdd(&counters[CNT_SHADOW + li], sc); }
  } else if (li == 8u) {
    let cc = atomicLoad(&wgCandCount);
    if (cc != 0u) { wgCandBase = atomicAdd(&counters[CNT_CANDIDATES], cc); }
  } else if (li == 9u) {
    let pc = atomicLoad(&wgPairCount);
    if (pc != 0u) { wgPairBase = atomicAdd(&counters[CNT_CURSOR], pc); }
  } else if (li == 10u) {
    let xc = atomicLoad(&wgExpandCount);
    if (xc != 0u) { wgExpandBase = atomicAdd(&counters[CNT_EXPAND_JOBS], xc); }
  } else if (li == 11u) {
    let sp = atomicLoad(&wgShPairCount);
    if (sp != 0u) { wgShPairBase = atomicAdd(&counters[CNT_SHADOW_CUR], sp); }
  }

  workgroupBarrier();

  if (alive) {
    let n = rec.instCount;
    let cap = cull.counts.y;
    if (wantInstCull) {
      let ji = wgExpandBase + localExpand;
      let pairBase = wgPairBase + localPair;
      let shBase = wgShPairBase + localShPair;
      var earlySlot = NO_SLOT;
      var shadowSlot = NO_SLOT;
      let shPairAbs = cap + shBase;
      if (wantEarly) {
        let bStart = binStart(rec.bin);
        let bCount = binStart(rec.bin + 1u) - bStart;
        let k = wgBinBase[rec.bin] + localEarly;
        if (k < bCount && pairBase + n <= cap) {
          earlySlot = REGION_EARLY * cull.counts.x + bStart + k;
          args[earlySlot] = DrawIndexedIndirectArgs(rec.indexCount, 0u, rec.firstIndex, rec.baseVertex, pairBase);
          countTris(rec);
        } else {
          atomicAdd(&stats[STAT_OVERFLOW], 1u);
        }
      }
      if (wantShPair) {
        if (shBase + n <= cap) {
          shadowSlot = REGION_SHADOW * cull.counts.x + id;
          args[shadowSlot] = DrawIndexedIndirectArgs(rec.indexCount, 0u, rec.firstIndex, rec.baseVertex, shPairAbs);
        } else {
          atomicAdd(&stats[STAT_OVERFLOW], 1u);
        }
      }
      if (ji < MAX_EXPAND_JOBS && (earlySlot != NO_SLOT || shadowSlot != NO_SLOT)) {
        let isBark = select(0u, 8u, (rec.slotFlags & 0xffffu) == 54u);
        expandJobs[ji] = ExpandJob(id, pairBase, rec.firstInst, n, earlySlot, shadowSlot, shPairAbs, 1u | (lodKind << 1u) | isBark);
      } else if (earlySlot != NO_SLOT) {
        writePairsInline(id, pairBase, rec.firstInst, n);
        args[earlySlot].instanceCount = n;
        if (shadowSlot != NO_SLOT) {
          args[shadowSlot] = DrawIndexedIndirectArgs(rec.indexCount, n, rec.firstIndex, rec.baseVertex, pairBase);
        }
      }
    } else {
      let pairBase = wgPairBase + localPair;
      if (pairBase + n > cap) {
        atomicAdd(&stats[STAT_OVERFLOW], 1u);
      } else {
        candidates[cull.counts.x + id] = pairBase;
        if (wantExpand) {
          let ji = wgExpandBase + localExpand;
          if (ji < MAX_EXPAND_JOBS) {
            expandJobs[ji] = ExpandJob(id, pairBase, rec.firstInst, n, NO_SLOT, NO_SLOT, 0u, 0u);
          } else {
            writePairsInline(id, pairBase, rec.firstInst, n);
          }
        } else {
          writePairsInline(id, pairBase, rec.firstInst, n);
        }

        // Shadow region writes directly to fixed record slot `id` so casters can per-cascade frustum cull by index.
        args[REGION_SHADOW * cull.counts.x + id] =
          DrawIndexedIndirectArgs(rec.indexCount, n, rec.firstIndex, rec.baseVertex, pairBase);

        if (wantCand) {
          candidates[wgCandBase + localCand] = id;
        } else if (wantEarly) {
          let bStart = binStart(rec.bin);
          let bCount = binStart(rec.bin + 1u) - bStart;
          let k = wgBinBase[rec.bin] + localEarly;
          if (k < bCount) {
            args[REGION_EARLY * cull.counts.x + bStart + k] =
              DrawIndexedIndirectArgs(rec.indexCount, n, rec.firstIndex, rec.baseVertex, pairBase);
            countTris(rec);
          } else {
            atomicAdd(&stats[STAT_OVERFLOW], 1u);
          }
        }
      }
    }
  }

  statsEnd(li);
}

// Parallel 256-thread expansion + per-instance foliage frustum & LOD distance culling (1 workgroup per job).
// Both workgroupBarrier() calls sit at top-level uniform control flow so Tint proves static uniformity.
@compute @workgroup_size(256)
fn cullExpand(@builtin(workgroup_id) wgid : vec3u, @builtin(local_invocation_index) li : u32) {
  if (li == 0u) {
    atomicStore(&wgExpEarly, 0u);
    atomicStore(&wgExpShadow, 0u);
  }
  workgroupBarrier();

  let jobCount = min(atomicLoad(&counters[CNT_EXPAND_JOBS]), MAX_EXPAND_JOBS);
  let ji = wgid.x;
  var valid = false;
  var job : ExpandJob;
  if (ji < jobCount) {
    valid = true;
    job = expandJobs[ji];
    if ((job.kindFlags & 1u) == 0u) {
      let isNoInst = job.firstInst == NO_INSTANCE;
      for (var j = li; j < job.instCount; j += 256u) {
        let p = 2u * (job.pairBase + j);
        visibleOut[p] = job.recId;
        visibleOut[p + 1u] = select(job.firstInst + j, NO_INSTANCE, isNoInst);
      }
    } else {
      let lodKind = (job.kindFlags >> 1u) & 3u;
      let isBark = (job.kindFlags & 8u) != 0u;
      // Non-overlapping LOD distance bands (matching Tyaicoon vegetation.js):
      //   CARDS (leaf sprays): 0..105 m
      //   CROWN bark/trunks:   0..240 m (sub-pixel past 240 m)
      //   CROWN overview:      0..680 m
      //   IMPOSTOR billboards: 520..1650 m (avoids double-drawing impostors on top of near/mid 3D crowns)
      let eyeMinD = select(0.0, 520.0, lodKind == 2u);
      let eyeMinD2 = eyeMinD * eyeMinD;
      let crownMaxD = select(680.0, 240.0, isBark);
      let eyeMaxD = select(select(crownMaxD, 105.0, lodKind == 1u), 1650.0, lodKind == 2u);
      let eyeMaxD2 = eyeMaxD * eyeMaxD;
      // Shadow cutoff: leaf sprays <= 105 m (cascade 0), solid crowns <= 270 m (cascades 0-1), impostors never cast.
      let shMaxD = select(270.0, 105.0, lodKind == 1u);
      let shMaxD2 = shMaxD * shMaxD;
      let doEarly = job.earlySlot != NO_SLOT;
      let doShadow = job.shadowSlot != NO_SLOT && lodKind != 2u;

      for (var j = li; j < job.instCount; j += 256u) {
        let instId = job.firstInst + j;
        let inst = instances[instId];
        let base = originCurrent(inst.originIndex) + vec3f(inst.transform[0].w, inst.transform[1].w, inst.transform[2].w);
        let sx = length(vec3f(inst.transform[0].x, inst.transform[1].x, inst.transform[2].x));
        let sy = length(vec3f(inst.transform[0].y, inst.transform[1].y, inst.transform[2].y));
        let sz = length(vec3f(inst.transform[0].z, inst.transform[1].z, inst.transform[2].z));
        let center = base + vec3f(0.0, sy * 0.5, 0.0);
        let radius = max(max(sx, sz) * 0.75, sy * 0.65) + 1.5;
        let d2 = dot(center, center);

        if (doEarly && d2 >= eyeMinD2 && d2 <= eyeMaxD2 && inFrustum(center, radius)) {
          let k = atomicAdd(&wgExpEarly, 1u);
          let p = 2u * (job.pairBase + k);
          visibleOut[p] = job.recId;
          visibleOut[p + 1u] = instId;
        }
        if (doShadow && d2 <= shMaxD2) {
          let k = atomicAdd(&wgExpShadow, 1u);
          let p = 2u * (job.shadowPairBase + k);
          visibleOut[p] = job.recId;
          visibleOut[p + 1u] = instId;
        }
      }
    }
  }

  workgroupBarrier();

  if (valid && li == 0u && (job.kindFlags & 1u) != 0u) {
    let lodKind = (job.kindFlags >> 1u) & 3u;
    if (job.earlySlot != NO_SLOT) { args[job.earlySlot].instanceCount = atomicLoad(&wgExpEarly); }
    if (job.shadowSlot != NO_SLOT && lodKind != 2u) { args[job.shadowSlot].instanceCount = atomicLoad(&wgExpShadow); }
  }
}

@compute @workgroup_size(64)
fn cullLate(@builtin(global_invocation_id) gid : vec3u, @builtin(local_invocation_index) li : u32) {
  if (li < STAT_WORDS) { atomicStore(&stats[li], 0u); }
  if (li < BIN_COUNT) { atomicStore(&wgBinCount[li], 0u); }
  workgroupBarrier();

  let j = gid.x;
  let totalCand = atomicLoad(&counters[CNT_CANDIDATES]);
  var rec : DrawRecord;
  var id = 0u;
  var wantLate = false;
  var localLate = 0u;

  if (j < totalCand) {
    id = candidates[j];
    rec = drawRecords[id];
    let c = originCurrent(rec.originIndex) + rec.sphere.xyz;
    if (occluded(c, rec.sphere.w, cull.viewProj)) {
      atomicAdd(&stats[STAT_HIDDEN], 1u);
    } else {
      atomicAdd(&stats[STAT_LATE], 1u);
      wantLate = true;
      localLate = atomicAdd(&wgBinCount[rec.bin], 1u);
    }
  }

  workgroupBarrier();

  if (li < BIN_COUNT) {
    let lc = atomicLoad(&wgBinCount[li]);
    if (lc != 0u) { wgBinBase[li] = atomicAdd(&counters[CNT_LATE + li], lc); }
  }

  workgroupBarrier();

  if (wantLate) {
    let bStart = binStart(rec.bin);
    let bCount = binStart(rec.bin + 1u) - bStart;
    let k = wgBinBase[rec.bin] + localLate;
    if (k < bCount) {
      let pairBase = candidates[cull.counts.x + id];
      args[REGION_LATE * cull.counts.x + bStart + k] =
        DrawIndexedIndirectArgs(rec.indexCount, rec.instCount, rec.firstIndex, rec.baseVertex, pairBase);
      countTris(rec);
    } else {
      atomicAdd(&stats[STAT_OVERFLOW], 1u);
    }
  }

  statsEnd(li);
}
