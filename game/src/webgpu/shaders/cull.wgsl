// GPU visibility (bead P3-01, ARCH1 3.4, 4 row 4). Composed after common.wgsl, which gives DrawRecord,
// DrawIndexedIndirectArgs, NO_INSTANCE, drawRecords (group 1 binding 0) and origins (group 1 binding 3).
//
// Two-phase occlusion culling, one thread per draw record:
//   cullEarly  (encode)      LOD by screen-space error, 6-plane frustum, then the PREVIOUS frame's Hi-Z with the
//                            previous matrices and origins. Survivors go to the early region; frustum-visible
//                            records the old pyramid hides go to `candidates`. Every LOD survivor also goes to
//                            the shadow region (casters outside the view still cast).
//   cullLate   (encodeLate)  after the early draws and the Hi-Z rebuild (hiz.wgsl), re-tests only the candidates
//                            against the CURRENT pyramid and appends what is now visible to the late region.
// Anything visible this frame is drawn by one of the two phases, so disocclusion never pops a frame late.
//
// Output layout (passes/cull.js mirrors it):
//   args        DrawIndexedIndirectArgs, 3 regions of recordCount slots: early | late | shadow. Records are sorted by
//               bin, so bin b owns slots binStart[b] .. binStart[b + 1] of each region. Survivors are compacted
//               to the front of their bin; the tail keeps the cleared zeros (instanceCount 0, a no-op draw).
//   visibleOut  pairs (record id, instance id or NO_INSTANCE). Camera pairs 0 .. cap, shadow pairs cap .. 2 cap.
//               Draw passes read this buffer as common.wgsl visibleIds (group 1 binding 2).
//               A draw's firstInstance is its first pair, so the vertex stage reads pair instance_index.
//   counters    CNT_* words below; passes/cull.js copies them to a readback ring for the profiler.
//
// LOD sign convention for DrawRecord.lodError (metres of geometric error):
//   0      always drawn
//   > 0    coarse proxy: drawn while its error projects to <= maxErrorPx (far away)
//   < 0    detail that replaces a proxy of error |lodError|: drawn while that error projects to > maxErrorPx
// Both sides measure from the sphere centre, so a proxy and its detail with one centre switch on the same frame.

struct CullParams {
  viewProj     : mat4x4<f32>,      // current, no jitter: pairs with originCurrent
  prevViewProj : mat4x4<f32>,      // previous frame: pairs with originPrevious
  planes       : array<vec4<f32>, 6>,  // inward normals, normalized; a zero normal (infinite far) always passes
  binStart     : array<vec4<u32>, 2>,  // BIN_COUNT + 1 slot offsets
  screen       : vec4<f32>,        // depth width, height, 1/width, 1/height
  lod          : vec4<f32>,        // pixels per metre at 1 m, max error px, near, 0
  counts       : vec4<u32>,        // recordCount, visible pair cap per view, flags (CULL_FLAG_*), Hi-Z mip count
}

const CULL_FLAG_HIZ : u32 = 1u;      // phase 1 may reject with the previous pyramid

// Counter words.
const CNT_EARLY      : u32 = 0u;     // + bin: early survivors per bin
const CNT_LATE       : u32 = 6u;     // + bin
const CNT_SHADOW     : u32 = 12u;    // + bin
const CNT_CURSOR     : u32 = 18u;    // camera visible pairs used
const CNT_SHADOW_CUR : u32 = 19u;    // shadow visible pairs used
const CNT_CANDIDATES : u32 = 20u;    // phase 2 candidates
const CNT_STATS      : u32 = 21u;    // first of the STAT_* words
const STAT_SUBMITTED : u32 = 0u;
const STAT_LOD       : u32 = 1u;     // rejected by screen-space error
const STAT_FRUSTUM   : u32 = 2u;
const STAT_OCCLUDED  : u32 = 3u;     // rejected by the previous pyramid (phase 2 candidates)
const STAT_LATE      : u32 = 4u;     // candidates the current pyramid shows
const STAT_HIDDEN    : u32 = 5u;     // candidates still hidden
const STAT_OVERFLOW  : u32 = 6u;     // bin or pair capacity exceeded (records not sorted by bin)
const STAT_TRIS      : u32 = 7u;     // camera triangles, early + late
const STAT_WORDS     : u32 = 8u;
const COUNTER_WORDS  : u32 = 32u;

const REGION_EARLY  : u32 = 0u;
const REGION_LATE   : u32 = 1u;
const REGION_SHADOW : u32 = 2u;

@group(3) @binding(0) var<uniform> cull : CullParams;
@group(3) @binding(1) var hiz : texture_2d<f32>;
@group(3) @binding(2) var<storage, read_write> args : array<DrawIndexedIndirectArgs>;
@group(3) @binding(3) var<storage, read_write> visibleOut : array<u32>;
@group(3) @binding(4) var<storage, read_write> candidates : array<u32>;
@group(3) @binding(5) var<storage, read_write> counters : array<atomic<u32>, COUNTER_WORDS>;

var<workgroup> stats : array<atomic<u32>, STAT_WORDS>;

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

// Append record `id` to a region: a compacted args slot in its bin and its visible pairs. Returns false on overflow.
fn emit(id : u32, rec : DrawRecord, region : u32) -> bool {
  let n = rec.instCount;
  let binCount = binStart(rec.bin + 1u) - binStart(rec.bin);
  let counter = select(select(CNT_EARLY, CNT_LATE, region == REGION_LATE), CNT_SHADOW, region == REGION_SHADOW);
  let k = atomicAdd(&counters[counter + rec.bin], 1u);
  if (k >= binCount) { return false; }
  let cap = cull.counts.y;
  let cursor = select(CNT_CURSOR, CNT_SHADOW_CUR, region == REGION_SHADOW);
  let first = atomicAdd(&counters[cursor], n);
  if (first + n > cap) { return false; }
  let pairBase = first + select(0u, cap, region == REGION_SHADOW);
  // shortcut: one thread writes every instance pair of its record; a per-instance cull dispatch replaces this
  // when foliage or transit records carry thousands of instances.
  for (var j = 0u; j < n; j++) {
    let p = 2u * (pairBase + j);
    visibleOut[p] = id;
    visibleOut[p + 1u] = select(rec.firstInst + j, NO_INSTANCE, rec.firstInst == NO_INSTANCE);
  }
  args[region * cull.counts.x + binStart(rec.bin) + k] =
    DrawIndexedIndirectArgs(rec.indexCount, n, rec.firstIndex, rec.baseVertex, pairBase);
  return true;
}

fn countTris(rec : DrawRecord) {
  atomicAdd(&stats[STAT_TRIS], rec.indexCount / 3u * rec.instCount);
}

fn early(id : u32) {
  let rec = drawRecords[id];
  if (rec.indexCount == 0u || rec.instCount == 0u || rec.bin >= BIN_COUNT) { return; }
  atomicAdd(&stats[STAT_SUBMITTED], 1u);
  let c = originCurrent(rec.originIndex) + rec.sphere.xyz;
  let r = rec.sphere.w;
  if (!lodVisible(c, rec.lodError)) { atomicAdd(&stats[STAT_LOD], 1u); return; }
  if (!emit(id, rec, REGION_SHADOW)) { atomicAdd(&stats[STAT_OVERFLOW], 1u); }
  if (!inFrustum(c, r)) { atomicAdd(&stats[STAT_FRUSTUM], 1u); return; }
  if ((cull.counts.z & CULL_FLAG_HIZ) != 0u) {
    let prev = originPrevious(rec.prevOrigin) + rec.sphere.xyz;
    if (occluded(prev, r, cull.prevViewProj)) {
      atomicAdd(&stats[STAT_OCCLUDED], 1u);
      candidates[atomicAdd(&counters[CNT_CANDIDATES], 1u)] = id;
      return;
    }
  }
  if (emit(id, rec, REGION_EARLY)) { countTris(rec); } else { atomicAdd(&stats[STAT_OVERFLOW], 1u); }
}

fn late(j : u32) {
  if (j >= atomicLoad(&counters[CNT_CANDIDATES])) { return; }
  let id = candidates[j];
  let rec = drawRecords[id];
  let c = originCurrent(rec.originIndex) + rec.sphere.xyz;
  if (occluded(c, rec.sphere.w, cull.viewProj)) { atomicAdd(&stats[STAT_HIDDEN], 1u); return; }
  atomicAdd(&stats[STAT_LATE], 1u);
  if (emit(id, rec, REGION_LATE)) { countTris(rec); } else { atomicAdd(&stats[STAT_OVERFLOW], 1u); }
}

// Workgroup-local stats, one global add per word per workgroup.
fn statsBegin(li : u32) {
  if (li < STAT_WORDS) { atomicStore(&stats[li], 0u); }
  workgroupBarrier();
}

fn statsEnd(li : u32) {
  workgroupBarrier();
  if (li < STAT_WORDS) {
    let v = atomicLoad(&stats[li]);
    if (v != 0u) { atomicAdd(&counters[CNT_STATS + li], v); }
  }
}

@compute @workgroup_size(64)
fn cullEarly(@builtin(global_invocation_id) gid : vec3u, @builtin(local_invocation_index) li : u32) {
  statsBegin(li);
  if (gid.x < cull.counts.x) { early(gid.x); }
  statsEnd(li);
}

@compute @workgroup_size(64)
fn cullLate(@builtin(global_invocation_id) gid : vec3u, @builtin(local_invocation_index) li : u32) {
  statsBegin(li);
  late(gid.x);
  statsEnd(li);
}
