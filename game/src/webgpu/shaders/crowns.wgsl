// GPU runtime for 6,517,922 Medziu_lajos measured Vilnius tree crowns (ARCH1 3.8, 3.9, 4 row 8; bead P4-04).
// Composed after common + sky-sample + shadow-sample + cluster-sample + ao-sample by engine/shader-lib.js.
// passes/crowns.js owns the pipelines and bind groups.
//
// Two-level GPU compute culling directly over renderAssets.crowns.getResidentChunks() (16-byte CrownRecords):
//   1. crownCullCells   (Level 1, 125 m cells): frustum + max distance + shadow box + conservative Hi-Z -> emits
//      64-crown work tiles into cellTiles and atomically increments dispatchArgs[chunkSlot].x.
//   2. crownCullCrowns  (Level 2, dispatchWorkgroupsIndirect): decodes each 16-byte CrownRecord, resolves ground
//      elevation from terrainHeightTex when groundM == 0 or GROUND_UNRESOLVED, runs frustum + Hi-Z occlusion +
//      sub-pixel cull + distance-band LOD with smooth cross-fade into near LOD0, mid LOD1 cards, far 8x8
//      octahedral impostors, and near shadow casters.
//   3. crownFinalizeIndirect: builds unified DrawIndexedIndirectArgs (with firstInstance for indirect-first-instance!)
//      for all 16 variants x (LOD0, LOD1, Shadow), batched impostor DrawIndirectArgs, and precomputes 3-term frame
//      sky irradiance once from skyAmbient() (zero per-fragment sky LUT fetches!).
//
// Rendering uses a depth-only alpha-test pre-pass (0 color attachments) followed by a zero-discard
// depthCompare='equal' shading pass for 100% hardware Early-Z rejection across overlapping crowns.

const CROWN_BIAS           : f32 = 32768.0;
const CROWN_HEIGHT_STEP    : f32 = 0.25;
const CROWN_RADIUS_STEP    : f32 = 0.1;
const CROWN_FLAG_GROUND    : u32 = 1u;
const CROWN_SLOT_BARK      : u32 = 54u;

const CROWN_SPECIES_COUNT  : u32 = 8u;
const CROWN_VARIANT_COUNT  : u32 = 16u;
const CROWN_LOD0_PER_VAR   : u32 = 1024u;
const CROWN_LOD1_PER_VAR   : u32 = 4096u;
const CROWN_IMPOSTOR_CAP   : u32 = 131072u;
const CROWN_SHADOW_PER_VAR : u32 = 2048u;

const CROWN_LOD0_BASE      : u32 = 0u;
const CROWN_LOD1_BASE      : u32 = 16384u;    // 16 * 1024
const CROWN_IMPOSTOR_BASE  : u32 = 81920u;    // 16384 + 16 * 4096
const CROWN_SHADOW_BASE    : u32 = 212992u;   // 81920 + 131072

const CROWN_MAX_TILES      : u32 = 8192u;

const CROWN_CULL_HIZ       : u32 = 1u;
const CROWN_CULL_SHADOW    : u32 = 2u;
const CROWN_CULL_FIRST_INS : u32 = 4u;

// Counter word offsets in cullCounters (64 u32s = 256 B).
const CCNT_LOD0            : u32 = 0u;   // 0..15: per-variant LOD0 count
const CCNT_LOD1            : u32 = 16u;  // 16..31: per-variant LOD1 count
const CCNT_SHADOW          : u32 = 32u;  // 32..47: per-variant shadow count
const CCNT_IMPOSTOR        : u32 = 48u;  // 48: total impostors
const CCNT_LOD0_TOTAL      : u32 = 49u;  // 49: total LOD0 budget guard
const CCNT_CELLS_VIS       : u32 = 50u;  // 50: visible 125 m cells
const CCNT_CELLS_CULLED    : u32 = 51u;  // 51: culled 125 m cells
const CCNT_CROWNS_TESTED   : u32 = 52u;  // 52: crowns tested in Level 2
const CCNT_CROWNS_FRUSTUM  : u32 = 53u;  // 53: crowns frustum-culled in Level 2
const CCNT_CROWNS_HIZ      : u32 = 54u;  // 54: crowns Hi-Z occluded in Level 2
const CCNT_OVERFLOW        : u32 = 55u;  // 55: capacity overflow count

// ---------------------------------------------------------------------------
// Structs (mirrored in passes/crowns.js and verified by tests/webgpu-crowns.test.js)

struct CrownParams {
  viewProjNoJitter : mat4x4<f32>,
  prevViewProj     : mat4x4<f32>,
  planes           : array<vec4<f32>, 6>,
  shadowPlanes     : array<vec4<f32>, 6>,
  anchorRel        : vec4<f32>,  // xyz = anchorWorld - camPos, w = defaultGroundM
  camMove          : vec4<f32>,  // xyz = currCamPos - prevCamPos, w = prevTimeSec
  lodParams        : vec4<f32>,  // x = lod0End, y = lod0HalfFade, z = lod1End, w = lod1HalfFade
  distParams       : vec4<f32>,  // x = maxDist, y = shadowMaxDist, z = windStrength, w = currTimeSec
  seasonParams     : vec4<f32>,  // x = autumn 0..1, y = winter 0..1, z = snow 0..1, w = alphaCutoff
  terrainBounds    : vec4<f32>,  // x = minX, y = minZ, z = invSpanX (<=0 off), w = invSpanZ
  terrainScale     : vec4<f32>,  // x = scaleY, y = offsetY, z = minY, w = maxY
  screenHiz        : vec4<f32>,  // x = width, y = height, z = 1/w, w = 1/h
  flags            : vec4<u32>,  // x = CROWN_CULL_*, y = hizMips, z = maxLod0Total, w = pxPerMetreBits (f32 bitcast)
}

struct ArchetypeInfo {
  refDims   : vec4<f32>,  // x = refHeightM, y = refRadiusM, z = impRadius, w = isConifer
  impCenter : vec4<f32>,  // xyz = impostor sphere center (archetype local), w = speciesIdx (0..7)
  lod0Wood  : vec4<u32>,  // x = indexCount, y = firstIndex, z = baseVertex, w = loaded
  lod0Leaf  : vec4<u32>,  // x = indexCount, y = firstIndex, z = baseVertex, w = pad
  lod1Wood  : vec4<u32>,  // x = indexCount, y = firstIndex, z = baseVertex, w = loaded
  lod1Leaf  : vec4<u32>,  // x = indexCount, y = firstIndex, z = baseVertex, w = pad
}

struct ArchetypeTable {
  items : array<ArchetypeInfo, 16>,
}

struct ChunkParams {
  centerRel   : vec4<f32>,  // xyz = (chunkCenterX - camX, -camY, chunkCenterZ - camZ), w = chunkSizeM
  centerWorld : vec4<f32>,  // x = chunkCenterX, y = chunkCenterZ, z = cullCellM, w = anchorY
  anchorOff   : vec4<f32>,  // x = chunkCenterX - anchorX, y = -anchorY, z = chunkCenterZ - anchorZ, w = 0
  counts      : vec4<u32>,  // x = crownCount, y = cellsPerSide, z = chunkSlot, w = cellCount
}

struct CrownInstance {
  posAndH : vec4<f32>,  // xyz = anchor-relative base metres, w = heightScale
  packed  : vec4<u32>,  // x = pack2x16float(radiusScale, yawRad), y = pack2x16float(crownHeight, lodFade), z = spec|var<<4|lod<<8|seed<<16, w = flags
}

struct DrawSlotUniform {
  info : vec4<u32>,     // x = variant, y = species, z = instanceBase (0 when indirect-first-instance), w = lodLevel
}

struct ViewOverrideUniform {
  viewProj  : mat4x4<f32>,
  sunDir    : vec4<f32>,  // xyz towards sun, w = normalInset (shadow) or planeY (reflection)
  bias      : vec4<f32>,  // x = casterPush (shadow) or camY (reflection), y = mode (0 shadow, 1 reflect), zw unused
  anchorRel : vec4<f32>,  // xyz = anchorWorld - overrideCamPos, w = 0
}

struct SkyIrrCache {
  up   : vec4<f32>,
  side : vec4<f32>,
  down : vec4<f32>,
}

// ---------------------------------------------------------------------------
// Group 3 pass-local bindings

@group(3) @binding(0)  var<uniform> crownParams : CrownParams;
@group(3) @binding(1)  var<uniform> archTable : ArchetypeTable;
@group(3) @binding(2)  var<uniform> chunkParams : ChunkParams;
@group(3) @binding(3)  var<storage, read> chunkCrowns : array<CrownRecord>;
@group(3) @binding(4)  var<storage, read> cellOffsets : array<u32>;
@group(3) @binding(5)  var<storage, read_write> cellTiles : array<vec2<u32>>;
@group(3) @binding(6)  var<storage, read_write> dispatchArgs : array<atomic<u32>>;
@group(3) @binding(7)  var<storage, read_write> visibleInstancesRW : array<CrownInstance>;
@group(3) @binding(8)  var<storage, read_write> cullCounters : array<atomic<u32>, 64>;
@group(3) @binding(9)  var<storage, read_write> indirectArgs : array<u32>;
@group(3) @binding(10) var terrainHeightTex : texture_2d<f32>;
@group(3) @binding(11) var hizTex : texture_2d<f32>;
@group(3) @binding(12) var<storage, read> visibleInstances : array<CrownInstance>;
@group(3) @binding(13) var<uniform> drawSlot : DrawSlotUniform;
@group(3) @binding(14) var leafAlbedoArr : texture_2d_array<f32>;
@group(3) @binding(15) var leafNraArr : texture_2d_array<f32>;
@group(3) @binding(16) var impostorColorArr : texture_2d_array<f32>;
@group(3) @binding(17) var impostorNdArr : texture_2d_array<f32>;
@group(3) @binding(18) var crownSampler : sampler;
@group(3) @binding(19) var<uniform> viewOverride : ViewOverrideUniform;
@group(3) @binding(20) var<storage, read_write> skyIrrRW : SkyIrrCache;
@group(3) @binding(21) var<storage, read> skyIrr : SkyIrrCache;

// ---------------------------------------------------------------------------
// Shared math & decoding helpers

fn crownHash11(p: u32) -> f32 {
  var h = p * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return f32((h >> 22u) ^ h) * (1.0 / 4294967296.0);
}

fn crownIgn(pixel: vec2f) -> f32 {
  let seed = floor(pixel) + f32(frame.frameIndex % 64u) * 5.588238;
  return fract(52.9829189 * fract(dot(seed, vec2f(0.06711056, 0.00583715))));
}

fn crownOctDecode(e: vec2f) -> vec3f {
  var n = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn crownOctEncode(n: vec3f) -> vec2f {
  let p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
  let w = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select(w, p, n.z >= 0.0);
}

fn crownOctEncodeY(n: vec3f) -> vec2f {
  let invL1 = 1.0 / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
  var p = n.xz * invL1;
  if (n.y < 0.0) {
    p = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  }
  return p;
}

fn crownRotY(v: vec3f, c: f32, s: f32) -> vec3f {
  return vec3f(v.x * c + v.z * s, v.y, -v.x * s + v.z * c);
}

fn crownMotionOf(currNj: vec4f, prevNj: vec4f) -> vec2f {
  let a = currNj.xy / max(currNj.w, 1e-6) * vec2f(0.5, -0.5);
  let b = prevNj.xy / max(prevNj.w, 1e-6) * vec2f(0.5, -0.5);
  return a - b;
}

fn crownMapSpecies(rawArchetype: u32, seed: u32) -> u32 {
  if (rawArchetype >= 1u && rawArchetype <= 8u) { return rawArchetype - 1u; }
  if (rawArchetype == 10u) { return (seed >> 1u) & 1u; }
  if (rawArchetype == 11u) { return select(3u, 6u, ((seed >> 1u) & 1u) != 0u); }
  if (rawArchetype == 9u) {
    let pick = (seed >> 1u) % 3u;
    return select(select(3u, 5u, pick == 1u), 2u, pick == 2u);
  }
  let pick = (seed >> 1u) & 3u;
  if (pick == 0u) { return 3u; }
  if (pick == 1u) { return 5u; }
  if (pick == 2u) { return 2u; }
  return 4u;
}

fn crownSampleTerrain(worldX: f32, worldZ: f32) -> f32 {
  if (crownParams.terrainBounds.z <= 0.0 || crownParams.terrainBounds.w <= 0.0) {
    return crownParams.anchorRel.w;
  }
  let u = clamp((worldX - crownParams.terrainBounds.x) * crownParams.terrainBounds.z, 0.0, 1.0);
  let v = clamp((worldZ - crownParams.terrainBounds.y) * crownParams.terrainBounds.w, 0.0, 1.0);
  let dims = textureDimensions(terrainHeightTex);
  let fx = u * f32(max(dims.x, 1u) - 1u);
  let fy = v * f32(max(dims.y, 1u) - 1u);
  let x0 = u32(floor(fx));
  let y0 = u32(floor(fy));
  let x1 = min(x0 + 1u, dims.x - 1u);
  let y1 = min(y0 + 1u, dims.y - 1u);
  let tx = fx - f32(x0);
  let ty = fy - f32(y0);
  let h00 = textureLoad(terrainHeightTex, vec2u(x0, y0), 0).r;
  let h10 = textureLoad(terrainHeightTex, vec2u(x1, y0), 0).r;
  let h01 = textureLoad(terrainHeightTex, vec2u(x0, y1), 0).r;
  let h11 = textureLoad(terrainHeightTex, vec2u(x1, y1), 0).r;
  let h = mix(mix(h00, h10, tx), mix(h01, h11, tx), ty);
  return h * crownParams.terrainScale.x + crownParams.terrainScale.y;
}

fn crownAabbInPlanes(bmin: vec3f, bmax: vec3f, planes: array<vec4<f32>, 6>) -> bool {
  for (var i = 0u; i < 6u; i++) {
    let p = planes[i];
    let pv = vec3f(
      select(bmin.x, bmax.x, p.x >= 0.0),
      select(bmin.y, bmax.y, p.y >= 0.0),
      select(bmin.z, bmax.z, p.z >= 0.0),
    );
    if (dot(p.xyz, pv) + p.w < 0.0) { return false; }
  }
  return true;
}

fn crownSphereInPlanes(c: vec3f, r: f32, planes: array<vec4<f32>, 6>) -> bool {
  for (var i = 0u; i < 6u; i++) {
    let p = planes[i];
    if (dot(p.xyz, c) + p.w < -r) { return false; }
  }
  return true;
}

fn crownOccludedHiZ(c: vec3f, r: f32) -> bool {
  if ((crownParams.flags.x & CROWN_CULL_HIZ) == 0u || crownParams.flags.y == 0u) {
    return false;
  }
  let vp = crownParams.prevViewProj;
  let cPrev = c + crownParams.camMove.xyz;
  var lo = vec2f(1.0);
  var hi = vec2f(-1.0);
  var nearest = 0.0;
  for (var i = 0u; i < 8u; i++) {
    let corner = cPrev + r * vec3f(
      select(-1.0, 1.0, (i & 1u) != 0u),
      select(-1.0, 1.0, (i & 2u) != 0u),
      select(-1.0, 1.0, (i & 4u) != 0u),
    );
    let clip = vp * vec4f(corner, 1.0);
    if (clip.w <= 1e-4) { return false; }
    let ndc = clip.xyz / clip.w;
    lo = min(lo, ndc.xy);
    hi = max(hi, ndc.xy);
    nearest = max(nearest, ndc.z);
  }
  if (nearest >= 1.0) { return false; }
  let uvLo = saturate(vec2f(lo.x, -hi.y) * 0.5 + 0.5 - crownParams.screenHiz.zw);
  let uvHi = saturate(vec2f(hi.x, -lo.y) * 0.5 + 0.5 + crownParams.screenHiz.zw);
  let base = vec2f(textureDimensions(hizTex, 0));
  let extent = (uvHi - uvLo) * base;
  let top = crownParams.flags.y - 1u;
  var level = min(u32(max(ceil(log2(max(max(extent.x, extent.y), 1.0))), 0.0)), top);
  var a = vec2u(0u);
  var b = vec2u(0u);
  loop {
    let size = textureDimensions(hizTex, level);
    a = min(vec2u(uvLo * vec2f(size)), size - 1u);
    b = min(vec2u(uvHi * vec2f(size)), size - 1u);
    if (all(b - a <= vec2u(1u)) || level >= top) { break; }
    level++;
  }
  if (any(b - a > vec2u(1u))) { return false; }
  let lvl = i32(level);
  let farthest = min(
    min(textureLoad(hizTex, a, lvl).r, textureLoad(hizTex, vec2u(b.x, a.y), lvl).r),
    min(textureLoad(hizTex, vec2u(a.x, b.y), lvl).r, textureLoad(hizTex, b, lvl).r),
  );
  return nearest < farthest;
}

// ---------------------------------------------------------------------------
// Level 1 Compute: 125 m cell culling

@compute @workgroup_size(64)
fn crownCullCells(@builtin(global_invocation_id) gid: vec3u) {
  let cellIdx = gid.x;
  let cellCount = chunkParams.counts.w;
  if (cellIdx >= cellCount) { return; }

  let start = cellOffsets[cellIdx];
  let end = cellOffsets[cellIdx + 1u];
  if (end <= start) { return; }

  let side = chunkParams.counts.y;
  let cx = cellIdx % side;
  let cz = cellIdx / side;
  let halfChunk = chunkParams.centerRel.w * 0.5;
  let cellM = chunkParams.centerWorld.z;

  let minX = chunkParams.centerRel.x - halfChunk + f32(cx) * cellM - 16.0;
  let maxX = minX + cellM + 32.0;
  let minZ = chunkParams.centerRel.z - halfChunk + f32(cz) * cellM - 16.0;
  let maxZ = minZ + cellM + 32.0;
  let camY = -chunkParams.centerRel.y;
  let minY = crownParams.terrainScale.z - camY - 2.0;
  let maxY = crownParams.terrainScale.w - camY + 48.0;

  let bmin = vec3f(minX, minY, minZ);
  let bmax = vec3f(maxX, maxY, maxZ);

  let nearX = clamp(0.0, minX, maxX);
  let nearZ = clamp(0.0, minZ, maxZ);
  let distXZ = length(vec2f(nearX, nearZ));

  var eyeVis = distXZ <= crownParams.distParams.x && crownAabbInPlanes(bmin, bmax, crownParams.planes);
  if (eyeVis) {
    let center = (bmin + bmax) * 0.5;
    let radius = length(bmax - center);
    if (crownOccludedHiZ(center, radius)) { eyeVis = false; }
  }

  let shadowOn = (crownParams.flags.x & CROWN_CULL_SHADOW) != 0u;
  let shadowVis = shadowOn && distXZ <= crownParams.distParams.y && crownAabbInPlanes(bmin, bmax, crownParams.shadowPlanes);

  if (!eyeVis && !shadowVis) {
    atomicAdd(&cullCounters[CCNT_CELLS_CULLED], 1u);
    return;
  }

  atomicAdd(&cullCounters[CCNT_CELLS_VIS], 1u);
  let count = end - start;
  let numTiles = (count + 63u) >> 6u;
  let slotOff = chunkParams.counts.z * 4u;
  let tileBase = atomicAdd(&dispatchArgs[slotOff], numTiles);
  let visMask = select(0u, 1u, eyeVis) | select(0u, 2u, shadowVis);

  for (var t = 0u; t < numTiles; t++) {
    let dst = tileBase + t;
    if (dst < CROWN_MAX_TILES) {
      let first = start + t * 64u;
      let n = min(64u, end - first);
      cellTiles[dst] = vec2u(first, n | (visMask << 16u));
    }
  }
}

// ---------------------------------------------------------------------------
// Level 2 Compute: per-crown frustum + Hi-Z + distance-band LOD classification

@compute @workgroup_size(64)
fn crownCullCrowns(
  @builtin(workgroup_id) wg: vec3u,
  @builtin(local_invocation_id) lid: vec3u,
) {
  let tileIdx = wg.x;
  if (tileIdx >= CROWN_MAX_TILES) { return; }
  let tile = cellTiles[tileIdx];
  let tileCount = tile.y & 0xffffu;
  if (lid.x >= tileCount) { return; }

  let crownIdx = tile.x + lid.x;
  if (crownIdx >= chunkParams.counts.x) { return; }

  let visMask = (tile.y >> 16u) & 3u;
  let rec = chunkCrowns[crownIdx];

  let dx = (f32(rec.xz & 0xffffu) - CROWN_BIAS) * 0.1;
  let dz = (f32((rec.xz >> 16u) & 0xffffu) - CROWN_BIAS) * 0.1;
  let rawGroundM = f32(rec.yHeightRadius & 0xffffu) * 0.1;
  let heightM = max(f32((rec.yHeightRadius >> 16u) & 0xffu) * CROWN_HEIGHT_STEP, 1.5);
  let radiusM = max(f32((rec.yHeightRadius >> 24u) & 0xffu) * CROWN_RADIUS_STEP, 0.5);
  let rawArch = rec.speciesConditionSeed & 0xffu;
  let seed = (rec.speciesConditionSeed >> 16u) & 0xffffu;
  let flags = rec.flagsReserved & 0xffffu;

  let worldX = chunkParams.centerWorld.x + dx;
  let worldZ = chunkParams.centerWorld.y + dz;
  let unresolved = (flags & CROWN_FLAG_GROUND) != 0u || rawGroundM <= 0.01;
  let groundY = select(rawGroundM, crownSampleTerrain(worldX, worldZ), unresolved);

  let anchorPos = vec3f(chunkParams.anchorOff.x + dx, groundY + chunkParams.anchorOff.y, chunkParams.anchorOff.z + dz);
  let posCam = anchorPos + crownParams.anchorRel.xyz;

  let sphereCenter = posCam + vec3f(0.0, heightM * 0.55, 0.0);
  let sphereRadius = max(heightM * 0.58, radiusM * 1.35);
  let dist = length(sphereCenter);

  let wantShadow = (visMask & 2u) != 0u && dist <= crownParams.distParams.y && crownSphereInPlanes(sphereCenter, sphereRadius, crownParams.shadowPlanes);
  var wantEye = (visMask & 1u) != 0u;
  if (wantEye) {
    atomicAdd(&cullCounters[CCNT_CROWNS_TESTED], 1u);
    if (dist - sphereRadius > crownParams.distParams.x) {
      wantEye = false;
    } else if (!crownSphereInPlanes(sphereCenter, sphereRadius, crownParams.planes)) {
      atomicAdd(&cullCounters[CCNT_CROWNS_FRUSTUM], 1u);
      wantEye = false;
    } else {
      // Sub-pixel horizon cull + progressive distant understory thinning (> 340 m) while keeping tall canopy silhouettes.
      let pxPerM = bitcast<f32>(crownParams.flags.w);
      let screenPx = sphereRadius * pxPerM / max(dist, 1.0);
      if (dist > 165.0 && screenPx < 3.6) {
        wantEye = false;
      } else if (dist > 340.0) {
        let keepProb = clamp(1.0 - (dist - 340.0) / 1300.0, 0.14, 1.0);
        let tallBoost = smoothstep(12.0, 24.0, heightM) * 0.28;
        if (crownHash11(seed ^ (crownIdx * 2654435761u)) > min(keepProb + tallBoost, 1.0)) {
          wantEye = false;
        }
      }
      if (wantEye && dist > sphereRadius * 2.5 && crownOccludedHiZ(sphereCenter, sphereRadius)) {
        atomicAdd(&cullCounters[CCNT_CROWNS_HIZ], 1u);
        wantEye = false;
      }
    }
  }
  if (!wantEye && !wantShadow) { return; }

  let species = crownMapSpecies(rawArch, seed);
  let variant = species * 2u + (seed & 1u);
  let arch = archTable.items[variant];
  let heightScale = clamp(heightM / max(arch.refDims.x, 1.0), 0.12, 3.5);
  let radiusScale = clamp(radiusM / max(arch.refDims.y, 0.5), 0.18, 3.5);
  let yaw = f32(seed) * (6.2831853 / 65536.0);
  let packedRadYaw = pack2x16float(vec2f(radiusScale, yaw));

  // Shadow caster classification (near trees inside cascade 0 shadow range).
  if (wantShadow && arch.lod1Wood.w != 0u) {
    let idx = atomicAdd(&cullCounters[CCNT_SHADOW + variant], 1u);
    if (idx < CROWN_SHADOW_PER_VAR) {
      let dst = CROWN_SHADOW_BASE + variant * CROWN_SHADOW_PER_VAR + idx;
      let zShadow = species | (variant << 4u) | (1u << 8u) | (seed << 16u);
      visibleInstancesRW[dst] = CrownInstance(
        vec4f(anchorPos, heightScale),
        vec4u(packedRadYaw, pack2x16float(vec2f(heightM, 1.0)), zShadow, flags),
      );
    }
  }

  if (!wantEye) { return; }

  let sizeFactor = clamp(heightM / 18.0, 0.55, 1.45);
  let effDist = dist / sizeFactor;

  let lod0End = crownParams.lodParams.x;
  let lod0Fade = crownParams.lodParams.y;
  let lod1End = crownParams.lodParams.z;
  let lod1Fade = crownParams.lodParams.w;

  let jitter = (crownHash11(seed ^ (crownIdx * 1664525u)) - 0.5) * 0.14;
  let d0 = lod0End * (1.0 + jitter);
  let d1 = lod1End * (1.0 + jitter);

  let hasLod0 = arch.lod0Wood.w != 0u;
  let hasLod1 = arch.lod1Wood.w != 0u;

  var emittedLod0 = false;
  if (hasLod0 && effDist < d0 + lod0Fade) {
    let total0 = atomicAdd(&cullCounters[CCNT_LOD0_TOTAL], 1u);
    if (total0 < crownParams.flags.z) {
      let slot = atomicAdd(&cullCounters[CCNT_LOD0 + variant], 1u);
      if (slot < CROWN_LOD0_PER_VAR) {
        let fade = 1.0 - smoothstep(d0 - lod0Fade, d0 + lod0Fade, effDist);
        let dst = CROWN_LOD0_BASE + variant * CROWN_LOD0_PER_VAR + slot;
        let z0 = species | (variant << 4u) | (0u << 8u) | (seed << 16u);
        visibleInstancesRW[dst] = CrownInstance(
          vec4f(anchorPos, heightScale),
          vec4u(packedRadYaw, pack2x16float(vec2f(heightM, fade)), z0, flags),
        );
        emittedLod0 = true;
      } else {
        atomicAdd(&cullCounters[CCNT_OVERFLOW], 1u);
      }
    }
  }

  let needLod1 = hasLod1 && ((effDist >= d0 - lod0Fade && effDist < d1 + lod1Fade) || (!emittedLod0 && effDist < d1 + lod1Fade));
  var emittedLod1 = false;
  if (needLod1) {
    let slot = atomicAdd(&cullCounters[CCNT_LOD1 + variant], 1u);
    if (slot < CROWN_LOD1_PER_VAR) {
      let fadeIn = select(smoothstep(d0 - lod0Fade, d0 + lod0Fade, effDist), 1.0, !emittedLod0);
      let fadeOut = 1.0 - smoothstep(d1 - lod1Fade, d1 + lod1Fade, effDist);
      let fade = min(fadeIn, fadeOut);
      let dst = CROWN_LOD1_BASE + variant * CROWN_LOD1_PER_VAR + slot;
      let z1 = species | (variant << 4u) | (1u << 8u) | (seed << 16u);
      visibleInstancesRW[dst] = CrownInstance(
        vec4f(anchorPos, heightScale),
        vec4u(packedRadYaw, pack2x16float(vec2f(heightM, fade)), z1, flags),
      );
      emittedLod1 = true;
    } else {
      atomicAdd(&cullCounters[CCNT_OVERFLOW], 1u);
    }
  }

  let needImp = (effDist >= d1 - lod1Fade) || (!emittedLod0 && !emittedLod1);
  if (needImp) {
    let slot = atomicAdd(&cullCounters[CCNT_IMPOSTOR], 1u);
    if (slot < CROWN_IMPOSTOR_CAP) {
      let fadeIn = select(smoothstep(d1 - lod1Fade, d1 + lod1Fade, effDist), 1.0, !emittedLod1);
      let farFade = 1.0 - smoothstep(crownParams.distParams.x * 0.86, crownParams.distParams.x, dist);
      let fade = min(fadeIn, farFade);
      let dst = CROWN_IMPOSTOR_BASE + slot;
      let z2 = species | (variant << 4u) | (2u << 8u) | (seed << 16u);
      visibleInstancesRW[dst] = CrownInstance(
        vec4f(anchorPos, heightScale),
        vec4u(packedRadYaw, pack2x16float(vec2f(heightM, fade)), z2, flags),
      );
    } else {
      atomicAdd(&cullCounters[CCNT_OVERFLOW], 1u);
    }
  }
}

// ---------------------------------------------------------------------------
// Finalize indirect draw buffers + precompute frame sky irradiance (1 workgroup)
// Indirect slots (20 B each, 97 slots):
//   0..15:  LOD0 wood    16..31: LOD0 leaf
//   32..47: LOD1 wood    48..63: LOD1 leaf
//   64..79: Shadow wood  80..95: Shadow leaf
//   96:     Impostors DrawIndirectArgs (6 verts x impCount)

@compute @workgroup_size(64)
fn crownFinalizeIndirect(@builtin(local_invocation_id) lid: vec3u) {
  let i = lid.x;
  let useFirst = (crownParams.flags.x & CROWN_CULL_FIRST_INS) != 0u;
  if (i < CROWN_VARIANT_COUNT) {
    let arch = archTable.items[i];
    let n0 = min(atomicLoad(&cullCounters[CCNT_LOD0 + i]), CROWN_LOD0_PER_VAR);
    let n1 = min(atomicLoad(&cullCounters[CCNT_LOD1 + i]), CROWN_LOD1_PER_VAR);
    let ns = min(atomicLoad(&cullCounters[CCNT_SHADOW + i]), CROWN_SHADOW_PER_VAR);
    let f0 = select(0u, CROWN_LOD0_BASE + i * CROWN_LOD0_PER_VAR, useFirst);
    let f1 = select(0u, CROWN_LOD1_BASE + i * CROWN_LOD1_PER_VAR, useFirst);
    let fs = select(0u, CROWN_SHADOW_BASE + i * CROWN_SHADOW_PER_VAR, useFirst);

    let o0w = i * 5u;
    indirectArgs[o0w + 0u] = arch.lod0Wood.x;
    indirectArgs[o0w + 1u] = select(0u, n0, arch.lod0Wood.x > 0u);
    indirectArgs[o0w + 2u] = arch.lod0Wood.y;
    indirectArgs[o0w + 3u] = arch.lod0Wood.z;
    indirectArgs[o0w + 4u] = f0;

    let o0l = (16u + i) * 5u;
    indirectArgs[o0l + 0u] = arch.lod0Leaf.x;
    indirectArgs[o0l + 1u] = select(0u, n0, arch.lod0Leaf.x > 0u);
    indirectArgs[o0l + 2u] = arch.lod0Leaf.y;
    indirectArgs[o0l + 3u] = arch.lod0Leaf.z;
    indirectArgs[o0l + 4u] = f0;

    let o1w = (32u + i) * 5u;
    indirectArgs[o1w + 0u] = arch.lod1Wood.x;
    indirectArgs[o1w + 1u] = select(0u, n1, arch.lod1Wood.x > 0u);
    indirectArgs[o1w + 2u] = arch.lod1Wood.y;
    indirectArgs[o1w + 3u] = arch.lod1Wood.z;
    indirectArgs[o1w + 4u] = f1;

    let o1l = (48u + i) * 5u;
    indirectArgs[o1l + 0u] = arch.lod1Leaf.x;
    indirectArgs[o1l + 1u] = select(0u, n1, arch.lod1Leaf.x > 0u);
    indirectArgs[o1l + 2u] = arch.lod1Leaf.y;
    indirectArgs[o1l + 3u] = arch.lod1Leaf.z;
    indirectArgs[o1l + 4u] = f1;

    let osw = (64u + i) * 5u;
    indirectArgs[osw + 0u] = arch.lod1Wood.x;
    indirectArgs[osw + 1u] = select(0u, ns, arch.lod1Wood.x > 0u);
    indirectArgs[osw + 2u] = arch.lod1Wood.y;
    indirectArgs[osw + 3u] = arch.lod1Wood.z;
    indirectArgs[osw + 4u] = fs;

    let osl = (80u + i) * 5u;
    indirectArgs[osl + 0u] = arch.lod1Leaf.x;
    indirectArgs[osl + 1u] = select(0u, ns, arch.lod1Leaf.x > 0u);
    indirectArgs[osl + 2u] = arch.lod1Leaf.y;
    indirectArgs[osl + 3u] = arch.lod1Leaf.z;
    indirectArgs[osl + 4u] = fs;
  }

  if (i == 0u) {
    let nImp = min(atomicLoad(&cullCounters[CCNT_IMPOSTOR]), CROWN_IMPOSTOR_CAP);
    let oi = 96u * 5u;
    indirectArgs[oi + 0u] = 6u;
    indirectArgs[oi + 1u] = nImp;
    indirectArgs[oi + 2u] = 0u;
    indirectArgs[oi + 3u] = 0u;
    indirectArgs[oi + 4u] = 0u;

    let upIrr = skyAmbient(vec3f(0.0, 1.0, 0.0));
    let sideIrr = (skyAmbient(vec3f(1.0, 0.0, 0.0)) + skyAmbient(vec3f(-1.0, 0.0, 0.0))
                 + skyAmbient(vec3f(0.0, 0.0, 1.0)) + skyAmbient(vec3f(0.0, 0.0, -1.0))) * 0.25;
    let downIrr = skyAmbient(vec3f(0.0, -1.0, 0.0));
    skyIrrRW.up = vec4f(upIrr, 0.0);
    skyIrrRW.side = vec4f(sideIrr, 0.0);
    skyIrrRW.down = vec4f(downIrr, 0.0);
  }
}

// ---------------------------------------------------------------------------
// Analytic wind sway from VT36 wind_key

fn crownWindCurr(localPos: vec3f, windKey: u32, treeWorldXZ: vec2f, crownSeed: u32, timeSec: f32, isLod0: bool) -> vec3f {
  let strength = crownParams.distParams.z;
  if (strength <= 0.0001) { return vec3f(0.0); }
  let bend = f32(windKey & 0xffu) * (1.0 / 255.0);
  if (bend <= 0.001) { return vec3f(0.0); }

  let level = (windKey >> 8u) & 0xffu;
  let treePhase = crownHash11(crownSeed) * 6.2831853;
  let windDir = vec2f(0.953, 0.303);
  let windPerp = vec2f(-0.303, 0.953);
  let gust = 0.72 + 0.28 * sin(dot(treeWorldXZ, vec2f(0.032, 0.014)) - timeSec * 0.78);

  let swayArg = timeSec * 1.15 + treePhase;
  let s1 = sin(swayArg);
  let c1 = cos(swayArg);
  let trunkAmp = bend * bend * strength * 0.40 * gust;
  var dXZ = windDir * ((0.35 + s1 * 0.72) * trunkAmp) + windPerp * (c1 * trunkAmp * 0.32);
  var dY = -abs(s1) * trunkAmp * 0.07;

  if (isLod0 && level >= 1u) {
    let phase = f32((windKey >> 16u) & 0xffffu) * (6.2831853 / 65535.0);
    let brArg = timeSec * 2.4 + phase + treePhase;
    let s2 = sin(brArg);
    let brAmp = bend * strength * 0.10 * gust;
    dXZ += windDir * (s2 * brAmp) + windPerp * (cos(brArg) * brAmp * 0.55);
    dY += s2 * brAmp * 0.22;
    if (level >= 4u) {
      let fArg = timeSec * 5.8 + phase + dot(localPos, vec3f(2.7, 3.9, 2.3));
      let fAmp = (0.35 + 0.65 * bend) * strength * 0.036 * gust;
      dXZ += vec2f(sin(fArg), cos(fArg)) * fAmp;
    }
  }
  return vec3f(dXZ.x, dY, dXZ.y);
}

struct WindPair {
  curr : vec3f,
  prev : vec3f,
}

fn crownWindPair(localPos: vec3f, windKey: u32, treeWorldXZ: vec2f, crownSeed: u32, timeSec: f32, dt: f32, isLod0: bool) -> WindPair {
  let strength = crownParams.distParams.z;
  if (strength <= 0.0001) { return WindPair(vec3f(0.0), vec3f(0.0)); }
  let bend = f32(windKey & 0xffu) * (1.0 / 255.0);
  if (bend <= 0.001) { return WindPair(vec3f(0.0), vec3f(0.0)); }

  let level = (windKey >> 8u) & 0xffu;
  let treePhase = crownHash11(crownSeed) * 6.2831853;
  let windDir = vec2f(0.953, 0.303);
  let windPerp = vec2f(-0.303, 0.953);

  let gust = 0.72 + 0.28 * sin(dot(treeWorldXZ, vec2f(0.032, 0.014)) - timeSec * 0.78);

  let swayArg = timeSec * 1.15 + treePhase;
  let s1 = sin(swayArg);
  let c1 = cos(swayArg);
  let trunkAmp = bend * bend * strength * 0.40 * gust;
  var dXZ = windDir * ((0.35 + s1 * 0.72) * trunkAmp) + windPerp * (c1 * trunkAmp * 0.32);
  var vXZ = windDir * (c1 * 0.83 * trunkAmp) - windPerp * (s1 * 0.37 * trunkAmp);
  var dY = -abs(s1) * trunkAmp * 0.07;

  if (isLod0 && level >= 1u) {
    let phase = f32((windKey >> 16u) & 0xffffu) * (6.2831853 / 65535.0);
    let brArg = timeSec * 2.4 + phase + treePhase;
    let s2 = sin(brArg);
    let c2 = cos(brArg);
    let brAmp = bend * strength * 0.10 * gust;
    dXZ += windDir * (s2 * brAmp) + windPerp * (c2 * brAmp * 0.55);
    vXZ += windDir * (c2 * 2.4 * brAmp) - windPerp * (s2 * 1.32 * brAmp);
    dY += s2 * brAmp * 0.22;
    if (level >= 4u) {
      let fArg = timeSec * 5.8 + phase + dot(localPos, vec3f(2.7, 3.9, 2.3));
      let s3 = sin(fArg);
      let c3 = cos(fArg);
      let fAmp = (0.35 + 0.65 * bend) * strength * 0.036 * gust;
      dXZ += vec2f(s3, c3) * fAmp;
      vXZ += vec2f(c3, -s3) * (5.8 * fAmp);
    }
  }

  return WindPair(vec3f(dXZ.x, dY, dXZ.y), vec3f(dXZ.x - vXZ.x * dt, dY, dXZ.y - vXZ.y * dt));
}

// ---------------------------------------------------------------------------
// Seasonal Lithuanian foliage tinting & procedural bark

fn crownSeasonalFactors() -> vec3f {
  var autumn = crownParams.seasonParams.x;
  var winter = crownParams.seasonParams.y;
  var snow = crownParams.seasonParams.z;
  if (autumn <= 0.0 && winter <= 0.0 && snow <= 0.0) {
    let day = frame.time.z;
    let seasonW = clamp(frame.time.w, 0.0, 1.0);
    if (day > 0.0) {
      autumn = smoothstep(245.0, 285.0, day) * (1.0 - smoothstep(305.0, 335.0, day));
      winter = max(smoothstep(310.0, 345.0, day), 1.0 - smoothstep(55.0, 105.0, day));
      snow = max(seasonW, winter * 0.85);
    } else {
      snow = seasonW;
      winter = smoothstep(0.55, 0.95, seasonW);
      autumn = smoothstep(0.15, 0.45, seasonW) * (1.0 - smoothstep(0.55, 0.85, seasonW));
    }
  }
  return vec3f(autumn, winter, snow);
}

fn crownAutumnColor(species: u32, h: f32) -> vec3f {
  if (species == 2u) { return mix(vec3f(0.78, 0.48, 0.03), vec3f(0.92, 0.62, 0.05), h); }
  if (species == 3u) { return mix(vec3f(0.68, 0.46, 0.04), vec3f(0.82, 0.56, 0.07), h); }
  if (species == 4u) { return mix(vec3f(0.36, 0.11, 0.02), vec3f(0.50, 0.18, 0.03), h); }
  if (species == 5u) { return mix(vec3f(0.76, 0.18, 0.02), vec3f(0.88, 0.36, 0.03), h); }
  if (species == 6u) { return mix(vec3f(0.45, 0.38, 0.06), vec3f(0.58, 0.48, 0.09), h); }
  return mix(vec3f(0.72, 0.52, 0.05), vec3f(0.85, 0.62, 0.08), h);
}

fn crownApplySeasonAndVariation(baseAlbedo: vec3f, species: u32, seed: u32, worldN: vec3f, isConifer: bool) -> vec3f {
  let h0 = crownHash11(seed * 73u + 19u);
  let h1 = crownHash11(seed * 197u + 41u);
  let sf = crownSeasonalFactors();
  let autumn = sf.x;
  let snow = sf.z;

  let summerTint = vec3f(0.92 + 0.16 * h0, 0.90 + 0.20 * h1, 0.88 + 0.16 * (1.0 - h0));
  var col = baseAlbedo * summerTint;

  if (!isConifer && autumn > 0.001) {
    let localAutumn = clamp((autumn - (h0 - 0.5) * 0.35) * 1.35, 0.0, 1.0);
    let lum = dot(col, vec3f(0.2126, 0.7152, 0.0722));
    let autCol = crownAutumnColor(species, h1) * clamp(lum * 3.8 + 0.32, 0.40, 1.50);
    col = mix(col, autCol, localAutumn * 0.92);
  }
  if (snow > 0.001) {
    let snowMask = smoothstep(0.32, 0.84, worldN.y) * snow * select(0.55, 0.88, isConifer);
    col = mix(col, vec3f(0.78, 0.83, 0.90), snowMask);
  }
  return col;
}

fn crownBarkAlbedo(species: u32, uv: vec2f, localY: f32, refH: f32, seed: u32) -> vec3f {
  let phase = f32(seed & 255u) * 0.17;
  let n1 = fract(sin(dot(floor(uv * vec2f(6.0, 2.0) + phase), vec2f(127.1, 311.7))) * 43758.5453);
  let ridge = 0.5 + 0.5 * sin(uv.x * 24.0 + sin(uv.y * 5.0 + phase) * 2.2);
  let grain = mix(0.75, 1.22, ridge * 0.65 + n1 * 0.35);

  if (species == 2u) {
    let lenticel = smoothstep(0.82, 0.95, sin(uv.y * 42.0 + sin(uv.x * 9.0 + phase) * 1.8) * 0.5 + 0.5)
                 * smoothstep(0.35, 0.75, sin(uv.x * 11.0 + uv.y * 3.7 + phase) * 0.5 + 0.5);
    let baseDark = 1.0 - smoothstep(0.8, 2.2, localY);
    var c = mix(vec3f(0.74, 0.70, 0.63), vec3f(0.055, 0.044, 0.038), lenticel * 0.82);
    c = mix(c, vec3f(0.085, 0.068, 0.055) * grain, baseDark * 0.88);
    return c;
  }
  if (species == 0u) {
    let lower = vec3f(0.11, 0.068, 0.044) * grain;
    let upper = vec3f(0.42, 0.16, 0.058) * mix(0.82, 1.18, ridge);
    return mix(lower, upper, smoothstep(refH * 0.40, refH * 0.60, localY));
  }
  if (species == 1u) { return vec3f(0.13, 0.078, 0.052) * grain; }
  if (species == 4u) { return vec3f(0.10, 0.078, 0.058) * grain; }
  if (species == 5u) { return vec3f(0.098, 0.084, 0.070) * grain; }
  if (species == 6u) { return vec3f(0.125, 0.105, 0.075) * grain; }
  if (species == 7u) { return vec3f(0.145, 0.128, 0.108) * grain; }
  return vec3f(0.105, 0.085, 0.066) * grain;
}

// ---------------------------------------------------------------------------
// Fast 0-tap sky irradiance + aerial + shading

fn crownEvalSkyIrr(n: vec3f) -> vec3f {
  let y = n.y;
  let upMix = select(mix(skyIrr.side.rgb, skyIrr.down.rgb, -y), mix(skyIrr.side.rgb, skyIrr.up.rgb, y), y >= 0.0);
  let dayFloor = vec3f(0.32, 0.44, 0.62) * max(frame.sunDir.w * 0.15 * saturate(frame.sunDir.y * 2.5 + 0.2), 0.0);
  return max(upMix * max(frame.sunColor.w, 1.0), dayFloor * (0.58 + 0.42 * y));
}

fn crownShadowFast(posCam: vec3f, nrm: vec3f, depthVS: f32) -> f32 {
  if (cascades.splits.y <= 0.0 || depthVS >= cascades.splits.y) { return 1.0; }
  let ci = select(1u, 0u, depthVS < cascades.splits.x);
  let l = normalize(frame.sunDir.xyz);
  let texel = cascades.texelSize[ci];
  let p = posCam + nrm * (texel * 1.4) + l * (texel * 0.25);
  let s = cascades.viewProj[ci] * vec4f(p, 1.0);
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || s.z > 1.0) { return 1.0; }
  return textureSampleCompareLevel(shadowCascades, shadowSampler, uv, i32(ci), s.z);
}

fn crownAerialFactors(posCam: vec3f) -> vec4f {
  let dist = length(posCam);
  if (dist < 1.0) { return vec4f(0.0, 0.0, 0.0, 1.0); }
  let rd = posCam / dist;
  let sunFlat = frame.sunDir.xz;
  let front = select(vec2f(1.0, 0.0), sunFlat * inverseSqrt(max(dot(sunFlat, sunFlat), 1e-12)), dot(sunFlat, sunFlat) > 1e-8);
  let flatLen = length(rd.xz);
  let delta = select(0.0, acos(clamp(dot(rd.xz / max(flatLen, 1e-6), front), -1.0, 1.0)), flatLen > 1e-6);
  let elevation = asin(clamp(rd.y, -1.0, 1.0));
  let u = sqrt(delta * 0.31830989);
  let v = 0.5 + 0.5 * sign(elevation) * sqrt(abs(elevation) * 0.63661977);
  let w = sqrt(min(dist * 0.000025, 1.0));
  let uvw = vec3f(vec2f(u, v) * (31.0 / 32.0) + 0.5 / 32.0, w - 0.5 / 32.0);
  let air = textureSampleLevel(aerialLut, clampSampler, uvw, 0.0);
  let t = clamp(w * 32.0, 0.0, 1.0);
  return vec4f(air.rgb * t, mix(1.0, air.a, t));
}

fn crownShortAerial(posCam: vec3f) -> vec4f {
  let dist = length(posCam);
  let f = clamp(dist * 0.00022, 0.0, 0.06);
  return vec4f(skyIrr.side.rgb * (f * 0.16), 1.0 - f);
}

fn crownShade(
  posCam: vec3f,
  worldN: vec3f,
  albedo: vec3f,
  roughness: f32,
  bakedAo: f32,
  translucency: f32,
  fragPos: vec4f,
  air: vec4f,
  shadowMode: u32,
) -> vec3f {
  let n = normalize(worldN);
  let invDist = inverseSqrt(max(dot(posCam, posCam), 1e-4));
  let v = -posCam * invDist;
  let l = normalize(frame.sunDir.xyz);
  let depthVS = (frame.viewProj * vec4f(posCam, 1.0)).w;

  var color = vec3f(0.0);
  if (frame.sunDir.w > 0.0 && l.y > -0.05) {
    var vis = 1.0;
    if (shadowMode == 2u) { vis = sunShadow(posCam, n, depthVS); }
    else if (shadowMode == 1u) { vis = crownShadowFast(posCam, n, depthVS); }

    let effVis = select(vis, mix(0.20, 1.0, vis), translucency > 0.1);
    let sunIrr = frame.sunColor.rgb * (frame.sunDir.w * effVis);
    let wrap = select(0.08, 0.48, translucency > 0.05);
    let nlRaw = dot(n, l);
    let nlWrap = saturate((nlRaw + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
    let diff = albedo * (1.0 / 3.14159265) * nlWrap;

    var spec = vec3f(0.0);
    if (shadowMode > 0u && nlRaw > 0.0) {
      let hv = normalize(l + v);
      let nh = saturate(dot(n, hv));
      let vh = saturate(dot(v, hv));
      let a2 = max(roughness * roughness * roughness * roughness, 0.008);
      let d = nh * nh * (a2 - 1.0) + 1.0;
      let ndf = a2 / (3.14159265 * d * d);
      let f = 0.03 + 0.97 * pow(1.0 - vh, 5.0);
      spec = vec3f(f * ndf * 0.22 * nlRaw);
    }

    var sss = vec3f(0.0);
    if (translucency > 0.01) {
      let backView = pow(saturate(dot(-l, v)), 3.0);
      let thinRim = 0.35 + 0.65 * saturate(-nlRaw * 0.5 + 0.5);
      let sssTint = albedo * vec3f(1.30, 1.45, 0.55);
      sss = sssTint * (backView * thinRim * translucency * 0.95 * (0.4 + 0.6 * bakedAo) * mix(0.45, 1.0, vis));
    }
    color += (diff + spec) * sunIrr + sss * (frame.sunColor.rgb * frame.sunDir.w);
  }

  let ao = select(bakedAo, ambientOcclusion(fragPos, bakedAo), shadowMode == 2u);
  let skyN = crownEvalSkyIrr(n);
  let bounceTint = mix(vec3f(1.0), vec3f(0.92, 1.08, 0.80), select(0.0, 0.45, translucency > 0.1));
  color += albedo * (1.0 / 3.14159265) * skyN * bounceTint * (0.35 + 0.65 * ao);

  if (frame.city.y > 0.01 || frame.sunDir.y < 0.12) {
    color += localLights(posCam, n, v, Surface(albedo, roughness, vec3f(0.03), 0.0), fragPos);
  }
  return color * air.w + air.rgb;
}

// ---------------------------------------------------------------------------
// Pass 1: Split Depth-Only Pre-Pass
//   - Wood trunks/branches: vertex-only (0 fragment shader, cullMode='back') -> 2x HW depth rate + zero trunk dither!
//   - Leaf cards: lean uniform textureSample alpha-test (no manual dpdx/dpdy, no wood branch!)
//   - Impostors: single-tap nearest octahedral cell alpha-test (1 tap instead of 3!)

struct CrownDepthOut {
  @invariant @builtin(position) clip : vec4f,
  @location(0) uv   : vec2f,
  @location(1) fade : f32,
  @location(2) @interpolate(flat) flags : u32, // bits 0..3 species, bit 4 conifer
}

@vertex
fn crownMeshDepthVs(v: VT36In, @builtin(instance_index) ii: u32) -> CrownDepthOut {
  let inst = visibleInstances[drawSlot.info.z + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let hFade = unpack2x16float(inst.packed.y);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let species = inst.packed.z & 0xfu;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let lodBit = (inst.packed.z >> 8u) & 1u;
  let seed = (inst.packed.z >> 16u) & 0xffffu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scaledPos = vec3f(v.position.x * radiusScale, v.position.y * heightScale, v.position.z * radiusScale);
  let rotPos = crownRotY(scaledPos, c, s);
  let baseCam = inst.posAndH.xyz + crownParams.anchorRel.xyz;
  let treeWorldXZ = baseCam.xz + frame.cameraWorldHi.xz + frame.cameraWorldLo.xz;
  let wind = crownWindCurr(v.position, v.featureKey, treeWorldXZ, seed, crownParams.distParams.w, lodBit == 0u);
  let posCam = baseCam + rotPos + wind;

  var o : CrownDepthOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.uv = v.uv;
  o.fade = hFade.y;
  o.flags = species | (select(0u, 1u, arch.refDims.w > 0.5) << 4u);
  return o;
}

@fragment
fn crownLeafDepthFs(i: CrownDepthOut) {
  let species = i.flags & 0xfu;
  let isConifer = ((i.flags >> 4u) & 1u) != 0u;
  let alpha = textureSample(leafAlbedoArr, crownSampler, i.uv, i32(species)).a;
  let winterBare = select(crownSeasonalFactors().y * 0.72, 0.0, isConifer);
  if (alpha < clamp(crownParams.seasonParams.w + winterBare * 0.52, 0.15, 0.92)) {
    discard;
  }
  if (i.fade < 0.995 && crownIgn(i.clip.xy) > i.fade) {
    discard;
  }
}

struct ImpostorDepthOut {
  @invariant @builtin(position) clip : vec4f,
  @location(0) uvA  : vec2f,
  @location(1) fade : f32,
  @location(2) @interpolate(flat) metaBits : u32, // bits 0..3 variant, bit 4 conifer
}

@vertex
fn crownImpostorDepthVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ImpostorDepthOut {
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let q = corners[vi % 6u];

  let inst = visibleInstances[CROWN_IMPOSTOR_BASE + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let hFade = unpack2x16float(inst.packed.y);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scale = vec3f(radiusScale, heightScale, radiusScale);
  let baseCam = inst.posAndH.xyz + crownParams.anchorRel.xyz;
  let centerCam = baseCam + crownRotY(arch.impCenter.xyz * scale, c, s);
  let distCam = length(centerCam);

  let viewDirWorld = -centerCam / max(distCam, 1e-4);
  let dLocal = normalize(crownRotY(viewDirWorld, c, -s) / max(scale, vec3f(0.1)));
  let up0 = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0), abs(dLocal.y) > 0.999);
  let rLocal = normalize(cross(up0, dLocal));
  let uLocal = cross(dLocal, rLocal);

  let impR = arch.refDims.z;
  let tightAspect = clamp((arch.refDims.y * 1.55) / max(impR, 1.0), 0.44, 1.0);
  let qXScale = mix(tightAspect, 1.0, smoothstep(0.42, 0.88, abs(dLocal.y)));
  let qEff = vec2f(q.x * qXScale, q.y);
  let pLocal = arch.impCenter.xyz + (rLocal * qEff.x + uLocal * qEff.y) * impR;
  let posCam = baseCam + crownRotY(pLocal * scale, c, s);

  let octP = crownOctEncodeY(dLocal);
  let cell = clamp(round((octP * 0.5 + 0.5) * 8.0 - 0.5), vec2f(0.0), vec2f(7.0));
  let cellUv = clamp(vec2f(qEff.x * 0.5 + 0.5, 0.5 - qEff.y * 0.5), vec2f(0.008), vec2f(0.992));

  var o : ImpostorDepthOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.uvA = (cell + cellUv) * 0.125;
  o.fade = hFade.y;
  o.metaBits = variant | (select(0u, 1u, arch.refDims.w > 0.5) << 4u);
  return o;
}

@fragment
fn crownImpostorDepthFs(i: ImpostorDepthOut) {
  let variant = i.metaBits & 0xfu;
  let isConifer = ((i.metaBits >> 4u) & 1u) != 0u;
  let alpha = textureSample(impostorColorArr, crownSampler, i.uvA, i32(variant)).a;
  let winterBare = select(crownSeasonalFactors().y * 0.45, 0.0, isConifer);
  if (alpha < clamp(0.38 + winterBare * 0.28, 0.2, 0.85)) { discard; }
  if (i.fade < 0.995 && crownIgn(i.clip.xy) > i.fade) { discard; }
}

// ---------------------------------------------------------------------------
// Pass 2: Split Shading Pass (depthCompare='equal', depthWriteEnabled=false, ZERO discard -> 100% Early-Z!)

struct CrownMeshOut {
  @invariant @builtin(position) clip : vec4f,
  @location(0) posCam     : vec3f,
  @location(1) worldN     : vec3f,
  @location(2) uv         : vec2f,
  @location(3) tintAo     : vec4f,
  @location(4) currNj     : vec4f,
  @location(5) prevNj     : vec4f,
  @location(6) localY     : f32,
  @location(7) @interpolate(flat) packedMeta : vec2u, // x = species | (isCon << 4) | (lod << 5) | (seed << 16), y = variant
  @location(8) @interpolate(flat) air : vec4f,
}

struct CrownTargets {
  @location(0) color  : vec4f,
  @location(1) motion : vec4f,
  @location(2) normal : vec4f,
}

@vertex
fn crownMeshVs(v: VT36In, @builtin(instance_index) ii: u32) -> CrownMeshOut {
  let inst = visibleInstances[drawSlot.info.z + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let hFade = unpack2x16float(inst.packed.y);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let species = inst.packed.z & 0xfu;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let lodBit = (inst.packed.z >> 8u) & 1u;
  let seed = (inst.packed.z >> 16u) & 0xffffu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scaledPos = vec3f(v.position.x * radiusScale, v.position.y * heightScale, v.position.z * radiusScale);
  let rotPos = crownRotY(scaledPos, c, s);
  let baseCam = inst.posAndH.xyz + crownParams.anchorRel.xyz;
  let treeWorldXZ = baseCam.xz + frame.cameraWorldHi.xz + frame.cameraWorldLo.xz;
  let dt = clamp(crownParams.distParams.w - crownParams.camMove.w, 0.0, 0.1);
  let wind = crownWindPair(v.position, v.featureKey, treeWorldXZ, seed, crownParams.distParams.w, dt, lodBit == 0u);

  let posCam = baseCam + rotPos + wind.curr;
  let prevPosCam = baseCam + crownParams.camMove.xyz + rotPos + wind.prev;

  let localN = crownOctDecode(v.normalOct);
  let invScaleN = vec3f(localN.x / max(radiusScale, 0.1), localN.y / max(heightScale, 0.1), localN.z / max(radiusScale, 0.1));
  let worldN = normalize(crownRotY(invScaleN, c, s));

  let isCon = select(0u, 1u, arch.refDims.w > 0.5);

  var o : CrownMeshOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.worldN = worldN;
  o.uv = v.uv;
  o.tintAo = v.tintAo;
  o.currNj = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(prevPosCam, 1.0);
  o.localY = v.position.y;
  o.packedMeta = vec2u(species | (isCon << 4u) | (lodBit << 5u) | (seed << 16u), variant);
  o.air = crownShortAerial(baseCam + vec3f(0.0, hFade.x * 0.5, 0.0));
  return o;
}

@fragment
fn crownWoodFs(i: CrownMeshOut) -> CrownTargets {
  let species = i.packedMeta.x & 0xfu;
  let lod = (i.packedMeta.x >> 5u) & 1u;
  let seed = (i.packedMeta.x >> 16u) & 0xffffu;
  let arch = archTable.items[i.packedMeta.y];

  let n = normalize(i.worldN);
  var albedo = crownBarkAlbedo(species, i.uv, i.localY, arch.refDims.x, seed) * i.tintAo.rgb;
  let snow = crownSeasonalFactors().z;
  if (snow > 0.001) {
    albedo = mix(albedo, vec3f(0.76, 0.80, 0.88), smoothstep(0.55, 0.92, n.y) * snow * 0.65);
  }
  let color = crownShade(i.posCam, n, albedo, 0.86, i.tintAo.a, 0.0, i.clip, i.air, select(2u, 1u, lod != 0u));

  var o : CrownTargets;
  o.color = vec4f(color, 1.0);
  o.motion = vec4f(crownMotionOf(i.currNj, i.prevNj), 0.0, 1.0);
  o.normal = vec4f(crownOctEncode(n) * 0.5 + 0.5, 0.86, 1.0);
  return o;
}

@fragment
fn crownLeafFs(i: CrownMeshOut, @builtin(front_facing) facing: bool) -> CrownTargets {
  let species = i.packedMeta.x & 0xfu;
  let isConifer = ((i.packedMeta.x >> 4u) & 1u) != 0u;
  let lod = (i.packedMeta.x >> 5u) & 1u;
  let seed = (i.packedMeta.x >> 16u) & 0xffffu;

  let texAlb = textureSample(leafAlbedoArr, crownSampler, i.uv, i32(species));

  let baseN = normalize(i.worldN) * select(-1.0, 1.0, facing);
  var n = baseN;
  var roughness = 0.54;
  if (lod == 0u && dot(i.posCam, i.posCam) < 400.0) {
    let texNra = textureSampleLevel(leafNraArr, crownSampler, i.uv, i32(species), 0.0);
    let ln = texNra.xy * 2.0 - 1.0;
    let refUp = select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(baseN.y) > 0.92);
    let tang = normalize(cross(refUp, baseN));
    let bitang = cross(baseN, tang);
    n = normalize(baseN + (tang * ln.x + bitang * ln.y) * 0.30);
    roughness = clamp(texNra.b, 0.35, 0.85);
  }
  n = normalize(mix(n, normalize(vec3f(n.x * 0.65, abs(n.y) + 0.65, n.z * 0.65)), 0.36));

  let albedo = crownApplySeasonAndVariation(texAlb.rgb * i.tintAo.rgb, species, seed, n, isConifer);
  let color = crownShade(i.posCam, n, albedo, roughness, i.tintAo.a, select(0.95, 0.48, isConifer), i.clip, i.air, 1u);

  var o : CrownTargets;
  o.color = vec4f(color, 1.0);
  o.motion = vec4f(crownMotionOf(i.currNj, i.prevNj), 0.0, 1.0);
  o.normal = vec4f(crownOctEncode(n) * 0.5 + 0.5, roughness, 1.0);
  return o;
}

// ---------------------------------------------------------------------------
// Pass 2: Far 8x8 Octahedral Impostors (single batched drawIndirect!)

struct ImpostorOut {
  @invariant @builtin(position) clip : vec4f,
  @location(0) posCam     : vec3f,
  @location(1) cellUv     : vec2f,
  @location(2) currNj     : vec4f,
  @location(3) prevNj     : vec4f,
  @location(4) weights    : vec4f,
  @location(5) @interpolate(flat) cellsAB : vec4u,
  @location(6) @interpolate(flat) cellCMeta : vec4u,
  @location(7) @interpolate(flat) scaleInv : vec4f,
  @location(8) @interpolate(flat) air : vec4f,
}

@vertex
fn crownImpostorVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ImpostorOut {
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let q = corners[vi % 6u];

  let inst = visibleInstances[CROWN_IMPOSTOR_BASE + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let hFade = unpack2x16float(inst.packed.y);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let species = inst.packed.z & 0xfu;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let seed = (inst.packed.z >> 16u) & 0xffffu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scale = vec3f(radiusScale, heightScale, radiusScale);
  let baseCam = inst.posAndH.xyz + crownParams.anchorRel.xyz;
  let centerCam = baseCam + crownRotY(arch.impCenter.xyz * scale, c, s);
  let distCam = length(centerCam);

  let viewDirWorld = -centerCam / max(distCam, 1e-4);
  let dLocal = normalize(crownRotY(viewDirWorld, c, -s) / max(scale, vec3f(0.1)));
  let up0 = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0), abs(dLocal.y) > 0.999);
  let rLocal = normalize(cross(up0, dLocal));
  let uLocal = cross(dLocal, rLocal);

  let impR = arch.refDims.z;
  let tightAspect = clamp((arch.refDims.y * 1.55) / max(impR, 1.0), 0.44, 1.0);
  let qXScale = mix(tightAspect, 1.0, smoothstep(0.42, 0.88, abs(dLocal.y)));
  let qEff = vec2f(q.x * qXScale, q.y);
  let pLocal = arch.impCenter.xyz + (rLocal * qEff.x + uLocal * qEff.y) * impR;
  let worldOff = crownRotY(pLocal * scale, c, s);

  let posCam = baseCam + worldOff;
  let prevPosCam = baseCam + crownParams.camMove.xyz + worldOff;

  let octP = crownOctEncodeY(dLocal);
  let g = clamp((octP * 0.5 + 0.5) * 8.0 - 0.5, vec2f(0.0), vec2f(7.0));
  let c0 = vec2u(floor(g));
  let f = g - floor(g);
  let upper = f.x > f.y;
  let cellA = select(c0, vec2u(round(g)), distCam > 135.0);
  let cellB = min(c0 + vec2u(1u, 1u), vec2u(7u, 7u));
  let cellC = select(min(c0 + vec2u(0u, 1u), vec2u(7u, 7u)), min(c0 + vec2u(1u, 0u), vec2u(7u, 7u)), upper);
  let wA = select(1.0 - f.y, 1.0 - f.x, upper);
  let wC = select(f.y - f.x, f.x - f.y, upper);
  let wB = select(f.x, f.y, upper);

  var o : ImpostorOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.cellUv = vec2f(qEff.x * 0.5 + 0.5, 0.5 - qEff.y * 0.5);
  o.currNj = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(prevPosCam, 1.0);
  o.weights = vec4f(wA, wB, wC, hFade.y);
  o.cellsAB = vec4u(cellA.x, cellA.y, cellB.x, cellB.y);
  let isCon = select(0u, 1u, arch.refDims.w > 0.5);
  o.cellCMeta = vec4u(cellC.x, cellC.y, species | (variant << 4u) | (isCon << 8u) | (seed << 16u), pack2x16float(vec2f(c, s)));
  o.scaleInv = vec4f(1.0 / max(radiusScale, 0.1), 1.0 / max(heightScale, 0.1), 1.0 / max(radiusScale, 0.1), distCam);
  o.air = crownAerialFactors(centerCam);
  return o;
}

@fragment
fn crownImpostorFs(i: ImpostorOut) -> CrownTargets {
  let info = i.cellCMeta.z;
  let species = info & 0xfu;
  let variant = (info >> 4u) & 0xfu;
  let isConifer = ((info >> 8u) & 1u) != 0u;
  let seed = (info >> 16u) & 0xffffu;
  let layer = i32(variant);

  let du = dpdx(i.cellUv) * 0.125;
  let dv = dpdy(i.cellUv) * 0.125;
  let innerUv = clamp(i.cellUv, vec2f(0.008), vec2f(0.992));
  let uvA = (vec2f(f32(i.cellsAB.x), f32(i.cellsAB.y)) + innerUv) * 0.125;
  let distCam = i.scaleInv.w;

  var rawAlbedo : vec3f;
  var rawNd : vec4f;

  if (distCam > 135.0) {
    let colA = textureSampleGrad(impostorColorArr, crownSampler, uvA, layer, du, dv);
    rawAlbedo = colA.rgb;
    rawNd = textureSampleGrad(impostorNdArr, crownSampler, uvA, layer, du, dv);
  } else {
    let uvB = (vec2f(f32(i.cellsAB.z), f32(i.cellsAB.w)) + innerUv) * 0.125;
    let uvC = (vec2f(f32(i.cellCMeta.x), f32(i.cellCMeta.y)) + innerUv) * 0.125;
    let colA = textureSampleGrad(impostorColorArr, crownSampler, uvA, layer, du, dv);
    let colB = textureSampleGrad(impostorColorArr, crownSampler, uvB, layer, du, dv);
    let colC = textureSampleGrad(impostorColorArr, crownSampler, uvC, layer, du, dv);
    let ndA = textureSampleGrad(impostorNdArr, crownSampler, uvA, layer, du, dv);
    let ndB = textureSampleGrad(impostorNdArr, crownSampler, uvB, layer, du, dv);
    let ndC = textureSampleGrad(impostorNdArr, crownSampler, uvC, layer, du, dv);
    let awA = i.weights.x * max(colA.a, 0.001);
    let awB = i.weights.y * max(colB.a, 0.001);
    let awC = i.weights.z * max(colC.a, 0.001);
    let awSum = max(awA + awB + awC, 1e-4);
    rawAlbedo = (colA.rgb * awA + colB.rgb * awB + colC.rgb * awC) / awSum;
    rawNd = (ndA * awA + ndB * awB + ndC * awC) / awSum;
  }

  let cs = unpack2x16float(i.cellCMeta.w);
  let nLocal = rawNd.xyz * 2.0 - 1.0;
  let rotN = normalize(crownRotY(nLocal * i.scaleInv.xyz, cs.x, cs.y));
  let worldN = normalize(mix(rotN, vec3f(rotN.x * 0.6, abs(rotN.y) + 0.7, rotN.z * 0.6), 0.38));

  let albedo = crownApplySeasonAndVariation(rawAlbedo, species, seed, worldN, isConifer);
  let depthAo = clamp(1.0 - rawNd.a * 0.30, 0.62, 1.0);
  let translucency = select(0.75, 0.38, isConifer);
  let color = crownShade(i.posCam, worldN, albedo, 0.64, depthAo, translucency, i.clip, i.air, 0u);

  var o : CrownTargets;
  o.color = vec4f(color, 1.0);
  o.motion = vec4f(crownMotionOf(i.currNj, i.prevNj), 0.0, 1.0);
  o.normal = vec4f(crownOctEncode(worldN) * 0.5 + 0.5, 0.64, 1.0);
  return o;
}

// ---------------------------------------------------------------------------
// Unified Shadow Casters (encodeShadow into cascade 0)

struct CrownShadowOut {
  @builtin(position) clip : vec4f,
  @location(0) uv         : vec2f,
  @location(1) @interpolate(flat) flags : u32, // bits 0..3 species, bit 4 conifer, bit 5 isWood
}

@vertex
fn crownShadowVs(v: VT36In, @builtin(instance_index) ii: u32) -> CrownShadowOut {
  let inst = visibleInstances[drawSlot.info.z + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let species = inst.packed.z & 0xfu;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let seed = (inst.packed.z >> 16u) & 0xffffu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scaledPos = vec3f(v.position.x * radiusScale, v.position.y * heightScale, v.position.z * radiusScale);
  let rotPos = crownRotY(scaledPos, c, s);
  let baseCam = inst.posAndH.xyz + viewOverride.anchorRel.xyz;
  let treeWorldXZ = baseCam.xz + frame.cameraWorldHi.xz + frame.cameraWorldLo.xz;
  let wind = crownWindCurr(v.position, v.featureKey, treeWorldXZ, seed, crownParams.distParams.w, false);

  let localN = crownOctDecode(v.normalOct);
  let worldN = normalize(crownRotY(localN, c, s));
  let slope = 1.0 - abs(dot(worldN, viewOverride.sunDir.xyz));
  let pos = baseCam + rotPos + wind
    - worldN * (viewOverride.sunDir.w * slope)
    - viewOverride.sunDir.xyz * viewOverride.bias.x;

  let isWood = select(0u, 1u, v.slotFlags.x == CROWN_SLOT_BARK);
  let isCon = select(0u, 1u, arch.refDims.w > 0.5);

  var o : CrownShadowOut;
  o.clip = viewOverride.viewProj * vec4f(pos, 1.0);
  o.uv = v.uv;
  o.flags = species | (isCon << 4u) | (isWood << 5u);
  return o;
}

@fragment
fn crownShadowLeafFs(i: CrownShadowOut) {
  let species = i.flags & 0xfu;
  let isConifer = ((i.flags >> 4u) & 1u) != 0u;
  let alpha = textureSample(leafAlbedoArr, crownSampler, i.uv, i32(species)).a;
  let winterBare = select(crownSeasonalFactors().y * 0.72, 0.0, isConifer);
  if (alpha < clamp(crownParams.seasonParams.w + winterBare * 0.52, 0.25, 0.92)) {
    discard;
  }
}

// ---------------------------------------------------------------------------
// Neris / Vilnele River Reflection Pass (encodeReflection: single rgba16float HDR target)

struct ReflectImpostorOut {
  @builtin(position) clip : vec4f,
  @location(0) posCam     : vec3f,
  @location(1) cellUv     : vec2f,
  @location(2) worldY     : f32,
  @location(3) @interpolate(flat) cellMeta : vec4u,
}

@vertex
fn crownReflectImpostorVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> ReflectImpostorOut {
  let corners = array<vec2f, 6>(
    vec2f(-1.0, -1.0), vec2f(1.0, -1.0), vec2f(1.0, 1.0),
    vec2f(-1.0, -1.0), vec2f(1.0, 1.0), vec2f(-1.0, 1.0),
  );
  let q = corners[vi % 6u];

  let inst = visibleInstances[CROWN_IMPOSTOR_BASE + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let species = inst.packed.z & 0xfu;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let seed = (inst.packed.z >> 16u) & 0xffffu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scale = vec3f(radiusScale, heightScale, radiusScale);
  let baseCam = inst.posAndH.xyz + viewOverride.anchorRel.xyz;
  let centerCam = baseCam + crownRotY(arch.impCenter.xyz * scale, c, s);

  let viewDirWorld = normalize(-centerCam);
  let dLocal = normalize(crownRotY(viewDirWorld, c, -s) / max(scale, vec3f(0.1)));
  let up0 = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, -1.0), abs(dLocal.y) > 0.999);
  let rLocal = normalize(cross(up0, dLocal));
  let uLocal = cross(dLocal, rLocal);

  let impR = arch.refDims.z;
  let tightAspect = clamp((arch.refDims.y * 1.55) / max(impR, 1.0), 0.44, 1.0);
  let qXScale = mix(tightAspect, 1.0, smoothstep(0.42, 0.88, abs(dLocal.y)));
  let qEff = vec2f(q.x * qXScale, q.y);
  let pLocal = arch.impCenter.xyz + (rLocal * qEff.x + uLocal * qEff.y) * impR;
  let posCam = baseCam + crownRotY(pLocal * scale, c, s);

  let octP = crownOctEncodeY(dLocal);
  let g = clamp(round((octP * 0.5 + 0.5) * 8.0 - 0.5), vec2f(0.0), vec2f(7.0));
  let cell = vec2u(g);

  var o : ReflectImpostorOut;
  o.clip = viewOverride.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.cellUv = vec2f(qEff.x * 0.5 + 0.5, 0.5 - qEff.y * 0.5);
  o.worldY = posCam.y + viewOverride.bias.x;
  let isCon = select(0u, 1u, arch.refDims.w > 0.5);
  o.cellMeta = vec4u(cell.x, cell.y, species | (variant << 4u) | (isCon << 8u) | (seed << 16u), pack2x16float(vec2f(c, s)));
  return o;
}

@fragment
fn crownReflectImpostorFs(i: ReflectImpostorOut) -> @location(0) vec4f {
  let info = i.cellMeta.z;
  let species = info & 0xfu;
  let variant = (info >> 4u) & 0xfu;
  let isConifer = ((info >> 8u) & 1u) != 0u;
  let seed = (info >> 16u) & 0xffffu;
  let layer = i32(variant);

  let du = dpdx(i.cellUv) * 0.125;
  let dv = dpdy(i.cellUv) * 0.125;
  let uv = (vec2f(f32(i.cellMeta.x), f32(i.cellMeta.y)) + clamp(i.cellUv, vec2f(0.008), vec2f(0.992))) * 0.125;
  let col = textureSampleGrad(impostorColorArr, crownSampler, uv, layer, du, dv);
  if (i.worldY < viewOverride.sunDir.w - 0.5 || col.a < 0.4) { discard; }
  let nd = textureSampleGrad(impostorNdArr, crownSampler, uv, layer, du, dv);

  let cs = unpack2x16float(i.cellMeta.w);
  let worldN = normalize(crownRotY(nd.xyz * 2.0 - 1.0, cs.x, cs.y));
  let albedo = crownApplySeasonAndVariation(col.rgb, species, seed, worldN, isConifer);

  let l = normalize(frame.sunDir.xyz);
  let nl = saturate((dot(worldN, l) + 0.45) / 2.1025);
  let lit = albedo * (1.0 / 3.14159265) * (frame.sunColor.rgb * (frame.sunDir.w * nl) + crownEvalSkyIrr(worldN));
  return vec4f(aerial(i.posCam, lit), 1.0);
}

struct ReflectMeshOut {
  @builtin(position) clip : vec4f,
  @location(0) posCam     : vec3f,
  @location(1) worldN     : vec3f,
  @location(2) uv         : vec2f,
  @location(3) tintY      : vec4f,
  @location(4) @interpolate(flat) packedMeta : vec2u,
}

@vertex
fn crownReflectMeshVs(v: VT36In, @builtin(instance_index) ii: u32) -> ReflectMeshOut {
  let inst = visibleInstances[drawSlot.info.z + ii];
  let radYaw = unpack2x16float(inst.packed.x);
  let radiusScale = radYaw.x;
  let yaw = radYaw.y;
  let heightScale = inst.posAndH.w;
  let species = inst.packed.z & 0xfu;
  let variant = (inst.packed.z >> 4u) & 0xfu;
  let seed = (inst.packed.z >> 16u) & 0xffffu;
  let arch = archTable.items[variant];

  let c = cos(yaw);
  let s = sin(yaw);
  let scaledPos = vec3f(v.position.x * radiusScale, v.position.y * heightScale, v.position.z * radiusScale);
  let posCam = inst.posAndH.xyz + viewOverride.anchorRel.xyz + crownRotY(scaledPos, c, s);
  let worldN = normalize(crownRotY(crownOctDecode(v.normalOct), c, s));

  let isWood = select(0u, 1u, v.slotFlags.x == CROWN_SLOT_BARK);
  let isCon = select(0u, 1u, arch.refDims.w > 0.5);

  var o : ReflectMeshOut;
  o.clip = viewOverride.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.worldN = worldN;
  o.uv = v.uv;
  o.tintY = vec4f(v.tintAo.rgb, posCam.y + viewOverride.bias.x);
  o.packedMeta = vec2u(species | (isCon << 4u) | (isWood << 6u) | (seed << 16u), variant);
  return o;
}

@fragment
fn crownReflectMeshFs(i: ReflectMeshOut) -> @location(0) vec4f {
  let species = i.packedMeta.x & 0xfu;
  let isConifer = ((i.packedMeta.x >> 4u) & 1u) != 0u;
  let isWood = ((i.packedMeta.x >> 6u) & 1u) != 0u;
  let seed = (i.packedMeta.x >> 16u) & 0xffffu;

  let du = dpdx(i.uv);
  let dv = dpdy(i.uv);
  if (i.tintY.a < viewOverride.sunDir.w - 0.5) { discard; }

  let n = normalize(i.worldN);
  var albedo : vec3f;
  if (isWood) {
    let arch = archTable.items[i.packedMeta.y];
    albedo = crownBarkAlbedo(species, i.uv, max(i.tintY.a - viewOverride.sunDir.w, 0.0), arch.refDims.x, seed) * i.tintY.rgb;
  } else {
    let tex = textureSampleGrad(leafAlbedoArr, crownSampler, i.uv, i32(species), du, dv);
    if (tex.a < crownParams.seasonParams.w) { discard; }
    albedo = crownApplySeasonAndVariation(tex.rgb * i.tintY.rgb, species, seed, n, isConifer);
  }
  let l = normalize(frame.sunDir.xyz);
  let nl = saturate((dot(n, l) + 0.45) / 2.1025);
  let lit = albedo * (1.0 / 3.14159265) * (frame.sunColor.rgb * (frame.sunDir.w * nl) + crownEvalSkyIrr(n));
  return vec4f(aerial(i.posCam, lit), 1.0);
}
