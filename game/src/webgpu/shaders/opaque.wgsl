// Whole-city opaque pass (ARCH1 3.2, 3.3, 3.9, 4; beads P2-10 & vilnius-yxl.65).
// Composed after common, sky-sample, shadow-sample, cluster-sample, ao-sample, lighting, material, ground.
//
// Draws:
//   - VT36 detail geometry (buildings, roads, plazas, sidewalks, landmarks, bridges, ground)
//   - VM16 massing geometry (m1, m2, landmarks, canopy) with exact owner-leaf collapse (massing.js:124-155)
//   - Resident Pastatai_3D enhanced roof leaves (VT36, per-leaf origin) while classic roofs check featureHidden()
//   - Shadow casters into 3 stabilized cascades (with owner collapse for VM16)
//   - River mirror reflections into passes/water.js half-res reflection target
//
// Targets (main pass):
//   @location(0) hdr     rgba16float  Cook-Torrance GGX + sky IBL + shadows + GTAO + night lamps + aerial
//   @location(1) motion  rg16float    unjittered screen-space UV motion (uvCurrent - uvPrevious, y-down)
//   @location(2) normal  rgba8unorm   rg = octEncodeZ(worldNormal) * 0.5 + 0.5 (matches ao.wgsl), b = roughness, a = 1

// Aux uniform for reflection and shadow pipelines (group 3 binding 0, VERTEX only).
// Main pipelines never reference opaqueAux and use only contract groups 0, 1, 2.
struct OpaqueAux {
  viewProj : mat4x4<f32>,
  param0   : vec4<f32>,  // shadow: sunDir.xyz, normalInsetM | reflect: planeY, camY, 0, 0
  param1   : vec4<f32>,  // shadow: casterPushM, camWorldX, camWorldZ, 0 | reflect: camWorldX, camWorldZ, 0, 0
}

@group(3) @binding(0) var<uniform> opaqueAux : OpaqueAux;

const OP_PI : f32 = 3.14159265;
const HIDDEN_FEATURE_MASK : u32 = 33554431u;   // (1 << 25) - 1, matches engine/render-assets.js
const OP_FLAG_MASS_GROUND : u32 = 0x10000u;    // DrawRecord/Instance high flag: massing ground/canopy (m2/canopy)
const OP_FLAG_BASE_TERRAIN : u32 = 0x20000u;   // Base terrain mesh (discard interior under drawn detail leaves)
const OP_FLAG_SWAPPED_ROOF : u32 = 0x40000u;   // Enhanced Pastatai_3D roof (never hidden by hiddenFeatureBits)
const OP_FLAG_VM16 : u32 = 0x80000u;           // Flat-shaded VM16 massing vertex
const OP_FLAG_VM16_PROFILE : u32 = 0x100000u;  // VM16 owner-byte profile bit (skip windows)

// --- Octahedral normals (exact match to engine/convert.js octEncode and shaders/ao.wgsl octEncodeZ/octDecodeZ) ---

fn octEncodeZ(n : vec3f) -> vec2f {
  let l1 = abs(n.x) + abs(n.y) + abs(n.z);
  if (l1 <= 0.0) { return vec2f(0.0, 1.0); }
  let p = n / l1;
  let s = select(vec2f(-1.0), vec2f(1.0), p.xy >= vec2f(0.0));
  return select(p.xy, (1.0 - abs(p.yx)) * s, p.z < 0.0);
}

fn octDecodeZ(e : vec2f) -> vec3f {
  let z = 1.0 - abs(e.x) - abs(e.y);
  let s = select(vec2f(-1.0), vec2f(1.0), e >= vec2f(0.0));
  let xy = select(e, (1.0 - abs(e.yx)) * s, z < 0.0);
  return normalize(vec3f(xy.x, xy.y, z));
}

fn srgbToLinear(c : vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

// --- Massing owner-leaf bitset (group 1 binding 4, VERTEX stage only) ---
// Header in ownerBits[0..7]:
//   [0] massFrame.x (f32), [1] massFrame.y (f32), [2] massChunk (f32), [3] massLeaf (f32),
//   [4] leafRect.x (i32),  [5] leafRect.y (i32),  [6] leafRect.w (u32, 0 = inactive), [7] leafRect.h (u32).
// Bitset starts at ownerBits[8].

fn ownerActive() -> bool {
  return arrayLength(&ownerBits) > 8u && ownerBits[6] > 0u && ownerBits[7] > 0u;
}

fn massDrawn(leaf : vec2i) -> bool {
  if (!ownerActive()) { return false; }
  let origin = vec2i(bitcast<i32>(ownerBits[4]), bitcast<i32>(ownerBits[5]));
  let dims = vec2i(i32(ownerBits[6]), i32(ownerBits[7]));
  let t = leaf - origin;
  if (t.x < 0 || t.y < 0 || t.x >= dims.x || t.y >= dims.y) { return false; }
  let bit = u32(t.y * dims.x + t.x);
  let word = 8u + (bit >> 5u);
  if (word >= arrayLength(&ownerBits)) { return false; }
  return (ownerBits[word] & (1u << (bit & 31u))) != 0u;
}

// Exact Tyaicoon massing.js:124-142 owner-leaf test for a VM16 vertex.
fn massOwnerCollapsed(chunkWorldXZ : vec2f, ownerAlpha : f32) -> bool {
  let massCode = u32(round(ownerAlpha * 255.0)) & VM_OWNER_CODE_MASK;
  if (massCode == 0u || !ownerActive()) { return false; }
  let massFrame = vec2f(bitcast<f32>(ownerBits[0]), bitcast<f32>(ownerBits[1]));
  let massChunk = max(bitcast<f32>(ownerBits[2]), 1.0);
  let chunkCell = vec2i(floor((chunkWorldXZ + massFrame) / massChunk));
  let k = i32(massCode) - 1;
  let leafCell = chunkCell * 4 - 1 + vec2i(k - (k / 6) * 6, k / 6);
  return massDrawn(leafCell);
}

fn worldInDrawnLeaf(worldXZ : vec2f) -> bool {
  if (!ownerActive()) { return false; }
  let massFrame = vec2f(bitcast<f32>(ownerBits[0]), bitcast<f32>(ownerBits[1]));
  let massLeaf = max(bitcast<f32>(ownerBits[3]), 1.0);
  let leafCell = vec2i(floor((worldXZ + massFrame) / massLeaf));
  return massDrawn(leafCell);
}

// --- Active-building roof guard (group 1 binding 2 in g1Roof, VERTEX stage only) ---
// Header in visibleIds[0..3]: [u32 tableMask (0 = inactive/passthrough), u32 activeCount, 0, 0].
// Slot s at 4 + s*4: [u32 featureKey (0 = empty), f32 eaveY, f32 maxAllowedY, f32 minAllowedY].

// Returns vec3f(found (0 or 1), minAllowedY, maxAllowedY).
// `found` depends ONLY on v.featureKey (uniform across all 3 vertices of a triangle -> safe for VS collapse).
// Elevation range check (`minY..maxY`) is evaluated per-vertex and discarded in FS via clipMask (never stretches tris!).
fn roofFeatureLookup(featureKey : u32) -> vec3f {
  let len = arrayLength(&visibleIds);
  if (len < 8u) { return vec3f(1.0, -1e9, 1e9); }
  let mask = visibleIds[0];
  if (mask == 0u) { return vec3f(1.0, -1e9, 1e9); }
  if (featureKey == 0u) { return vec3f(0.0, 0.0, 0.0); }
  let h = featureKey * 2654435761u;
  for (var step = 0u; step < 16u; step++) {
    let slot = (h + step) & mask;
    let base = 4u + slot * 4u;
    if (base + 3u >= len) { return vec3f(0.0, 0.0, 0.0); }
    let k = visibleIds[base];
    if (k == 0u) { return vec3f(0.0, 0.0, 0.0); }
    if (k == featureKey) {
      let maxY = bitcast<f32>(visibleIds[base + 2u]);
      let minY = bitcast<f32>(visibleIds[base + 3u]);
      return vec3f(1.0, minY, maxY);
    }
  }
  return vec3f(0.0, 0.0, 0.0);
}

// --- Hidden-feature bitset (group 1 binding 5, FRAGMENT stage only, engine/render-assets.js) ---

fn featureHidden(featureKey : u32) -> bool {
  if (featureKey == 0u) { return false; }
  let id = featureKey & HIDDEN_FEATURE_MASK;
  let word = id >> 5u;
  if (word >= arrayLength(&hiddenFeatureBits)) { return false; }
  return (hiddenFeatureBits[word] & (1u << (id & 31u))) != 0u;
}

// --- Instance transform helpers ---

fn transformPos(local : vec3f, inst : Instance) -> vec3f {
  return (vec4f(local, 1.0) * inst.transform) + originCurrent(inst.originIndex);
}

fn transformPosPrev(local : vec3f, inst : Instance, prevOriginIdx : u32) -> vec3f {
  return (vec4f(local, 1.0) * inst.transform) + originPrevious(prevOriginIdx);
}

fn transformNormal(nLocal : vec3f, m : mat3x4<f32>) -> vec3f {
  let c0 = vec3f(m[0].x, m[1].x, m[2].x);
  let c1 = vec3f(m[0].y, m[1].y, m[2].y);
  let c2 = vec3f(m[0].z, m[1].z, m[2].z);
  let n0 = cross(c1, c2);
  let n1 = cross(c2, c0);
  let n2 = cross(c0, c1);
  let detSign = select(-1.0, 1.0, dot(c0, n0) >= 0.0);
  let nw = (n0 * nLocal.x + n1 * nLocal.y + n2 * nLocal.z) * detSign;
  let len2 = dot(nw, nw);
  return select(vec3f(0.0, 1.0, 0.0), nw * inverseSqrt(len2), len2 > 1e-12);
}

// --- Vertex -> Fragment structs ---

struct OpaqueOut {
  @builtin(position) clip : vec4f,
  @location(0) posCam     : vec3f,
  @location(1) nrm        : vec3f,     // world normal (VT36) or (0,0,0) for VM16 flat derivatives
  @location(2) uv         : vec2f,
  @location(3) tintAo     : vec4f,     // linear rgb tint, a = baked AO
  @location(4) currNj     : vec4f,     // unjittered current clip
  @location(5) prevNj     : vec4f,     // unjittered previous clip
  @location(6) clipMask   : f32,       // > 0.99 discards Base terrain under drawn detail leaves
  @location(7) @interpolate(flat) slot       : u32,
  @location(8) @interpolate(flat) flags      : u32,
  @location(9) @interpolate(flat) featureKey : u32,
}

struct OpaqueTargets {
  @location(0) hdr    : vec4f,
  @location(1) motion : vec4f,
  @location(2) normal : vec4f,
}

struct ReflectOut {
  @builtin(position) clip : vec4f,
  @location(0) posCam     : vec3f,
  @location(1) nrm        : vec3f,
  @location(2) tintAo     : vec4f,
  @location(3) clipMask   : f32,
  @location(4) @interpolate(flat) slot  : u32,
  @location(5) @interpolate(flat) flags : u32,
}

fn motionOf(currNj : vec4f, prevNj : vec4f) -> vec2f {
  let a = currNj.xy / max(currNj.w, 1e-6) * vec2f(0.5, -0.5);
  let b = prevNj.xy / max(prevNj.w, 1e-6) * vec2f(0.5, -0.5);
  return a - b;
}

// --- Main Eye Vertex Entry Points ---

@vertex
fn opaqueVt36Vs(v : VT36In, @builtin(instance_index) ii : u32) -> OpaqueOut {
  let recId = visibleIds[2u * ii];
  let instId = visibleIds[2u * ii + 1u];
  let rec = drawRecords[recId];

  var posCam : vec3f;
  var prevCam : vec3f;
  var nrm : vec3f;
  var instColor = vec3f(1.0);
  var slot = v.slotFlags.x;
  var flags = v.slotFlags.y | (rec.slotFlags & 0xffff0000u);
  var fkey = v.featureKey;
  if (fkey == 0u) { fkey = rec.featureKey; }

  let recSlot = rec.slotFlags & 0xffffu;
  if (recSlot != SLOT_OVERRIDE_NONE) { slot = recSlot; }

  if (instId != NO_INSTANCE) {
    let inst = instances[instId];
    posCam = transformPos(v.position, inst);
    prevCam = transformPosPrev(v.position, inst, rec.prevOrigin);
    nrm = transformNormal(octDecodeZ(v.normalOct), inst.transform);
    instColor = unpack4x8unorm(inst.color).rgb;
    let instSlot = inst.slotFlags & 0xffffu;
    if (instSlot != SLOT_OVERRIDE_NONE) { slot = instSlot; }
    flags |= (inst.slotFlags & 0xffff0000u);
    if (fkey == 0u) { fkey = inst.featureKey; }
  } else {
    posCam = v.position + originCurrent(rec.originIndex);
    prevCam = v.position + originPrevious(rec.prevOrigin);
    nrm = octDecodeZ(v.normalOct);
  }

  var clipMask = 0.0;
  if ((flags & OP_FLAG_BASE_TERRAIN) != 0u) {
    let worldXZ = (frame.cameraWorldHi.xz + frame.cameraWorldLo.xz) + posCam.xz;
    clipMask = select(0.0, 1.0, worldInDrawnLeaf(worldXZ));
  }

  var o : OpaqueOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.nrm = nrm;
  o.uv = v.uv;
  o.tintAo = vec4f(v.tintAo.rgb * instColor, v.tintAo.a);
  o.currNj = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(prevCam, 1.0);
  o.clipMask = clipMask;
  o.slot = slot;
  o.flags = flags;
  o.featureKey = fkey;
  return o;
}

@vertex
fn opaqueVm16Vs(v : VM16In, @builtin(instance_index) ii : u32) -> OpaqueOut {
  let recId = visibleIds[2u * ii];
  let instId = visibleIds[2u * ii + 1u];
  let rec = drawRecords[recId];

  let local = vec3f(v.position.xyz) * rec.posScale;
  var posCam : vec3f;
  var prevCam : vec3f;
  var chunkOriginCam : vec3f;
  var slot = v.slotFlags.x;
  var flags = v.slotFlags.y | (rec.slotFlags & 0xffff0000u) | OP_FLAG_VM16;

  let recSlot = rec.slotFlags & 0xffffu;
  if (recSlot != SLOT_OVERRIDE_NONE) { slot = recSlot; }

  if (instId != NO_INSTANCE) {
    let inst = instances[instId];
    chunkOriginCam = originCurrent(inst.originIndex);
    posCam = (vec4f(local, 1.0) * inst.transform) + chunkOriginCam;
    prevCam = (vec4f(local, 1.0) * inst.transform) + originPrevious(rec.prevOrigin);
    let instSlot = inst.slotFlags & 0xffffu;
    if (instSlot != SLOT_OVERRIDE_NONE) { slot = instSlot; }
    flags |= (inst.slotFlags & 0xffff0000u);
  } else {
    chunkOriginCam = originCurrent(rec.originIndex);
    posCam = local + chunkOriginCam;
    prevCam = local + originPrevious(rec.prevOrigin);
  }

  let camXZ = frame.cameraWorldHi.xz + frame.cameraWorldLo.xz;
  let isGroundOrCanopy = (flags & OP_FLAG_MASS_GROUND) != 0u || slot == 42u || slot == 52u;
  var collapsed = false;
  var clipMask = 0.0;
  if (isGroundOrCanopy) {
    clipMask = select(0.0, 1.0, worldInDrawnLeaf(camXZ + posCam.xz));
  } else {
    collapsed = massOwnerCollapsed(camXZ + chunkOriginCam.xz, v.colorOwner.a);
    if ((u32(round(v.colorOwner.a * 255.0)) & VM_OWNER_PROFILE) != 0u) {
      flags |= OP_FLAG_VM16_PROFILE;
    }
  }

  var o : OpaqueOut;
  o.clip = select(frame.viewProj * vec4f(posCam, 1.0), vec4f(0.0, 0.0, 2.0, 1.0), collapsed);
  o.posCam = posCam;
  o.nrm = vec3f(0.0);
  o.uv = vec2f(0.0);
  // VM16 colours are authored sRGB bytes (massing.js:121): decode to linear.
  o.tintAo = vec4f(srgbToLinear(v.colorOwner.rgb), 1.0);
  o.currNj = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(prevCam, 1.0);
  o.clipMask = clipMask;
  o.slot = slot;
  o.flags = flags;
  o.featureKey = 0u;
  return o;
}

// Enhanced Pastatai_3D roof leaves (engine/render-assets.js: VT36 relative to leaf origin).
@vertex
fn opaqueRoofVs(v : VT36In, @builtin(instance_index) ii : u32) -> OpaqueOut {
  let posCam = v.position + originCurrent(ii);
  let prevCam = v.position + originPrevious(ii);
  let camW = frame.cameraWorldHi.xyz + frame.cameraWorldLo.xyz;
  // Collapse in VS ONLY on triangle-uniform building residency (!found); per-vertex elevation & leaf-edge
  // checks go through clipMask -> FS discard so no triangle ever stretches to clip origin!
  let info = roofFeatureLookup(v.featureKey);
  let isActive = info.x > 0.5;
  let worldY = camW.y + posCam.y;
  let outElev = worldY < info.y || worldY > info.z;
  let outsideDetail = ownerActive() && !worldInDrawnLeaf(camW.xz + posCam.xz);
  var o : OpaqueOut;
  o.clip = select(vec4f(0.0, 0.0, 2.0, 1.0), frame.viewProj * vec4f(posCam, 1.0), isActive);
  o.posCam = posCam;
  o.nrm = octDecodeZ(v.normalOct);
  o.uv = v.uv;
  o.tintAo = v.tintAo;
  o.currNj = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(prevCam, 1.0);
  o.clipMask = select(0.0, 1.0, outElev || outsideDetail);
  o.slot = v.slotFlags.x;
  o.flags = v.slotFlags.y | OP_FLAG_SWAPPED_ROOF;
  o.featureKey = v.featureKey;
  return o;
}

fn isClassicRoof(slot : u32, flags : u32) -> bool {
  if ((flags & OP_FLAG_SWAPPED_ROOF) != 0u) { return false; }
  if (slot >= 16u && slot <= 20u) { return true; }
  return ((flags >> VT_ROOF_CLASS_SHIFT) & VT_ROOF_CLASS_MASK) != 0u;
}

fn isWallWindowSlot(slot : u32) -> bool {
  return slot >= 1u && slot <= 11u;
}

// --- Main Eye Fragment Shader (P3-04 material.wgsl + lighting.wgsl + P4-06 ground.wgsl) ---

@fragment
fn opaqueFs(in : OpaqueOut, @builtin(front_facing) facing : bool) -> OpaqueTargets {
  // Derivatives, surfaceAt() and groundInput() MUST run in uniform control flow BEFORE any discard.
  let dpx = dpdx(in.posCam);
  let dpy = dpdy(in.posCam);
  let faceN = cross(dpy, dpx);
  let faceLen2 = dot(faceN, faceN);
  let flatN = select(vec3f(0.0, 1.0, 0.0), faceN * inverseSqrt(faceLen2), faceLen2 > 1e-12);
  let hasVtxN = dot(in.nrm, in.nrm) > 1e-4;
  var geomN = select(flatN, normalize(in.nrm) * select(-1.0, 1.0, facing), hasVtxN);
  let v = -in.posCam * inverseSqrt(max(dot(in.posCam, in.posCam), 1e-8));
  if (dot(geomN, v) < 0.0) { geomN = -geomN; }

  let isVm16 = (in.flags & OP_FLAG_VM16) != 0u;
  let isProfile = (in.flags & OP_FLAG_VM16_PROFILE) != 0u;
  var matFlags = in.flags & 0xffffu;
  let dist2 = dot(in.posCam, in.posCam);
  if (isWallWindowSlot(in.slot) && !isProfile && abs(geomN.y) < 0.25 && (!isVm16 || dist2 < 90000.0)) {
    matFlags |= VT_FLAG_WINDOW_MASK;
  }

  // Natural Baltic fallback albedo for untextured white ground before orthophoto overview finishes loading.
  var baseTint = in.tintAo.rgb;
  if (in.slot == 42u && !isVm16) {
    let nearWhite = smoothstep(0.88, 0.98, min(baseTint.r, min(baseTint.g, baseTint.b)));
    baseTint = mix(baseTint, vec3f(0.18, 0.23, 0.14), nearWhite * 0.95);
  }

  let si = SurfaceInput(
    in.posCam,
    geomN,
    baseTint,
    in.tintAo.a,
    min(in.slot, MATERIAL_SLOT_COUNT - 1u),
    matFlags,
    in.featureKey,
    MAT_HEIGHT_UNKNOWN,
    vec4f(-1.0, 0.0, 0.0, 0.0),
  );
  var surf = surfaceAt(si);
  let gi = groundInput(in.posCam, surf.geomNormal, surf.albedo, surf.roughness, 0.0);

  let clipThresh = select(0.99, 0.05, (in.flags & OP_FLAG_SWAPPED_ROOF) != 0u);
  if (in.clipMask > clipThresh) {
    discard;
  }
  // Hide classic roof triangles whose building has a resident Pastatai_3D enhanced roof (P4-08 handoff).
  if (isClassicRoof(in.slot, in.flags) && featureHidden(in.featureKey)) {
    discard;
  }

  // Orthophoto + near-ground PBR detail blend on Vilnius terrain & landcover (P4-06).
  if (in.slot == 42u) {
    let g = sampleGround(gi);
    surf.albedo = g.albedo;
    surf.roughness = g.roughness;
    surf.normal = g.normal;
    surf.ao *= g.ao;
  }

  let color = shadeSurface(surf, in.posCam, in.clip);

  var out : OpaqueTargets;
  out.hdr = vec4f(color, 1.0);
  out.motion = vec4f(motionOf(in.currNj, in.prevNj), 0.0, 1.0);
  // Exact octahedral normal encoding matching engine/convert.js and shaders/ao.wgsl (vilnius-yxl.65).
  out.normal = vec4f(octEncodeZ(surf.normal) * 0.5 + 0.5, surf.roughness, 1.0);
  return out;
}

// Depth-only pre-pass fragment shader: resolves clipMask and classic-roof handoff discards with zero PBR work
// so the main shade pass runs with depthCompare='equal', depthWriteEnabled=false and 100% hardware Early-Z.
@fragment
fn opaqueDepthFs(in : OpaqueOut) {
  let clipThresh = select(0.99, 0.05, (in.flags & OP_FLAG_SWAPPED_ROOF) != 0u);
  if (in.clipMask > clipThresh) {
    discard;
  }
  if (isClassicRoof(in.slot, in.flags) && featureHidden(in.featureKey)) {
    discard;
  }
}

// Early-Z-clean main shade fragment shader (no discard): runs after opaqueDepthFs pre-pass with depthCompare='equal',
// shading strictly the 1.00x front-most visible pixel per screen coordinate.
@fragment
fn opaqueShadeFs(in : OpaqueOut, @builtin(front_facing) facing : bool) -> OpaqueTargets {
  let dpx = dpdx(in.posCam);
  let dpy = dpdy(in.posCam);
  let faceN = cross(dpy, dpx);
  let faceLen2 = dot(faceN, faceN);
  let flatN = select(vec3f(0.0, 1.0, 0.0), faceN * inverseSqrt(faceLen2), faceLen2 > 1e-12);
  let hasVtxN = dot(in.nrm, in.nrm) > 1e-4;
  var geomN = select(flatN, normalize(in.nrm) * select(-1.0, 1.0, facing), hasVtxN);
  let v = -in.posCam * inverseSqrt(max(dot(in.posCam, in.posCam), 1e-8));
  if (dot(geomN, v) < 0.0) { geomN = -geomN; }

  let isVm16 = (in.flags & OP_FLAG_VM16) != 0u;
  let isProfile = (in.flags & OP_FLAG_VM16_PROFILE) != 0u;
  var matFlags = in.flags & 0xffffu;
  let dist2 = dot(in.posCam, in.posCam);
  if (isWallWindowSlot(in.slot) && !isProfile && abs(geomN.y) < 0.25 && (!isVm16 || dist2 < 90000.0)) {
    matFlags |= VT_FLAG_WINDOW_MASK;
  }

  var baseTint = in.tintAo.rgb;
  if (in.slot == 42u && !isVm16) {
    let nearWhite = smoothstep(0.88, 0.98, min(baseTint.r, min(baseTint.g, baseTint.b)));
    baseTint = mix(baseTint, vec3f(0.18, 0.23, 0.14), nearWhite * 0.95);
  }

  let si = SurfaceInput(
    in.posCam,
    geomN,
    baseTint,
    in.tintAo.a,
    min(in.slot, MATERIAL_SLOT_COUNT - 1u),
    matFlags,
    in.featureKey,
    MAT_HEIGHT_UNKNOWN,
    vec4f(-1.0, 0.0, 0.0, 0.0),
  );
  var surf = surfaceAt(si);
  let gi = groundInput(in.posCam, surf.geomNormal, surf.albedo, surf.roughness, 0.0);

  if (in.slot == 42u) {
    let g = sampleGround(gi);
    surf.albedo = g.albedo;
    surf.roughness = g.roughness;
    surf.normal = g.normal;
    surf.ao *= g.ao;
  }

  let color = shadeSurface(surf, in.posCam, in.clip);

  var out : OpaqueTargets;
  out.hdr = vec4f(color, 1.0);
  out.motion = vec4f(motionOf(in.currNj, in.prevNj), 0.0, 1.0);
  out.normal = vec4f(octEncodeZ(surf.normal) * 0.5 + 0.5, surf.roughness, 1.0);
  return out;
}

// --- River Mirror Reflection Entry Points (passes/water.js encodeReflection) ---

@vertex
fn opaqueReflectVt36Vs(v : VT36In, @builtin(instance_index) ii : u32) -> ReflectOut {
  let recId = visibleIds[2u * ii];
  let instId = visibleIds[2u * ii + 1u];
  let rec = drawRecords[recId];

  var posCam : vec3f;
  var nrm : vec3f;
  var instColor = vec3f(1.0);
  var slot = v.slotFlags.x;
  var flags = v.slotFlags.y | (rec.slotFlags & 0xffff0000u);

  let recSlot = rec.slotFlags & 0xffffu;
  if (recSlot != SLOT_OVERRIDE_NONE) { slot = recSlot; }

  if (instId != NO_INSTANCE) {
    let inst = instances[instId];
    posCam = transformPos(v.position, inst);
    nrm = transformNormal(octDecodeZ(v.normalOct), inst.transform);
    instColor = unpack4x8unorm(inst.color).rgb;
    let instSlot = inst.slotFlags & 0xffffu;
    if (instSlot != SLOT_OVERRIDE_NONE) { slot = instSlot; }
    flags |= (inst.slotFlags & 0xffff0000u);
  } else {
    posCam = v.position + originCurrent(rec.originIndex);
    nrm = octDecodeZ(v.normalOct);
  }

  var clipMask = 0.0;
  if ((flags & OP_FLAG_BASE_TERRAIN) != 0u) {
    clipMask = select(0.0, 1.0, worldInDrawnLeaf(opaqueAux.param1.xy + posCam.xz));
  }

  var o : ReflectOut;
  o.clip = opaqueAux.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.nrm = nrm;
  o.tintAo = vec4f(v.tintAo.rgb * instColor, v.tintAo.a);
  o.clipMask = clipMask;
  o.slot = slot;
  o.flags = flags;
  return o;
}

@vertex
fn opaqueReflectVm16Vs(v : VM16In, @builtin(instance_index) ii : u32) -> ReflectOut {
  let recId = visibleIds[2u * ii];
  let instId = visibleIds[2u * ii + 1u];
  let rec = drawRecords[recId];

  let local = vec3f(v.position.xyz) * rec.posScale;
  var posCam : vec3f;
  var chunkOriginCam : vec3f;
  var slot = v.slotFlags.x;
  var flags = v.slotFlags.y | (rec.slotFlags & 0xffff0000u) | OP_FLAG_VM16;

  let recSlot = rec.slotFlags & 0xffffu;
  if (recSlot != SLOT_OVERRIDE_NONE) { slot = recSlot; }

  if (instId != NO_INSTANCE) {
    let inst = instances[instId];
    chunkOriginCam = originCurrent(inst.originIndex);
    posCam = (vec4f(local, 1.0) * inst.transform) + chunkOriginCam;
    let instSlot = inst.slotFlags & 0xffffu;
    if (instSlot != SLOT_OVERRIDE_NONE) { slot = instSlot; }
    flags |= (inst.slotFlags & 0xffff0000u);
  } else {
    chunkOriginCam = originCurrent(rec.originIndex);
    posCam = local + chunkOriginCam;
  }

  let camXZ = opaqueAux.param1.xy;
  let isGroundOrCanopy = (flags & OP_FLAG_MASS_GROUND) != 0u || slot == 42u || slot == 52u;
  var collapsed = false;
  var clipMask = 0.0;
  if (isGroundOrCanopy) {
    clipMask = select(0.0, 1.0, worldInDrawnLeaf(camXZ + posCam.xz));
  } else {
    collapsed = massOwnerCollapsed(camXZ + chunkOriginCam.xz, v.colorOwner.a);
  }

  var o : ReflectOut;
  o.clip = select(opaqueAux.viewProj * vec4f(posCam, 1.0), vec4f(0.0, 0.0, 2.0, 1.0), collapsed);
  o.posCam = posCam;
  o.nrm = vec3f(0.0);
  o.tintAo = vec4f(srgbToLinear(v.colorOwner.rgb), 1.0);
  o.clipMask = clipMask;
  o.slot = slot;
  o.flags = flags;
  return o;
}

@fragment
fn opaqueReflectFs(in : ReflectOut) -> @location(0) vec4f {
  let dpx = dpdx(in.posCam);
  let dpy = dpdy(in.posCam);
  if (in.clipMask > 0.99) { discard; }

  let faceN = cross(dpy, dpx);
  let faceLen2 = dot(faceN, faceN);
  let flatN = select(vec3f(0.0, 1.0, 0.0), faceN * inverseSqrt(faceLen2), faceLen2 > 1e-12);
  let hasVtxN = dot(in.nrm, in.nrm) > 1e-4;
  let n = select(flatN, normalize(in.nrm), hasVtxN);

  var albedo = in.tintAo.rgb;
  if (in.slot == 42u && (in.flags & OP_FLAG_VM16) == 0u) {
    let nearWhite = smoothstep(0.88, 0.98, min(albedo.r, min(albedo.g, albedo.b)));
    albedo = mix(albedo, vec3f(0.18, 0.23, 0.14), nearWhite * 0.95);
  }

  let lLen2 = dot(frame.sunDir.xyz, frame.sunDir.xyz);
  let l = select(vec3f(0.0, 1.0, 0.0), frame.sunDir.xyz * inverseSqrt(lLen2), lLen2 > 1e-8);
  let nl = max(dot(n, l), 0.0);
  let sunLit = frame.sunColor.rgb * (frame.sunDir.w * nl);
  let skyIrr = skyAmbient(n) * max(frame.sunColor.w, 0.0);
  let color = aerial(in.posCam, (albedo * (1.0 / OP_PI)) * (sunLit + skyIrr * in.tintAo.a));
  return vec4f(color, 1.0);
}

// --- Shadow Caster Entry Points (passes/shadows.js encodeShadow) ---

@vertex
fn opaqueShadowVt36Vs(v : VT36In, @builtin(instance_index) ii : u32) -> @builtin(position) vec4f {
  let recId = visibleIds[2u * ii];
  let instId = visibleIds[2u * ii + 1u];
  let rec = drawRecords[recId];

  var posCam : vec3f;
  var n : vec3f;
  if (instId != NO_INSTANCE) {
    let inst = instances[instId];
    posCam = transformPos(v.position, inst);
    n = transformNormal(octDecodeZ(v.normalOct), inst.transform);
  } else {
    posCam = v.position + originCurrent(rec.originIndex);
    n = octDecodeZ(v.normalOct);
  }

  let slope = 1.0 - abs(dot(n, opaqueAux.param0.xyz));
  let p = posCam - n * (opaqueAux.param0.w * slope) - opaqueAux.param0.xyz * opaqueAux.param1.x;
  return opaqueAux.viewProj * vec4f(p, 1.0);
}

@vertex
fn opaqueShadowVm16Vs(v : VM16In, @builtin(instance_index) ii : u32) -> @builtin(position) vec4f {
  let recId = visibleIds[2u * ii];
  let instId = visibleIds[2u * ii + 1u];
  let rec = drawRecords[recId];

  let local = vec3f(v.position.xyz) * rec.posScale;
  var posCam : vec3f;
  var chunkOriginCam : vec3f;
  var slot = v.slotFlags.x;
  let recSlot = rec.slotFlags & 0xffffu;
  if (recSlot != SLOT_OVERRIDE_NONE) { slot = recSlot; }

  if (instId != NO_INSTANCE) {
    let inst = instances[instId];
    chunkOriginCam = originCurrent(inst.originIndex);
    posCam = (vec4f(local, 1.0) * inst.transform) + chunkOriginCam;
    let instSlot = inst.slotFlags & 0xffffu;
    if (instSlot != SLOT_OVERRIDE_NONE) { slot = instSlot; }
  } else {
    chunkOriginCam = originCurrent(rec.originIndex);
    posCam = local + chunkOriginCam;
  }

  let camXZ = opaqueAux.param1.yz;
  let isGroundOrCanopy = ((rec.slotFlags & OP_FLAG_MASS_GROUND) != 0u) || slot == 42u || slot == 52u;
  let collapsed = select(
    massOwnerCollapsed(camXZ + chunkOriginCam.xz, v.colorOwner.a),
    worldInDrawnLeaf(camXZ + posCam.xz),
    isGroundOrCanopy
  );
  if (collapsed) { return vec4f(0.0, 0.0, 2.0, 1.0); }
  let p = posCam - opaqueAux.param0.xyz * opaqueAux.param1.x;
  return opaqueAux.viewProj * vec4f(p, 1.0);
}

@vertex
fn opaqueShadowRoofVs(v : VT36In, @builtin(instance_index) ii : u32) -> @builtin(position) vec4f {
  let info = roofFeatureLookup(v.featureKey);
  if (info.x < 0.5) {
    return vec4f(0.0, 0.0, 2.0, 1.0);
  }
  let posCam = v.position + originCurrent(ii);
  let n = octDecodeZ(v.normalOct);
  let slope = 1.0 - abs(dot(n, opaqueAux.param0.xyz));
  let p = posCam - n * (opaqueAux.param0.w * slope) - opaqueAux.param0.xyz * opaqueAux.param1.x;
  return opaqueAux.viewProj * vec4f(p, 1.0);
}
