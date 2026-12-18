// Botanical foliage (ARCH1 3.9, 4; bead P4-02). Composed after common.wgsl, sky-sample.wgsl, shadow-sample.wgsl
// and cluster-sample.wgsl by engine/shader-lib.js. passes/foliage.js owns the pipelines.
//
// Input: BIN_FOLIAGE draw records issued by cull.js indirect draws over the VT36 bank. visibleIds holds
// (record id, instance id or NO_INSTANCE) pairs; instance_index is the pair index.
// Tree space (Tyaicoon): y 0..1 is the height fraction, the crown lies within xz [-0.5, 0.5]; the instance
// transform scales it to the real tree. Leaf quads carry uv into one leaf tile, (0.5, 0.5) is the opaque core.
// DrawRecord.slotFlags bits 24-25 pick the LOD: 0 crown mesh, 1 leaf cards, 2 impostor quad (camera-facing).
//
// Wind is a pure function of (tree-space position, tree seed, world position, time), so the vertex stage runs
// it at this frame's time and at the previous frame's time and the motion vector carries the true leaf motion.
// Shadows use the same geometry without wind: static cascades cache it and the sun shadow never shimmers.
//
// Bindings: main pass group 3 b1-b4; the shadow entry uses group 3 b0 (passes/shadows.js CasterParams) and
// its own group 1 b6-b8, so no two variables share a (group, binding) pair.

const FOL_SLOT_BROADLEAF : u32 = 52u;
const FOL_SLOT_NEEDLES   : u32 = 53u;
const FOL_SLOT_BARK      : u32 = 54u;
const FOL_KIND_SHIFT     : u32 = 24u;
const FOL_KIND_IMPOSTOR  : u32 = 2u;
const FOL_ATLAS_IMPOSTOR : u32 = 2u;
const FOL_PI             : f32 = 3.14159265;
const FOL_R_GROUND       : f32 = 6360.0;
const FOL_R_TOP          : f32 = 6460.0;

struct FoliageParams {     // 128 B, passes/foliage.js packFoliageParams
  sun     : vec4f,  // xyz towards the sun, w = sun irradiance at the top of the air (sky units), 0 at night
  moon    : vec4f,  // xyz towards the moon, w = moon irradiance
  wind    : vec4f,  // xy wind direction (world x, z), z strength 0..2, w gust strength
  clock   : vec4f,  // x time (s, wrapped), y previous frame time, z flutter fade distance (m), w atlas bits
  leaf    : vec4f,  // rgb season multiplier on the leaf colour, w fraction of broadleaf leaves fallen
  autumn  : vec4f,  // rgb unused, w fraction of trees that turned
  look    : vec4f,  // x snow 0..1, y leaf translucency, z diffuse wrap, w ambient scale
  misc    : vec4f,  // x camera altitude (km), y spring flush 0..1, zw unused
}

struct CasterParams {      // shaders/shadow.wgsl, set by passes/shadows.js
  viewProj : mat4x4<f32>,
  sunDir   : vec4<f32>,
  bias     : vec4<f32>,
}

@group(3) @binding(0) var<uniform> caster : CasterParams;
@group(3) @binding(1) var<uniform> fol : FoliageParams;
@group(3) @binding(2) var leafAtlas : texture_2d_array<f32>;
@group(3) @binding(3) var impostorAtlas : texture_2d_array<f32>;
@group(3) @binding(4) var folSampler : sampler;
@group(1) @binding(6) var<uniform> folShadow : FoliageParams;
@group(1) @binding(7) var leafAtlasShadow : texture_2d_array<f32>;
@group(1) @binding(8) var folSamplerShadow : sampler;

// ---------------------------------------------------------------------------
// Shared helpers

fn folHash(p: vec3f) -> f32 {
  let q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
  let r = q + dot(q, q.yzx + 33.33);
  return fract((r.x + r.y) * r.z);
}

fn folHashU(x: u32) -> f32 {
  var h = x * 747796405u + 2891336453u;
  h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
  return f32((h >> 22u) ^ h) / 4294967295.0;
}

fn folOctDecode(e: vec2f) -> vec3f {
  var n = vec3f(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn folOctEncode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let w = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select(w, p, n.z >= 0.0);
}

struct Tree {
  model   : mat3x4<f32>,  // tree space -> camera-relative offset (rotation and scale)
  origin  : u32,
  seed    : u32,
  slot    : u32,          // DrawRecord slot override, or SLOT_OVERRIDE_NONE
  kind    : u32,
  color   : vec4f,        // instance leaf colour (a = 0: use the vertex tint)
}

fn folTree(ii: u32) -> Tree {
  let rid = visibleIds[2u * ii];
  let iid = visibleIds[2u * ii + 1u];
  let rec = drawRecords[rid];
  var t: Tree;
  t.kind = (rec.slotFlags >> FOL_KIND_SHIFT) & 3u;
  t.slot = rec.slotFlags & 0xffffu;
  if (iid == NO_INSTANCE) {
    t.model = mat3x4<f32>(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0));
    t.origin = rec.originIndex;
    t.seed = rec.featureKey ^ (rid * 2654435761u);
    t.color = vec4f(0.0);
  } else {
    let inst = instances[iid];
    t.model = inst.transform;
    t.origin = inst.originIndex;
    t.seed = inst.featureKey ^ (iid * 2654435761u);
    t.color = unpack4x8unorm(inst.color);
  }
  return t;
}

fn folApplyPos(t: Tree, local: vec3f) -> vec3f { return vec4f(local, 1.0) * t.model; }
fn folApplyVec(t: Tree, local: vec3f) -> vec3f { return vec4f(local, 0.0) * t.model; }
fn folOriginOffset(t: Tree) -> vec3f { return vec3f(t.model[0].w, t.model[1].w, t.model[2].w); }
fn folHeight(t: Tree) -> f32 { return length(vec3f(t.model[0].y, t.model[1].y, t.model[2].y)); }
fn folRadius(t: Tree) -> f32 { return 0.5 * length(vec3f(t.model[0].x, t.model[1].x, t.model[2].x)); }

// Impostor quad: uv spans the tree's bounding card, turned to face `toward` about world Y.
fn folImpostor(t: Tree, uv: vec2f, toward: vec3f) -> vec3f {
  let ground = vec2f(toward.x, toward.z);
  let f = select(vec2f(0.0, 1.0), normalize(ground), dot(ground, ground) > 1e-8);
  let right = vec3f(f.y, 0.0, -f.x);
  return right * ((uv.x - 0.5) * 2.0 * folRadius(t)) + vec3f(0.0, (1.0 - uv.y) * folHeight(t), 0.0);
}

// Wind displacement (world metres) of a tree-space point. base: the tree's world xz; h: height fraction;
// flutter: leaf flutter weight (0 for bark, fades with distance). Three scales:
//   trunk   whole-tree lean that grows with h^2, driven by a gust front travelling downwind
//   branch  2-3 Hz sway of the outer crown, phase from the branch's place in the crown (skipped past 180 m)
//   leaf    8-12 Hz flutter of single leaves, a few centimetres (skipped when flutter <= 0)
fn folWind(p: FoliageParams, local: vec3f, base: vec2f, seed: u32, height: f32, flutter: f32, time: f32) -> vec3f {
  let dir = vec3f(p.wind.x, 0.0, p.wind.y);
  let strength = p.wind.z;
  if (strength <= 0.0) { return vec3f(0.0); }
  let phase = folHashU(seed) * 6.2831853;
  let along = dot(base, p.wind.xy);
  let gust = 0.55 + 0.45 * sin(along * 0.035 - time * 0.9) * sin(along * 0.011 - time * 0.37 + phase);
  let h = clamp(local.y, 0.0, 1.2);
  let stiff = 1.0 / (1.0 + height * 0.04);
  let lean = (gust * p.wind.w + 0.35 * sin(time * 0.62 + phase) + 0.15 * sin(time * 1.31 + phase * 1.7));
  var disp = dir * (lean * strength * h * h * height * 0.018 * stiff);

  let radial = length(local.xz);
  if (radial > 0.01) {
    let bp = phase + dot(local, vec3f(7.1, 3.3, 5.9));
    let swirl = vec3f(sin(time * 2.1 + bp), 0.35 * sin(time * 2.7 + bp * 1.3), cos(time * 2.4 + bp * 0.7));
    disp += (swirl * 0.6 + dir * 0.4 * gust) * (strength * radial * h * height * 0.012);
  }

  if (flutter > 0.0) {
    let lp = phase * 3.0 + dot(local, vec3f(41.0, 29.0, 37.0));
    disp += vec3f(sin(time * 9.0 + lp), sin(time * 11.3 + lp * 1.9), sin(time * 10.1 + lp * 0.6))
      * (0.03 * flutter * strength * (0.5 + gust));
  }
  return disp;
}

// Leaf tile uv turned about its centre by a per-tree angle, so the one baked leaf cluster does not repeat
// across a stand. Bark and impostors keep their uv.
fn folLeafUv(uv: vec2f, seed: u32, leafCard: bool) -> vec2f {
  if (!leafCard) { return uv; }
  let a = folHashU(seed ^ 0x27d4eb2du) * 6.2831853;
  let cs = vec2f(cos(a), sin(a));
  let q = uv - 0.5;
  return vec2f(q.x * cs.x - q.y * cs.y, q.x * cs.y + q.y * cs.x) + 0.5;
}

// Impostor crown silhouette: an ellipsoid crown with lobes and a trunk, uv over the tree card.
fn folCrownShape(uv: vec2f, seed: f32, dilate: f32) -> f32 {
  let p = vec2f((uv.x - 0.5) * 2.0, 1.0 - uv.y);
  let trunk = min(0.045 - abs(p.x), 0.3 - p.y);
  let c = (p - vec2f(0.0, 0.62)) / vec2f(1.0, 0.4);
  let c2 = dot(c, c);
  // Early-out transparent quad corners before atan2/sin/sqrt.
  if (c2 > 1.45) { return trunk + dilate; }
  let ang = atan2(c.y, c.x);
  let lobes = 0.08 * sin(ang * 7.0 + seed * 30.0) + 0.05 * sin(ang * 13.0 + seed * 9.0);
  let crown = (1.0 + lobes - sqrt(c2)) * 0.3;
  return max(crown, trunk) + dilate;
}

// Sun light after the air (sky.wgsl transmittance LUT, Bruneton (r, mu) mapping).
fn folSunTransmittance(altitudeKm: f32, mu: f32) -> vec3f {
  let r = FOL_R_GROUND + altitudeKm;
  let H = sqrt(FOL_R_TOP * FOL_R_TOP - FOL_R_GROUND * FOL_R_GROUND);
  let rho = sqrt(max(r * r - FOL_R_GROUND * FOL_R_GROUND, 0.0));
  let disc = r * r * (mu * mu - 1.0) + FOL_R_TOP * FOL_R_TOP;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dMin = FOL_R_TOP - r;
  let dMax = rho + H;
  let size = vec2f(textureDimensions(transmittanceLut));
  let uv = vec2f((d - dMin) / (dMax - dMin), rho / H);
  return textureSampleLevel(transmittanceLut, clampSampler, uv * (size - 1.0) / size + 0.5 / size, 0.0).rgb;
}

fn folToLinear(c: vec3f) -> vec3f { return pow(max(c, vec3f(0.0)), vec3f(2.2)); }

// ---------------------------------------------------------------------------
// Main pass

struct FolOut {
  @builtin(position) @invariant pos : vec4f,   // the depth prepass and the shading pass must agree exactly
  @location(0) posCam : vec3f,
  @location(1) nrm : vec3f,
  @location(2) uv : vec2f,
  @location(3) @interpolate(flat) info : vec4u,   // x slot, y kind, z tree seed, w leaf cell hash bits
  @location(4) albedo : vec4f,                    // rgb linear leaf or bark colour, a baked AO
  @location(5) clipCur : vec4f,                   // unjittered clip position this frame
  @location(6) clipPrev : vec4f,                  // clip position last frame (previous wind, origin, camera)
  @location(7) crown : vec4f,                     // xyz crown-sphere normal (world), w height fraction
}

// Where one vertex sits this frame. The depth prepass and the shading pass both call this, so with @invariant
// they write bit-identical depth for the 'equal' test.
struct FolPose {
  t : Tree,
  slot : u32,
  leafy : bool,
  impostor : bool,
  local : vec3f,
  offset : vec3f,
  treeOrigin : vec3f,
  base : vec2f,
  height : f32,
  flutter : f32,
  dist : f32,
  windNow : vec3f,
  posCam : vec3f,
}

fn folPose(v: VT36In, ii: u32) -> FolPose {
  var p: FolPose;
  p.t = folTree(ii);
  p.slot = select(v.slotFlags.x, p.t.slot, p.t.slot != SLOT_OVERRIDE_NONE);
  let originNow = originCurrent(p.t.origin);
  p.treeOrigin = originNow + folOriginOffset(p.t);
  p.height = max(folHeight(p.t), 0.5);
  p.impostor = p.t.kind == FOL_KIND_IMPOSTOR;

  // Tree space: an impostor quad faces the camera about world Y; every other LOD uses its mesh.
  p.offset = folApplyPos(p.t, v.position);
  p.local = v.position;
  if (p.impostor) {
    p.offset = folOriginOffset(p.t) + folImpostor(p.t, v.uv, -p.treeOrigin);
    p.local = vec3f((v.uv.x - 0.5), 1.0 - v.uv.y, 0.0);
  }
  p.base = p.treeOrigin.xz + frame.cameraWorldHi.xz + frame.cameraWorldLo.xz;
  let posRest = originNow + p.offset;
  p.dist = length(posRest);
  p.leafy = p.slot != FOL_SLOT_BARK;
  p.flutter = select(0.0, 1.0 - smoothstep(fol.clock.z * 0.5, fol.clock.z, p.dist), p.leafy && !p.impostor);
  // Distant canopies (> 220 m) sway by < 0.05 px: skip trig wind work entirely there.
  p.windNow = select(vec3f(0.0), folWind(fol, p.local, p.base, p.t.seed, p.height, p.flutter, fol.clock.x), p.dist < 220.0);
  p.posCam = posRest + p.windNow;
  return p;
}

// Bare broadleaf card once every leaf has fallen. The vertex collapses to a point, so the card never reaches
// the rasteriser instead of being cut out pixel by pixel. During leaf fall the fragment test drops single cells.
const FOL_HIDDEN = vec4f(0.0, 0.0, 0.0, 1.0);
fn folBare(slot: u32, kind: u32, leafFall: f32) -> bool {
  return leafFall >= 1.0 && kind != FOL_KIND_IMPOSTOR && slot != FOL_SLOT_BARK && slot != FOL_SLOT_NEEDLES;
}

fn folCellBits(p: FolPose) -> u32 {
  return u32(folHash(floor(p.local * 9.0) + f32(p.t.seed & 1023u)) * 65535.0);
}

@vertex
fn foliageVs(v: VT36In, @builtin(instance_index) ii: u32) -> FolOut {
  let p = folPose(v, ii);
  let t = p.t;
  var windThen = p.windNow;
  if (p.dist < 200.0 && fol.clock.x != fol.clock.y) {
    windThen = folWind(fol, p.local, p.base, t.seed, p.height, p.flutter, fol.clock.y);
  }
  let posPrev = originPrevious(t.origin) + p.offset + windThen;

  // Normal computed only in the shading VS (skipped in foliageCoreVs and foliageDepthVs).
  let n = select(normalize(folApplyVec(t, folOctDecode(v.normalOct))),
    normalize(-vec3f(p.treeOrigin.x, 0.0, p.treeOrigin.z) + vec3f(0.0, 1e-3, 0.0)), p.impostor);

  // Crown sphere: centre at 62 % of the height, so inner leaves read darker and the top rim catches the sky.
  let crownC = folApplyPos(t, vec3f(0.0, 0.62, 0.0));
  let crownN = normalize(p.offset - crownC + vec3f(0.0, 1e-4, 0.0));

  var o: FolOut;
  o.pos = select(frame.viewProj * vec4f(p.posCam, 1.0), FOL_HIDDEN, folBare(p.slot, t.kind, fol.leaf.w));
  o.posCam = p.posCam;
  o.nrm = n;
  o.uv = folLeafUv(v.uv, t.seed, p.leafy && !p.impostor);
  o.info = vec4u(p.slot, t.kind, t.seed, folCellBits(p));
  let tint = select(v.tintAo.rgb, t.color.rgb, t.color.a > 0.0 && p.leafy);
  o.albedo = vec4f(folToLinear(tint), v.tintAo.a);
  o.clipCur = frame.viewProjNoJitter * vec4f(p.posCam, 1.0);
  o.clipPrev = frame.prevViewProj * vec4f(posPrev, 1.0);
  o.crown = vec4f(crownN, clamp(p.local.y, 0.0, 1.0));
  return o;
}

// Core pass, before the alpha-tested prepass: Tyaicoon crowns carry an inset core mesh whose uv sits on the opaque
// tile centre. Its depth goes down first with no alpha test, so leaf cards and whole trees behind it fail the early
// depth test in the prepass. Every other vertex collapses to one point. Leaf fall can bare the core, so the pass
// stands down while any leaves are off.
@vertex
fn foliageCoreVs(v: VT36In, @builtin(instance_index) ii: u32) -> @builtin(position) @invariant vec4f {
  if (any(v.uv != vec2f(0.5)) || fol.leaf.w > 0.0) { return FOL_HIDDEN; }
  let p = folPose(v, ii);
  if (!p.leafy || p.impostor) { return FOL_HIDDEN; }
  return frame.viewProj * vec4f(p.posCam, 1.0);
}

@fragment
fn foliageCoreFs() {}

// Depth prepass varyings: only what the alpha test reads.
struct FolDepthOut {
  @builtin(position) @invariant pos : vec4f,
  @location(0) posCam : vec3f,
  @location(2) uv : vec2f,
  @location(3) @interpolate(flat) info : vec4u,
}

@vertex
fn foliageDepthVs(v: VT36In, @builtin(instance_index) ii: u32) -> FolDepthOut {
  var o: FolDepthOut;
  // Core triangles (uv == 0.5) were already written opaque by foliageCoreVs when leaves are on; skip duplicate rasterization.
  if (all(v.uv == vec2f(0.5)) && fol.leaf.w <= 0.0) {
    let t = folTree(ii);
    let slot = select(v.slotFlags.x, t.slot, t.slot != SLOT_OVERRIDE_NONE);
    if (slot != FOL_SLOT_BARK && t.kind != FOL_KIND_IMPOSTOR) {
      o.pos = FOL_HIDDEN;
      o.posCam = vec3f(0.0);
      o.uv = v.uv;
      o.info = vec4u(0u);
      return o;
    }
  }
  let p = folPose(v, ii);
  o.pos = select(frame.viewProj * vec4f(p.posCam, 1.0), FOL_HIDDEN, folBare(p.slot, p.t.kind, fol.leaf.w));
  o.posCam = p.posCam;
  o.uv = folLeafUv(v.uv, p.t.seed, p.leafy && !p.impostor);
  o.info = vec4u(p.slot, p.t.kind, p.t.seed, folCellBits(p));
  return o;
}

struct FolTargets {
  @location(0) color : vec4f,
  @location(1) motion : vec2f,
  @location(2) normal : vec4f,
}

// Season colour of one tree's leaves: spring flush, summer Baltic green, autumn gold, amber and rust.
fn folSeasonLeaf(base: vec3f, seed: u32) -> vec3f {
  let h = folHashU(seed ^ 0x9e3779b9u);
  var c = base * fol.leaf.rgb;
  let spring = fol.misc.y;
  c = mix(c, c * vec3f(1.05, 1.18, 0.62) + vec3f(0.01, 0.025, 0.0), spring);
  let turned = h < fol.autumn.w;
  let pick = folHashU(seed ^ 0x85ebca6bu);
  let gold = vec3f(0.32, 0.21, 0.025);    // birch, linden
  let amber = vec3f(0.38, 0.13, 0.02);    // maple, oak
  let rust = vec3f(0.24, 0.06, 0.016);    // late maple, rowan
  let autumnC = select(select(gold, amber, pick > 0.55), rust, pick > 0.85) * (0.8 + 0.4 * h);
  return select(c, mix(c, autumnC, 0.85), turned);
}

struct FolCover {
  cover : f32,    // >= 0.5 inside a leaf (always 1 when the mask was skipped)
  atlas : vec4f,  // leaf or impostor atlas sample, a = 0 when no atlas is bound
}

// Leaf, needle or impostor coverage plus the atlas colour. mask = false skips the impostor silhouette and the
// leaf fall test: the shading pass runs after the depth prepass already cut the leaves out.
fn folCoverage(posCam: vec3f, uv: vec2f, info: vec4u, duvdx: vec2f, duvdy: vec2f, mask: bool) -> FolCover {
  let g2 = max(dot(duvdx, duvdx), dot(duvdy, duvdy));
  let slot = info.x;
  let kind = info.y;
  let seedF = folHashU(info.z);
  let needles = slot == FOL_SLOT_NEEDLES;
  let atlasBits = u32(fol.clock.w);
  let procOnly = (frame.flags & FRAME_FLAG_PROCEDURAL_ONLY) != 0u;
  var c: FolCover;
  c.cover = 1.0;
  c.atlas = vec4f(0.0);
  if (kind == FOL_KIND_IMPOSTOR) {
    if ((atlasBits & FOL_ATLAS_IMPOSTOR) != 0u && !procOnly) {
      // 8 x 8 cells: azimuth around the tree x elevation of the view.
      let v = normalize(-posCam);
      let az = fract(atan2(v.z, v.x) / 6.2831853 + 1.0);
      let el = clamp(asin(clamp(v.y, -1.0, 1.0)) / 1.5707963, 0.0, 0.999);
      let cell = vec2f(floor(az * 8.0), floor(el * 8.0));
      c.atlas = textureSampleGrad(impostorAtlas, folSampler, (cell + uv) / 8.0, 0, duvdx / 8.0, duvdy / 8.0);
      c.cover = c.atlas.a;
    } else if (mask) {
      let dilate = clamp(sqrt(g2) * 0.6, 0.0, 0.09);
      var shape = folCrownShape(uv, seedF, dilate);
      // Winter bare broadleaf impostors thin to branch silhouettes instead of keeping solid summer crowns.
      if (!needles && fol.leaf.w > 0.0) {
        let p = vec2f((uv.x - 0.5) * 2.0, 1.0 - uv.y);
        let c = p - vec2f(0.0, 0.52);
        let limbs = abs(sin(atan2(c.y, c.x) * 7.0 + seedF * 19.0)) * abs(sin(length(c) * 18.0 + seedF * 11.0));
        let bare = max(min(0.055 - abs(p.x), 0.55 - p.y), (0.34 - length(c * vec2f(1.2, 1.1))) - 0.22 * limbs) + dilate;
        shape = mix(shape, bare, fol.leaf.w);
      }
      c.cover = select(0.0, 1.0, shape > 0.0);
    }
  } else if (slot != FOL_SLOT_BARK) {
    // Leaf atlas, or the procedural leaf and needle masks passes/foliage.js bakes into the same slot.
    c.atlas = textureSampleGrad(leafAtlas, folSampler, uv, i32(select(0u, 1u, needles)), duvdx, duvdy);
    // Mip-compensated alpha: coverage lost to minification is given back, about 25 % per mip, so distant
    // canopies stay full instead of thinning away.
    let dim = f32(textureDimensions(leafAtlas).x);
    let mip = max(0.5 * log2(max(g2 * dim * dim, 1e-8)), 0.0);
    c.cover = c.atlas.a * (1.0 + 0.25 * mip);
    // Leaf fall: whole leaf cells drop with the season, broadleaf only.
    if (mask && !needles && f32(info.w) / 65535.0 < fol.leaf.w) { c.cover = 0.0; }
  }
  return c;
}

// Depth prepass: alpha test only, so the shading pass below runs once per pixel with early depth (equal).
@fragment
fn foliageDepthFs(i: FolDepthOut) {
  let duvdx = dpdx(i.uv);
  let duvdy = dpdy(i.uv);
  if (i.info.x == FOL_SLOT_BARK) { return; }
  if (folCoverage(i.posCam, i.uv, i.info, duvdx, duvdy, true).cover < 0.5) { discard; }
}

// Lean single-pass clustered local lights for foliage (replaces double GGX localLights() calls that spiked
// Old Town Night to 6.94 ms): evaluates both direct front lighting and backlit warm uplight in one loop,
// capped at 4 lights per cluster cell within 160 m, with zero GGX/Smith/Fresnel overhead.
fn folLocalLights(posCam: vec3f, n: vec3f, depthVS: f32, albedo: vec3f, bark: bool, frag: vec4f) -> vec3f {
  if (frame.city.x <= 0.001 || depthVS <= 0.0 || depthVS > 160.0) { return vec3f(0.0); }
  let grid = frame.clusters;
  let tile = vec2u(max(frag.xy, vec2f(0.0)) / f32(CLUSTER_TILE_PX));
  if (tile.x >= grid.x || tile.y >= grid.y) { return vec3f(0.0); }
  let slice = u32(clamp(log(max(depthVS, 1e-4)) * frame.clusterZ.x + frame.clusterZ.y, 0.0, f32(max(grid.z, 1u) - 1u)));
  let cell = clusterCells[(slice * grid.y + tile.y) * grid.x + tile.x];
  if (cell.count == 0u) { return vec3f(0.0); }

  let palette = array<vec3f, 16>(
    vec3f(2.5226, 0.6463, 0.0200),
    vec3f(2.3126, 0.7041, 0.0657),
    vec3f(1.9296, 0.8051, 0.1930),
    vec3f(1.7668, 0.8455, 0.2727),
    vec3f(1.5636, 0.8925, 0.4050),
    vec3f(1.4148, 0.9238, 0.5334),
    vec3f(1.2123, 0.9608, 0.7630),
    vec3f(1.0426, 0.9838, 1.0351),
    vec3f(1.7668, 0.8455, 0.2727),
    vec3f(1.4148, 0.9238, 0.5334),
    vec3f(1.1432, 0.9713, 0.8627),
    vec3f(4.7037, 0.0000, 0.0000),
    vec3f(2.6433, 0.6125, 0.0000),
    vec3f(1.4148, 0.9238, 0.5334),
    vec3f(1.4148, 0.9238, 0.5334),
    vec3f(1.4148, 0.9238, 0.5334));

  let diff = albedo * (1.0 / FOL_PI);
  let backDiff = select(diff * (0.6 * sqrt(max(albedo, vec3f(0.0)))), vec3f(0.0), bark);
  let count = min(cell.count, 4u);
  let distFade = 1.0 - smoothstep(115.0, 160.0, depthVS);
  var sum = vec3f(0.0);
  for (var k = 0u; k < count; k++) {
    let e = cell.offset + k;
    let light = lights[(clusterLightIndices[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu];
    let range = f32((light.packed >> 16u) & 0xffu) * 0.25;
    let toLight = light.pos - posCam;
    let d2 = dot(toLight, toLight);
    let r2 = range * range;
    if (d2 >= r2) { continue; }
    let l = toLight * inverseSqrt(max(d2, 1e-8));
    let nl = dot(n, l);
    if (bark && nl <= 0.0) { continue; }

    let ratio = d2 / r2;
    let w = saturate(1.0 - ratio * ratio);
    let code = (light.packed >> 4u) & 0xfffu;
    let classId = light.packed & 0xfu;
    var spot = 1.0;
    if ((light.packed & LIGHT_FLAG_SPOT) != 0u) {
      if ((light.packed & LIGHT_FLAG_VEHICLE) != 0u) {
        let yawCode = ((light.packed >> 26u) & 0x3cu) | ((light.packed >> 25u) & 0x2u) | ((light.packed >> 24u) & 0x1u);
        let yawAngle = f32(yawCode) * (6.2831853 / 64.0);
        let beamDir = vec3f(cos(yawAngle) * 0.988, -0.154, sin(yawAngle) * 0.988);
        spot = smoothstep(0.70, 0.95, dot(-l, beamDir));
      } else {
        let up = classId == 8u || classId == 9u;
        let c = select(l.y, -l.y, up);
        spot = select(smoothstep(0.0, 0.55, c), smoothstep(0.45, 0.8, c), up);
      }
    }
    let radiant = exp2((f32(code) - 2048.0) / 128.0) * w * w / max(d2, 0.25) * spot;
    if (radiant <= 0.0) { continue; }
    let leafColor = diff * max(nl, 0.0) + backDiff * max(-nl, 0.0);
    sum += leafColor * palette[classId] * radiant;
  }
  return sum * distFade;
}

// Fast 1-tap hardware 2x2 PCF lookup for distant cascade-2 foliage (saves 9 shadow taps/pixel on aerial forests).
fn folShadowFast(posCam: vec3f, nrm: vec3f, depthVS: f32) -> f32 {
  let far = cascades.splits.z;
  if (far <= 0.0 || depthVS >= far) { return 1.0; }
  if (depthVS < cascades.splits.y) { return sunShadow(posCam, nrm, depthVS); }
  let l = normalize(frame.sunDir.xyz);
  let texel = cascades.texelSize.z;
  let p = posCam + nrm * (texel * 1.5) + l * (texel * 0.25);
  let s = cascades.viewProj[2] * vec4f(p, 1.0);
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || s.z > 1.0) { return 1.0; }
  let fade = 1.0 - smoothstep(far * 0.9, far, depthVS);
  return mix(1.0, textureSampleCompareLevel(shadowCascades, shadowSampler, uv, 2, s.z), fade);
}

@fragment
fn foliageFs(i: FolOut, @builtin(front_facing) front: bool) -> FolTargets {
  // No discard here: depth 'equal' against the prepass keeps early depth testing on.
  let duvdx = dpdx(i.uv);
  let duvdy = dpdy(i.uv);
  let slot = i.info.x;
  let kind = i.info.y;
  let bark = slot == FOL_SLOT_BARK;
  let needles = slot == FOL_SLOT_NEEDLES;
  var atlasColor = vec4f(0.0);
  if (!bark && (kind != FOL_KIND_IMPOSTOR || (u32(fol.clock.w) & FOL_ATLAS_IMPOSTOR) != 0u)) {
    atlasColor = folCoverage(i.posCam, i.uv, i.info, duvdx, duvdy, false).atlas;
  }

  // Surface.
  let posCam = i.posCam;
  let v = normalize(-posCam);
  var nv = normalize(i.nrm);
  if (bark && !front) { nv = -nv; }
  let n = select(normalize(mix(nv, i.crown.xyz, 0.5)), nv, bark);
  var albedo = i.albedo.rgb;
  if (bark) {
    // Birch-white or dark bark from the vertex tint, with horizontal lenticels.
    let lent = smoothstep(0.82, 0.95, sin(i.uv.y * 140.0 + sin(i.uv.x * 23.0) * 2.0) * 0.5 + 0.5);
    albedo = albedo * (1.0 - 0.6 * lent * smoothstep(0.35, 0.6, albedo.g));
  } else if (atlasColor.a > 0.0 && kind != FOL_KIND_IMPOSTOR) {
    albedo = albedo * atlasColor.rgb * 2.0;
  } else if (kind == FOL_KIND_IMPOSTOR && atlasColor.a > 0.0) {
    albedo = atlasColor.rgb;
  }
  if (!bark && !needles) {
    albedo = folSeasonLeaf(albedo, i.info.z);
    if (kind == FOL_KIND_IMPOSTOR && fol.leaf.w > 0.0) {
      albedo = mix(albedo, vec3f(0.085, 0.072, 0.06), fol.leaf.w);
    }
  }
  if (needles) { albedo = albedo * mix(vec3f(1.0), vec3f(0.82, 0.9, 0.85), fol.look.x); }
  let snow = fol.look.x * smoothstep(0.25, 0.75, n.y) * select(1.0, 0.0, !bark && !needles && fol.leaf.w < 0.9);
  albedo = mix(albedo, vec3f(0.86, 0.88, 0.92), snow);
  let roughness = select(0.55, 0.9, bark || snow > 0.5);

  // Crown ambient: inner leaves darker, the outer shell and the top bright.
  let h = i.crown.w;
  let shell = select(clamp(dot(nv, i.crown.xyz) * 0.5 + 0.5, 0.0, 1.0), 1.0, bark || kind == FOL_KIND_IMPOSTOR);
  let crownAo = select(mix(0.4, 1.0, clamp(shell * 0.65 + h * 0.45, 0.0, 1.0)), mix(0.45, 0.9, h), bark) * i.albedo.a;

  // Sun: wrapped diffuse for both leaf sides plus light through the leaves when it backlights them.
  // Guard with a real branch so night skips sunShadow (10 PCF taps) and transmittance LUT completely.
  let depthVS = i.clipCur.w;
  let wrap = select(fol.look.z, 0.0, bark);
  var color = vec3f(0.0);
  if (fol.sun.w > 0.0) {
    let L = fol.sun.xyz;
    let sunE = fol.sun.w * folSunTransmittance(fol.misc.x, L.y);
    let shadow = folShadowFast(posCam, n, depthVS);
    let ndl = dot(n, L);
    let diffuse = clamp((ndl + wrap) / ((1.0 + wrap) * (1.0 + wrap)), 0.0, 1.0);
    let impLeaf = select(1.0, 1.0 - fol.leaf.w, kind == FOL_KIND_IMPOSTOR && !needles);
    let translucency = select(fol.look.y * (1.0 - snow) * impLeaf, 0.0, bark);
    let back = pow(clamp(dot(-L, v), 0.0, 1.0), 3.0) * translucency * mix(0.45, 1.0, crownAo) * mix(1.0, 0.55, 1.0 - shell);
    // Light leaving through a leaf is the leaf colour twice filtered: deeper, warmer green-gold.
    let transColor = albedo * sqrt(max(albedo, vec3f(0.0))) * vec3f(2.2, 2.0, 1.2);
    let hv = normalize(L + v);
    let sheen = pow(clamp(dot(n, hv), 0.0, 1.0), 24.0) * 0.06 * (1.0 - roughness) * select(1.0, 0.0, ndl <= 0.0);
    color = sunE * shadow * (albedo / FOL_PI * diffuse + transColor * back + vec3f(sheen));
  }

  // Moon and sky.
  if (fol.moon.w > 0.0) {
    let moonD = clamp((dot(n, fol.moon.xyz) + wrap) / (1.0 + wrap), 0.0, 1.0);
    color += fol.moon.w * moonD * albedo / FOL_PI * vec3f(0.75, 0.85, 1.1);
  }
  color += skyAmbient(n) * albedo / FOL_PI * crownAo * fol.look.w;

  // Street lamps: single-pass front + backlit warm leaf uplight.
  color += folLocalLights(posCam, n, depthVS, albedo, bark, i.pos) * mix(0.7, 1.0, crownAo);

  color = aerial(posCam, color);

  var o: FolTargets;
  o.color = vec4f(color, 1.0);
  let ndcNow = i.clipCur.xy / max(i.clipCur.w, 1e-6);
  let ndcThen = i.clipPrev.xy / max(i.clipPrev.w, 1e-6);
  o.motion = (ndcNow - ndcThen) * vec2f(0.5, -0.5);
  o.normal = vec4f(folOctEncode(n) * 0.5 + 0.5, roughness, 1.0);
  return o;
}

// ---------------------------------------------------------------------------
// Sun shadow caster: rigid (no wind), alpha-tested, leaf fall respected.

struct FolShadowOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
  @location(1) @interpolate(flat) info : vec4u,   // x slot, y kind, z tree seed, w leaf cell hash bits
}

@vertex
fn foliageShadowVs(v: VT36In, @builtin(instance_index) ii: u32) -> FolShadowOut {
  let t = folTree(ii);
  let slot = select(v.slotFlags.x, t.slot, t.slot != SLOT_OVERRIDE_NONE);
  var o: FolShadowOut;
  if (folBare(slot, t.kind, folShadow.leaf.w)) {
    o.pos = FOL_HIDDEN;
    o.uv = v.uv;
    o.info = vec4u(0u);
    return o;
  }
  // Per-instance cascade frustum clip: collapse trees whose base lies well outside this cascade's orthographic box.
  let treeCenter = originCurrent(t.origin) + folOriginOffset(t) + vec3f(0.0, folHeight(t) * 0.5, 0.0);
  let cClip = caster.viewProj * vec4f(treeCenter, 1.0);
  if (abs(cClip.x) > 1.18 || abs(cClip.y) > 1.18) {
    o.pos = FOL_HIDDEN;
    o.uv = v.uv;
    o.info = vec4u(0u);
    return o;
  }
  var offset = folApplyPos(t, v.position);
  var local = v.position;
  if (t.kind == FOL_KIND_IMPOSTOR) {
    // Turned broadside to the sun so the card casts the crown's full width.
    offset = folOriginOffset(t) + folImpostor(t, v.uv, caster.sunDir.xyz);
    local = vec3f((v.uv.x - 0.5), 1.0 - v.uv.y, 0.0);
  }
  let p = originCurrent(t.origin) + offset - caster.sunDir.xyz * caster.bias.x;
  o.pos = caster.viewProj * vec4f(p, 1.0);
  o.uv = folLeafUv(v.uv, t.seed, slot != FOL_SLOT_BARK && t.kind != FOL_KIND_IMPOSTOR);
  o.info = vec4u(slot, t.kind, t.seed, u32(folHash(floor(local * 9.0) + f32(t.seed & 1023u)) * 65535.0));
  return o;
}

@fragment
fn foliageShadowFs(i: FolShadowOut) {
  let duvdx = dpdx(i.uv);
  let duvdy = dpdy(i.uv);
  let footprint = max(length(duvdx), length(duvdy));
  let slot = i.info.x;
  let needles = slot == FOL_SLOT_NEEDLES;
  let seedF = folHashU(i.info.z);
  let dilate = clamp(footprint * 0.6, 0.0, 0.09);
  var cover = 1.0;
  if (i.info.y == FOL_KIND_IMPOSTOR) {
    cover = select(0.0, 1.0, folCrownShape(i.uv, seedF, dilate) > 0.0) * (1.0 - 0.8 * folShadow.leaf.w);
  } else if (slot != FOL_SLOT_BARK) {
    let a = textureSampleGrad(leafAtlasShadow, folSamplerShadow, i.uv, i32(select(0u, 1u, needles)), duvdx, duvdy).a;
    let mip = max(log2(footprint * f32(textureDimensions(leafAtlasShadow).x)), 0.0);
    cover = a * (1.0 + 0.25 * mip);
    if (!needles && f32(i.info.w) / 65535.0 < folShadow.leaf.w) { cover = 0.0; }
  }
  if (cover < 0.5) { discard; }
}
