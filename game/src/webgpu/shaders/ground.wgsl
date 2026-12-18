// Ground surface: orthophoto pages, near-ground class pages and the PBR detail blend (ARCH1 3.3, 5 item 6; P4-06).
//
// Needs common.wgsl only. It uses no binding of its own: group 0 binding 11 (orthoPages) and binding 12
// (nearGroundPages), the surface arrays (bindings 1-4), materials (5) and repeatSampler (6), all declared in
// common.wgsl. engine/ground.js fills both arrays and keeps the page table in layer 0 of nearGroundPages:
//
//   row 0 header texels (u32 little-endian from the rgba bytes, floats bitcast):
//     t0 [ngColMin + 128, ngRowMin + 128, ngCols, ngRows]   t1 [orthoCols, orthoRows, flags, cellMetres]
//     t2 tileMetres  t3 orthoX0  t4 orthoZ0  t5 sheetWidth  t6 sheetDepth  t7..t10 overview rect x0 z0 x1 z1
//     flags: bit 0 overview resident, bit 1 near-ground pages exist
//   rows 1 .. orthoRows: texel (col, 1 + row) = [ortho layer (0 = not resident), fade 0..255, 0, 0]
//   rows 1 + orthoRows ..: texel (C - ngColMin, 1 + orthoRows + R - ngRowMin) = [near layer, fade, 0, 0]
// orthoPages layer 0 is the city overview; layer L >= 1 holds one sheet resampled to fill the layer, so
// uv = (world - sheet corner) / sheet size. Near-ground layers hold one texel per 2 m cell with one cell of
// margin round the 500 m tile: r = class | status << 6, g b a = 128 + 128 log2(orthophoto linear / class reference).
// Image rows run north to south, which is +z, so v grows with world z everywhere.
//
// Use (opaque.wgsl, ground slot 42 and any terrain-like surface):
//   let gi = groundInput(in.relPos, geomNormal, baseAlbedo, baseRoughness, keep);  // uniform control flow (dpdx)
//   let g  = sampleGround(gi);                                                       // anywhere
//   albedo = g.albedo; roughness = g.roughness; normal = g.normal; ao *= g.ao;
// keep = 1 keeps the caller's own surface (painted lines, kerb faces, road decals); 0 lets the ground draw.
// Without pages (placeholders, flags 0) sampleGround returns the caller's surface unchanged.

const GROUND_DIR_FLAG_ORTHO : u32 = 1u;
const GROUND_DIR_FLAG_NEAR  : u32 = 2u;

// Near-ground fades in from 1,250 m down to 650 m (ARCH1).
const GROUND_NEAR_FAR  : f32 = 1250.0;
const GROUND_NEAR_FULL : f32 = 650.0;
// Width (metres) of the smooth cross-fade at 500 m near-ground tile borders (masks per-tile tint/derived steps).
const GROUND_NEAR_EDGE_M : f32 = 12.0;
// Share of the orthophoto's hue kept in the near-ground tint (luminance stays whole; removes blue shadow cast).
const GROUND_TINT_CHROMA : f32 = 0.55;
// Sheet with an absent neighbour fades to the overview over this many texels before the shared edge.
const GROUND_EDGE_FADE_TEXELS : f32 = 64.0;
// The overview has about 12 sheet texels per texel: past this footprint the sheets add nothing.
const GROUND_SHEET_FOOT_FULL : f32 = 8.0;
const GROUND_SHEET_FOOT_NONE : f32 = 16.0;

struct GroundInput {
  worldXZ   : vec2f,  // world metres
  dx        : vec2f,  // screen derivatives of worldXZ
  dy        : vec2f,
  viewDist  : f32,    // metres from the camera
  normal    : vec3f,  // geometric world normal, unit
  albedo    : vec3f,  // the caller's surface, linear
  roughness : f32,
  keep      : f32,    // 0..1 of the caller's surface to keep over the ground
}

struct GroundSurface {
  albedo    : vec3f,  // linear
  roughness : f32,
  normal    : vec3f,  // world, unit
  ao        : f32,    // texture AO, 1 = none
  coverage  : f32,    // 0..1 the ground pages drew here
  near      : f32,    // 0..1 weight of the near-ground PBR detail
}

struct GroundDir {
  ngMin     : vec2i,
  ngDim     : vec2i,
  orthoDim  : vec2i,
  flags     : u32,
  cellM     : f32,
  tileM     : f32,
  origin    : vec2f,  // ortho sheet grid corner
  sheet     : vec2f,  // sheet width, depth
  overview  : vec4f,  // x0 z0 x1 z1
}

// Class reference colours from near-ground/index.json, linear. The tint is relative to these.
const GROUND_CLASS_REF = array<vec3f, 16>(
  vec3f(0.2159, 0.2159, 0.2159),   // 0 reserved
  vec3f(0.1590, 0.2542, 0.0908),   // 1 lawn
  vec3f(0.2542, 0.2831, 0.1170),   // 2 meadow
  vec3f(0.2664, 0.2051, 0.1248),   // 3 worn_grass_soil
  vec3f(0.5395, 0.4452, 0.2961),   // 4 sand
  vec3f(0.3467, 0.3095, 0.2542),   // 5 gravel
  vec3f(0.1022, 0.1070, 0.1119),   // 6 asphalt_yard
  vec3f(0.3663, 0.3613, 0.3325),   // 7 concrete
  vec3f(0.3325, 0.3231, 0.2961),   // 8 paving
  vec3f(0.0999, 0.1248, 0.0685),   // 9 forest_floor
  vec3f(0.1559, 0.1620, 0.0612),   // 10 garden
  vec3f(0.2016, 0.1812, 0.1559),   // 11 railway_ballast
  vec3f(0.1470, 0.1441, 0.0844),   // 12 water_edge
  vec3f(0.2086, 0.2016, 0.1946),   // 13 setts
  vec3f(0.3231, 0.1470, 0.1144),   // 14 rubber
  vec3f(0.1144, 0.2747, 0.1248),   // 15 turf
);
const GROUND_CLASS_ROUGH = array<f32, 16>(1.0, 0.95, 0.97, 0.98, 0.96, 0.93, 0.88, 0.9, 0.88, 0.98, 0.97, 0.95, 0.8, 0.85, 0.9, 0.85);
// Class mean colour bounds from near-ground/index.json: sRGB HSV (value min, value max, sat min, sat max).
const GROUND_CLASS_BOUNDS = array<vec4f, 16>(
  vec4f(0.00, 1.00, 0.00, 1.00),   // 0 reserved
  vec4f(0.58, 0.70, 0.16, 0.28),   // 1 lawn
  vec4f(0.56, 0.70, 0.14, 0.26),   // 2 meadow
  vec4f(0.44, 0.62, 0.15, 0.38),   // 3 worn_grass_soil
  vec4f(0.62, 0.82, 0.12, 0.30),   // 4 sand
  vec4f(0.50, 0.70, 0.03, 0.15),   // 5 gravel
  vec4f(0.32, 0.45, 0.00, 0.08),   // 6 asphalt_yard
  vec4f(0.56, 0.76, 0.00, 0.10),   // 7 concrete
  vec4f(0.56, 0.74, 0.00, 0.10),   // 8 paving
  vec4f(0.45, 0.58, 0.15, 0.30),   // 9 forest_floor
  vec4f(0.44, 0.62, 0.18, 0.40),   // 10 garden
  vec4f(0.40, 0.58, 0.03, 0.15),   // 11 railway_ballast
  vec4f(0.36, 0.54, 0.10, 0.30),   // 12 water_edge
  vec4f(0.40, 0.58, 0.00, 0.10),   // 13 setts
  vec4f(0.42, 0.64, 0.25, 0.50),   // 14 rubber
  vec4f(0.45, 0.66, 0.28, 0.50),   // 15 turf
);
// Class -> material slots: bits 0-7 slot A, 8-15 slot B, 16-23 amount of B (0..255, broken up by noise).
// Slots (contract.js MATERIAL_SLOTS): 9 concrete, 32 asphalt, 33 granite setts, 34 concrete pavers, 36 grass,
// 37 gravel, 38 mud, 39 forest floor, 40 embankment granite, 41 rail ballast.
const GROUND_CLASS_SLOTS = array<u32, 16>(
  38u,                              // 0 reserved: never seen, holds the nearest class anyway
  36u,                              // 1 lawn
  36u,                              // 2 meadow
  36u | (38u << 8u) | (128u << 16u),// 3 worn grass and soil
  37u,                              // 4 sand
  37u,                              // 5 gravel
  32u,                              // 6 asphalt yard
  9u,                               // 7 concrete
  34u,                              // 8 paving
  39u,                              // 9 forest floor
  36u | (38u << 8u) | (90u << 16u), // 10 garden
  41u,                              // 11 railway ballast
  40u | (38u << 8u) | (77u << 16u), // 12 water edge
  33u,                              // 13 setts
  9u,                               // 14 rubber: smooth poured surface, the tint carries the colour
  36u,                              // 15 turf
);

// ---------------------------------------------------------------------------
// Inputs

/** Build the input. Calls dpdx: keep it in uniform control flow. relPos is the camera-relative position. */
fn groundInput(relPos: vec3f, normal: vec3f, albedo: vec3f, roughness: f32, keep: f32) -> GroundInput {
  var gi : GroundInput;
  gi.worldXZ = (frame.cameraWorldHi.xz + frame.cameraWorldLo.xz) + relPos.xz;
  gi.dx = dpdx(relPos.xz);
  gi.dy = dpdy(relPos.xz);
  gi.viewDist = length(relPos);
  gi.normal = normal;
  gi.albedo = albedo;
  gi.roughness = roughness;
  gi.keep = keep;
  return gi;
}

// ---------------------------------------------------------------------------
// Page directory

fn groundDirTexel(x: i32, y: i32) -> vec4<u32> {
  return textureLoad(nearGroundPages, vec2i(x, y), 0, 0);
}

fn groundDirF32(x: i32) -> f32 {
  let t = groundDirTexel(x, 0);
  return bitcast<f32>(t.x | (t.y << 8u) | (t.z << 16u) | (t.w << 24u));
}

fn groundDir() -> GroundDir {
  var d : GroundDir;
  let t0 = vec4i(groundDirTexel(0, 0));
  let t1 = groundDirTexel(1, 0);
  d.ngMin = t0.xy - vec2i(128);
  d.ngDim = t0.zw;
  d.orthoDim = vec2i(t1.xy);
  d.flags = t1.z;
  d.cellM = f32(t1.w);
  d.tileM = groundDirF32(2);
  d.origin = vec2f(groundDirF32(3), groundDirF32(4));
  d.sheet = vec2f(groundDirF32(5), groundDirF32(6));
  d.overview = vec4f(groundDirF32(7), groundDirF32(8), groundDirF32(9), groundDirF32(10));
  return d;
}

/** Ortho sheet (layer, fade 0..1); (0, 0) outside the grid or not resident. */
fn groundSheetEntry(d: GroundDir, c: i32, r: i32) -> vec2f {
  if (c < 0 || r < 0 || c >= d.orthoDim.x || r >= d.orthoDim.y) { return vec2f(0.0); }
  let e = groundDirTexel(c, 1 + r);
  if (e.x == 0u) { return vec2f(0.0); }
  return vec2f(f32(e.x), f32(e.y) / 255.0);
}

/** Near-ground tile (layer, fade 0..1); (0, 0) outside the grid or not resident. */
fn groundNearEntry(d: GroundDir, c: i32, r: i32) -> vec2f {
  let i = vec2i(c, r) - d.ngMin;
  if (any(i < vec2i(0)) || any(i >= d.ngDim)) { return vec2f(0.0); }
  let e = groundDirTexel(i.x, 1 + d.orthoDim.y + i.y);
  if (e.x == 0u) { return vec2f(0.0); }
  return vec2f(f32(e.x), f32(e.y) / 255.0);
}

// ---------------------------------------------------------------------------
// Noise (world space, for anti-tiling and class edges)

fn groundHash(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let r = q + dot(q, q.yx + 33.33);
  return fract((r.x + r.y) * r.x);
}

fn groundNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = groundHash(i);
  let b = groundHash(i + vec2f(1.0, 0.0));
  let c = groundHash(i + vec2f(0.0, 1.0));
  let e = groundHash(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, e, u.x), u.y);
}

// ---------------------------------------------------------------------------
// Orthophoto

/** Per axis: [neighbour step -1/0/1, weight of the own sheet]. Mirrors orthoTaps in engine/ground.js. */
fn groundAxis(t: f32, m: f32, size: f32) -> vec2f {
  if (t < m) { return vec2f(-1.0, 0.5 + 0.5 * t / m); }
  if (t > size - m) { return vec2f(1.0, 0.5 + 0.5 * (size - t) / m); }
  return vec2f(0.0, 1.0);
}

/**
 * Colour of one sheet tap at grid position g (sheet units). Not resident: the overview. A sheet whose neighbour
 * is absent fades to the overview over GROUND_EDGE_FADE_TEXELS; at a shared edge both sides compute the same
 * weight (fade A x fade B), so the blend is continuous. uv stays m texels inside the sheet: no foreign texels.
 */
fn groundSheetTap(d: GroundDir, c: i32, r: i32, g: vec2f, m: f32, size: f32, gx: vec2f, gy: vec2f, ov: vec3f, foot: f32) -> vec3f {
  let e = groundSheetEntry(d, c, r);
  if (e.y <= 0.0) { return ov; }
  let local = (g - vec2f(f32(c), f32(r))) * size;
  let nx = select(c - 1, c + 1, local.x > 0.5 * size);
  let nz = select(r - 1, r + 1, local.y > 0.5 * size);
  let edge = max(min(local, vec2f(size) - local), vec2f(0.0));
  let rx = mix(saturate(edge.x / GROUND_EDGE_FADE_TEXELS), 1.0, groundSheetEntry(d, nx, r).y);
  let rz = mix(saturate(edge.y / GROUND_EDGE_FADE_TEXELS), 1.0, groundSheetEntry(d, c, nz).y);
  let uv = clamp(local, vec2f(m), vec2f(size - m)) / size;
  let col = textureSampleGrad(orthoPages, repeatSampler, uv, i32(e.x), gx, gy).rgb;
  return mix(ov, col, e.y * rx * rz * foot);
}

/** Orthophoto colour (linear) in rgb and coverage in a. */
fn groundOrtho(d: GroundDir, gi: GroundInput) -> vec4f {
  let size = f32(textureDimensions(orthoPages).x);
  // Overview, layer 0.
  let ovSize = d.overview.zw - d.overview.xy;
  let ouv = (gi.worldXZ - d.overview.xy) / ovSize;
  let ogx = gi.dx / ovSize;
  let ogy = gi.dy / ovSize;
  let om = clamp(max(length(ogx), length(ogy)) * size, 0.5, 0.25 * size) / size;
  let edgeUv = min(ouv, 1.0 - ouv);
  let coverage = saturate(min(edgeUv.x, edgeUv.y) * 200.0);   // 0.5 % soft rim
  if (coverage <= 0.0) { return vec4f(0.0); }
  let ov = textureSampleGrad(orthoPages, repeatSampler, clamp(ouv, vec2f(om), vec2f(1.0 - om)), 0, ogx, ogy).rgb;
  if (d.orthoDim.x == 0) { return vec4f(ov, coverage); }

  // Sheets, bilinear across the shared edge within m texels.
  let g = (gi.worldXZ - d.origin) / d.sheet;
  let gx = gi.dx / d.sheet;
  let gy = gi.dy / d.sheet;
  let footTexels = max(length(gx), length(gy)) * size;
  let foot = 1.0 - smoothstep(GROUND_SHEET_FOOT_FULL, GROUND_SHEET_FOOT_NONE, footTexels);
  if (foot <= 0.0) { return vec4f(ov, coverage); }
  let m = clamp(footTexels, 0.5, GROUND_SHEET_FOOT_NONE);
  let cell = vec2i(floor(g));
  let t = (g - floor(g)) * size;
  let ax = groundAxis(t.x, m, size);
  let az = groundAxis(t.y, m, size);
  let n = vec2i(i32(ax.x), i32(az.x));
  var col = groundSheetTap(d, cell.x, cell.y, g, m, size, gx, gy, ov, foot) * (ax.y * az.y);
  if (n.x != 0) { col += groundSheetTap(d, cell.x + n.x, cell.y, g, m, size, gx, gy, ov, foot) * ((1.0 - ax.y) * az.y); }
  if (n.y != 0) { col += groundSheetTap(d, cell.x, cell.y + n.y, g, m, size, gx, gy, ov, foot) * (ax.y * (1.0 - az.y)); }
  if (n.x != 0 && n.y != 0) {
    col += groundSheetTap(d, cell.x + n.x, cell.y + n.y, g, m, size, gx, gy, ov, foot) * ((1.0 - ax.y) * (1.0 - az.y));
  }
  return vec4f(col, coverage);
}

// ---------------------------------------------------------------------------
// PBR surface slots

struct GroundTexel {
  detail : vec3f,  // albedo / the texture's mean: 1 = the mean colour
  nra    : vec4f,  // tangent normal xy (0..1), roughness, AO
}

fn groundSlotSample(slot: u32, uv: vec2f, gx: vec2f, gy: vec2f) -> GroundTexel {
  let m = materials[slot];
  var t : GroundTexel;
  t.detail = vec3f(1.0);
  t.nra = vec4f(0.5, 0.5, 0.85, 1.0);
  if ((m.layer & LAYER_UNTEXTURED) != 0u) { return t; }
  let layer = i32(m.layer & LAYER_INDEX_MASK);
  var albedo : vec3f;
  var mean : vec3f;
  if ((m.layer & LAYER_TIER_1K) != 0u) {
    albedo = textureSampleGrad(surf1kAlbedo, repeatSampler, uv, layer, gx, gy).rgb;
    mean = textureSampleLevel(surf1kAlbedo, repeatSampler, vec2f(0.5), layer, f32(textureNumLevels(surf1kAlbedo) - 1u)).rgb;
    t.nra = textureSampleGrad(surf1kNra, repeatSampler, uv, layer, gx, gy);
  } else {
    albedo = textureSampleGrad(surf2kAlbedo, repeatSampler, uv, layer, gx, gy).rgb;
    mean = textureSampleLevel(surf2kAlbedo, repeatSampler, vec2f(0.5), layer, f32(textureNumLevels(surf2kAlbedo) - 1u)).rgb;
    t.nra = textureSampleGrad(surf2kNra, repeatSampler, uv, layer, gx, gy);
  }
  t.detail = albedo / max(mean, vec3f(0.02));
  t.nra.z = saturate(t.nra.z + m.roughness);
  return t;
}

/** Rotate a tangent normal (0..1 encoded xy) by the angle whose cos, sin are cs. */
fn groundRotateNormal(nra: vec4f, cs: vec2f) -> vec4f {
  let n = nra.xy * 2.0 - 1.0;
  let r = vec2f(cs.x * n.x + cs.y * n.y, -cs.y * n.x + cs.x * n.y);
  return vec4f(r * 0.5 + 0.5, nra.zw);
}

/** One slot with two rotated, scaled lookups blended by world noise, so the repeat never shows. */
fn groundSlotAntiTile(slot: u32, gi: GroundInput) -> GroundTexel {
  let tile = max(materials[slot].tileMetres, 0.25);
  let uv1 = gi.worldXZ / tile;
  let a = groundSlotSample(slot, uv1, gi.dx / tile, gi.dy / tile);
  let b = smoothstep(0.3, 0.7, groundNoise(gi.worldXZ / (tile * 3.1) + vec2f(17.0, 5.0)));
  if (b <= 0.0) { return a; }
  let cs = vec2f(0.8253, 0.5646);                     // 34.4 degrees
  let rot = mat2x2f(cs.x, -cs.y, cs.y, cs.x);          // world -> uv2 frame
  let s = 1.0 / (tile * 0.83);
  let uv2 = rot * gi.worldXZ * s + vec2f(0.37, 0.61);
  var c = groundSlotSample(slot, uv2, rot * gi.dx * s, rot * gi.dy * s);
  c.nra = groundRotateNormal(c.nra, cs);
  var o : GroundTexel;
  o.detail = mix(a.detail, c.detail, b);
  o.nra = mix(a.nra, c.nra, b);
  return o;
}

/** A class's PBR detail: slot A, plus slot B where the class mixes two (worn grass, garden, water edge). */
fn groundClassTexel(cls: u32, gi: GroundInput) -> GroundTexel {
  let s = GROUND_CLASS_SLOTS[cls & 15u];
  var t = groundSlotAntiTile(s & 0xffu, gi);
  let amount = f32((s >> 16u) & 0xffu) / 255.0;
  if (amount > 0.0) {
    let n = groundNoise(gi.worldXZ * 0.45 + vec2f(3.1, 7.7)) * 0.65 + groundNoise(gi.worldXZ * 1.7) * 0.35;
    let w = smoothstep(1.0 - amount - 0.12, 1.0 - amount + 0.12, n);
    if (w > 0.0) {
      let u = groundSlotAntiTile((s >> 8u) & 0xffu, gi);
      t.detail = mix(t.detail, u.detail, w);
      t.nra = mix(t.nra, u.nra, w);
    }
  }
  return t;
}

// ---------------------------------------------------------------------------
// Near-ground

struct GroundNear {
  color  : vec3f,   // reference x tint, bilinear: the orthophoto's 8 m colour per class
  rough  : f32,
  clsA   : u32,
  clsB   : u32,
  blend  : f32,     // 0 = class A, 1 = class B
}

/** Clamp orthophoto tint ratio: keep luminance, tame hue and strip blue shadow cast (matches Tyaicoon near-ground). */
fn groundClampTint(rawRatio: vec3f) -> vec3f {
  let lum = dot(rawRatio, vec3f(0.2126, 0.7152, 0.0722));
  var r = mix(vec3f(lum), rawRatio, GROUND_TINT_CHROMA);
  r = clamp(r, vec3f(lum * 0.85), vec3f(lum * 1.15));
  r.z = min(r.z, lum * 1.04);
  return r;
}

/** Class mean colour (linear) held within the class's sRGB HSV value/saturation bounds from near-ground/index.json. */
fn groundNearTone(cls: u32, ratio: vec3f) -> vec3f {
  let refCol = GROUND_CLASS_REF[cls];
  var m = pow(max(refCol * ratio, vec3f(1e-5)), vec3f(1.0 / 2.2));
  let b = GROUND_CLASS_BOUNDS[cls];
  let v = max(max(m.x, m.y), m.z);
  let lo = min(min(m.x, m.y), m.z);
  let sat = select(0.0, (v - lo) / v, v > 0.0);
  let v2 = clamp(v, b.x, b.y);
  let s2 = clamp(sat, b.z, b.w);
  let h = select(vec3f(1.0), (m / v - (1.0 - sat)) / sat, sat > 1e-4);
  m = v2 * (1.0 - s2 * (1.0 - h));
  return pow(max(m, vec3f(0.0)), vec3f(2.2));
}

fn groundNearSample(d: GroundDir, layer: i32, c: i32, r: i32, gi: GroundInput) -> GroundNear {
  let dim = vec2i(textureDimensions(nearGroundPages));
  let ox = f32(c) * d.tileM - d.cellM;
  let oz = f32(r) * d.tileM - d.cellM;
  let warp = (vec2f(groundNoise(gi.worldXZ / 11.0), groundNoise(gi.worldXZ / 11.0 + vec2f(19.3, 7.1))) - 0.5) * 0.9;
  let pRaw = (gi.worldXZ - vec2f(ox, oz)) / d.cellM + warp - 0.5;
  let p = clamp(pRaw, vec2f(0.0), vec2f(dim - vec2i(2)) + vec2f(0.9999));
  let i0 = vec2i(floor(p));
  let f = p - floor(p);
  var w = array<f32, 4>((1.0 - f.x) * (1.0 - f.y), f.x * (1.0 - f.y), (1.0 - f.x) * f.y, f.x * f.y);
  var o = array<vec2i, 4>(vec2i(0, 0), vec2i(1, 0), vec2i(0, 1), vec2i(1, 1));
  var cls : array<u32, 4>;
  var tintSum = vec3f(0.0);
  var out : GroundNear;
  out.color = vec3f(0.0);
  out.rough = 0.0;
  for (var k = 0; k < 4; k++) {
    let t = textureLoad(nearGroundPages, i0 + o[k], layer, 0);
    cls[k] = t.x & 15u;
    tintSum += w[k] * vec3f(t.yzw);
    out.rough += w[k] * GROUND_CLASS_ROUGH[cls[k]];
  }
  let ratio = groundClampTint(exp2((tintSum - 128.0) / 128.0));
  for (var k = 0; k < 4; k++) {
    out.color += w[k] * groundNearTone(cls[k], ratio);
  }
  // Bilinear weight of each tap's class, then the two strongest classes.
  var sum : array<f32, 4>;
  for (var k = 0; k < 4; k++) {
    sum[k] = 0.0;
    for (var j = 0; j < 4; j++) { sum[k] += select(0.0, w[j], cls[j] == cls[k]); }
  }
  var a = 0;
  for (var k = 1; k < 4; k++) { if (sum[k] > sum[a]) { a = k; } }
  var b = -1;
  for (var k = 0; k < 4; k++) {
    if (cls[k] != cls[a] && (b < 0 || sum[k] > sum[b])) { b = k; }
  }
  out.clsA = cls[a];
  out.clsB = cls[a];
  out.blend = 0.0;
  if (b < 0) { return out; }
  // Ordered by id so the blend never flips where two classes weigh the same.
  let lo = select(b, a, cls[a] < cls[b]);
  let hi = select(a, b, cls[a] < cls[b]);
  out.clsA = cls[lo];
  out.clsB = cls[hi];
  let tb = sum[hi] / max(sum[lo] + sum[hi], 1e-4);
  // Natural edges: world noise sharpens and breaks the 2 m grid.
  let n = groundNoise(gi.worldXZ * 0.9 + vec2f(11.0, 2.0)) * 0.7 + groundNoise(gi.worldXZ * 3.3) * 0.3;
  out.blend = smoothstep(0.3, 0.7, tb + (n - 0.5) * 0.45);
  return out;
}

struct GroundNearPbr {
  color  : vec3f,
  rough  : f32,
  normal : vec3f,
  ao     : f32,
  fade   : f32,
}

fn groundNearTilePbr(d: GroundDir, c: i32, r: i32, gi: GroundInput) -> GroundNearPbr {
  var pbr : GroundNearPbr;
  let e = groundNearEntry(d, c, r);
  pbr.fade = e.y;
  pbr.color = gi.albedo;
  pbr.rough = gi.roughness;
  pbr.normal = gi.normal;
  pbr.ao = 1.0;
  if (e.y <= 0.0) { return pbr; }
  let ng = groundNearSample(d, i32(e.x), c, r, gi);
  var nc = ng.color;
  var nr = ng.rough;
  var nn = gi.normal;
  var na = 1.0;
  if ((frame.flags & FRAME_FLAG_PROCEDURAL_ONLY) == 0u) {
    var t = groundClassTexel(ng.clsA, gi);
    if (ng.blend > 0.0) {
      let u = groundClassTexel(ng.clsB, gi);
      t.detail = mix(t.detail, u.detail, ng.blend);
      t.nra = mix(t.nra, u.nra, ng.blend);
    }
    // Macro variation over tens of metres keeps large lawns and yards from reading flat.
    let macroVar = 0.92 + 0.16 * groundNoise(gi.worldXZ / 23.0 + vec2f(41.0, 9.0));
    nc = ng.color * clamp(t.detail, vec3f(0.0), vec3f(3.0)) * macroVar;
    nr = mix(ng.rough, t.nra.z, 0.6);
    nn = groundTangentToWorld(t.nra, gi.normal);
    na = t.nra.w;
  } else {
    nc = ng.color * (0.9 + 0.2 * groundNoise(gi.worldXZ * 0.5));
  }
  pbr.color = min(nc, vec3f(0.9));
  pbr.rough = nr;
  pbr.normal = nn;
  pbr.ao = na;
  return pbr;
}

fn groundTangentToWorld(nra: vec4f, normal: vec3f) -> vec3f {
  let t = normalize(vec3f(1.0, 0.0, 0.0) - normal * normal.x);
  let b = cross(normal, t);                     // -z on flat ground: image up is north
  let n = nra.xy * 2.0 - 1.0;
  let z = sqrt(saturate(1.0 - dot(n, n)));
  return normalize(t * n.x + b * n.y + normal * z);
}

// ---------------------------------------------------------------------------

/** Ground surface at gi. Safe in non-uniform control flow (explicit gradients, loads only). */
fn sampleGround(gi: GroundInput) -> GroundSurface {
  var s : GroundSurface;
  s.albedo = gi.albedo;
  s.roughness = gi.roughness;
  s.normal = gi.normal;
  s.ao = 1.0;
  s.coverage = 0.0;
  s.near = 0.0;
  let d = groundDir();
  if ((d.flags & (GROUND_DIR_FLAG_ORTHO | GROUND_DIR_FLAG_NEAR)) == 0u) { return s; }
  // Orthophoto projected straight down smears on kerb faces and walls: fade out on steep faces.
  let flat = smoothstep(0.55, 0.8, gi.normal.y) * (1.0 - saturate(gi.keep));
  if (flat <= 0.0) { return s; }

  var color = gi.albedo;
  var cover = 0.0;
  if ((d.flags & GROUND_DIR_FLAG_ORTHO) != 0u) {
    let o = groundOrtho(d, gi);
    color = o.rgb;
    cover = o.a;
  }

  var rough = gi.roughness;
  var normal = gi.normal;
  var ao = 1.0;
  var nearW = 0.0;
  if ((d.flags & GROUND_DIR_FLAG_NEAR) != 0u && d.tileM > 0.0 && d.cellM > 0.0) {
    let distW = 1.0 - smoothstep(GROUND_NEAR_FULL, GROUND_NEAR_FAR, gi.viewDist);
    if (distW > 0.0) {
      let g = gi.worldXZ / d.tileM;
      let cell = vec2i(floor(g));
      let localM = (g - floor(g)) * d.tileM;
      let ax = groundAxis(localM.x, GROUND_NEAR_EDGE_M, d.tileM);
      let az = groundAxis(localM.y, GROUND_NEAR_EDGE_M, d.tileM);
      let step = vec2i(i32(ax.x), i32(az.x));

      var nc = vec3f(0.0);
      var nr = 0.0;
      var nn = vec3f(0.0);
      var na = 0.0;
      var fadeSum = 0.0;
      var wSum = 0.0;

      let p0 = groundNearTilePbr(d, cell.x, cell.y, gi);
      let w0 = ax.y * az.y;
      if (p0.fade > 0.0) {
        let tw = w0 * p0.fade;
        nc += p0.color * tw; nr += p0.rough * tw; nn += p0.normal * tw; na += p0.ao * tw;
        wSum += tw; fadeSum += tw;
      }
      if (step.x != 0) {
        let px = groundNearTilePbr(d, cell.x + step.x, cell.y, gi);
        let wx = (1.0 - ax.y) * az.y;
        if (px.fade > 0.0) {
          let tw = wx * px.fade;
          nc += px.color * tw; nr += px.rough * tw; nn += px.normal * tw; na += px.ao * tw;
          wSum += tw; fadeSum += tw;
        }
      }
      if (step.y != 0) {
        let pz = groundNearTilePbr(d, cell.x, cell.y + step.y, gi);
        let wz = ax.y * (1.0 - az.y);
        if (pz.fade > 0.0) {
          let tw = wz * pz.fade;
          nc += pz.color * tw; nr += pz.rough * tw; nn += pz.normal * tw; na += pz.ao * tw;
          wSum += tw; fadeSum += tw;
        }
      }
      if (step.x != 0 && step.y != 0) {
        let pxz = groundNearTilePbr(d, cell.x + step.x, cell.y + step.y, gi);
        let wxz = (1.0 - ax.y) * (1.0 - az.y);
        if (pxz.fade > 0.0) {
          let tw = wxz * pxz.fade;
          nc += pxz.color * tw; nr += pxz.rough * tw; nn += pxz.normal * tw; na += pxz.ao * tw;
          wSum += tw; fadeSum += tw;
        }
      }

      if (wSum > 0.0) {
        nearW = saturate(fadeSum) * distW;
        let invW = 1.0 / wSum;
        color = mix(color, nc * invW, nearW);
        rough = mix(rough, nr * invW, nearW);
        normal = normalize(mix(normal, normalize(nn), nearW));
        ao = mix(1.0, na * invW, nearW);
        cover = max(cover, nearW);
      }
    }
  }

  let w = cover * flat;
  s.albedo = mix(gi.albedo, color, w);
  s.roughness = mix(gi.roughness, rough, w);
  s.normal = normalize(mix(gi.normal, normal, w));
  s.ao = mix(1.0, ao, w);
  s.coverage = w;
  s.near = nearW * flat;
  return s;
}
