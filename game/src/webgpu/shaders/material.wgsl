// Vilnius PBR materials (ARCH1 3.3, 3.9, bead P3-04). Composed after common.wgsl and lighting.wgsl.
//
// API for lit passes (opaque.wgsl, ground.wgsl):
//   surfaceAt(i: SurfaceInput) -> Surface      evaluate the material of one fragment
//   shadeSurface(s, posCam, frag) -> vec3f      in lighting.wgsl: light it (sun, sky, lamps, AO, aerial)
// surfaceAt uses dpdx / dpdy, so call it from uniform control flow in a fragment shader (no discard before it).
//
// Slot data comes from `materials` (engine/material-table.js): texture tier and layer, physical tile size, the
// contract's procedural kind, weathering bits and emissive class, and a 24-bit payload in `pad` (metallic, F0,
// snow affinity, weathering strength, family, window class). Without the texture pack (FRAME_FLAG_PROCEDURAL_ONLY
// or an untextured slot) each family draws a procedural surface of the same scale and colour, so nothing pops
// from flat to textured.
//
// Coordinates: world metres, Y up, +Z south (a north-facing slope has n.z < 0). Textures are projected in
// world space at physical scale: paving and ground on XZ, walls and roofs in a frame that follows the wall
// (u along the wall, v up) or the roof slope (v up the slope). Two offset taps blended on a noise field
// (Quilez's "texture repetition" variant) plus large-scale tone noise hide the repeat.
// shortcut: world position is f32 (about 1 mm at 10 km from the origin), fine for street views; wrap the camera
// term per slot on the CPU if close-up (< 1 m) texture swim ever shows.

const MATF_GENERIC    : u32 = 0u;
const MATF_PLASTER    : u32 = 1u;
const MATF_BRICK      : u32 = 2u;
const MATF_CONCRETE   : u32 = 3u;
const MATF_RENDER     : u32 = 4u;
const MATF_ROOF_TILE  : u32 = 5u;
const MATF_METAL      : u32 = 6u;
const MATF_GLASS      : u32 = 7u;
const MATF_SETTS      : u32 = 8u;
const MATF_PAVING     : u32 = 9u;
const MATF_ASPHALT    : u32 = 10u;
const MATF_VEGETATION : u32 = 11u;
const MATF_LOOSE      : u32 = 12u;
const MATF_TIMBER     : u32 = 13u;
const MATF_BARK       : u32 = 14u;
const MATF_STONE      : u32 = 15u;

const WIN_NONE        : u32 = 0u;
const WIN_RESIDENTIAL : u32 = 1u;
const WIN_OFFICE      : u32 = 2u;
const WIN_HERITAGE    : u32 = 3u;
const WIN_PANEL       : u32 = 4u;
const WIN_INDUSTRIAL  : u32 = 5u;

// heightAG at or above this means "ground height unknown".
const MAT_HEIGHT_UNKNOWN : f32 = 1.0e4;

struct Surface {
  albedo        : vec3f,  // linear base colour
  roughness     : f32,    // perceptual
  f0            : vec3f,  // specular reflectance at normal incidence
  metallic      : f32,
  normal        : vec3f,  // shading normal, world, unit
  ao            : f32,    // material cavity x baked vertex AO (lighting.wgsl adds the screen-space AO)
  emissive      : vec3f,  // radiance added after lighting (windows, lamp heads)
  coat          : f32,    // clear coat weight (0 = none)
  geomNormal    : vec3f,  // interpolated geometric normal (shadow bias, horizon occlusion)
  coatRoughness : f32,
}

struct SurfaceInput {
  posCam     : vec3f,  // camera-relative position (m)
  normal     : vec3f,  // interpolated world normal (any length)
  tint       : vec3f,  // linear vertex x instance colour (white when none)
  bakedAo    : f32,    // vertex AO, 1 = open
  slot       : u32,    // material slot 0..63
  flags      : u32,    // VT_FLAG_* bits (windows need VT_FLAG_WINDOW_MASK)
  featureKey : u32,    // building or feature id: seeds windows and per-building variation
  heightAG   : f32,    // metres above the local ground, or >= MAT_HEIGHT_UNKNOWN
  activity   : vec4f,  // activityMap texel: x lit share upper floors, y ground floor, z facade wash; x < 0 = built-in curves
}

// Decoded MaterialSlot.pad payload (engine/material-table.js packPayload).
struct MatPayload {
  metallic : f32,
  f0       : f32,
  snow     : f32,
  weather  : f32,
  family   : u32,
  window   : u32,
}

struct MatTex {
  albedo : vec3f,
  nrm    : vec2f,  // tangent-space normal xy (u along the wall or east, v up or north)
  rough  : f32,
  ao     : f32,
}

fn matPayload(pad: f32) -> MatPayload {
  let p = u32(max(pad, 0.0));
  let n = vec4f(vec4u(p, p >> 4u, p >> 8u, p >> 12u) & vec4u(0xfu));
  return MatPayload(n.x / 15.0, select(0.04, n.y * 0.01, n.y > 0.0), n.z / 15.0, n.w / 15.0,
    (p >> 16u) & 0xfu, (p >> 20u) & 0xfu);
}

// ---------------------------------------------------------------------------
// Hashes and noise

fn matPcg(v: u32) -> u32 {
  let s = v * 747796405u + 2891336453u;
  let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

// Hash of an integer cell (floored coordinates) to [0, 1).
fn matHash2(c: vec2f) -> f32 {
  let u = bitcast<vec2u>(vec2i(c));
  return f32(matPcg(u.x ^ matPcg(u.y + 0x9e3779b9u)) >> 8u) * (1.0 / 16777216.0);
}

fn matHashU(a: u32, b: u32) -> f32 {
  return f32(matPcg(a ^ matPcg(b + 0x632be5abu)) >> 8u) * (1.0 / 16777216.0);
}

// Value noise with its analytic gradient: (value in [0, 1], d/dx, d/dy).
fn matNoiseD(p: vec2f) -> vec3f {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let du = 6.0 * f * (1.0 - f);
  let a = matHash2(i);
  let b = matHash2(i + vec2f(1.0, 0.0));
  let c = matHash2(i + vec2f(0.0, 1.0));
  let d = matHash2(i + vec2f(1.0, 1.0));
  let k = a - b - c + d;
  return vec3f(a + (b - a) * u.x + (c - a) * u.y + k * u.x * u.y,
    du.x * ((b - a) + k * u.y), du.y * ((c - a) + k * u.x));
}

fn matNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = p - i;
  let u = f * f * (3.0 - 2.0 * f);
  let a = matHash2(i);
  let b = matHash2(i + vec2f(1.0, 0.0));
  let c = matHash2(i + vec2f(0.0, 1.0));
  let d = matHash2(i + vec2f(1.0, 1.0));
  return a + (b - a) * u.x + (c - a) * u.y + (a - b - c + d) * u.x * u.y;
}

// Three-octave value noise (scalar only, cheaper than matFbmD when gradients are not needed).
fn matFbm(p: vec2f) -> f32 {
  return (matNoise(p) + matNoise(p * 2.03 + vec2f(17.1, 3.7)) * 0.5 + matNoise(p * 4.01 + vec2f(-5.3, 11.9)) * 0.25) / 1.75;
}

// Three octaves with gradient (gradient in units of p).
fn matFbmD(p: vec2f) -> vec3f {
  let a = matNoiseD(p);
  let b = matNoiseD(p * 2.03 + vec2f(17.1, 3.7));
  let c = matNoiseD(p * 4.01 + vec2f(-5.3, 11.9));
  return (a * vec3f(1.0, 1.0, 1.0) + b * vec3f(1.0, 2.03, 2.03) * 0.5 + c * vec3f(1.0, 4.01, 4.01) * 0.25) / 1.75;
}

fn matLuma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// Mean luminance of each family's procedural albedo (matProcedural), so tinted slots keep the tint's brightness.
fn matFamilyLuma(family: u32) -> f32 {
  let l = array<f32, 16>(0.5, 0.66, 0.21, 0.45, 0.54, 0.24, 0.61, 0.03, 0.28, 0.43, 0.077, 0.17, 0.28, 0.22, 0.16, 0.51);
  return l[min(family, 15u)];
}

// Running-bond block grid in metres. Returns (distance to the nearest vertical joint, to the nearest horizontal
// joint, signed direction x, signed direction y) and the cell hash in `id`.
struct MatBlock {
  edge : vec2f,  // metres to the nearest joint centre line, x and y
  dir  : vec2f,  // +1 / -1: side of that joint
  id   : f32,
  cell : vec2f,
}

fn matBlocks(q: vec2f, size: vec2f, stagger: f32) -> MatBlock {
  let row = floor(q.y / size.y);
  let x = q.x / size.x + row * stagger;
  let cell = vec2f(floor(x), row);
  let f = vec2f(x - cell.x, q.y / size.y - row);
  let e = min(f, 1.0 - f) * size;
  return MatBlock(e, select(vec2f(-1.0), vec2f(1.0), f > vec2f(0.5)), matHash2(cell), cell);
}

// Joint coverage (1 in the joint) and bevel normal of a block grid, antialiased by the pixel footprint fw (m).
fn matJoint(b: MatBlock, joint: f32, bevel: f32, fw: f32) -> vec3f {
  let h = 0.5 * joint;
  let j = 1.0 - smoothstep(vec2f(h - fw), vec2f(h + fw), b.edge);
  let slope = (1.0 - smoothstep(vec2f(h), vec2f(h + bevel), b.edge)) * (1.0 - j);
  let fade = 1.0 - smoothstep(bevel * 0.5, bevel * 3.0, fw);
  return vec3f(max(j.x, j.y) * (1.0 - smoothstep(joint, joint * 4.0, fw)) , b.dir * slope * 0.7 * fade);
}

// ---------------------------------------------------------------------------
// Procedural surfaces (no texture pack): albedo, normal, roughness and cavity per family, at the same scale and
// mean colour as the scans so the pack's arrival changes detail, not tone. fw: pixel footprint (m).

fn matProcedural(family: u32, q: vec2f, fw: f32, seed: f32) -> MatTex {
  let fine = matFbmD(q * 9.0);
  let grain = (fine.yz * 9.0) * (0.035 * (1.0 - smoothstep(0.01, 0.06, fw)));
  var t = MatTex(vec3f(0.5), grain, 0.8, 1.0);
  switch family {
    case MATF_PLASTER: {
      let lime = matFbmD(q * 0.9 + seed * 7.0);
      t.albedo = vec3f(0.70, 0.66, 0.58) * (0.88 + 0.22 * lime.x) * (0.95 + 0.1 * fine.x);
      t.rough = 0.86;
    }
    case MATF_BRICK, MATF_STONE: {
      let isBrick = family == MATF_BRICK;
      let size = select(vec2f(0.62, 0.31), vec2f(0.25, 0.075), isBrick);
      let b = matBlocks(q, size, 0.5);
      let j = matJoint(b, select(0.012, 0.011, isBrick), 0.012, fw);
      let base = select(vec3f(0.55, 0.52, 0.47), vec3f(0.42, 0.17, 0.09), isBrick);
      let face = base * (0.78 + 0.4 * b.id) * (0.9 + 0.2 * fine.x);
      t.albedo = mix(face, vec3f(0.36, 0.34, 0.30), j.x);
      t.nrm = t.nrm + j.yz;
      t.rough = mix(0.78, 0.95, j.x);
      t.ao = 1.0 - 0.5 * j.x;
    }
    case MATF_CONCRETE: {
      let pores = smoothstep(0.82, 0.9, matNoise(q * 60.0)) * (1.0 - smoothstep(0.004, 0.02, fw));
      t.albedo = vec3f(0.46, 0.45, 0.42) * (0.9 + 0.18 * matNoise(q * 1.7)) * (1.0 - 0.35 * pores);
      t.rough = 0.82;
      t.ao = 1.0 - 0.4 * pores;
    }
    case MATF_RENDER: {
      let peb = matNoiseD(q * 70.0);
      let fade = 1.0 - smoothstep(0.003, 0.02, fw);
      t.albedo = vec3f(0.56, 0.54, 0.50) * (0.85 + 0.3 * peb.x);
      t.nrm = peb.yz * (0.012 * fade);
      t.rough = 0.95;
      t.ao = 1.0 - 0.3 * (1.0 - peb.x) * fade;
    }
    case MATF_ROOF_TILE: {
      // Pantiles: barrel waves every 0.21 m across the slope, courses of 0.33 m with a lip at each overlap.
      let w = q.x / 0.21;
      let course = fract(q.y / 0.33);
      let id = matHash2(vec2f(floor(w), floor(q.y / 0.33)));
      let fade = 1.0 - smoothstep(0.01, 0.06, fw);
      let barrel = cos(6.2831853 * w);
      t.albedo = vec3f(0.50, 0.19, 0.09) * (0.8 + 0.35 * id) * (0.9 + 0.2 * fine.x);
      t.nrm = vec2f(-sin(6.2831853 * w) * 0.68, 0.14 - (1.0 - smoothstep(0.0, 0.08, course)) * 0.82) * fade;
      t.rough = 0.68;
      t.ao = mix(1.0, 0.50 + 0.50 * smoothstep(-1.0, 0.4, barrel) * smoothstep(0.0, 0.25, course), fade);
    }
    case MATF_METAL: {
      t.albedo = vec3f(0.6, 0.61, 0.63) * (0.95 + 0.1 * matNoise(vec2f(q.x * 40.0, q.y * 0.5)));
      t.nrm = vec2f(0.0);
      t.rough = 0.38;
    }
    case MATF_GLASS: {
      t.albedo = vec3f(0.03);
      t.nrm = vec2f(0.0);
      t.rough = 0.05;
    }
    case MATF_SETTS: {
      // Granite setts, 0.1 x 0.1 m in offset rows, domed faces and deep sand joints.
      let b = matBlocks(q, vec2f(0.1, 0.1), 0.5);
      let j = matJoint(b, 0.014, 0.032, fw);
      t.albedo = mix(vec3f(0.30, 0.28, 0.26) * (0.68 + 0.64 * b.id), vec3f(0.15, 0.13, 0.11), j.x);
      t.nrm = t.nrm + j.yz * 1.25;
      t.rough = mix(0.54, 0.95, j.x);
      t.ao = 1.0 - 0.65 * j.x;
    }
    case MATF_PAVING: {
      let b = matBlocks(q, vec2f(0.4, 0.4), 0.0);
      let j = matJoint(b, 0.008, 0.006, fw);
      t.albedo = mix(vec3f(0.44, 0.43, 0.41) * (0.85 + 0.3 * b.id), vec3f(0.22, 0.21, 0.2), j.x);
      t.nrm = t.nrm + j.yz;
      t.rough = 0.8;
      t.ao = 1.0 - 0.4 * j.x;
    }
    case MATF_ASPHALT: {
      let agg = matNoise(q * 120.0);
      let fade = 1.0 - smoothstep(0.002, 0.012, fw);
      t.albedo = vec3f(0.075, 0.075, 0.08) * (0.85 + 0.3 * matNoise(q * 0.6)) * (1.0 + 0.7 * smoothstep(0.75, 0.95, agg) * fade);
      t.rough = 0.88 - 0.12 * matNoise(q * 0.25);
    }
    case MATF_VEGETATION: {
      let g = matFbmD(q * 3.0);
      t.albedo = mix(vec3f(0.08, 0.15, 0.03), vec3f(0.2, 0.24, 0.07), g.x) * (0.9 + 0.2 * fine.x);
      t.nrm = t.nrm * 2.0;
      t.rough = 0.95;
    }
    case MATF_LOOSE: {
      let peb = matNoiseD(q * 45.0);
      let fade = 1.0 - smoothstep(0.004, 0.03, fw);
      t.albedo = vec3f(0.31, 0.28, 0.23) * (0.7 + 0.5 * peb.x) * (0.85 + 0.3 * matNoise(q * 0.8));
      t.nrm = peb.yz * (0.02 * fade);
      t.rough = 0.93;
      t.ao = 1.0 - 0.35 * (1.0 - peb.x) * fade;
    }
    case MATF_TIMBER: {
      let b = matBlocks(vec2f(q.x * 0.25, q.y), vec2f(1.0, 0.15), 0.37);
      let j = matJoint(b, 0.008, 0.005, fw);
      let streak = matNoise(vec2f(q.x * 3.0, q.y * 60.0));
      t.albedo = mix(vec3f(0.33, 0.21, 0.12) * (0.8 + 0.3 * b.id) * (0.85 + 0.25 * streak), vec3f(0.1, 0.07, 0.05), j.x);
      t.nrm = vec2f(0.0, j.z);
      t.rough = 0.78;
      t.ao = 1.0 - 0.5 * j.x;
    }
    case MATF_BARK: {
      let furrow = matNoiseD(vec2f(q.x * 14.0, q.y * 2.0));
      t.albedo = vec3f(0.21, 0.16, 0.11) * (0.6 + 0.6 * furrow.x);
      t.nrm = vec2f(furrow.y * 0.08, 0.0);
      t.rough = 0.92;
      t.ao = 0.55 + 0.45 * furrow.x;
    }
    default: {}
  }
  return t;
}

// ---------------------------------------------------------------------------
// Texture arrays: two offset taps per array, blended on a noise field, gradients from the projected uv.

fn matSample(tier1k: bool, layer: u32, uv: vec2f, dx: vec2f, dy: vec2f) -> MatTex {
  let k = matNoise(uv * 0.37) * 8.0;
  let ia = floor(k);
  let f = k - ia;
  let oa = sin(vec2f(3.0, 7.0) * ia);
  let ob = sin(vec2f(3.0, 7.0) * (ia + 1.0));
  var a0 : vec4f; var a1 : vec4f; var n0 : vec4f; var n1 : vec4f;
  if (tier1k) {
    a0 = textureSampleGrad(surf1kAlbedo, repeatSampler, uv + oa, layer, dx, dy);
    a1 = textureSampleGrad(surf1kAlbedo, repeatSampler, uv + ob, layer, dx, dy);
    n0 = textureSampleGrad(surf1kNra, repeatSampler, uv + oa, layer, dx, dy);
    n1 = textureSampleGrad(surf1kNra, repeatSampler, uv + ob, layer, dx, dy);
  } else {
    a0 = textureSampleGrad(surf2kAlbedo, repeatSampler, uv + oa, layer, dx, dy);
    a1 = textureSampleGrad(surf2kAlbedo, repeatSampler, uv + ob, layer, dx, dy);
    n0 = textureSampleGrad(surf2kNra, repeatSampler, uv + oa, layer, dx, dy);
    n1 = textureSampleGrad(surf2kNra, repeatSampler, uv + ob, layer, dx, dy);
  }
  let w = smoothstep(0.3, 0.7, f - 0.1 * dot(a0.rgb - a1.rgb, vec3f(1.0)));
  let a = mix(a0, a1, w);
  let n = mix(n0, n1, w);
  return MatTex(a.rgb, n.xy * 2.0 - 1.0, n.z, n.w);
}

// Mean albedo of a layer (its last mip), for tinted slots: tint x (texel luminance / mean luminance).
fn matMeanLuma(tier1k: bool, layer: u32) -> f32 {
  var m : vec4f;
  if (tier1k) { m = textureSampleLevel(surf1kAlbedo, clampSampler, vec2f(0.5), layer, 16.0); }
  else { m = textureSampleLevel(surf2kAlbedo, clampSampler, vec2f(0.5), layer, 16.0); }
  return max(matLuma(m.rgb), 0.02);
}

// ---------------------------------------------------------------------------
// Night, occupancy and window light

// 0 by day, 1 at night: windows switch on through dusk as the sun sinks (lamps follow lights.js on illuminance).
fn matNight() -> f32 {
  let bySun = smoothstep(0.12, -0.06, frame.sunDir.y);
  let byLux = 1.0 - smoothstep(0.5, 1.8, frame.sunDir.w);
  let derived = max(bySun, select(byLux, bySun, frame.sunDir.y < -0.2));
  return clamp(max(frame.city.y, derived), 0.0, 1.0);
}

fn matBand(h: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
  return smoothstep(a, b, h) * (1.0 - smoothstep(c, d, h));
}

// Authentic Vilnius Old Town Baroque pastel plaster palette (linear Rec.709): warm ochre, ivory cream, pale
// terracotta, sandstone buff, soft apricot, muted sage, lime parchment and warm peach-ochre.
fn matBaroqueTint(seed: f32) -> vec3f {
  let pal = array<vec3f, 8>(
    vec3f(0.73, 0.53, 0.27),  // warm Vilnius ochre
    vec3f(0.79, 0.71, 0.56),  // Baroque ivory cream
    vec3f(0.68, 0.38, 0.25),  // pale terracotta
    vec3f(0.69, 0.56, 0.39),  // warm sandstone buff
    vec3f(0.73, 0.46, 0.24),  // soft Baroque apricot
    vec3f(0.52, 0.57, 0.43),  // muted historic sage
    vec3f(0.76, 0.68, 0.54),  // warm lime parchment
    vec3f(0.70, 0.44, 0.30)); // warm Senamiestis peach-terracotta
  let idx = min(u32(floor(fract(seed) * 8.0)), 7u);
  return pal[idx];
}

// Subtle warm mineral stone/render variation for outer-district weathered plaster and massing (no pink panel blocks).
fn matMineralTint(seed: f32) -> vec3f {
  let pal = array<vec3f, 4>(
    vec3f(0.66, 0.62, 0.54),  // warm limestone
    vec3f(0.60, 0.58, 0.52),  // weathered sand render
    vec3f(0.70, 0.66, 0.58),  // pale cream plaster
    vec3f(0.56, 0.54, 0.49)); // warm grey mineral concrete
  let idx = min(u32(floor(fract(seed) * 4.0)), 3u);
  return pal[idx];
}

// Lit share of a window class: activityMap when the pass supplies it, else calibrated Vilnius occupancy curves by hour
// (frame.time.y, minute of day; 0 = unknown, then the share follows the night factor). Target ~30-45% selective lit
// apartments/heritage rooms and ~20-30% late-evening office suites so facades read as crisp silhouettes with jewel lights.
fn matOccupancy(cls: u32, activity: vec4f, night: f32) -> vec2f {
  if (activity.x >= 0.0) { return activity.xy; }
  let minute = frame.time.y;
  let h = minute / 60.0;
  let known = minute > 0.0;
  var upper : f32;
  var ground : f32;
  switch cls {
    case WIN_OFFICE: {
      upper = select(0.14 + 0.18 * night, 0.14 + 0.38 * matBand(h, 6.0, 9.0, 18.0, 23.8), known);
      ground = select(0.52, 0.08 + 0.54 * matBand(h, 6.5, 9.0, 20.5, 23.8), known);
    }
    case WIN_INDUSTRIAL: {
      upper = select(0.10, 0.04 + 0.45 * matBand(h, 5.5, 8.0, 17.0, 21.0), known);
      ground = upper;
    }
    case WIN_HERITAGE: {
      upper = select(0.08 + 0.28 * night, 0.06 + 0.24 * matBand(h, 5.0, 7.2, 8.2, 10.0) + 0.34 * matBand(h, 15.5, 18.5, 21.8, 24.5), known);
      ground = select(0.56, 0.04 + 0.56 * matBand(h, 6.5, 9.0, 21.0, 24.0), known);
    }
    default: {
      upper = select(0.06 + 0.30 * night, 0.05 + 0.26 * matBand(h, 5.0, 7.2, 8.2, 10.0) + 0.38 * matBand(h, 15.5, 18.5, 21.5, 24.2), known);
      ground = upper;
    }
  }
  return vec2f(upper, ground);
}

// Fake room behind a window (interior mapping, one box). uv in [0, 1] across the opening; dir the view ray in the
// wall frame (x along the wall, y up, z out of the wall, so dir.z < 0 looks in), scaled so one unit is half the
// opening in x and in y; depth in the same half-width units. Returns the light seen: a bright ceiling with a
// luminaire, lit back and side walls, a dark floor.
fn matRoom(uv: vec2f, dir: vec3f, depth: f32, seed: f32) -> f32 {
  let p = uv * 2.0 - 1.0;
  let sgn = select(vec2f(-1.0), vec2f(1.0), dir.xy >= vec2f(0.0));
  let txy = (sgn - p) / (sgn * max(abs(dir.xy), vec2f(1e-4)));
  let tz = depth / -min(dir.z, -0.05);
  let t = min(min(txy.x, txy.y), tz);
  let hit = vec3f(p, 0.0) + dir * t;
  let isY = txy.y <= txy.x && txy.y < tz;
  let isX = txy.x < txy.y && txy.x < tz;
  let ceiling = select(0.0, 1.0, isY && sgn.y > 0.0);
  let floorHit = select(0.0, 1.0, isY && sgn.y < 0.0);
  let lc = vec2f(0.8 * seed - 0.4, -0.45 * depth);
  let lamp = exp(-1.6 * dot(hit.xz - lc, hit.xz - lc));
  let wallL = select(0.55, 0.42, isX) + 0.25 * (hit.y * 0.5 + 0.5);
  let fade = 1.0 - 0.35 * clamp(-hit.z / depth, 0.0, 1.0);
  return mix(mix(wallL, 0.2, floorHit), 0.85 + 1.5 * lamp, ceiling) * fade;
}

// Window colour by class (linear, luminance about 1): warm tungsten / LED for homes, neutral white offices, with a
// cool TV or desk-lamp tint in some rooms.
fn matWindowColor(cls: u32, r: f32) -> vec3f {
  let warm = mix(vec3f(1.93, 0.80, 0.19), vec3f(1.62, 0.88, 0.37), fract(r * 7.13));  // 2400-3200 K
  let office = mix(vec3f(1.41, 0.92, 0.53), vec3f(1.12, 0.97, 0.86), fract(r * 5.7));  // 4000-4800 K
  let tv = vec3f(0.55, 0.85, 1.6);
  let home = select(warm, tv, r > 0.93);
  return select(home, office, cls == WIN_OFFICE || cls == WIN_INDUSTRIAL);
}

struct MatWindowLayout {
  bay    : f32,  // column spacing (m)
  size   : vec2f, // opening width, height (m)
  storey : f32,  // floor height (m)
  sill   : f32,  // sill height above the floor (m)
  depth  : f32,  // room depth in half-widths of the opening
}

fn matLayout(cls: u32) -> MatWindowLayout {
  switch cls {
    case WIN_OFFICE: { return MatWindowLayout(1.6, vec2f(1.42, 1.7), 3.5, 0.9, 6.0); }
    case WIN_HERITAGE: { return MatWindowLayout(3.3, vec2f(1.25, 2.1), 4.0, 0.95, 6.0); }
    case WIN_PANEL: { return MatWindowLayout(3.0, vec2f(1.5, 1.45), 2.8, 0.85, 4.5); }
    case WIN_INDUSTRIAL: { return MatWindowLayout(6.0, vec2f(3.6, 1.4), 5.0, 2.6, 3.0); }
    default: { return MatWindowLayout(3.0, vec2f(1.35, 1.55), 3.0, 0.9, 5.0); }
  }
}

// ---------------------------------------------------------------------------
// The material

fn surfaceAt(i: SurfaceInput) -> Surface {
  let m = materials[min(i.slot, MATERIAL_SLOT_COUNT - 1u)];
  let pay = matPayload(m.pad);
  let ng = normalize(i.normal);

  // Projection frame. Ground families and flat roofs: u east, v north. Walls and slopes: u along the contour,
  // v up the wall or slope, n out (t x b = n).
  let groundFamily = pay.family >= MATF_SETTS && pay.family <= MATF_LOOSE;
  let hl = length(ng.xz);
  let flatProj = groundFamily || ng.y > 0.96 || hl < 1e-3;
  let tw = select(vec3f(ng.z, 0.0, -ng.x) / max(hl, 1e-6), vec3f(1.0, 0.0, 0.0), flatProj);
  let nf = select(ng, vec3f(0.0, 1.0, 0.0), flatProj);
  let bw = cross(nf, tw);
  let qLocal = vec2f(dot(i.posCam, tw), dot(i.posCam, bw));
  let cam = frame.cameraWorldHi.xyz;
  let camLo = frame.cameraWorldLo.xyz;
  let q = vec2f(dot(cam, tw), dot(cam, bw)) + (vec2f(dot(camLo, tw), dot(camLo, bw)) + qLocal);
  let world = cam + (camLo + i.posCam);
  // Derivatives from the camera-relative part only (exact at any distance from the origin).
  let dqx = dpdx(qLocal);
  let dqy = dpdy(qLocal);
  let fw = max(max(length(dqx), length(dqy)), 1e-5);

  let seed = matHashU(i.featureKey, 0x51u);
  let tile = max(m.tileMetres, 0.05);
  let tier1k = (m.layer & LAYER_TIER_1K) != 0u;
  let textured = (m.layer & (LAYER_UNTEXTURED | LAYER_PASS_ARRAY)) == 0u && (frame.flags & FRAME_FLAG_PROCEDURAL_ONLY) == 0u;
  let night = matNight();
  let season = clamp(frame.time.w, 0.0, 1.0);
  let w8 = m.weathering;
  let weather = pay.weather;
  let wall = abs(ng.y) < 0.35;
  let hag = select(i.heightAG, 1.0e3, i.heightAG >= MAT_HEIGHT_UNKNOWN);

  // Base layer. Preserve natural vertex tints AND restore authentic Vilnius Baroque pastel plaster tints when
  // Tyaicoon's fabric:wall meshes carry neutral white vertex colors (their pastel palette lived in the 2D canvas map).
  let tintChroma = max(i.tint.r, max(i.tint.g, i.tint.b)) - min(i.tint.r, min(i.tint.g, i.tint.b));
  let tintActive = m.tintMix * smoothstep(0.01, 0.07, tintChroma + abs(matLuma(i.tint) - 1.0));
  var baseMean = matFamilyLuma(pay.family);
  var t : MatTex;
  if (textured) {
    let uv = vec2f(q.x, -q.y) / tile;
    t = matSample(tier1k, m.layer & LAYER_INDEX_MASK, uv, vec2f(dqx.x, -dqx.y) / tile, vec2f(dqy.x, -dqy.y) / tile);
    baseMean = matMeanLuma(tier1k, m.layer & LAYER_INDEX_MASK);
  } else {
    t = matProcedural(pay.family, q, fw, seed);
  }
  let texRelLuma = clamp(matLuma(t.albedo) / baseMean, 0.45, 1.45);
  if (tintActive > 0.001) {
    t.albedo = mix(t.albedo, i.tint * texRelLuma * 0.96, tintActive);
  }
  let hasChroma = smoothstep(0.015, 0.06, tintChroma);
  if (pay.family == MATF_PLASTER && wall && m.tintMix >= 0.5 && hasChroma < 0.95) {
    let palSeed = select(matHash2(floor(world.xz / 14.0)), matHashU(i.featureKey, 0x3b7u), i.featureKey != 0u);
    let wallPal = select(matMineralTint(palSeed), matBaroqueTint(palSeed), i.slot == 1u);
    let tintVal = mix(1.0, clamp(matLuma(i.tint), 0.72, 1.08), tintActive);
    let baroque = wallPal * (texRelLuma * tintVal * 0.96);
    t.albedo = mix(t.albedo, baroque, (1.0 - hasChroma) * select(0.55, 0.90, i.slot == 1u));
  }
  if (pay.family == MATF_ROOF_TILE) {
    // Subtle per-building terracotta clay variation (deep burnt sienna to warm sunlit clay) and crisp tile relief.
    let roofVar = mix(vec3f(0.88, 0.82, 0.78), vec3f(1.14, 1.00, 0.86), seed);
    t.albedo *= roofVar;
    t.nrm *= 1.24;
  } else if (pay.family == MATF_SETTS) {
    t.nrm *= 1.24;
  }
  // Large-scale tone breakup (7 m and 31 m) so wide walls and squares never read as one repeat.
  let tone = matNoise(q * 0.143 + seed * 13.0) * 0.6 + matNoise(q * 0.032 + seed * 5.0) * 0.4;
  t.albedo *= 0.91 + 0.18 * tone;
  t.rough = clamp(t.rough + m.roughness + (tone - 0.5) * 0.08, 0.02, 1.0);

  var metallic = pay.metallic;
  let f0d = pay.f0;
  var albedo = t.albedo;
  var nt = t.nrm;
  var rough = t.rough;
  var cavity = t.ao;
  var emissive = vec3f(0.0);
  var coat = 0.0;
  var coatRough = 0.1;
  var coatedGlass = 0.0;   // 1 = low-e coated glass: cool-tinted dielectric F0

  if (m.procedural == PROC_CLEARCOAT) {
    coat = 1.0;
    coatRough = 0.08;
  }
  if (pay.family == MATF_ASPHALT) {
    // Subtle tire-track polishing and worn-bitumen sheen along traffic lanes.
    let track = smoothstep(0.32, 0.72, matNoise(vec2f(q.x * 0.45, q.y * 0.09) + seed * 4.0))
      * smoothstep(0.25, 0.75, matNoise(vec2f(q.x * 0.09, q.y * 0.45) - seed * 3.0));
    rough = clamp(rough - 0.16 * track, 0.35, 0.96);
    albedo *= 1.0 - 0.08 * track;
  }

  // Signature surfaces.
  if (m.procedural == PROC_STANDING_SEAM) {
    // Seams every 0.53 m down the slope, 25 mm upstands, slight oil-canning in the pans.
    let s = fract(q.x / 0.53 + seed);
    let d = (min(s, 1.0 - s)) * 0.53;
    let rib = 1.0 - smoothstep(0.012, 0.012 + fw, d);
    let shoulder = (1.0 - smoothstep(0.012, 0.03, d)) * (1.0 - smoothstep(0.02, 0.08, fw));
    let can = matNoiseD(vec2f(q.x / 0.53, q.y * 0.6) * vec2f(4.0, 1.0));
    nt = nt * 0.3 + vec2f(select(-1.0, 1.0, s > 0.5) * shoulder * 1.05 + can.y * 0.035, can.z * 0.012);
    cavity *= 1.0 - 0.38 * shoulder;
    let isCopper = (w8 & WEATHER_VERDIGRIS) != 0u;
    let metal = select(vec3f(0.62, 0.63, 0.65), vec3f(0.75, 0.43, 0.30), isCopper);
    albedo = metal * (0.85 + 0.3 * matLuma(t.albedo)) * (1.0 + 0.16 * rib);
    metallic = 1.0;
    rough = clamp(select(0.38, 0.32, isCopper) + 0.14 * (tone - 0.5), 0.16, 0.65);
  }
  if ((w8 & WEATHER_VERDIGRIS) != 0u) {
    // Copper patina: green where rain and air reach it (upper slopes, streaks down from the seams), dark
    // cuprite brown under it.
    let streak = matNoise(vec2f(q.x * 9.0, q.y * 0.35));
    let p = clamp(0.25 + 0.55 * weather + 0.35 * (tone - 0.5) + 0.4 * (streak - 0.5) + 0.2 * ng.y, 0.0, 1.0);
    let patina = smoothstep(0.35, 0.65, p);
    albedo = mix(albedo * vec3f(0.62, 0.55, 0.5), vec3f(0.26, 0.50, 0.40) * (0.85 + 0.3 * streak), patina);
    metallic = mix(metallic, 0.0, patina);
    rough = mix(rough, 0.68, patina);
  }
  if (m.procedural == PROC_PANEL_JOINTS) {
    // Precast panels: 3.0 m x 2.8 m (one storey), 30 mm mastic-filled joints, each panel cast with its own tone,
    // and dark leaching below the horizontal joints.
    let pq = vec2f(q.x + seed * 3.0, select(q.y, hag, i.heightAG < MAT_HEIGHT_UNKNOWN));
    let b = matBlocks(pq, vec2f(3.0, 2.8), 0.0);
    let j = matJoint(b, 0.03, 0.015, fw);
    albedo = mix(albedo * (0.9 + 0.2 * b.id) * mix(vec3f(1.0), vec3f(1.03, 1.0, 0.96), b.id), vec3f(0.11, 0.11, 0.115), j.x);
    nt += j.yz * 1.4;
    cavity *= 1.0 - 0.55 * j.x;
    let below = 2.8 * fract(pq.y / 2.8);
    let leach = (1.0 - smoothstep(0.0, 0.5 + 0.4 * matNoise(vec2f(pq.x * 3.0, 0.0)), 2.8 - below)) * matNoise(vec2f(pq.x * 5.0, pq.y * 0.5));
    albedo *= 1.0 - 0.3 * leach * weather;
  }
  if (m.procedural == PROC_TIMBER_PLANKS && textured) {
    let b = matBlocks(vec2f(q.x * 0.25, q.y), vec2f(1.0, 0.15), 0.37);
    let j = matJoint(b, 0.008, 0.005, fw);
    albedo *= 1.0 - 0.6 * j.x;
    nt.y += j.z;
  }

  // Weathering.
  let up = clamp(ng.y, 0.0, 1.0);
  if ((w8 & WEATHER_RAIN_STREAK) != 0u && wall) {
    // Rain tracks: narrow dark streaks hanging from every horizontal ledge (floor lines, sills) and the top.
    let col = matNoise(vec2f(q.x * 2.3, q.y * 0.18 + seed * 9.0));
    let fineS = matNoise(vec2f(q.x * 11.0, q.y * 0.5));
    let s = smoothstep(0.58, 0.92, col * 0.7 + fineS * 0.45) * weather;
    albedo *= 1.0 - 0.21 * s;
    rough = min(rough + 0.05 * s, 1.0);
  }
  if ((w8 & WEATHER_SOOT) != 0u && wall) {
    // Traffic soot and splash-back: the lowest metres darken warmly, fading by 4 m.
    let n = matNoise(q * vec2f(1.3, 3.0));
    let soot = (1.0 - smoothstep(0.3, 4.0 + 1.5 * n, hag)) * weather;
    albedo *= mix(vec3f(1.0), vec3f(0.77, 0.73, 0.68), soot);
  }
  if (wall && hag < 1.2) {
    // Splash-back and damp: every wall material darkens and wets in its bottom 0.8 m.
    let damp = (1.0 - smoothstep(0.25 + 0.5 * matNoise(q * vec2f(2.0, 6.0)), 0.95, hag)) * (0.4 + 0.6 * weather);
    albedo *= 1.0 - 0.35 * damp;
    rough = mix(rough, rough * 0.75, damp);
  }
  if ((w8 & WEATHER_MOSS) != 0u) {
    // Moss and lichen: north-facing roof slopes and shaded joints; also in paving cavities.
    let north = clamp(0.35 - ng.z * 1.2, 0.0, 1.0);
    let growth = matFbm(q * 0.8 + seed * 3.0);
    let roof = select(0.0, north * up, ng.y > 0.25 && ng.y < 0.97);
    let joints = (1.0 - cavity) * 1.6 * select(0.0, 1.0, groundFamily);
    let moss = clamp(smoothstep(0.45, 0.8, growth + roof * 0.35) * (roof + 0.2) + joints * growth, 0.0, 1.0) * weather;
    albedo = mix(albedo, vec3f(0.11, 0.14, 0.05) * (0.8 + 0.4 * growth), moss * 0.8);
    rough = mix(rough, 0.95, moss);
  }
  if ((w8 & WEATHER_WATERLINE) != 0u) {
    // River embankments: a wet, algae-dark band up to 1.2 m with a sharp-ish high-water mark.
    let mark = 1.2 + 0.25 * matNoise(vec2f(q.x * 0.7, 0.0));
    let wet = 1.0 - smoothstep(mark - 0.15, mark, hag);
    albedo *= mix(vec3f(1.0), vec3f(0.42, 0.45, 0.36), wet);
    rough = mix(rough, 0.3, wet * 0.8);
  }
  if (i.slot == 38u) {
    // Wet river banks & mud skirts (hydrography water bank / Tile bank): dark damp Baltic river silt.
    let siltNoise = 0.88 + 0.24 * matNoise(q * 0.6 + seed * 5.0);
    albedo *= vec3f(0.42, 0.44, 0.40) * siltNoise;
    rough = mix(rough, 0.48, 0.45);
  }
  if ((w8 & WEATHER_EDGE_WEAR) != 0u) {
    // Grime settles in cavities, raised surfaces wear lighter.
    albedo *= mix(0.82, 1.06, cavity) * (1.0 + 0.04 * weather);
  }
  // Ground families: cavity (joints, gaps) darkens hard, as packed dirt does.
  if (groundFamily) { albedo *= mix(0.6, 1.0, cavity); }

  // Glass, then windows.
  if (m.procedural == PROC_CURTAIN_WALL || m.procedural == PROC_SKY_GLASS) {
    // Curtain wall: 1.5 m modules, 3.6 m storeys, 60 mm aluminium mullions, a 0.9 m spandrel at each slab,
    // vision panes tilted a little each (real glass never lies perfectly flat).
    let storey = max(tile, 2.8);
    let hy = select(q.y + seed * storey, hag, i.heightAG < MAT_HEIGHT_UNKNOWN);
    let b = matBlocks(vec2f(q.x + seed * 1.5, hy), vec2f(1.5, storey), 0.0);
    let mull = matJoint(b, 0.06, 0.01, fw);
    let floorIdx = b.cell.y;
    let local = fract(vec2f((q.x + seed * 1.5) / 1.5, hy / storey));
    let spandrel = smoothstep(0.24 + fw / storey, 0.24 - fw / storey, local.y);
    let jitter = vec2f(matHash2(b.cell + vec2f(17.0, 3.0)), matHash2(b.cell + vec2f(5.0, 29.0))) - 0.5;
    albedo = mix(mix(vec3f(0.012, 0.014, 0.016), vec3f(0.05, 0.055, 0.06), spandrel), vec3f(0.55, 0.56, 0.58), mull.x);
    coatedGlass = 1.0;
    metallic = mull.x;
    rough = mix(mix(0.035, 0.14, spandrel), 0.35, mull.x);
    nt = jitter * 0.03 * (1.0 - mull.x) + mull.yz * 0.6;
    cavity = 1.0 - 0.3 * mull.x;
    // Night: selective office suites, blinds, dark spandrels, warm ground-floor lobby/retail.
    let lobby = abs(floorIdx) < 0.5 && i.heightAG < MAT_HEIGHT_UNKNOWN;
    let occ = matOccupancy(WIN_OFFICE, i.activity, night);
    let share = clamp(select(occ.x, occ.y, lobby) * (0.75 + 0.5 * seed), 0.0, 0.85);
    let suite = floor(b.cell.x / 4.0);
    let floorHash = matHashU(i.featureKey, u32(i32(floorIdx) + 4096));
    let suiteHash = matHashU(i.featureKey ^ u32(i32(suite) * 3571 + 1024), u32(i32(floorIdx) + 4096));
    let floorLit = select(0.0, 1.0, lobby || floorHash < share * 0.45 || suiteHash < share * 0.58);
    let blind = select(1.0, 0.24, !lobby && matHash2(b.cell + vec2f(41.0, 7.0)) < 0.28);
    let vt = vec3f(dot(-normalize(i.posCam), tw), dot(-normalize(i.posCam), bw), dot(-normalize(i.posCam), nf));
    let paneHalf = vec2f(0.75, 0.38 * storey);
    let room = matRoom(vec2f(local.x, (local.y - 0.24) / 0.76), -vt * vec3f(1.0, paneHalf.x / paneHalf.y, 1.0), 8.0, matHash2(b.cell));
    let on = floorLit * blind * (1.0 - spandrel) * (1.0 - mull.x) * smoothstep(0.0, 0.5, night - 0.25 * matHashU(i.featureKey, 9u));
    let far = smoothstep(0.25, 0.85, fw);   // preserve individual lit suites out to skyline distances
    let farBand = select(0.18, 0.95, floorHash < share * 0.95) * (1.0 - spandrel * 0.75);
    let lit = mix(on * room, share * 0.34 * farBand, far) * smoothstep(0.0, 0.5, night) * select(1.0, 1.15, lobby);
    let glassCol = select(matWindowColor(WIN_OFFICE, matHash2(b.cell)), matWindowColor(WIN_HERITAGE, matHash2(b.cell) * 0.5), lobby);
    emissive += glassCol * (lit * 0.78);
  } else if (m.emissive == EMISSIVE_WINDOW_MASK && pay.window != WIN_NONE && wall && (i.flags & VT_FLAG_WINDOW_MASK) != 0u) {
    let lay = matLayout(pay.window);
    let hy = select(q.y, hag, i.heightAG < MAT_HEIGHT_UNKNOWN);
    let xo = q.x + seed * lay.bay;
    let cell = vec2f(floor(xo / lay.bay), floor(hy / lay.storey));
    let ground = abs(cell.y) < 0.5 && i.heightAG < MAT_HEIGHT_UNKNOWN && (pay.window == WIN_HERITAGE || pay.window == WIN_OFFICE);
    // Ground-floor shopfronts in Old Town and offices: wide, tall, mostly lit in the evening.
    let size = select(lay.size, vec2f(lay.bay * 0.78, lay.storey * 0.62), ground);
    let sill = select(lay.sill, 0.35, ground);
    let lx = (xo - cell.x * lay.bay) - 0.5 * lay.bay;          // metres from the bay centre
    let ly = (hy - cell.y * lay.storey) - sill - 0.5 * size.y;  // metres from the opening centre
    let half = 0.5 * size;
    let d = abs(vec2f(lx, ly)) - half;                          // > 0 outside the opening
    let inside = (1.0 - smoothstep(-fw, fw, d.x)) * (1.0 - smoothstep(-fw, fw, d.y));
    let frameW = select(0.07, 0.05, pay.window == WIN_OFFICE);
    let rawGlass = (1.0 - smoothstep(-frameW - fw, -frameW + fw, d.x)) * (1.0 - smoothstep(-frameW - fw, -frameW + fw, d.y));
    // Crisp interior casement mullion + upper transom sash bars (classic Vilnius heritage & panel windows).
    let barW = 0.024;
    let vBar = 1.0 - smoothstep(barW - fw, barW + fw, abs(lx));
    let hBar = 1.0 - smoothstep(barW - fw, barW + fw, abs(ly - 0.24 * half.y));
    let sash = select(max(vBar, hBar), vBar * 0.7, ground) * rawGlass * (1.0 - smoothstep(0.02, 0.09, fw));
    let glass = rawGlass * (1.0 - sash);
    let euclidD = length(max(d, vec2f(0.0)));
    let reveal = (1.0 - smoothstep(0.0, 0.14, euclidD)) * (1.0 - inside);
    let far = smoothstep(0.28 * lay.bay, 0.78 * lay.bay, fw);
    let area = size.x * size.y / (lay.bay * lay.storey);
    // Loggias on Soviet panel blocks: some bays are recessed balconies, deep in shade.
    let loggia = select(0.0, 1.0, pay.window == WIN_PANEL && matHashU(i.featureKey, u32(i32(cell.x) + 777)) < 0.3)
      * (1.0 - smoothstep(-fw, fw, abs(lx) - 0.46 * lay.bay)) * (1.0 - smoothstep(-fw, fw, abs(ly + 0.05) - 0.5 * size.y - 0.15));

    let r1 = matHashU(i.featureKey, u32(i32(cell.x) * 131 + i32(cell.y) * 7919 + 65536));
    let r2 = fract(r1 * 97.31 + 0.13);
    let occ = matOccupancy(pay.window, i.activity, night);
    let share = clamp(select(occ.x, occ.y, ground) * (0.72 + 0.56 * seed), 0.0, 0.80);
    // Rooms switch on one by one through dusk instead of all at once.
    let on = select(0.0, 1.0, r1 < share) * smoothstep(r2 * 0.6, r2 * 0.6 + 0.25, night);
    let lu = vec2f(lx, ly) / size + 0.5;
    let vt = vec3f(dot(-normalize(i.posCam), tw), dot(-normalize(i.posCam), bw), dot(-normalize(i.posCam), nf));
    let curtain = select(1.0, mix(0.42, 1.0, smoothstep(0.35, 0.65, lu.y + 0.3 * r2)), r2 > 0.65);
    let room = matRoom(lu, -vt * vec3f(1.0, half.x / half.y, 1.0), lay.depth, r2) * curtain * (0.38 + 0.82 * r2 * r2);
    let col = matWindowColor(select(pay.window, WIN_OFFICE, ground && pay.window == WIN_OFFICE), r2);
    let near = on * room * glass;
    // Distant skyline blocks keep dark masonry silhouettes speckled with selective warm window clusters (never solid glowing boxes).
    let farCell = vec2f(floor(xo / (lay.bay * 2.0)), floor(hy / (lay.storey * 1.5)));
    let farHash = matHashU(i.featureKey, u32(i32(farCell.x) * 193 + i32(farCell.y) * 6151 + 12345));
    let farSpeckle = smoothstep(1.0 - share * 1.25, 1.0 - share * 0.25, farHash);
    let farLit = share * area * 0.26 * (0.28 + 1.15 * farSpeckle) * smoothstep(0.0, 0.6, night);
    let lit = mix(near, farLit, far) * select(1.0, 1.18, ground);
    emissive += col * (lit * 0.82);
    // Tight physical spill onto the window reveal and sill (Euclidean falloff, stronger on bottom sill, no boxy halo).
    let sillBias = select(0.55, 1.0, ly < 0.0);
    let spillRange = select(0.055, 0.095, ly < 0.0);
    let bleed = on * (1.0 - far) * exp(-euclidD / spillRange) * sillBias * (1.0 - inside) * (1.0 + 0.4 * loggia);
    emissive += albedo * col * (bleed * 0.055);

    // Daylight look: dark interior behind reflective glass, painted frames, shadowed reveals, darker loggias.
    let glassMix = mix(glass, area * 0.85, far);
    let frameMix = mix(inside - glass, area * 0.15, far);
    albedo = mix(albedo * mix(1.0, 0.45, loggia), vec3f(0.02, 0.021, 0.023), glassMix);
    albedo = mix(albedo, vec3f(0.62, 0.6, 0.56) * select(1.0, 0.35, pay.window == WIN_HERITAGE && r2 < 0.5), frameMix);
    rough = mix(mix(rough, 0.45, frameMix), 0.04, glassMix);
    metallic = metallic * (1.0 - glassMix);
    cavity *= (1.0 - 0.45 * reveal * (1.0 - far)) * mix(1.0, 0.55, loggia);
    nt = mix(nt, (vec2f(r1, r2) - 0.5) * 0.02, glass * (1.0 - far));
    // Streaks below sills: dirt washed off each sill runs down the wall.
    let below = -ly - half.y;
    let drip = (1.0 - smoothstep(0.0, 1.4, below)) * step(0.0, below) * (1.0 - smoothstep(half.x - 0.1, half.x + 0.05, abs(lx)))
      * matNoise(vec2f(lx * 14.0, below * 0.8 + r1 * 9.0)) * weather * (1.0 - far);
    albedo *= 1.0 - 0.3 * drip;
  }

  // Facade wash (activityMap z) at night: floodlit landmark and shop facades.
  emissive += albedo * vec3f(1.6, 1.0, 0.55) * (max(i.activity.z, 0.0) * night * 0.45);
  if (m.emissive == EMISSIVE_LAMP_HEAD) { emissive += i.tint * mix(0.15, 3.6, night); }
  if (i.slot == MATERIAL_SLOT_COUNT - 1u) { emissive = albedo; albedo = vec3f(0.0); }

  // Snow (frame.time.w): uneven wind-drifted accumulation on up-facing roofs/streets, preserving micro-relief and sparkles.
  let snowAff = select(pay.snow, max(pay.snow, 0.7), (w8 & WEATHER_SNOW) != 0u);
  let seasonSnow = clamp(season * 1.6 - 0.35, 0.0, 1.0) * snowAff;
  var snow = 0.0;
  if (seasonSnow > 0.001 && ng.y > 0.25) {
    let drift = matFbm(q * 0.35 + seed * 3.1) * 0.65 + matNoise(q * 2.2) * 0.35;
    let cover = smoothstep(0.38, 0.88, ng.y + 0.34 * (drift - 0.48) + 0.16 * (cavity - 0.5)) * i.bakedAo;
    snow = clamp(seasonSnow * cover, 0.0, 0.92);
    if (snow > 0.001) {
      let sparkleCell = floor(world.xz * 220.0) + floor(world.y * 220.0);
      let glint = vec2f(matHash2(sparkleCell), matHash2(sparkleCell + vec2f(3.0, 11.0))) - 0.5;
      let driftN = (matNoiseD(q * 1.1).yz) * 0.14;
      albedo = mix(albedo, vec3f(0.84, 0.88, 0.94) * (0.93 + 0.12 * drift), snow);
      rough = mix(rough, 0.44 + 0.18 * (1.0 - drift), snow);
      metallic = mix(metallic, 0.0, snow);
      nt = mix(nt, nt * 0.32 + driftN + glint * 0.45 * (1.0 - smoothstep(0.002, 0.01, fw)), snow);
      cavity = mix(cavity, 0.88 + 0.12 * drift, snow * 0.75);
      emissive *= 1.0 - 0.5 * snow;
    }
  }

  // Debug slot 0 draws magenta.
  if (i.slot == SLOT_DEBUG_UNKNOWN) { albedo = vec3f(1.0, 0.0, 1.0); rough = 0.5; metallic = 0.0; }

  var s : Surface;
  s.albedo = clamp(albedo, vec3f(0.0), vec3f(1.0));
  s.roughness = clamp(rough, 0.03, 1.0);
  s.metallic = clamp(metallic, 0.0, 1.0);
  let dielectric = mix(vec3f(f0d), vec3f(0.055, 0.072, 0.085), coatedGlass);
  let f0Base = mix(mix(dielectric, vec3f(0.035), snow), s.albedo, s.metallic);
  s.f0 = select(f0Base, vec3f(0.0), i.slot == MATERIAL_SLOT_COUNT - 1u);
  let nz = sqrt(max(1.0 - min(dot(nt, nt), 0.92), 0.08));
  s.normal = normalize(tw * nt.x + bw * nt.y + ng * nz);
  s.ao = clamp(cavity, 0.0, 1.0) * i.bakedAo;
  s.emissive = max(emissive, vec3f(0.0));
  s.coat = coat * (1.0 - snow);
  s.coatRoughness = coatRough;
  s.geomNormal = ng;
  return s;
}
