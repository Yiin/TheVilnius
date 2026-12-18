// Pass "ao" (ARCH1 4, bead P4-10): half-resolution GTAO fused with the baked per-leaf sky visibility.
// passes/ao.js owns the layout (group 0, bindings 0-7 below) and packs AoParams and the page table.
//
// gtao (compute, one thread per half-res pixel):
//   Ground-truth AO (Jimenez et al. 2016, horizon search as in Intel XeGTAO): 2 slice directions x 4 steps on
//   each side, read from the full-res reverse-Z depth. Slice angle and step offset come from interleaved gradient
//   noise stepped every frame, and the full-res pixel inside each 2x2 quad rotates every frame, so the post TAA
//   resolves the noise. Radius RADIUS m with a linear falloff over its outer part: contact occlusion from about
//   0.5 m to 6 m. Writes rgba16float: visibility, linear view depth (m, 0 = sky), world bent normal (octahedral).
// vs + resolve (render pass into the r8unorm `ao` target, half res):
//   3x3 depth-aware bilateral filter of the gtao result (a neighbour on another surface gets no weight, so no
//   halo around façades or poles), then the fusion with the baked page of the pixel's 500 m leaf:
//     R sky_vis (cosine-weighted open sky to 64 m), G contact_ao (the same, within 6 m), BA bent sky direction.
//   The baked contact term and GTAO describe the same near occluders, so GTAO replaces it:
//     ao = local * clamp(skyDir / contact, 0, 1),  local = mix(contact, gtao, fade)
//   skyDir re-aims sky_vis (baked for an upward surface) at the pixel's bent normal through the baked bent sky
//   direction. fade drops GTAO where its radius covers under 2 half-res pixels, so far districts keep the baked
//   contact term. A leaf whose page is not loaded reads (1, 1, up), and the result is plain GTAO.
//
// Normal target convention (written by opaque.js): rg = octahedral world normal * 0.5 + 0.5 with the
// engine/convert.js octEncode axes (z folds), b = roughness. Without it (flags.y = 0) normals come from depth.

struct AoParams {
  right  : vec4f,   // camera axes in world space (rows of the view rotation)
  up     : vec4f,
  back   : vec4f,
  proj   : vec4f,   // x 1/P00, y 1/P11, z near (m), w unused
  jitter : vec4f,   // xy NDC jitter of this frame's depth
  size   : vec4f,   // half-res w, h, full-res w, h
  gtao   : vec4f,   // x radius (m), y falloff share of the radius, z full-res px per (m / view depth), w max radius px
  cam    : vec4f,   // xy camera xz minus the page window's NW corner (m), z leaf size (m), w page texels per side
  fuse   : vec4f,   // x page lookup offset along the bent normal (m), y/z GTAO fade start/end (half-res px), w power
  flags  : vec4u,   // x frame index, y normal target written, z page window leaves per side, w unused
}

@group(0) @binding(0) var<uniform> params : AoParams;
@group(0) @binding(1) var depthTex : texture_depth_2d;
@group(0) @binding(2) var normalTex : texture_2d<f32>;
@group(0) @binding(3) var gtaoOut : texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var gtaoIn : texture_2d<f32>;
@group(0) @binding(5) var skyPages : texture_2d_array<f32>;
@group(0) @binding(6) var skySampler : sampler;
@group(0) @binding(7) var<uniform> pageTable : array<vec4u, 64>;   // 16 x 16 leaves, layer + 1 (0 = not loaded)

const PI = 3.14159265;
const HALF_PI = 1.57079633;
const SLICES = 2u;
const STEPS = 4u;
const DEPTH_SIGMA = 0.04;   // bilateral: relative view-depth difference that halves a neighbour's weight

// --- shared helpers -------------------------------------------------------------------------------------

fn ign(p: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2f(0.06711056, 0.00583715))));
}

// View position in the GTAO convention: x right, y up, z = positive view depth. full = full-res pixel coords.
fn viewAt(full: vec2f, dist: f32) -> vec3f {
  let ndc = vec2f(full.x * 2.0 / params.size.z - 1.0, 1.0 - full.y * 2.0 / params.size.w) - params.jitter.xy;
  return vec3f(ndc * params.proj.xy * dist, dist);
}

fn toView(w: vec3f) -> vec3f {
  return vec3f(dot(params.right.xyz, w), dot(params.up.xyz, w), -dot(params.back.xyz, w));
}

fn toWorld(v: vec3f) -> vec3f {
  return params.right.xyz * v.x + params.up.xyz * v.y - params.back.xyz * v.z;
}

// engine/convert.js octahedral axes: z is the folded axis.
fn octEncodeZ(n: vec3f) -> vec2f {
  let p = n / (abs(n.x) + abs(n.y) + abs(n.z));
  let s = select(vec2f(-1.0), vec2f(1.0), p.xy >= vec2f(0.0));
  return select(p.xy, (1.0 - abs(p.yx)) * s, p.z < 0.0);
}

fn octDecodeZ(e: vec2f) -> vec3f {
  let z = 1.0 - abs(e.x) - abs(e.y);
  let s = select(vec2f(-1.0), vec2f(1.0), e >= vec2f(0.0));
  let xy = select(e, (1.0 - abs(e.yx)) * s, z < 0.0);
  return normalize(vec3f(xy.x, xy.y, z));
}

// harness/sky_visibility.py octahedral axes: y (up) is the folded axis, u = x, v = z.
fn octDecodeY(e: vec2f) -> vec3f {
  let y = 1.0 - abs(e.x) - abs(e.y);
  let s = select(vec2f(-1.0), vec2f(1.0), e >= vec2f(0.0));
  let xz = select(e, (1.0 - abs(e.yx)) * s, y < 0.0);
  return normalize(vec3f(xz.x, y, xz.y));
}

// --- gtao -----------------------------------------------------------------------------------------------

fn depthAt(full: vec2f) -> f32 {
  let p = clamp(vec2i(floor(full)), vec2i(0), vec2i(params.size.zw) - 1);
  return textureLoad(depthTex, p, 0);
}

fn distOf(d: f32) -> f32 {
  return params.proj.z / max(d, 1e-7);   // reverse-Z infinite: d = near / view depth
}

// Normal from depth when the normal target is not written: the smaller of the two one-sided differences per axis.
fn depthNormal(c: vec2f, p: vec3f) -> vec3f {
  let l = viewAt(c - vec2f(1.0, 0.0), distOf(depthAt(c - vec2f(1.0, 0.0))));
  let r = viewAt(c + vec2f(1.0, 0.0), distOf(depthAt(c + vec2f(1.0, 0.0))));
  let t = viewAt(c - vec2f(0.0, 1.0), distOf(depthAt(c - vec2f(0.0, 1.0))));
  let b = viewAt(c + vec2f(0.0, 1.0), distOf(depthAt(c + vec2f(0.0, 1.0))));
  let dx = select(p - l, r - p, abs(r.z - p.z) < abs(p.z - l.z));
  let dy = select(p - t, b - p, abs(b.z - p.z) < abs(p.z - t.z));
  let n = normalize(cross(dy, dx));
  return select(n, -n, dot(n, p) > 0.0);
}

// Rotate v by the rotation that takes (0, 0, -1) to `to` (XeGTAO RotFromToMatrix, Rodrigues form).
fn rotFromForward(to: vec3f, v: vec3f) -> vec3f {
  let e = -to.z;
  if (e > 0.9997) {
    return v;
  }
  let c = vec3f(to.y, -to.x, 0.0);
  return v * e + cross(c, v) + c * (dot(c, v) / (1.0 + e));
}

@compute @workgroup_size(8, 8)
fn gtao(@builtin(global_invocation_id) id: vec3u) {
  if (any(vec2f(id.xy) >= params.size.xy)) {
    return;
  }
  let f = params.flags.x;
  let quad = vec2f(f32(f & 1u), f32((f >> 1u) & 1u));
  let centre = min(vec2f(id.xy) * 2.0 + quad, params.size.zw - 1.0) + 0.5;
  let d = depthAt(centre);
  if (d <= 0.0) {
    textureStore(gtaoOut, id.xy, vec4f(1.0, 0.0, 0.0, 0.0));   // sky: open, depth 0 marks "no surface"
    return;
  }
  let p = viewAt(centre, distOf(d));
  let v = normalize(-p);
  var n = depthNormal(centre, p);
  if (params.flags.y != 0u) {
    let stored = toView(octDecodeZ(textureLoad(normalTex, vec2i(centre), 0).xy * 2.0 - 1.0));
    n = select(stored, n, dot(stored, v) <= 0.0);   // back-facing stored normal (thin geometry): trust depth
  }

  let radius = params.gtao.x;
  let radiusPx = min(radius * params.gtao.z / p.z, params.gtao.w);
  let bentFallback = vec4f(1.0, p.z, octEncodeZ(toWorld(n)));
  if (radiusPx < 1.5) {
    textureStore(gtaoOut, id.xy, bentFallback);   // radius under a pixel: the resolve fades to the baked term
    return;
  }
  let falloffRange = params.gtao.y * radius;
  let falloffMul = -1.0 / falloffRange;
  let falloffAdd = (radius - falloffRange) / falloffRange + 1.0;
  let minS = 1.3 / radiusPx;   // first step clears the centre pixel

  let seed = vec2f(id.xy) + f32(f % 64u) * 5.588238;
  let noiseSlice = ign(seed);
  let noiseStep = ign(seed + vec2f(17.0, 43.0));

  var vis = 0.0;
  var bent = vec3f(0.0);
  for (var s = 0u; s < SLICES; s++) {
    let phi = (f32(s) + noiseSlice) * PI / f32(SLICES);
    let cs = vec2f(cos(phi), sin(phi));
    let omega = vec2f(cs.x, -cs.y) * radiusPx;   // screen y points down
    let dir = vec3f(cs, 0.0);
    let ortho = dir - dot(dir, v) * v;
    let axis = normalize(cross(ortho, v));
    let projN = n - axis * dot(n, axis);
    let projLen = length(projN);
    let cosN = clamp(dot(projN, v) / max(projLen, 1e-5), 0.0, 1.0);
    let an = sign(dot(ortho, projN)) * acos(cosN);
    let low0 = cos(an + HALF_PI);
    let low1 = cos(an - HALF_PI);
    var hc0 = low0;
    var hc1 = low1;
    for (var j = 0u; j < STEPS; j++) {
      let t = (f32(j) + noiseStep) / f32(STEPS);
      let off = round(omega * (t * t + minS));
      let p0 = centre + off;
      let p1 = centre - off;
      let d0 = viewAt(p0, distOf(depthAt(p0))) - p;
      let d1 = viewAt(p1, distOf(depthAt(p1))) - p;
      let l0 = length(d0);
      let l1 = length(d1);
      let w0 = clamp(l0 * falloffMul + falloffAdd, 0.0, 1.0);
      let w1 = clamp(l1 * falloffMul + falloffAdd, 0.0, 1.0);
      hc0 = max(hc0, mix(low0, dot(d0 / max(l0, 1e-5), v), w0));
      hc1 = max(hc1, mix(low1, dot(d1 / max(l1, 1e-5), v), w1));
    }
    let h0 = an + clamp(-acos(clamp(hc1, -1.0, 1.0)) - an, -HALF_PI, HALF_PI);
    let h1 = an + clamp(acos(clamp(hc0, -1.0, 1.0)) - an, -HALF_PI, HALF_PI);
    let sinN = sin(an);
    let iarc0 = (cosN + 2.0 * h0 * sinN - cos(2.0 * h0 - an)) * 0.25;
    let iarc1 = (cosN + 2.0 * h1 * sinN - cos(2.0 * h1 - an)) * 0.25;
    vis += projLen * (iarc0 + iarc1);

    let t0 = (6.0 * sin(h0 - an) - sin(3.0 * h0 - an) + 6.0 * sin(h1 - an) - sin(3.0 * h1 - an)
      + 16.0 * sinN - 3.0 * (sin(h0 + an) + sin(h1 + an))) / 12.0;
    let t1 = (-cos(3.0 * h0 - an) - cos(3.0 * h1 - an) + 8.0 * cos(an)
      - 3.0 * (cos(h0 + an) + cos(h1 + an))) / 12.0;
    bent += rotFromForward(v, vec3f(dir.xy * t0, -t1)) * projLen;
  }
  let visibility = clamp(pow(clamp(vis / f32(SLICES), 0.0, 1.0), params.fuse.w), 0.03, 1.0);
  let bentView = select(n, normalize(bent), dot(bent, bent) > 1e-8);
  textureStore(gtaoOut, id.xy, vec4f(visibility, p.z, octEncodeZ(toWorld(bentView))));
}

// --- resolve --------------------------------------------------------------------------------------------

@vertex
fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
  let q = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return vec4f(q * 2.0 - 1.0, 0.0, 1.0);
}

// Directional sky visibility: sky_vis is baked for an upward surface whose open sky leans towards `sky`. A
// surface facing `b` sees more of it when b leans the same way. Normalised by the open-sky answer for b, so an
// open field reads 1 for every orientation, and an upward surface reads sky_vis exactly.
fn skyToward(vis: f32, sky: vec3f, b: vec3f) -> f32 {
  let k = 0.25;   // keeps downward surfaces (bridge decks) from dividing by ~0
  let w = (0.5 + 0.5 * dot(b, sky) + k) * (1.0 + k) / ((0.5 + 0.5 * sky.y + k) * (0.5 + 0.5 * b.y + k));
  return clamp(vis * w, 0.0, 1.0);
}

@fragment
fn resolve(@builtin(position) pos: vec4f) -> @location(0) vec4f {
  let px = vec2i(pos.xy);
  let centre = textureLoad(gtaoIn, px, 0);
  if (centre.y <= 0.0) {
    return vec4f(1.0);
  }
  let last = vec2i(params.size.xy) - 1;
  var sumVis = 0.0;
  var sumBent = vec3f(0.0);
  var sumW = 0.0;
  for (var dy = -1; dy <= 1; dy++) {
    for (var dx = -1; dx <= 1; dx++) {
      let s = textureLoad(gtaoIn, clamp(px + vec2i(dx, dy), vec2i(0), last), 0);
      let spatial = select(1.0, 0.5, dx != 0 && dy != 0);
      let rel = abs(s.y - centre.y) / (centre.y * DEPTH_SIGMA);
      let w = select(0.0, spatial * exp2(-rel), s.y > 0.0);
      sumVis += s.x * w;
      sumBent += octDecodeZ(s.zw) * w;
      sumW += w;
    }
  }
  let gt = sumVis / sumW;   // the centre always weighs 1
  let bent = select(octDecodeZ(centre.zw), normalize(sumBent), dot(sumBent, sumBent) > 1e-6);

  // World position (relative to the page window) of the pixel the gtao pass read.
  let f = params.flags.x;
  let quad = vec2f(f32(f & 1u), f32((f >> 1u) & 1u));
  let full = min(floor(pos.xy) * 2.0 + quad, params.size.zw - 1.0) + 0.5;
  let world = toWorld(viewAt(full, centre.y));
  let xz = params.cam.xy + world.xz + bent.xz * params.fuse.x;
  let leafF = xz / params.cam.z;
  let leaf = vec2i(floor(leafF));
  let side = i32(params.flags.z);
  var layer = 0u;
  if (all(leaf >= vec2i(0)) && all(leaf < vec2i(side))) {
    let index = u32(leaf.y * side + leaf.x);
    layer = pageTable[index / 4u][index % 4u];
  }
  var page = vec4f(1.0, 1.0, 0.5, 0.5);   // open sky, no contact occluder, bent straight up
  if (layer > 0u) {
    let texels = params.cam.w;
    let uv = ((leafF - vec2f(leaf)) * (texels - 1.0) + 0.5) / texels;   // vertex-aligned texel grid
    page = textureSampleLevel(skyPages, skySampler, uv, layer - 1u, 0.0);
  }
  let contact = max(page.y, page.x);   // sky_vis counts the contact occluders too, so contact >= sky_vis
  let skyDir = skyToward(page.x, octDecodeY(page.zw * 2.0 - 1.0), bent);

  let radiusPx = params.gtao.x * params.gtao.z / centre.y * 0.5;
  let fade = smoothstep(params.fuse.y, params.fuse.z, radiusPx);
  let local = mix(contact, gt, fade);
  return vec4f(local * clamp(skyDir / max(contact, 1e-3), 0.0, 1.0));
}
