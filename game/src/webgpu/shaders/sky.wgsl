// Sky pass (ARCH1 4, bead P3-02): Hillaire 2020, "A Scalable and Production Ready Sky and Atmosphere
// Rendering Technique". Composed after common.wgsl, which declares group 0 (frame, clamp sampler,
// transmittance, sky-view and aerial LUTs). Group 3 is this pass's own.
//
// Units: km for the atmosphere, radiance relative to SKY_SUN_E (sky.js). Y is up; the camera sits at
// (0, R_GROUND + altitude, 0) above a planet centred under it, so world directions need no rotation.
//
// LUTs (contract.js TEXTURES):
//   transmittance 256x64   (r, mu) Bruneton mapping, once at start
//   multi-scatter 32x32    (mu_sun, height), Hillaire's isotropic 2nd+ order term, once at start
//   sky-view      192x108  world azimuth x Hillaire's horizon-warped zenith angle; sun, moon and city glow
//   aerial        32x32x32 azimuth from the frame sun (mirrored, sqrt-warped) x warped elevation x sqrt distance
// The sample side lives in sky-sample.wgsl and mirrors the sky-view and aerial mappings by hand.

const PI = 3.14159265358979;
const R_GROUND = 6360.0;
const R_TOP = 6460.0;

// Clear Baltic air: standard Rayleigh, a slightly deeper and denser boundary-layer haze than the
// Hillaire defaults (humid coastal-continental summer), and the ozone layer that keeps twilight blue.
const RAYLEIGH_SCATTER = vec3f(5.802e-3, 13.558e-3, 33.1e-3);
const RAYLEIGH_HEIGHT = 8.0;
const MIE_SCATTER = 3.996e-3;
const MIE_ABSORB = 0.444e-3;
const MIE_HEIGHT = 1.2;
const MIE_G = 0.8;
const OZONE_ABSORB = vec3f(0.650e-3, 1.881e-3, 0.085e-3);
const GROUND_ALBEDO = vec3f(0.12, 0.13, 0.11);   // forests, roofs and fields seen from far away

const AERIAL_MAX_KM = 40.0;   // sky-sample.wgsl uses the same depth range
const TRANSMITTANCE_SIZE = vec2f(256.0, 64.0);
const MULTI_SIZE = vec2f(32.0, 32.0);
const SKY_VIEW_SIZE = vec2f(192.0, 108.0);

struct SkyParams {
  sun      : vec4f,   // xyz towards the sun (true, also below the horizon), w = illuminance
  moon     : vec4f,   // xyz towards the moon, w = illuminance (0 by day)
  params   : vec4f,   // x camera altitude km, y night 0..1, z city glow 0..1, w star visibility 0..1
  glow     : vec4f,   // rgb horizon skyglow radiance at full city glow, w seconds (twinkle)
  refDir   : vec4f,   // xy = horizontal (x, z) azimuth reference of the aerial LUT (the frame sun)
  starX    : vec4f,   // rows of the world -> celestial rotation (x, y, pole)
  starY    : vec4f,
  starPole : vec4f,
}

@group(3) @binding(0) var<uniform> sky : SkyParams;
@group(3) @binding(1) var transmittanceOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(2) var multiOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(3) var skyViewOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(4) var aerialOut : texture_storage_3d<rgba16float, write>;
@group(3) @binding(5) var multiLut : texture_2d<f32>;

// ---------------------------------------------------------------------------------------------------
// Medium and phase functions

struct Medium {
  scatterR : vec3f,
  scatterM : vec3f,
  extinction : vec3f,
}

fn medium(heightKm: f32) -> Medium {
  let h = max(heightKm, 0.0);
  let dR = exp(-h / RAYLEIGH_HEIGHT);
  let dM = exp(-h / MIE_HEIGHT);
  let dO = max(0.0, 1.0 - abs(h - 25.0) / 15.0);
  var m : Medium;
  m.scatterR = RAYLEIGH_SCATTER * dR;
  m.scatterM = vec3f(MIE_SCATTER * dM);
  m.extinction = m.scatterR + vec3f((MIE_SCATTER + MIE_ABSORB) * dM) + OZONE_ABSORB * dO;
  return m;
}

fn rayleighPhase(c: f32) -> f32 { return 3.0 / (16.0 * PI) * (1.0 + c * c); }

// Cornette-Shanks: Henyey-Greenstein with a better backward lobe.
fn miePhase(c: f32) -> f32 {
  let g2 = MIE_G * MIE_G;
  let k = 3.0 / (8.0 * PI) * (1.0 - g2) / (2.0 + g2);
  return k * (1.0 + c * c) / pow(max(1.0 + g2 - 2.0 * MIE_G * c, 1e-4), 1.5);
}

// Nearest non-negative hit of a ray with a sphere at the planet centre, or -1.
fn raySphere(ro: vec3f, rd: vec3f, radius: f32) -> f32 {
  let b = dot(ro, rd);
  let c = dot(ro, ro) - radius * radius;
  let disc = b * b - c;
  if (disc < 0.0) { return -1.0; }
  let s = sqrt(disc);
  if (-b - s >= 0.0) { return -b - s; }
  if (-b + s >= 0.0) { return -b + s; }
  return -1.0;
}

// Unit coordinate <-> texel-centre coordinate, so texel 0 and texel N-1 hold the range ends exactly.
fn unitToTexel(u: vec2f, size: vec2f) -> vec2f { return u * (size - 1.0) / size + 0.5 / size; }

// ---------------------------------------------------------------------------------------------------
// Transmittance LUT (Bruneton 2017 mapping)

fn transmittanceUv(r: f32, mu: f32) -> vec2f {
  let H = sqrt(R_TOP * R_TOP - R_GROUND * R_GROUND);
  let rho = sqrt(max(r * r - R_GROUND * R_GROUND, 0.0));
  let disc = r * r * (mu * mu - 1.0) + R_TOP * R_TOP;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dMin = R_TOP - r;
  let dMax = rho + H;
  return unitToTexel(vec2f((d - dMin) / (dMax - dMin), rho / H), TRANSMITTANCE_SIZE);
}

fn sampleTransmittance(r: f32, mu: f32) -> vec3f {
  return textureSampleLevel(transmittanceLut, clampSampler, transmittanceUv(r, mu), 0.0).rgb;
}

@compute @workgroup_size(8, 8)
fn transmittanceMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 256u || id.y >= 64u) { return; }
  let uv = vec2f(id.xy) / (TRANSMITTANCE_SIZE - 1.0);
  let H = sqrt(R_TOP * R_TOP - R_GROUND * R_GROUND);
  let rho = H * uv.y;
  let r = sqrt(rho * rho + R_GROUND * R_GROUND);
  let dMin = R_TOP - r;
  let dMax = rho + H;
  let d = dMin + uv.x * (dMax - dMin);
  var mu = 1.0;
  if (d > 0.0) { mu = clamp((H * H - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0); }
  let ro = vec3f(0.0, r, 0.0);
  let rd = vec3f(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
  let tMax = max(raySphere(ro, rd, R_TOP), 0.0);
  let steps = 40.0;
  var depth = vec3f(0.0);
  for (var i = 0.0; i < steps; i += 1.0) {
    let p = ro + rd * ((i + 0.5) / steps * tMax);
    depth += medium(length(p) - R_GROUND).extinction;
  }
  textureStore(transmittanceOut, id.xy, vec4f(exp(-depth * tMax / steps), 1.0));
}

// ---------------------------------------------------------------------------------------------------
// Multiple-scattering LUT (Hillaire 2020 section 5.5): 64 directions per texel, one per thread.

fn sampleMulti(r: f32, muS: f32) -> vec3f {
  let uv = vec2f(muS * 0.5 + 0.5, (r - R_GROUND) / (R_TOP - R_GROUND));
  return textureSampleLevel(multiLut, clampSampler, unitToTexel(clamp(uv, vec2f(0.0), vec2f(1.0)), MULTI_SIZE), 0.0).rgb;
}

var<workgroup> sharedL : array<vec3f, 64>;
var<workgroup> sharedF : array<vec3f, 64>;

@compute @workgroup_size(64)
fn multiMain(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let uv = vec2f(group.xy) / (MULTI_SIZE - 1.0);
  let muS = uv.x * 2.0 - 1.0;
  let r = R_GROUND + max(uv.y, 1e-3) * (R_TOP - R_GROUND);
  let ro = vec3f(0.0, r, 0.0);
  let sunDir = vec3f(sqrt(max(1.0 - muS * muS, 0.0)), muS, 0.0);

  let a = (f32(lane / 8u) + 0.5) / 8.0;
  let b = (f32(lane % 8u) + 0.5) / 8.0;
  let theta = 2.0 * PI * a;
  let phi = acos(1.0 - 2.0 * b);
  let rd = vec3f(cos(theta) * sin(phi), cos(phi), sin(theta) * sin(phi));

  let tGround = raySphere(ro, rd, R_GROUND);
  let tTop = raySphere(ro, rd, R_TOP);
  let tMax = select(tTop, tGround, tGround > 0.0);
  let steps = 20.0;
  let dt = max(tMax, 0.0) / steps;
  let iso = 1.0 / (4.0 * PI);
  var L = vec3f(0.0);
  var F = vec3f(0.0);
  var throughput = vec3f(1.0);
  for (var i = 0.0; i < steps; i += 1.0) {
    let p = ro + rd * ((i + 0.3) * dt);
    let pr = length(p);
    let up = p / pr;
    let m = medium(pr - R_GROUND);
    let ext = max(m.extinction, vec3f(1e-7));
    let stepT = exp(-ext * dt);
    let muL = dot(up, sunDir);
    let shadow = select(1.0, 0.0, raySphere(p, sunDir, R_GROUND) > 0.0);
    let scatter = m.scatterR + m.scatterM;
    let S = shadow * sampleTransmittance(pr, muL) * scatter * iso;
    L += throughput * (S - S * stepT) / ext;
    F += throughput * (scatter - scatter * stepT) / ext;
    throughput *= stepT;
  }
  if (tGround > 0.0) {
    let p = ro + rd * tGround;
    let up = normalize(p);
    let muL = dot(up, sunDir);
    L += throughput * sampleTransmittance(length(p), muL) * max(muL, 0.0) * GROUND_ALBEDO / PI;
  }
  sharedL[lane] = L * (4.0 * PI / 64.0);
  sharedF[lane] = F * (4.0 * PI / 64.0);
  workgroupBarrier();
  for (var stride = 32u; stride > 0u; stride = stride >> 1u) {
    if (lane < stride) {
      sharedL[lane] += sharedL[lane + stride];
      sharedF[lane] += sharedF[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let f = sharedF[0] * iso;
    let psi = sharedL[0] * iso / max(vec3f(1.0) - f, vec3f(1e-3));
    textureStore(multiOut, group.xy, vec4f(psi, 1.0));
  }
}

// ---------------------------------------------------------------------------------------------------
// In-scattering along a view ray: sun and moon single scattering, multiple scattering from the LUT.

struct Scattered {
  L : vec3f,
  T : vec3f,
}

fn lightScatter(p: vec3f, pr: f32, up: vec3f, rd: vec3f, m: Medium, light: vec4f, isotropic: bool) -> vec3f {
  if (light.w <= 0.0) { return vec3f(0.0); }
  let dir = light.xyz;
  let muL = dot(up, dir);
  let shadow = select(1.0, 0.0, raySphere(p + up * 0.01, dir, R_GROUND) > 0.0);
  let c = dot(rd, dir);
  var phased = (m.scatterR + m.scatterM) / (4.0 * PI);
  if (!isotropic) { phased = m.scatterR * rayleighPhase(c) + m.scatterM * miePhase(c); }
  let single = shadow * sampleTransmittance(pr, muL) * phased;
  let multi = sampleMulti(pr, muL) * (m.scatterR + m.scatterM);
  return light.w * (single + multi);
}

// March [t0, t1] km from ro along rd with `steps` samples on a quadratic distribution.
fn march(ro: vec3f, rd: vec3f, t0: f32, t1: f32, steps: f32, moonIsotropic: bool) -> Scattered {
  var out : Scattered;
  out.L = vec3f(0.0);
  out.T = vec3f(1.0);
  var prev = t0;
  for (var i = 1.0; i <= steps; i += 1.0) {
    let s = i / steps;
    let t = t0 + (t1 - t0) * s * s;
    let dt = t - prev;
    let p = ro + rd * mix(prev, t, 0.3);
    prev = t;
    let pr = length(p);
    let up = p / pr;
    let m = medium(pr - R_GROUND);
    let ext = max(m.extinction, vec3f(1e-7));
    let stepT = exp(-ext * dt);
    let S = lightScatter(p, pr, up, rd, m, sky.sun, false) + lightScatter(p, pr, up, rd, m, sky.moon, moonIsotropic);
    out.L += out.T * (S - S * stepT) / ext;
    out.T *= stepT;
  }
  return out;
}

// Warm urban light pollution: sodium and 3000 K LED light scattered back down, strongest at the horizon.
// Below the horizon it fades the same way, dimmer: the lit haze over the city seen from above.
fn cityGlow(elevation: f32) -> vec3f {
  let e = abs(elevation);
  let below = select(1.0, 0.35, elevation < 0.0);
  return sky.glow.rgb * sky.params.z * below * (0.8 * exp(-e / 0.07) + 0.2 * exp(-e / 0.45));
}

// ---------------------------------------------------------------------------------------------------
// Sky-view LUT: x = world azimuth (texel 0 and 191 both hold azimuth 0), y = Hillaire's warp of the
// zenith angle around the horizon (upper half sky, lower half ground).

@compute @workgroup_size(8, 4)
fn skyViewMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 192u || id.y >= 108u) { return; }
  let uv = vec2f(id.xy) / (SKY_VIEW_SIZE - 1.0);
  let r = R_GROUND + max(sky.params.x, 0.001);
  let ro = vec3f(0.0, r, 0.0);
  let beta = acos(clamp(R_GROUND / r, -1.0, 1.0));
  let horizon = PI - beta;   // zenith angle of the geometric horizon (just past 90 degrees)
  var zenith : f32;
  if (uv.y < 0.5) {
    let c = 1.0 - 2.0 * uv.y;
    zenith = horizon * (1.0 - c * c);
  } else {
    let c = uv.y * 2.0 - 1.0;
    zenith = horizon + beta * c * c;
  }
  let azimuth = 2.0 * PI * uv.x;
  let rd = vec3f(sin(zenith) * cos(azimuth), cos(zenith), sin(zenith) * sin(azimuth));

  let tGround = raySphere(ro, rd, R_GROUND);
  let tTop = raySphere(ro, rd, R_TOP);
  let tMax = select(max(tTop, 0.0), tGround, tGround > 0.0);
  let s = march(ro, rd, 0.0, tMax, 30.0, false);
  var L = s.L;
  if (tGround > 0.0) {
    // Lit ground at the end of the ray, so ambient lookups below the horizon see bounce light.
    let p = ro + rd * tGround;
    let up = normalize(p);
    let lit = sky.sun.w * sampleTransmittance(R_GROUND, dot(up, sky.sun.xyz)) * max(dot(up, sky.sun.xyz), 0.0)
      + sky.moon.w * sampleTransmittance(R_GROUND, dot(up, sky.moon.xyz)) * max(dot(up, sky.moon.xyz), 0.0);
    L += s.T * lit * GROUND_ALBEDO / PI;
  }
  L += cityGlow(PI * 0.5 - zenith);
  textureStore(skyViewOut, id.xy, vec4f(L, 1.0));
}

// ---------------------------------------------------------------------------------------------------
// Aerial-perspective LUT: one thread per (azimuth, elevation) marches all 32 depth slices.
// x: azimuth from refDir, mirrored, |delta| = pi * u^2 (fine near the sun's Mie peak)
// y: elevation = sign(e) * e^2 * pi/2 with e = 2v - 1
// z: slice k holds distance AERIAL_MAX_KM * ((k + 1) / 32)^2
// rgb = in-scattered radiance, a = mean transmittance.

@compute @workgroup_size(8, 8)
fn aerialMain(@builtin(global_invocation_id) id: vec3u) {
  if (id.x >= 32u || id.y >= 32u) { return; }
  let u = f32(id.x) / 31.0;
  let e = f32(id.y) / 31.0 * 2.0 - 1.0;
  let delta = PI * u * u;
  let elevation = sign(e) * e * e * PI * 0.5;
  let front = vec3f(sky.refDir.x, 0.0, sky.refDir.y);
  let side = vec3f(-sky.refDir.y, 0.0, sky.refDir.x);
  let horiz = cos(delta) * front + sin(delta) * side;
  let rd = normalize(cos(elevation) * horiz + vec3f(0.0, sin(elevation), 0.0));
  let r = R_GROUND + max(sky.params.x, 0.001);
  let ro = vec3f(0.0, r, 0.0);
  let tGround = raySphere(ro, rd, R_GROUND);
  let glow = cityGlow(0.0);

  var L = vec3f(0.0);
  var T = vec3f(1.0);
  var prev = 0.0;
  for (var k = 0u; k < 32u; k++) {
    let f = f32(k + 1u) / 32.0;
    var t = AERIAL_MAX_KM * f * f;
    if (tGround > 0.0) { t = min(t, tGround); }
    if (t > prev) {
      // The moon's lobe would land on the mirrored side too; it lights the haze isotropically.
      let s = march(ro + rd * prev, rd, 0.0, t - prev, 2.0, true);
      L += T * s.L;
      T *= s.T;
      prev = t;
    }
    let mean = dot(T, vec3f(1.0 / 3.0));
    textureStore(aerialOut, vec3u(id.xy, k), vec4f(L + glow * (1.0 - mean), mean));
  }
}

// ---------------------------------------------------------------------------------------------------
// Sky dome: fullscreen triangle into HDR before the opaque pass draws over it. Adds the sun disk, the
// moon disk and the stars on top of the sky-view LUT.

struct DomeOut {
  @builtin(position) pos : vec4f,
  @location(0) ndc : vec2f,
}

@vertex
fn domeVs(@builtin(vertex_index) i: u32) -> DomeOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o : DomeOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}

fn skyViewUv(rd: vec3f) -> vec2f {
  let r = R_GROUND + max(sky.params.x, 0.001);
  let beta = acos(clamp(R_GROUND / r, -1.0, 1.0));
  let horizon = PI - beta;
  let zenith = acos(clamp(rd.y, -1.0, 1.0));
  var v : f32;
  if (zenith < horizon) {
    v = 0.5 * (1.0 - sqrt(max(1.0 - zenith / horizon, 0.0)));
  } else {
    v = 0.5 + 0.5 * sqrt(clamp((zenith - horizon) / beta, 0.0, 1.0));
  }
  var az = atan2(rd.z, rd.x);
  if (az < 0.0) { az += 2.0 * PI; }
  return unitToTexel(vec2f(az / (2.0 * PI), v), SKY_VIEW_SIZE);
}

fn hash3(p: vec3f) -> vec3f {
  var q = fract(p * vec3f(0.1031, 0.1030, 0.0973));
  q += dot(q, q.yxz + 33.33);
  return fract((q.xxy + q.yxx) * q.zyx);
}

// One star per celestial cell at most, sized to about one pixel.
fn stars(rd: vec3f, pixelAngle: f32) -> vec3f {
  let c = vec3f(dot(rd, sky.starX.xyz), dot(rd, sky.starY.xyz), dot(rd, sky.starPole.xyz));
  let cells = 160.0;
  let cell = floor(c * cells);
  let h = hash3(cell + 17.0);
  if (h.x > 0.18) { return vec3f(0.0); }
  let centre = normalize((cell + 0.25 + 0.5 * h.yzx) / cells);
  let d = acos(clamp(dot(c, centre), -1.0, 1.0));
  let size = max(pixelAngle * 0.8, 1e-5);
  // Magnitude-like spread: few bright stars, many faint ones.
  let bright = pow(h.y, 6.0) * 0.6 + 0.012;
  let temp = mix(vec3f(0.75, 0.82, 1.0), vec3f(1.0, 0.86, 0.68), h.z);
  let twinkle = 0.8 + 0.2 * sin(sky.glow.w * (3.0 + 5.0 * h.z) + h.y * 40.0);
  return temp * bright * twinkle * exp(-0.5 * (d * d) / (size * size));
}

@fragment
fn domeFs(v: DomeOut) -> @location(0) vec4f {
  let h = frame.invViewProj * vec4f(v.ndc, 1.0, 1.0);
  let rd = normalize(h.xyz / h.w);
  var L = textureSampleLevel(skyViewLut, clampSampler, skyViewUv(rd), 0.0).rgb;
  let r = R_GROUND + max(sky.params.x, 0.001);
  let tGround = raySphere(vec3f(0.0, r, 0.0), rd, R_GROUND);
  if (tGround < 0.0) {
    let T = sampleTransmittance(r, rd.y);
    let h2 = frame.invViewProj * vec4f(v.ndc + vec2f(0.0, 2.0 * frame.screen.w), 1.0, 1.0);
    let pixelAngle = max(length(normalize(h2.xyz / h2.w) - rd), 1e-5);
    let skyLum = dot(L, vec3f(0.2126, 0.7152, 0.0722));

    // Sun disk with limb darkening, clamped to stay inside float16.
    let sunCos = dot(rd, sky.sun.xyz);
    let sunR = 0.004675;   // 0.2675 degrees
    let sunD = acos(clamp(sunCos, -1.0, 1.0));
    if (sunD < sunR * 1.5) {
      let edge = 1.0 - smoothstep(sunR - pixelAngle, sunR + pixelAngle, sunD);
      let mu = sqrt(max(1.0 - (sunD / sunR) * (sunD / sunR), 0.0));
      let limb = vec3f(0.397, 0.503, 0.652) + vec3f(0.603, 0.497, 0.348) * mu;
      let radiance = min(sky.sun.w / (PI * sunR * sunR), 3.0e4);
      L += T * radiance * limb * edge;
    }

    // Moon: a lit sphere facing the sun, brighter at night; a faint ghost by day.
    let moonR = 0.0045;
    let moonD = acos(clamp(dot(rd, sky.moon.xyz), -1.0, 1.0));
    if (moonD < moonR * 1.5) {
      let edge = 1.0 - smoothstep(moonR - pixelAngle, moonR + pixelAngle, moonD);
      let mz = sky.moon.xyz;
      let mx = normalize(cross(mz, select(vec3f(0.0, 1.0, 0.0), vec3f(1.0, 0.0, 0.0), abs(mz.y) > 0.9)));
      let my = cross(mz, mx);
      let q = (rd - mz * dot(rd, mz)) / moonR;
      let n = normalize(mz * -sqrt(max(1.0 - dot(q, q), 0.0)) + q);
      let lit = smoothstep(-0.05, 0.15, dot(n, sky.sun.xyz));
      let maria = 0.82 + 0.18 * hash3(floor(vec3f(dot(q, mx), dot(q, my), 0.0) * 6.0)).x;
      let glowL = mix(0.5, 10.0, sky.params.y);
      L += T * vec3f(1.0, 0.97, 0.92) * glowL * mix(0.06, 1.0, lit) * maria * edge;
    }

    // Stars fade behind a bright sky and near the hazy, light-polluted horizon.
    let starVis = sky.params.w / (1.0 + (skyLum / 0.02) * (skyLum / 0.02));
    if (starVis > 0.001) { L += stars(rd, pixelAngle) * T * starVis; }
  }
  return vec4f(L, 1.0);
}
