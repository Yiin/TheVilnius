// Water pass (ARCH1 4, bead P4-01): Neris and Vilnele river water. Composed after common.wgsl, sky-sample.wgsl,
// shadow-sample.wgsl and cluster-sample.wgsl (group 0 frame and sky LUTs, group 2 sun shadows and lamps).
// Group 3 is this pass's own; passes/water.js packParams() and packDraw() are its only writers.
//
// mirrorVs + mirrorSkyFs     fullscreen, into mirror level 0: the sky-view LUT along the mirrored pixel ray.
//                            Other passes then draw their geometry into the same render pass (encodeReflection).
// mirrorVs + mirrorFilterFs  fullscreen, level k from level k - 1: four bilinear taps 0.75 texel off the
//                            centre, a 1:3:3:1 binomial on each axis (cdmx-eagle lake-filter.js).
// waterVs + waterFs          the water meshes over hdr and motion:
//   normal      10 ripple waves on a 512 m lattice (exact wrap of the camera position, so no seam and no
//               precision loss far from the origin), advected along the river flow. Waves shorter than about
//               4 pixels fade out and their slope variance moves into the roughness, so far water turns into
//               a blurred mirror instead of shimmering.
//   reflection  dual-polarized Fresnel for water (n = 1.333). The reflected ray hits the planar mirror at a
//               guessed distance; the cone of the roughness picks the mirror mip. Off the mirror, outside its
//               crop, or on a reach at another elevation the sky-view LUT answers instead.
//   lights      GGX sun and moon glints through the sun shadow, clustered lamps (night shimmer).
//   refraction  the scene copy behind the surface, offset by the ripple normal; the depth copy gives the
//               water thickness for Beer-Lambert absorption, a water-column in-scatter colour, a foam line
//               where the water is shallower than 0.25 m, and a soft edge at the bank.
//   motion      unjittered uv now minus uv last frame (taa.wgsl).

const WATER_PI = 3.14159265;
const WATER_R_GROUND = 6360.0;
const WATER_R_TOP = 6460.0;
const WATER_IOR = 1.3333;
const WATER_LATTICE = 512.0;                                  // metres: every wave repeats exactly on it
const WATER_SIGMA = vec3f(4.60, 3.25, 2.80);                  // deep turbid Baltic river attenuation (1/m)
const WATER_SCATTER = vec3f(0.008, 0.022, 0.030);             // deep Baltic dark slate-blue-teal column
const WATER_BASE_ALPHA = 0.012;                               // calm river mirror roughness
const WATER_SECONDARY_M = 0.75;                               // reaches further than this from the plane skip the mirror
const WATER_FOAM_M = 0.22;

struct WaterParams {
  mirrorViewProj : mat4x4f,   // oblique P * V * R, camera-relative
  mirrorInvPV    : mat4x4f,   // inverse of P * V (padded projection): mirror pixel rays before the reflection
  sun            : vec4f,     // xyz towards the sun, w = irradiance at the top of the air (sky units)
  moon           : vec4f,     // xyz towards the moon, w = irradiance
  plane          : vec4f,     // x plane y relative to the camera, y plane y (world), z mirror valid, w seconds
  wind           : vec4f,     // xy wind (m/s, world x and z), z screen focal length (px), w scene depth valid
  shift          : vec4f,     // xyz camera move since last frame (m), w mirror focal length (px)
  rect           : vec4f,     // mirror uv box that holds valid pixels (u0, v0, u1, v1)
  misc           : vec4f,     // x mirror mips, y camera altitude (km), z night 0..1, w unused
}

struct WaterDraw {
  c0 : vec4f,   // model column 0, w = flow x
  c1 : vec4f,   // model column 1, w = flow z
  c2 : vec4f,   // model column 2, w = flow speed (m/s)
  t  : vec4f,   // camera-relative origin
}

@group(3) @binding(0) var<uniform> water : WaterParams;
@group(3) @binding(1) var<storage, read> waterDraws : array<WaterDraw>;
@group(3) @binding(2) var mirrorTex : texture_2d<f32>;
@group(3) @binding(3) var sceneColor : texture_2d<f32>;
@group(3) @binding(4) var sceneDepth : texture_depth_2d;
@group(3) @binding(5) var waterSampler : sampler;
@group(3) @binding(6) var filterSource : texture_2d<f32>;

// ---------------------------------------------------------------------------------------------------
// Sky LUT mappings of sky.wgsl (skyViewUv, transmittanceUv), with the camera altitude from WaterParams.

fn waterTexel(u: vec2f, size: vec2f) -> vec2f { return u * (size - 1.0) / size + 0.5 / size; }

fn waterSky(rd: vec3f) -> vec3f {
  let r = WATER_R_GROUND + max(water.misc.y, 0.001);
  let beta = acos(clamp(WATER_R_GROUND / r, -1.0, 1.0));
  let horizon = WATER_PI - beta;
  let zenith = acos(clamp(rd.y, -1.0, 1.0));
  let v = select(0.5 + 0.5 * sqrt(clamp((zenith - horizon) / beta, 0.0, 1.0)),
    0.5 * (1.0 - sqrt(max(1.0 - zenith / horizon, 0.0))), zenith < horizon);
  var az = atan2(rd.z, rd.x);
  if (az < 0.0) { az += 2.0 * WATER_PI; }
  let uv = waterTexel(vec2f(az / (2.0 * WATER_PI), v), vec2f(textureDimensions(skyViewLut)));
  return textureSampleLevel(skyViewLut, clampSampler, uv, 0.0).rgb;
}

fn waterTransmittance(mu: f32) -> vec3f {
  let r = WATER_R_GROUND + max(water.misc.y, 0.001);
  let H = sqrt(WATER_R_TOP * WATER_R_TOP - WATER_R_GROUND * WATER_R_GROUND);
  let rho = sqrt(max(r * r - WATER_R_GROUND * WATER_R_GROUND, 0.0));
  let disc = r * r * (mu * mu - 1.0) + WATER_R_TOP * WATER_R_TOP;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dMin = WATER_R_TOP - r;
  let dMax = rho + H;
  let uv = waterTexel(vec2f((d - dMin) / (dMax - dMin), rho / H), vec2f(textureDimensions(transmittanceLut)));
  return textureSampleLevel(transmittanceLut, clampSampler, uv, 0.0).rgb;
}

// ---------------------------------------------------------------------------------------------------
// Mirror: sky fill and roughness chain

struct MirrorOut {
  @builtin(position) pos : vec4f,
  @location(0) ndc : vec2f,
}

@vertex
fn mirrorVs(@builtin(vertex_index) i: u32) -> MirrorOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0;
  var o : MirrorOut;
  o.pos = vec4f(p, 0.0, 1.0);
  o.ndc = p;
  return o;
}

@fragment
fn mirrorSkyFs(v: MirrorOut) -> @location(0) vec4f {
  // Reverse-Z: ndc z = 1 is the near plane, so this is a point on it; the camera sits at the origin.
  let q = water.mirrorInvPV * vec4f(v.ndc, 1.0, 1.0);
  let d = normalize(q.xyz / q.w);
  return vec4f(waterSky(vec3f(d.x, -d.y, d.z)), 1.0);
}

@fragment
fn mirrorFilterFs(v: MirrorOut) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(filterSource));
  let uv = v.ndc * vec2f(0.5, -0.5) + 0.5;
  let h = 0.75 / size;
  let a = textureSampleLevel(filterSource, waterSampler, uv - h, 0.0) + textureSampleLevel(filterSource, waterSampler, uv + h, 0.0);
  let b = textureSampleLevel(filterSource, waterSampler, uv - h * vec2f(1.0, -1.0), 0.0)
    + textureSampleLevel(filterSource, waterSampler, uv + h * vec2f(1.0, -1.0), 0.0);
  return 0.25 * (a + b);
}

// ---------------------------------------------------------------------------------------------------
// Water surface

struct WaterOut {
  @builtin(position) pos : vec4f,
  @location(0) posCam : vec3f,
  @location(1) flow : vec3f,          // xz direction, speed
  @location(2) clip : vec4f,          // unjittered clip position now
  @location(3) prevClip : vec4f,      // clip position last frame
}

@vertex
fn waterVs(@location(0) local: vec3f, @builtin(instance_index) id: u32) -> WaterOut {
  let d = waterDraws[id];
  let p = mat3x3f(d.c0.xyz, d.c1.xyz, d.c2.xyz) * local + d.t.xyz;
  var o : WaterOut;
  o.pos = frame.viewProj * vec4f(p, 1.0);
  o.posCam = p;
  o.flow = vec3f(d.c0.w, d.c1.w, d.c2.w);
  o.clip = frame.viewProjNoJitter * vec4f(p, 1.0);
  o.prevClip = frame.prevViewProj * vec4f(p + water.shift.xyz, 1.0);
  return o;
}

// Prime integer wave vectors on the 512 m lattice (wavelengths 5.2 m down to 0.28 m): fine natural river
// wind chop without large low-frequency oval blotches or diagonal grid moire.
fn waterWave(i: u32) -> vec2f {
  let waves = array<vec2f, 10>(
    vec2f(89.0, 41.0), vec2f(-53.0, 113.0), vec2f(149.0, -79.0), vec2f(211.0, 103.0), vec2f(-139.0, 263.0),
    vec2f(353.0, 151.0), vec2f(-227.0, 467.0), vec2f(619.0, -283.0), vec2f(479.0, 977.0), vec2f(1451.0, -733.0));
  return waves[i];
}

struct Ripples {
  normal : vec3f,
  lost   : f32,     // slope variance of the waves faded out by the pixel footprint
}

// p: lattice-wrapped world xz (m), footprint: metres per pixel along the surface, t: seconds.
fn waterRipples(p: vec2f, footprint: f32, t: f32) -> Ripples {
  var slope = vec2f(0.0);
  var lost = 0.0;
  // Gentle organic phase warp breaks long straight wave trains into natural Baltic river ripples.
  let warp = (waterNoise(p * 0.14) - 0.5) * 1.4;
  for (var i = 0u; i < 10u; i++) {
    let m = waterWave(i);
    let k = m * (2.0 * WATER_PI / WATER_LATTICE);
    let kl = length(k);
    let lambda = 2.0 * WATER_PI / kl;
    let steep = mix(0.018, 0.029, f32(i) / 9.0) * (0.78 + 0.22 * f32((i * 3u + 1u) & 3u) / 3.0);
    let keep = clamp(lambda / footprint * 0.25 - 0.5, 0.0, 1.0);  // gone below 2 px, full above 6 px
    // Phase from the integer lattice: exact for any wrapped p, dispersion sqrt(g k) in time.
    let phase = dot(m, p) * (2.0 * WATER_PI / WATER_LATTICE) + warp - sqrt(9.81 * kl) * t + f32(i) * 1.7;
    slope += (k / kl) * (steep * keep * cos(phase));
    lost += 0.5 * steep * steep * (1.0 - keep * keep);
  }
  var r : Ripples;
  r.normal = normalize(vec3f(-slope.x, 1.0, -slope.y));
  r.lost = lost;
  return r;
}

fn waterHash(p: vec2f) -> f32 {
  let q = fract(p * vec2f(0.1031, 0.1030));
  let s = q + dot(q, q.yx + 33.33);
  return fract((s.x + s.y) * s.x);
}

fn waterNoise(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  return mix(mix(waterHash(i), waterHash(i + vec2f(1.0, 0.0)), u.x),
    mix(waterHash(i + vec2f(0.0, 1.0)), waterHash(i + vec2f(1.0, 1.0)), u.x), u.y);
}

// Fresnel reflectance of water for unpolarized light: the mean of the s and p terms (cdmx-eagle water.wgsl).
fn waterReflectance(nv: f32) -> f32 {
  let c = clamp(nv, 0.0, 1.0);
  let t = sqrt(max(1.0 - (1.0 - c * c) / (WATER_IOR * WATER_IOR), 0.0));
  let s = (c - WATER_IOR * t) / (c + WATER_IOR * t);
  let p = (t - WATER_IOR * c) / (t + WATER_IOR * c);
  return 0.5 * (s * s + p * p);
}

// GGX specular for a light of irradiance e from direction l (Fresnel included).
fn waterGlint(n: vec3f, v: vec3f, l: vec3f, alpha: f32, e: vec3f) -> vec3f {
  let nl = dot(n, l);
  if (nl <= 0.0 || l.y <= 0.0) { return vec3f(0.0); }
  let h = normalize(l + v);
  let nh = clamp(dot(n, h), 0.0, 1.0);
  let nv = max(dot(n, v), 1e-4);
  let a2 = alpha * alpha;
  let dd = nh * nh * (a2 - 1.0) + 1.0;
  let ndf = a2 / (WATER_PI * dd * dd);
  let vis = 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
  return e * (ndf * vis * nl * waterReflectance(clamp(dot(v, h), 0.0, 1.0)));
}

struct WaterFrag {
  @location(0) color : vec4f,
  @location(1) motion : vec4f,
}

@fragment
fn waterFs(v: WaterOut) -> WaterFrag {
  let frag = v.pos;
  let pos = v.posCam;
  let dist = max(length(pos), 1e-3);
  let eye = -pos / dist;
  let up = vec3f(0.0, 1.0, 0.0);
  let viewDepth = max(v.clip.w, 1e-3);
  let t = water.plane.w;

  // Ripples: world xz wrapped on the lattice (exact: the camera position splits into a high and a low part),
  // advected downstream.
  let hi = frame.cameraWorldHi.xz;
  let wrapped = hi - floor(hi / WATER_LATTICE) * WATER_LATTICE + frame.cameraWorldLo.xz + pos.xz;
  let flowDir = v.flow.xy * inverseSqrt(max(dot(v.flow.xy, v.flow.xy), 1e-8));
  let drift = flowDir * (v.flow.z * t);
  let footprint = dist / max(water.wind.z, 1.0) / sqrt(max(abs(eye.y), 0.02));
  let rip = waterRipples(wrapped - drift - floor(drift / WATER_LATTICE) * WATER_LATTICE, footprint, t);
  var n = rip.normal;
  if (dot(n, eye) < 0.02) { n = normalize(n + up * (0.02 - dot(n, eye))); }
  let alpha = sqrt(WATER_BASE_ALPHA * WATER_BASE_ALPHA + 0.65 * rip.lost);
  let nv = max(dot(n, eye), 1e-3);
  let night = water.misc.z;
  let fresnel = clamp(waterReflectance(nv) * mix(1.18, 1.40, night) + 0.045 * (1.0 - nv), 0.04, 0.96);

  // Reflection: the mirror where it is valid, the sky elsewhere.
  var r = reflect(-eye, n);
  r = normalize(vec3f(r.x, max(r.y, 0.01), r.z));
  let sky = waterSky(r);
  var reflected = sky;
  let worldY = pos.y + water.plane.y - water.plane.x;
  if (water.plane.z > 0.5 && abs(worldY - water.plane.y) < WATER_SECONDARY_M) {
    let reach = clamp(dist * 0.55, 4.0, 90.0);
    let q = water.mirrorViewProj * vec4f(pos + r * reach, 1.0);
    if (q.w > 1e-3) {
      let uv = q.xy / q.w * vec2f(0.5, -0.5) + 0.5;
      let edge = 0.01;
      let inside = smoothstep(water.rect.x, water.rect.x + edge, uv.x) * smoothstep(water.rect.y, water.rect.y + edge, uv.y)
        * (1.0 - smoothstep(water.rect.z - edge, water.rect.z, uv.x)) * (1.0 - smoothstep(water.rect.w - edge, water.rect.w, uv.y));
      // Cone of the rough lobe at the reflected point, in mirror pixels (kept sharp enough for building & bridge silhouettes).
      let cone = alpha * reach / (dist + reach) * water.shift.w * 0.34;
      let mip = clamp(log2(max(cone, 1.0)), 0.0, water.misc.x - 1.0);
      let m = textureSampleLevel(mirrorTex, waterSampler, uv, mip);
      reflected = m.rgb * inside + sky * (1.0 - m.a * inside);
    }
  }

  // Sun and moon glints, shadowed by the sun cascades; shimmering vertical night streetlamp streaks on rippled water.
  let shadow = sunShadow(pos, up, viewDepth);
  let sunE = water.sun.w * waterTransmittance(water.sun.y) * shadow;
  let moonE = water.moon.w * waterTransmittance(water.moon.y);
  let glint = waterGlint(n, eye, water.sun.xyz, max(alpha, 0.018), sunE) + waterGlint(n, eye, water.moon.xyz, max(alpha, 0.018), moonE);
  var surf : Surface;
  surf.albedo = vec3f(0.0);
  surf.roughness = clamp(alpha * 1.4 + 0.075, 0.075, 0.22);
  surf.f0 = vec3f(0.04);
  surf.metallic = 0.0;
  let nLamp = normalize(vec3f(n.x * 1.35, n.y, n.z * 1.35));
  let lamps = localLights(pos, nLamp, eye, surf, frag) * 1.65;

  // Refraction and absorption from the scene copy.
  let size = vec2i(textureDimensions(sceneDepth));
  let pixel = vec2i(frag.xy);
  let near = frame.clusterZ.z;
  let depthValid = water.wind.w > 0.5;
  var bottomDepth = textureLoad(sceneDepth, clamp(pixel, vec2i(0), size - 1), 0);
  let thick0 = select(1e3, max(near / max(bottomDepth, 1e-9) - viewDepth, 0.0), depthValid && bottomDepth > 0.0);
  // True riverbed slope tan(theta) = |d(verticalDepth)/d(worldXZ)|: gentle DEM riverbeds (< 0.85) never trigger foam;
  // only steep granite embankments and bridge piers (> 0.95, ~44+ deg / normal.y < 0.72) produce waterline foam.
  let vertical0 = thick0 * dist / viewDepth * abs(eye.y);
  let dPosX = max(length(dpdx(pos.xz)), 0.02);
  let dPosY = max(length(dpdy(pos.xz)), 0.02);
  let bedSlope = max(abs(dpdx(vertical0)) / dPosX, abs(dpdy(vertical0)) / dPosY);
  let steepBank = smoothstep(0.95, 2.2, bedSlope);

  let bend = n.xz * (min(thick0, 2.0) * 0.055 * water.wind.z / viewDepth);
  var tap = clamp(pixel + vec2i(bend), vec2i(0), size - 1);
  bottomDepth = textureLoad(sceneDepth, tap, 0);
  if (depthValid && bottomDepth > frag.z) { tap = clamp(pixel, vec2i(0), size - 1); bottomDepth = textureLoad(sceneDepth, tap, 0); }
  let behind = textureLoad(sceneColor, tap, 0).rgb;
  let thickView = select(1e3, max(near / max(bottomDepth, 1e-9) - viewDepth, 0.0), depthValid && bottomDepth > 0.0);
  let path = thickView * dist / viewDepth;          // along the view ray
  let vertical = path * abs(eye.y);
  // Turbid Baltic river absorption + wet submerged riverbed darkening: prevents pale sandy DEM margins near banks.
  let effPath = path + select(0.0, 0.24, depthValid);
  let transmit = exp(-WATER_SIGMA * effPath);
  let skyScale = max(frame.sunColor.w, 0.0) * mix(1.0, 0.16, night);
  let ambient = skyAmbient(up) * skyScale;
  let lightIn = (ambient + sunE * max(water.sun.y, 0.0) + moonE * max(water.moon.y, 0.0)) / WATER_PI;
  let column = WATER_SCATTER / WATER_SIGMA * lightIn;
  let wetBed = behind * vec3f(0.36, 0.40, 0.38);
  let refracted = wetBed * transmit + column * (1.0 - transmit);

  var color = reflected * fresnel + refracted * (1.0 - fresnel) + glint + lamps;

  // Foam strictly on steep embankments and bridge piers, never on shallow mid-channel riverbeds.
  let foamBand = (1.0 - smoothstep(0.0, WATER_FOAM_M, vertical)) * select(0.0, 1.0, depthValid) * steepBank;
  let foamNoise = waterNoise((wrapped - drift) * 2.5) * 0.6 + waterNoise((wrapped - drift * 1.3) * 7.0) * 0.4;
  let foam = foamBand * smoothstep(0.50, 0.80, foamNoise + 0.25 * foamBand);
  let foamColor = (0.55 * lightIn * WATER_PI) * mix(1.0, 0.28, night);
  color = mix(color, foamColor, foam * 0.45);
  // Soft damp bank edge: keep dark wet river silt and sky Fresnel reflection right up to the stone embankment walls.
  let bankWet = behind * vec3f(0.34, 0.37, 0.35) + reflected * fresnel * 0.55;
  color = mix(bankWet, color, smoothstep(0.0, 0.045, vertical));

  var out : WaterFrag;
  out.color = vec4f(min(aerial(pos, color), vec3f(3e4)), 1.0);
  let uvNow = v.clip.xy / v.clip.w * vec2f(0.5, -0.5);
  let uvPrev = v.prevClip.xy / max(v.prevClip.w, 1e-6) * vec2f(0.5, -0.5);
  out.motion = vec4f(uvNow - uvPrev, 0.0, 0.0);
  return out;
}
