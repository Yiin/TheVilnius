// Buses, trolleybuses and cars (ARCH1 4 row 9, bead P4-05). Composed after common.wgsl, sky-sample.wgsl,
// shadow-sample.wgsl and cluster-sample.wgsl by engine/shader-lib.js. passes/transit.js owns the pipelines.
//
// Geometry is procedural and small: passes/transit.js builds one mesh per body kind (car, rigid bus, the front
// and rear sections of an articulated bus, the roof pod, a trolley pole) in part-local metres: +x forward, +y up,
// +z to the side, origin on the road under the part's centre. Windows, the windscreen, the LED destination sign,
// headlights and taillights are painted here from the part-local position, so a vehicle stays a few dozen
// triangles and one instance per body part.
//
// Each instance carries this frame's and last frame's camera-relative 3x4 transform, rebuilt on the CPU in
// float64 from the vehicle pose minus the camera position of that frame (engine/camera.js pairs viewProj with
// the current camera and prevViewProj with the previous one). The motion target gets the exact per-pixel
// difference of the two projections, so TAA reprojects a moving trolleybus without a trail even when the camera
// follows it.

struct VehicleInst {      // 128 B, group 3 binding 1 (passes/transit.js packInstance)
  c0    : vec4f,          // rows of the current camera-relative affine transform (x column scaled by length)
  c1    : vec4f,
  c2    : vec4f,
  p0    : vec4f,          // rows of last frame's transform, relative to last frame's camera
  p1    : vec4f,
  p2    : vec4f,
  dims  : vec4f,          // half length (m), roof height (m), half width (m), length scale along x
  look  : vec4u,          // x paint rgba8 (sRGB), y TRANSIT_* flags, z seed, w mesh id
}

struct TransitParams {    // 32 B, group 3 binding 2
  light : vec4f,          // x lamp power 0..1 (night), y daytime running-light level, z time (s), w unused
  misc  : vec4f,
}

// Shadow casters (shadows.js dynamic casters into cascades 0-1): same layout as shadow.wgsl CasterParams.
struct TransitCaster {
  viewProj : mat4x4<f32>,
  sunDir   : vec4f,       // xyz towards the sun, w = normal inset (m)
  bias     : vec4f,       // x = push away from the sun (m)
}

const TRANSIT_FRONT   : u32 = 0x1u;    // this part's +x face is the vehicle's nose
const TRANSIT_REAR    : u32 = 0x2u;    // this part's -x face is the vehicle's tail
const TRANSIT_BRAKE   : u32 = 0x4u;
const TRANSIT_KIND_SHIFT : u32 = 8u;   // 0 car, 1 bus, 2 trolleybus
const TRANSIT_CAR     : u32 = 0u;

const PART_BODY  : u32 = 0u;           // painted body: windows and lamps come from the local position
const PART_DARK  : u32 = 1u;           // tyres, bellows, bumpers
const PART_METAL : u32 = 2u;           // trolley poles, rims
const PART_ROOF  : u32 = 3u;           // roof pod (traction gear, air conditioning)

@group(3) @binding(0) var<uniform> transitCaster : TransitCaster;
@group(3) @binding(1) var<storage, read> vehicles : array<VehicleInst>;
@group(3) @binding(2) var<uniform> transitParams : TransitParams;

struct VehicleIn {
  @location(0) position : vec3f,
  @location(1) normal   : vec3f,
  @location(2) part     : u32,
}

struct VehicleOut {
  @builtin(position) clip : vec4f,
  @location(0) posCam : vec3f,
  @location(1) nrm    : vec3f,
  @location(2) local  : vec3f,
  @location(3) lnrm   : vec3f,
  @location(4) currNj : vec4f,
  @location(5) prevNj : vec4f,
  @location(6) @interpolate(flat) inst : u32,
  @location(7) @interpolate(flat) part : u32,
}

struct VehicleTargets {
  @location(0) color  : vec4f,
  @location(1) motion : vec4f,
  @location(2) normal : vec4f,
}

fn affine(r0: vec4f, r1: vec4f, r2: vec4f, p: vec4f) -> vec3f {
  return vec3f(dot(r0, p), dot(r1, p), dot(r2, p));
}

// Inverse-transpose of a rotation with the x column scaled by s: feed n / s^2 through the same rows.
fn vehicleNormal(inst: VehicleInst, n: vec3f) -> vec3f {
  let s = inst.dims.w;
  return normalize(affine(inst.c0, inst.c1, inst.c2, vec4f(n.x / (s * s), n.y, n.z, 0.0)));
}

@vertex
fn vehicleVs(v: VehicleIn, @builtin(instance_index) ii: u32) -> VehicleOut {
  let inst = vehicles[ii];
  let h = vec4f(v.position, 1.0);
  let posCam = affine(inst.c0, inst.c1, inst.c2, h);
  let prevCam = affine(inst.p0, inst.p1, inst.p2, h);
  var o : VehicleOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.nrm = vehicleNormal(inst, v.normal);
  o.local = vec3f(v.position.x * inst.dims.w, v.position.yz);
  o.lnrm = v.normal;
  o.currNj = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(prevCam, 1.0);
  o.inst = ii;
  o.part = v.part;
  return o;
}

fn srgbToLinear(c: vec3f) -> vec3f {
  return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

fn hash11(x: f32) -> f32 {
  return fract(sin(x * 12.9898) * 43758.5453);
}

fn box2(p: vec2f, lo: vec2f, hi: vec2f) -> bool {
  return all(p >= lo) && all(p <= hi);
}

// Material of one shaded point. kind: 0 paint (clearcoat), 1 glass, 2 rubber/plastic, 3 metal, 4 lamp lens.
struct VehicleMat {
  albedo   : vec3f,
  rough    : f32,
  metal    : f32,
  coat     : f32,
  glass    : f32,
  emissive : vec3f,
}

fn vehicleMaterial(inst: VehicleInst, part: u32, p: vec3f, n: vec3f) -> VehicleMat {
  let flags = inst.look.y;
  let kind = (flags >> TRANSIT_KIND_SHIFT) & 0xfu;
  let paint = srgbToLinear(unpack4x8unorm(inst.look.x).rgb);
  let night = transitParams.light.x;
  let drl = transitParams.light.y;
  let L2 = inst.dims.x;
  let H = inst.dims.y;
  let W2 = inst.dims.z;
  let az = abs(p.z);
  let seed = f32(inst.look.z & 0xffffu);
  var m = VehicleMat(paint, 0.38, 0.0, 1.0, 0.0, vec3f(0.0));
  if (part == PART_DARK) {
    return VehicleMat(vec3f(0.028), 0.82, 0.0, 0.0, 0.0, vec3f(0.0));
  }
  if (part == PART_METAL) {
    return VehicleMat(vec3f(0.42, 0.42, 0.44), 0.42, 1.0, 0.0, 0.0, vec3f(0.0));
  }
  if (part == PART_ROOF) {
    return VehicleMat(vec3f(0.36), 0.6, 0.0, 0.3, 0.0, vec3f(0.0));
  }
  let front = (flags & TRANSIT_FRONT) != 0u && n.x > 0.5;
  let rear = (flags & TRANSIT_REAR) != 0u && n.x < -0.5;
  let side = abs(n.z) > 0.6;
  let brake = select(0.0, 1.0, (flags & TRANSIT_BRAKE) != 0u);
  let head = mix(drl, 1.0, night);
  let warm = vec3f(1.0, 0.74, 0.46);
  let tail = vec3f(1.0, 0.02, 0.01);
  if (kind == TRANSIT_CAR) {
    // Lower body to 0.95 m, glass house above it (sloped screens have |n.x| < 0.9 and n.y > 0).
    if (p.y > 0.97 && n.y < 0.6) {
      m = VehicleMat(vec3f(0.012), 0.05, 0.0, 0.0, 1.0, vec3f(0.0));
      // A and C pillars.
      if (side && (p.x > L2 * 0.36 - 0.12 || p.x < -L2 * 0.62)) { m = VehicleMat(paint, 0.38, 0.0, 1.0, 0.0, vec3f(0.0)); }
    }
    if (p.y < 0.42) { m = VehicleMat(vec3f(0.035), 0.7, 0.0, 0.0, 0.0, vec3f(0.0)); }
    if (front && box2(vec2f(p.y, az), vec2f(0.6, W2 - 0.42), vec2f(0.8, W2 - 0.08))) {
      m = VehicleMat(vec3f(0.9), 0.1, 0.0, 1.0, 0.0, vec3f(1.0, 0.97, 0.9) * (30.0 * head));
    }
    if (rear && box2(vec2f(p.y, az), vec2f(0.72, W2 - 0.36), vec2f(0.92, W2 - 0.05))) {
      m = VehicleMat(vec3f(0.3, 0.02, 0.02), 0.15, 0.0, 1.0, 0.0, tail * (2.5 * night + 10.0 * brake));
    }
    return m;
  }
  // Buses and trolleybuses: skirt, window band with pillars, white roof, raked windscreen and LED sign.
  let bandLo = 1.05;
  let bandHi = H - 0.38;
  if (p.y < 0.45) { m = VehicleMat(vec3f(0.04), 0.65, 0.0, 0.0, 0.0, vec3f(0.0)); }
  if (n.y > 0.6 && p.y > H - 0.05) { m = VehicleMat(vec3f(0.62), 0.5, 0.0, 0.4, 0.0, vec3f(0.0)); }
  // Warm interior light behind the glass at night, a little uneven from window to window.
  let bay = floor((p.x + 0.3) / 1.45);
  let interior = warm * (night * (1.1 + 0.5 * hash11(bay + seed * 7.0)));
  if (side && p.y > bandLo && p.y < bandHi) {
    let pillar = fract((p.x + 0.3) / 1.45) < 0.08 || abs(p.x) > L2 - 0.12;
    if (!pillar) {
      m = VehicleMat(vec3f(0.01), 0.04, 0.0, 0.0, 1.0, interior);
    } else {
      m = VehicleMat(vec3f(0.02), 0.3, 0.0, 0.6, 0.0, vec3f(0.0));
    }
  }
  if (front) {
    if (p.y > 0.95 && p.y < H - 0.42 && az < W2 - 0.08) {
      m = VehicleMat(vec3f(0.01), 0.04, 0.0, 0.0, 1.0, interior * 0.6);
    }
    if (p.y >= H - 0.4 && p.y < H - 0.1 && az < W2 - 0.3) {
      // Amber LED destination sign: a 6 cm dot grid, lit day and night.
      let dots = step(0.35, fract(p.z / 0.06)) * step(0.35, fract(p.y / 0.06));
      m = VehicleMat(vec3f(0.02), 0.2, 0.0, 0.0, 0.0, vec3f(1.0, 0.55, 0.08) * (1.5 + 4.0 * night) * (0.25 + dots));
    }
    if (box2(vec2f(p.y, az), vec2f(0.42, W2 - 0.55), vec2f(0.7, W2 - 0.12))) {
      m = VehicleMat(vec3f(0.9), 0.1, 0.0, 1.0, 0.0, vec3f(1.0, 0.97, 0.9) * (30.0 * head));
    }
  }
  if (rear) {
    if (p.y > 1.5 && p.y < H - 0.5 && az < W2 - 0.3) {
      m = VehicleMat(vec3f(0.01), 0.05, 0.0, 0.0, 1.0, interior * 0.5);
    }
    if (box2(vec2f(p.y, az), vec2f(0.5, W2 - 0.22), vec2f(1.3, W2 - 0.04))) {
      m = VehicleMat(vec3f(0.3, 0.02, 0.02), 0.15, 0.0, 1.0, 0.0, tail * (2.5 * night + 10.0 * brake));
    }
  }
  return m;
}

fn ggx(nh: f32, a2: f32) -> f32 {
  let d = nh * nh * (a2 - 1.0) + 1.0;
  return a2 / (3.14159265 * d * d);
}

fn smithVis(nl: f32, nv: f32, a2: f32) -> f32 {
  return 0.5 / (nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2));
}

fn octEncode(n: vec3f) -> vec2f {
  let p = n.xy / (abs(n.x) + abs(n.y) + abs(n.z));
  let w = (1.0 - abs(p.yx)) * select(vec2f(-1.0), vec2f(1.0), p >= vec2f(0.0));
  return select(w, p, n.z >= 0.0);
}

fn motionOf(currNj: vec4f, prevNj: vec4f) -> vec2f {
  let a = currNj.xy / max(currNj.w, 1e-6) * vec2f(0.5, -0.5);
  let b = prevNj.xy / max(prevNj.w, 1e-6) * vec2f(0.5, -0.5);
  return a - b;
}

@fragment
fn vehicleFs(i: VehicleOut, @builtin(front_facing) facing: bool) -> VehicleTargets {
  let inst = vehicles[i.inst];
  let lnrm = normalize(i.lnrm) * select(-1.0, 1.0, facing);
  let n = normalize(i.nrm) * select(-1.0, 1.0, facing);
  let m = vehicleMaterial(inst, i.part, i.local, lnrm);
  let v = normalize(-i.posCam);
  let nv = max(dot(n, v), 1e-3);
  let r = reflect(-v, n);

  // Ground occlusion: the road under the vehicle and the wheel wells darken the lower body.
  let occl = select(clamp(0.45 + i.local.y / max(inst.dims.y * 0.7, 0.5), 0.0, 1.0), 0.25, lnrm.y < -0.5);

  let f0 = mix(vec3f(0.04), m.albedo, m.metal);
  let a = max(m.rough * m.rough, 0.003);
  let a2 = a * a;
  let diffuse = m.albedo * (1.0 - m.metal) * (1.0 / 3.14159265);

  // Sun.
  let l = normalize(frame.sunDir.xyz);
  let nl = dot(n, l);
  var color = vec3f(0.0);
  if (nl > 0.0 && frame.sunDir.w > 0.0) {
    let depthVS = (frame.viewProj * vec4f(i.posCam, 1.0)).w;
    let vis = sunShadow(i.posCam, n, depthVS);
    let e = frame.sunColor.rgb * (frame.sunDir.w * nl * vis);
    let hv = normalize(l + v);
    let nh = max(dot(n, hv), 0.0);
    let vh = max(dot(v, hv), 0.0);
    let fr = f0 + (vec3f(1.0) - f0) * pow(1.0 - vh, 5.0);
    var lit = ((vec3f(1.0) - fr) * diffuse + fr * (ggx(nh, a2) * smithVis(nl, nv, a2))) * e;
    if (m.coat > 0.0) {
      // Clearcoat: a thin 0.04 F0 layer at roughness 0.12 over the base, which keeps what the coat lets through.
      let ca2 = 0.0144 * 0.0144;
      let fc = (0.04 + 0.96 * pow(1.0 - vh, 5.0)) * m.coat;
      lit = lit * (1.0 - fc) + e * (fc * ggx(nh, ca2) * smithVis(nl, nv, ca2));
    }
    color += lit;
  }

  // Sky: diffuse irradiance and a reflection of the sky in the reflected direction (coat and glass).
  let skyN = skyAmbient(n);
  let skyR = skyAmbient(r) * (1.0 / 3.14159265);
  let fv = f0 + (vec3f(1.0) - f0) * pow(1.0 - nv, 5.0);
  color += diffuse * skyN * occl;
  color += fv * skyR * (1.0 - m.rough) * occl;
  let coatEnv = (0.04 + 0.96 * pow(1.0 - nv, 5.0)) * max(m.coat, m.glass);
  color += coatEnv * skyR * occl;

  // Street lamps and other vehicles' headlights.
  color += localLights(i.posCam, n, v, Surface(m.albedo, m.rough, f0, m.metal), i.clip);

  color = aerial(i.posCam, color + m.emissive);

  var o : VehicleTargets;
  o.color = vec4f(color, 1.0);
  o.motion = vec4f(motionOf(i.currNj, i.prevNj), 0.0, 1.0);
  o.normal = vec4f(octEncode(n) * 0.5 + 0.5, m.rough, 1.0);
  return o;
}

// Shadow caster into cascades 0-1: current transform only, pushed a little away from the sun.
@vertex
fn vehicleShadowVs(v: VehicleIn, @builtin(instance_index) ii: u32) -> @builtin(position) vec4f {
  let inst = vehicles[ii];
  let p = affine(inst.c0, inst.c1, inst.c2, vec4f(v.position, 1.0));
  let n = vehicleNormal(inst, v.normal);
  let slope = 1.0 - abs(dot(n, transitCaster.sunDir.xyz));
  let q = p - n * (transitCaster.sunDir.w * slope) - transitCaster.sunDir.xyz * transitCaster.bias.x;
  return transitCaster.viewProj * vec4f(q, 1.0);
}
