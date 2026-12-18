// Fog pass (ARCH1 4, bead P4-11): volumetric mist, haze and shadowed sun shafts in a 160x90x48 froxel grid.
// Composed after common.wgsl, sky-sample.wgsl and shadow-sample.wgsl (group 0 frame and sky LUTs, group 2 sun
// shadows and clustered lamps). Group 3 is this pass's own; passes/fog.js packFogParams() is the only writer
// of FogParams.
//
// Froxel x, y follow screen uv (y down). Froxel z is exponential in view depth (clip w, metres):
//   depth(z) = near * exp(z / 48 * ln(far / near)),  z in slices, so slice i spans depth(i)..depth(i + 1).
// The same mapping is written in fog.js (sliceDepth, depthSlice).
//
// injectMain     one thread per froxel: medium density at a slice position jittered each frame, sun light
//                through the shadow cascades with a Henyey-Greenstein phase, moon, sky ambient and clustered
//                lamps, then a blend with last frame's volume reprojected through prevViewProj. The jitter
//                and the blend integrate each slice over ~10 frames, so slices show no banding.
//                Output: rgb = in-scattered radiance per metre (sigma_s * L), a = extinction sigma_t (1/m).
// accumulateMain one thread per froxel column: front-to-back Beer-Lambert march over the 48 slices with the
//                energy-conserving slice integral (Hillaire 2015). Output at slice i: light scattered towards
//                the eye up to the far edge of slice i (rgb) and the transmittance to that edge (a).
// applySkyFs     fullscreen, before opaque draws: every pixel takes the whole froxel range (the sky dome).
// applySceneFs   fullscreen, after the scene drew: pixels with depth take the volume at their view depth; sky
//                pixels (reverse-Z depth 0) are rejected, the sky composite already fogged them.
// Both composites blend hdr = hdr * T + inscatter (src one, dst src-alpha).

const FOG_PI = 3.14159265;
const FOG_GRID = vec3u(160u, 90u, 48u);
const FOG_SLICES = 48.0;
const FOG_MAX_LAMPS = 16u;
// Atmosphere radii and transmittance LUT size of sky.wgsl (Bruneton (r, mu) mapping), for the sun colour.
const FOG_R_GROUND = 6360.0;
const FOG_R_TOP = 6460.0;
const FOG_TRANSMITTANCE_SIZE = vec2f(256.0, 64.0);

struct FogParams {
  sun     : vec4f,   // xyz towards the sun, w = sun irradiance at the top of the air (sky units), 0 below the horizon
  moon    : vec4f,   // xyz towards the moon, w = moon irradiance
  medium  : vec4f,   // x haze sigma at y = 0 (1/m), y haze scale height (m), z mist sigma at the mist base (1/m), w mist scale height (m)
  shape   : vec4f,   // x mist base (world y, m), y mist patchiness 0..1, zw wind (m/s, world x and z)
  scatter : vec4f,   // x sun phase g, y single-scattering albedo, z sky ambient scale, w lamp scale
  grid    : vec4f,   // x near (m), y far (m), z ln(far / near), w slice jitter 0..1 this frame
  history : vec4f,   // xyz camera move since last frame (m, world), w history weight (0 = reset)
  misc    : vec4f,   // x seconds (wind drift), y camera altitude (km), z lamp phase g, w unused
}

@group(3) @binding(0) var<uniform> fog : FogParams;
@group(3) @binding(1) var froxelHistory : texture_3d<f32>;
@group(3) @binding(2) var froxelOut : texture_storage_3d<rgba16float, write>;
@group(3) @binding(3) var froxelIn : texture_3d<f32>;
@group(3) @binding(4) var integratedOut : texture_storage_3d<rgba16float, write>;
@group(3) @binding(5) var integrated : texture_3d<f32>;
@group(3) @binding(6) var sceneDepth : texture_depth_2d;

// Per workgroup: sun and moon irradiance after the air, and the mean sky radiance (all constant per frame).
var<workgroup> sharedLight : array<vec3f, 3>;

fn sliceDepth(z: f32) -> f32 {
  return fog.grid.x * exp(z / FOG_SLICES * fog.grid.z);
}

fn depthSlice(depth: f32) -> f32 {
  return log(max(depth, 1e-4) / fog.grid.x) / fog.grid.z * FOG_SLICES;
}

// Camera-relative ray through screen uv (y down), scaled so its clip w (view depth) is 1.
// invViewProj maps the near plane (reverse-Z depth 1) to (p, 1) / w_near, so h.xyz = p / w_near.
fn froxelRay(uv: vec2f) -> vec3f {
  let h = frame.invViewProj * vec4f(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
  return h.xyz;
}

fn fogTransmittance(r: f32, mu: f32) -> vec3f {
  let H = sqrt(FOG_R_TOP * FOG_R_TOP - FOG_R_GROUND * FOG_R_GROUND);
  let rho = sqrt(max(r * r - FOG_R_GROUND * FOG_R_GROUND, 0.0));
  let disc = r * r * (mu * mu - 1.0) + FOG_R_TOP * FOG_R_TOP;
  let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
  let dMin = FOG_R_TOP - r;
  let dMax = rho + H;
  let uv = vec2f((d - dMin) / (dMax - dMin), rho / H);
  let texel = uv * (FOG_TRANSMITTANCE_SIZE - 1.0) / FOG_TRANSMITTANCE_SIZE + 0.5 / FOG_TRANSMITTANCE_SIZE;
  return textureSampleLevel(transmittanceLut, clampSampler, texel, 0.0).rgb;
}

// Henyey-Greenstein, normalised over the sphere. c = cosine between the light's travel and the eye ray's reverse.
fn henyeyGreenstein(c: f32, g: f32) -> f32 {
  let k = 1.0 + g * g - 2.0 * g * c;
  return (1.0 - g * g) / (4.0 * FOG_PI * k * sqrt(k));
}

// Forward lobe plus a weak back lobe: shafts flare towards the sun and stay faintly visible with it behind.
fn fogPhase(c: f32, g: f32) -> f32 {
  return mix(henyeyGreenstein(c, g), henyeyGreenstein(c, -0.25), 0.12);
}

fn fogHash(p: vec3i) -> f32 {
  var v = bitcast<vec3u>(p) * 1664525u + 1013904223u;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v = v ^ (v >> vec3u(16u));
  v.x += v.y * v.z;
  return f32(v.x) * (1.0 / 4294967295.0);
}

fn valueNoise(p: vec3f) -> f32 {
  let i = vec3i(floor(p));
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let x00 = mix(fogHash(i), fogHash(i + vec3i(1, 0, 0)), u.x);
  let x10 = mix(fogHash(i + vec3i(0, 1, 0)), fogHash(i + vec3i(1, 1, 0)), u.x);
  let x01 = mix(fogHash(i + vec3i(0, 0, 1)), fogHash(i + vec3i(1, 0, 1)), u.x);
  let x11 = mix(fogHash(i + vec3i(0, 1, 1)), fogHash(i + vec3i(1, 1, 1)), u.x);
  return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

// Extinction (1/m) at a world point: a thin haze with a scale height of a few hundred metres, plus river mist
// that pools in the low Neris valley, thins within tens of metres above the mist base and drifts in patches
// with the wind.
fn fogDensity(world: vec3f) -> f32 {
  let haze = fog.medium.x * exp(-max(world.y, 0.0) / fog.medium.y);
  let mistBase = fog.medium.z * exp(-max(world.y - fog.shape.x, 0.0) / fog.medium.w);
  if (mistBase <= haze * 0.02) {
    return haze;
  }
  let drift = world - vec3f(fog.shape.z, 0.0, fog.shape.w) * fog.misc.x;
  let n = 0.62 * valueNoise(drift * vec3f(0.021, 0.08, 0.021)) + 0.38 * valueNoise(drift * 0.059 + 17.3);
  let patches = max(1.0 + fog.shape.y * (2.6 * n - 1.3), 0.0);
  return haze + mistBase * patches;
}

// Light the clustered street lamps scatter at posCam (radiance per unit sigma_s). The cells and the light list
// come from last frame's clusters dispatch (clusters runs after fog), so light positions shift by the camera move.
fn lampLight(posCam: vec3f, dir: vec3f, uv: vec2f, depth: f32) -> vec3f {
  let grid = frame.clusters;
  if (grid.x == 0u || grid.y == 0u || grid.z == 0u) { return vec3f(0.0); }
  let tile = vec2u(uv * frame.screen.xy / f32(CLUSTER_TILE_PX));
  if (tile.x >= grid.x || tile.y >= grid.y) { return vec3f(0.0); }
  let slice = u32(clamp(log(max(depth, 1e-4)) * frame.clusterZ.x + frame.clusterZ.y, 0.0, f32(grid.z - 1u)));
  let cell = clusterCells[(slice * grid.y + tile.y) * grid.x + tile.x];
  let count = min(cell.count, FOG_MAX_LAMPS);
  // Linear Rec.709 by colour class (engine/lights.js COLOR_CLASSES, same table as cluster-sample.wgsl).
  let palette = array<vec3f, 16>(
    vec3f(2.5226, 0.6463, 0.0200), vec3f(2.3126, 0.7041, 0.0657), vec3f(1.9296, 0.8051, 0.1930),
    vec3f(1.7668, 0.8455, 0.2727), vec3f(1.5636, 0.8925, 0.4050), vec3f(1.4148, 0.9238, 0.5334),
    vec3f(1.2123, 0.9608, 0.7630), vec3f(1.0426, 0.9838, 1.0351), vec3f(1.7668, 0.8455, 0.2727),
    vec3f(1.4148, 0.9238, 0.5334), vec3f(1.1432, 0.9713, 0.8627), vec3f(4.7037, 0.0000, 0.0000),
    vec3f(2.6433, 0.6125, 0.0000), vec3f(1.4148, 0.9238, 0.5334), vec3f(1.4148, 0.9238, 0.5334),
    vec3f(1.4148, 0.9238, 0.5334));
  var sum = vec3f(0.0);
  for (var k = 0u; k < count; k++) {
    let e = cell.offset + k;
    let light = lights[(clusterLightIndices[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu];
    let range = f32((light.packed >> 16u) & 0xffu) * 0.25;
    let fromLight = posCam - (light.pos - fog.history.xyz);
    let d2 = dot(fromLight, fromLight);
    if (d2 >= range * range) { continue; }
    let l = fromLight * inverseSqrt(max(d2, 1e-8));
    let classId = light.packed & 0xfu;
    let up = classId == 8u || classId == 9u;
    let c = select(-l.y, l.y, up);
    let ySpot = select(smoothstep(0.0, 0.55, c), smoothstep(0.45, 0.8, c), up);
    let isVehSpot = (light.packed & (LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT)) == (LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT);
    let yawCode = ((light.packed >> 26u) & 0x3cu) | ((light.packed >> 25u) & 0x2u) | ((light.packed >> 24u) & 0x1u);
    let yawAngle = f32(yawCode) * (6.2831853 / 64.0);
    let beamDir = vec3f(cos(yawAngle) * 0.988, -0.154, sin(yawAngle) * 0.988);
    let headSpot = smoothstep(0.70, 0.95, dot(l, beamDir));
    let spot = select(1.0, select(ySpot, headSpot, isVehSpot), (light.packed & LIGHT_FLAG_SPOT) != 0u);
    let w = saturate(1.0 - (d2 * d2) / (range * range * range * range));
    let code = (light.packed >> 4u) & 0xfffu;
    let irradiance = exp2((f32(code) - 2048.0) / 128.0) * w * w / max(d2, 0.25) * spot;
    sum += palette[classId] * (irradiance * henyeyGreenstein(dot(l, -dir), fog.misc.z));
  }
  return sum;
}

@compute @workgroup_size(8, 8, 1)
fn injectMain(@builtin(global_invocation_id) id: vec3u, @builtin(local_invocation_index) lane: u32) {
  if (lane == 0u) {
    let r = FOG_R_GROUND + fog.misc.y;
    sharedLight[0] = fog.sun.w * fogTransmittance(r, fog.sun.y);
    sharedLight[1] = fog.moon.w * fogTransmittance(r, fog.moon.y);
    // Mean sky radiance over the sphere: irradiance up + down = 2 pi L for a uniform sky.
    sharedLight[2] = (skyAmbient(vec3f(0.0, 1.0, 0.0)) + skyAmbient(vec3f(0.0, -1.0, 0.0))) * (fog.scatter.z / (2.0 * FOG_PI));
  }
  workgroupBarrier();
  if (any(id >= FOG_GRID)) { return; }

  let uv = (vec2f(id.xy) + 0.5) / vec2f(FOG_GRID.xy);
  let ray = froxelRay(uv);
  let dir = normalize(ray);
  let depth = sliceDepth(f32(id.z) + fog.grid.w);
  let posCam = ray * depth;
  let world = frame.cameraWorldHi.xyz + (frame.cameraWorldLo.xyz + posCam);
  let sigmaT = fogDensity(world);

  var light = sharedLight[2];
  if (fog.sun.w > 0.0) {
    light += sharedLight[0] * (fogPhase(dot(dir, fog.sun.xyz), fog.scatter.x) * sunShadow(posCam, fog.sun.xyz, depth));
  }
  if (fog.moon.w > 0.0) {
    light += sharedLight[1] * fogPhase(dot(dir, fog.moon.xyz), fog.scatter.x * 0.6);
  }
  if (fog.scatter.w > 0.0) {
    light += lampLight(posCam, dir, uv, depth) * fog.scatter.w;
  }
  var value = vec4f(light * (sigmaT * fog.scatter.y), sigmaT);

  // Last frame's volume at this froxel's centre: move into last frame's camera space, project, find the slice.
  if (fog.history.w > 0.0) {
    let centre = ray * sliceDepth(f32(id.z) + 0.5) + fog.history.xyz;
    let clip = frame.prevViewProj * vec4f(centre, 1.0);
    if (clip.w > fog.grid.x) {
      let prevUv = vec2f(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
      let prevZ = depthSlice(clip.w) / FOG_SLICES;
      if (all(prevUv >= vec2f(0.0)) && all(prevUv <= vec2f(1.0)) && prevZ <= 1.0) {
        let prev = textureSampleLevel(froxelHistory, clampSampler, vec3f(prevUv, prevZ), 0.0);
        value = mix(value, prev, fog.history.w);
      }
    }
  }
  textureStore(froxelOut, id, value);
}

@compute @workgroup_size(8, 8, 1)
fn accumulateMain(@builtin(global_invocation_id) id: vec3u) {
  if (any(id.xy >= FOG_GRID.xy)) { return; }
  let uv = (vec2f(id.xy) + 0.5) / vec2f(FOG_GRID.xy);
  let metresPerDepth = length(froxelRay(uv));   // ray length per metre of view depth
  var scattered = vec3f(0.0);
  var transmittance = 1.0;
  var near = sliceDepth(0.0);
  for (var z = 0u; z < FOG_GRID.z; z++) {
    let far = sliceDepth(f32(z + 1u));
    let s = textureLoad(froxelIn, vec3u(id.xy, z), 0);
    let sigma = max(s.a, 1e-8);
    let sliceT = exp(-sigma * (far - near) * metresPerDepth);
    scattered += transmittance * s.rgb * ((1.0 - sliceT) / sigma);
    transmittance *= sliceT;
    textureStore(integratedOut, vec3u(id.xy, z), vec4f(scattered, transmittance));
    near = far;
  }
}

struct FogVsOut {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
}

@vertex
fn applyVs(@builtin(vertex_index) i: u32) -> FogVsOut {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return FogVsOut(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

// Integrated fog at screen uv and view depth: rgb = in-scatter, a = transmittance. Texel z = i holds the
// integral to the far edge of slice i, so continuous slice s reads at (s - 0.5) / 48; the first slice fades in.
fn fogAt(uv: vec2f, depth: f32) -> vec4f {
  let s = depthSlice(depth);
  let z = clamp((s - 0.5) / FOG_SLICES, 0.5 / FOG_SLICES, 1.0 - 0.5 / FOG_SLICES);
  let v = textureSampleLevel(integrated, clampSampler, vec3f(uv, z), 0.0);
  return mix(vec4f(0.0, 0.0, 0.0, 1.0), v, saturate(s));
}

@fragment
fn applySkyFs(v: FogVsOut) -> @location(0) vec4f {
  return fogAt(v.uv, fog.grid.y);
}

@fragment
fn applySceneFs(v: FogVsOut) -> @location(0) vec4f {
  let d = textureLoad(sceneDepth, vec2i(v.pos.xy), 0);
  if (d <= 0.0) { discard; }
  let h = frame.invViewProj * vec4f(v.uv.x * 2.0 - 1.0, 1.0 - v.uv.y * 2.0, d, 1.0);
  return fogAt(v.uv, 1.0 / max(h.w, 1e-8));
}
