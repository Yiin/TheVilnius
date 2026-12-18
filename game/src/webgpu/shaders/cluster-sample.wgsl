// Clustered local lights for lit shaders (ARCH1 3.7, 3.9). Composed after common.wgsl by engine/shader-lib.js.
// posCam is camera-relative (metres), nrm the world normal, v the unit vector to the eye, mat the shaded
// surface (struct Surface from material.wgsl), frag the fragment @builtin(position). Returns radiance added.
//
// passes/clusters.js fills group 2: `lights` (the visible list, camera-relative, already dimmed by the lamp
// power), `clusterCells` and `clusterLightIndices` (u16 pairs). The cell is the 32 px tile under `frag` and the
// log depth slice of the view depth (frame.clusterZ). Each light is a windowed inverse-square point light
// (Karis 2013) with a cut-off spot profile along world Y, shaded with Lambert diffuse and GGX specular.
// By day the pass leaves every cell empty, so this returns 0 after one load.
//
// The file holds this one function and no module-scope declarations (tests/webgpu-graph.test.js), so the
// colour-class table lives inside it and mirrors COLOR_CLASSES in engine/lights.js (tests/webgpu-clusters.test.js
// checks both). Function-scope `var`s share a line with a `let` for the same reason.

fn localLights(posCam: vec3f, nrm: vec3f, v: vec3f, mat: Surface, frag: vec4f) -> vec3f {
  let grid = frame.clusters;
  let depth = (frame.viewProj * vec4f(posCam, 1.0)).w;
  let tile = vec2u(max(frag.xy, vec2f(0.0)) / f32(CLUSTER_TILE_PX));
  let slice = u32(clamp(log(max(depth, 1e-4)) * frame.clusterZ.x + frame.clusterZ.y, 0.0, f32(max(grid.z, 1u) - 1u)));
  if (depth <= 0.0 || tile.x >= grid.x || tile.y >= grid.y) { return vec3f(0.0); }
  let cell = clusterCells[(slice * grid.y + tile.y) * grid.x + tile.x];
  if (cell.count == 0u) { return vec3f(0.0); }

  // Linear Rec.709, luminance 1, by colour class (engine/lights.js COLOR_CLASSES).
  let palette = array<vec3f, 16>(
    vec3f(2.5226, 0.6463, 0.0200),  //  0 sodium 2000 K
    vec3f(2.3126, 0.7041, 0.0657),  //  1 sodium 2200 K
    vec3f(1.9296, 0.8051, 0.1930),  //  2 LED 2700 K
    vec3f(1.7668, 0.8455, 0.2727),  //  3 LED 3000 K
    vec3f(1.5636, 0.8925, 0.4050),  //  4 LED 3500 K
    vec3f(1.4148, 0.9238, 0.5334),  //  5 LED 4000 K
    vec3f(1.2123, 0.9608, 0.7630),  //  6 LED 5000 K
    vec3f(1.0426, 0.9838, 1.0351),  //  7 LED 6500 K
    vec3f(1.7668, 0.8455, 0.2727),  //  8 uplight 3000 K
    vec3f(1.4148, 0.9238, 0.5334),  //  9 floodlight 4000 K
    vec3f(1.1432, 0.9713, 0.8627),  // 10 headlight 5500 K
    vec3f(4.7037, 0.0000, 0.0000),  // 11 taillight
    vec3f(2.6433, 0.6125, 0.0000),  // 12 lantern 1900 K
    vec3f(1.4148, 0.9238, 0.5334),  // 13 neutral
    vec3f(1.4148, 0.9238, 0.5334),  // 14 neutral
    vec3f(1.4148, 0.9238, 0.5334)); // 15 neutral

  let n = normalize(nrm);
  let alpha = max(mat.roughness * mat.roughness, 0.002);
  let a2 = alpha * alpha;
  let nv = max(dot(n, v), 1e-4);
  let diffuseColor = mat.albedo * (1.0 - mat.metallic) * (1.0 / 3.14159265);
  let count = min(cell.count, CLUSTER_MAX_LIGHTS); var sum = vec3f(0.0);
  for (var k = 0u; k < count; k++) {
    let e = cell.offset + k;
    let light = lights[(clusterLightIndices[e >> 1u] >> ((e & 1u) * 16u)) & 0xffffu];
    let range = f32((light.packed >> 16u) & 0xffu) * 0.25;
    let toLight = light.pos - posCam;
    let d2 = dot(toLight, toLight);
    if (d2 >= range * range) { continue; }
    let l = toLight * inverseSqrt(max(d2, 1e-8));
    let nl = dot(n, l);
    if (nl <= 0.0) { continue; }

    // Windowed inverse square with softened luminaire core (prevents blown-out flares near poles/embankments).
    let w = saturate(1.0 - (d2 * d2) / (range * range * range * range));
    let code = (light.packed >> 4u) & 0xfffu;
    let classId = light.packed & 0xfu;
    // Spot profile: cut-off street optics pool warmly onto roads, floodlights aim up, and vehicle headlights
    // (LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT) cast a dipped forward cone along their 6-bit packed yaw.
    let up = classId == 8u || classId == 9u;
    let c = select(l.y, -l.y, up);
    let ySpot = select(smoothstep(0.16, 0.72, c), smoothstep(0.45, 0.8, c), up);
    let isVeh = (light.packed & LIGHT_FLAG_VEHICLE) != 0u;
    let isVehSpot = (light.packed & (LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT)) == (LIGHT_FLAG_VEHICLE | LIGHT_FLAG_SPOT);
    let yawCode = ((light.packed >> 26u) & 0x3cu) | ((light.packed >> 25u) & 0x2u) | ((light.packed >> 24u) & 0x1u);
    let yawAngle = f32(yawCode) * (6.2831853 / 64.0);
    let beamDir = vec3f(cos(yawAngle) * 0.988, -0.154, sin(yawAngle) * 0.988);
    let headSpot = smoothstep(0.70, 0.95, dot(-l, beamDir));
    let spot = select(1.0, select(ySpot, headSpot, isVehSpot), (light.packed & LIGHT_FLAG_SPOT) != 0u);
    let lampGain = select(0.32, 0.58, isVeh);
    let coreD2 = select(d2 + 4.5, max(d2, 0.5), isVeh);
    let radiant = exp2((f32(code) - 2048.0) / 128.0) * lampGain * w * w / coreD2 * spot;
    if (radiant <= 0.0) { continue; }

    let h = normalize(l + v);
    let nh = saturate(dot(n, h));
    let vh = saturate(dot(v, h));
    let omv = 1.0 - vh;
    let omv2 = omv * omv;
    let f = mat.f0 + (vec3f(1.0) - mat.f0) * (omv2 * omv2 * omv);
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let ndf = a2 / (3.14159265 * max(dd * dd, 1e-6));
    let vis = 0.5 / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 1e-5);
    let specTerm = min(ndf * vis, 6.0);
    sum += ((vec3f(1.0) - f) * diffuseColor + f * specTerm) * palette[classId] * (radiant * nl);
  }
  return sum;
}
