// Sky sampling for lit shaders (ARCH1 3.9, bead P3-02). Composed after common.wgsl by engine/shader-lib.js.
// Reads the LUTs passes/sky.js keeps in group 0 bindings 8-10. The contract allows these two functions only
// (no module-scope names), so the LUT mappings of sky.wgsl are written out inline:
//   planet radius 6360 km, camera altitude = max(camera y, 0) / 1000 + 0.15 km (sky.js skyAltitudeKm),
//   aerial depth range 40 km, aerial azimuth measured from frame.sunDir.xz (or +x when the sun is off).
// The sun's own transmittance is a direct read of transmittanceLut (Bruneton (r, mu) mapping in sky.wgsl).
// posCam is camera-relative (metres).

// Sky irradiance on a surface with world normal n (same units as the frame sun light; Lambert diffuse is
// albedo / pi * skyAmbient(n)). Eight sky-view taps: the zenith, six at 12 degrees elevation every 60 degrees
// of azimuth (sky-view u = k / 6), and the nadir, which sees the sunlit ground for the bounce from below.
// Weights integrate a uniform sky to pi (up) and pi / 2 (sideways).
fn skyAmbient(n: vec3f) -> vec3f {
  let pi = 3.14159265;
  let r = 6360.0 + max(frame.cameraWorldHi.y + frame.cameraWorldLo.y, 0.0) * 0.001 + 0.15;
  let horizon = pi - acos(clamp(6360.0 / r, -1.0, 1.0));
  let ring = 0.5 * (1.0 - sqrt(max(1.0 - acos(0.208) / horizon, 0.0)));
  let size = vec2f(textureDimensions(skyViewLut));
  let s = (size - 1.0) / size;
  let o = 0.5 / size;
  return textureSampleLevel(skyViewLut, clampSampler, vec2f(0.0, 0.0) * s + o, 0.0).rgb * 2.14 * max(n.y, 0.0)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(0.0, 1.0) * s + o, 0.0).rgb * pi * (0.5 - 0.5 * n.y)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(0.0 / 6.0, ring) * s + o, 0.0).rgb * 0.803 * max(dot(n, vec3f(0.978, 0.208, 0.0)), 0.0)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(1.0 / 6.0, ring) * s + o, 0.0).rgb * 0.803 * max(dot(n, vec3f(0.489, 0.208, 0.847)), 0.0)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(2.0 / 6.0, ring) * s + o, 0.0).rgb * 0.803 * max(dot(n, vec3f(-0.489, 0.208, 0.847)), 0.0)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(3.0 / 6.0, ring) * s + o, 0.0).rgb * 0.803 * max(dot(n, vec3f(-0.978, 0.208, 0.0)), 0.0)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(4.0 / 6.0, ring) * s + o, 0.0).rgb * 0.803 * max(dot(n, vec3f(-0.489, 0.208, -0.847)), 0.0)
    + textureSampleLevel(skyViewLut, clampSampler, vec2f(5.0 / 6.0, ring) * s + o, 0.0).rgb * 0.803 * max(dot(n, vec3f(0.489, 0.208, -0.847)), 0.0);
}

// Aerial perspective: attenuate `color` by the air between the camera and posCam and add the light the
// air scatters in (sun, moon, multiple scattering and city skyglow).
fn aerial(posCam: vec3f, color: vec3f) -> vec3f {
  let pi = 3.14159265;
  let dist = length(posCam);
  if (dist < 0.01) { return color; }
  let rd = posCam / dist;
  let sunFlat = frame.sunDir.xz;
  let front = select(vec2f(1.0, 0.0), sunFlat * inverseSqrt(max(dot(sunFlat, sunFlat), 1e-12)), dot(sunFlat, sunFlat) > 1e-8);
  let flatLen = length(rd.xz);
  let delta = select(0.0, acos(clamp(dot(rd.xz / max(flatLen, 1e-6), front), -1.0, 1.0)), flatLen > 1e-6);
  let elevation = asin(clamp(rd.y, -1.0, 1.0));
  let u = sqrt(delta / pi);
  let v = 0.5 + 0.5 * sign(elevation) * sqrt(abs(elevation) / (0.5 * pi));
  let w = sqrt(min(dist * 0.001 / 40.0, 1.0));
  let uvw = vec3f(vec2f(u, v) * (31.0 / 32.0) + 0.5 / 32.0, w - 0.5 / 32.0);
  let air = textureSampleLevel(aerialLut, clampSampler, uvw, 0.0);
  return mix(color, color * air.a + air.rgb, clamp(w * 32.0, 0.0, 1.0));
}
