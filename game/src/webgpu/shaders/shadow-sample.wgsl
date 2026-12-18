// Sun shadow lookup for lit shaders (ARCH1 3.9). Composed after common.wgsl by engine/shader-lib.js.
// posCam is camera-relative (metres), nrm the world normal, depthVS the positive view depth (metres).
// Returns sun visibility in [0, 1].
//
// passes/shadows.js writes `cascades` each frame: 3 camera-relative orthographic matrices (reverse-Z, 1 =
// nearest the sun), the far split of each cascade in view metres and the world size of one texel. Splits of
// 0 mean no sun shadows this frame (night, or the shadows pass is off), so the stub answer 1.0 comes back.
//
// Cascade i covers view depth up to splits[i]. In its last 10 % a pixel reads cascade i + 1 instead, with a
// probability that rises across the band; past cascade 2 that "next cascade" is fully lit. TAA averages the
// dither into a smooth cross-fade, so no seam or hard edge shows at any split, and each pixel reads one cascade.
// Each lookup offsets the receiver along its normal by 1 texel (2 at grazing sun) and towards the sun by a
// quarter texel, then takes 10 Vogel-disk taps of the hardware 2x2 comparison filter, rotated per pixel and per
// frame by interleaved gradient noise. The disk spans about 0.25 m in the world (at least 1 texel), so the
// penumbra width matches across cascades and TAA resolves the noise into a smooth edge.
// The file declares only this function, with no var or const lines (tests/webgpu-graph.test.js), so the
// cascade pick is a select chain and the 10 taps are unrolled.

fn sunShadow(posCam: vec3f, nrm: vec3f, depthVS: f32) -> f32 {
  let far = cascades.splits.z;
  if (far <= 0.0 || depthVS >= far) {
    return 1.0;
  }
  let c = select(select(2u, 1u, depthVS < cascades.splits.y), 0u, depthVS < cascades.splits.x);
  let split = cascades.splits[c];
  let fadeStart = split * 0.9;
  let fade = clamp((depthVS - fadeStart) / max(split - fadeStart, 1e-3), 0.0, 1.0);

  // Interleaved gradient noise (Jimenez 2014) on the pixel this point lands on, stepped each frame for TAA.
  let clip = frame.viewProjNoJitter * vec4f(posCam, 1.0);
  let pixel = (clip.xy / max(clip.w, 1e-6) * vec2f(0.5, -0.5) + 0.5) * frame.screen.xy;
  let seed = floor(pixel) + f32(frame.frameIndex % 64u) * 5.588238;
  let angle = 6.2831853 * fract(52.9829189 * fract(dot(seed, vec2f(0.06711056, 0.00583715))));
  let dither = fract(52.9829189 * fract(dot(seed + vec2f(17.0, 43.0), vec2f(0.06711056, 0.00583715))));

  let ci = c + select(0u, 1u, dither < fade);
  if (ci >= 3u) {
    return 1.0;
  }
  let l = normalize(frame.sunDir.xyz);
  let grazing = 1.0 - clamp(abs(dot(nrm, l)), 0.0, 1.0);
  let texel = cascades.texelSize[ci];
  let p = posCam + nrm * (texel * (1.0 + grazing)) + l * (texel * 0.25);
  let s = cascades.viewProj[ci] * vec4f(p, 1.0);
  let uv = s.xy * vec2f(0.5, -0.5) + 0.5;
  let depthRef = s.z;
  if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0)) || depthRef > 1.0) {
    return 1.0;
  }
  // Disk radius in uv units, rotated by the noise angle.
  let radius = clamp(0.25 / texel, 1.0, 3.0) / f32(textureDimensions(shadowCascades).x);
  let r = mat2x2f(vec2f(cos(angle), sin(angle)), vec2f(-sin(angle), cos(angle))) * radius;
  let layer = i32(ci);
  let lit = textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(0.2236, 0.0000), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(-0.2856, 0.2616), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(0.0437, -0.4981), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(0.3600, 0.4695), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(-0.6606, -0.1168), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(0.6257, -0.3980), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(-0.2093, 0.7786), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(-0.3992, -0.7686), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(0.8660, 0.3163), layer, depthRef)
    + textureSampleCompareLevel(shadowCascades, shadowSampler, uv + r * vec2f(-0.9009, 0.3719), layer, depthRef);
  return lit * 0.1;
}
