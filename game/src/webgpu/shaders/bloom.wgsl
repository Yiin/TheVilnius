// Bloom chain (ARCH1 4, pass "post", bead P3-06). Composed after the post structs header from
// passes/post.js (Exposure). Three compute entry points over a quarter-resolution mip chain:
//
//   prefilter  resolved HDR -> down mip 0 (1/4): exact 4x4 box from 4 bilinear taps, Karis average
//              (each tap weighted 1 / (1 + exposed luma)) so one hot pixel cannot flash, then a soft-knee
//              threshold on exposed luminance so daylight stays clean and lamps, headlights and glints bloom.
//   down       mip i -> mip i + 1 (1/8, 1/16, 1/32): 13-tap dual filter (weights sum to 1, energy kept).
//   up         up[i] = down[i] + tent3x3(up[i + 1]); the coarsest level reads down mip 3 directly.
//
// Values stay in scene-linear radiance (before exposure); tonemap.wgsl adds up[0] / BLOOM_LEVELS.

@group(0) @binding(1) var bloomSrc : texture_2d<f32>;    // resolved HDR (prefilter) or one source mip
@group(0) @binding(2) var bloomBase : texture_2d<f32>;   // up: the down mip at the destination level
@group(0) @binding(3) var bloomDst : texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var linearClamp : sampler;
@group(0) @binding(5) var<storage, read> exposure : Exposure;

const BLOOM_THRESHOLD : f32 = 2.2;   // exposed luminance where cinematic bloom starts in full
const BLOOM_KNEE      : f32 = 0.6;   // soft ramp width below the threshold
const BLOOM_CAP       : f32 = 8.0;   // soft compression ceiling on exposed excess so lamps stay tight halos

fn bloomLuma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

fn tap(uv: vec2f) -> vec3f {
  let c = textureSampleLevel(bloomSrc, linearClamp, uv, 0.0).rgb;
  return select(vec3f(0.0), max(c, vec3f(0.0)), all(c == c));
}

@compute @workgroup_size(8, 8)
fn prefilter(@builtin(global_invocation_id) gid: vec3u) {
  let dst = textureDimensions(bloomDst);
  if (gid.x >= dst.x || gid.y >= dst.y) { return; }
  let texel = 1.0 / vec2f(textureDimensions(bloomSrc));
  let corner = vec2f(gid.xy) * 4.0;
  let scale = exposure.scale;
  var sum = vec3f(0.0);
  var weight = 0.0;
  for (var i = 0u; i < 4u; i++) {
    // Each bilinear tap sits on a texel corner and averages a 2x2 block: four taps cover the 4x4 block.
    let at = corner + vec2f(f32(i & 1u) * 2.0 + 1.0, f32(i >> 1u) * 2.0 + 1.0);
    let c = tap(at * texel);
    let w = 1.0 / (1.0 + bloomLuma(c) * scale);
    sum += c * w;
    weight += w;
  }
  let c = sum / weight;
  let l = bloomLuma(c) * scale;
  let soft = clamp(l - BLOOM_THRESHOLD + BLOOM_KNEE, 0.0, 2.0 * BLOOM_KNEE);
  let excess = max(soft * soft / (4.0 * BLOOM_KNEE), l - BLOOM_THRESHOLD);
  let compressed = excess / (1.0 + excess / BLOOM_CAP);
  let keep = compressed / max(l, 1e-4);
  textureStore(bloomDst, gid.xy, vec4f(c * keep, 1.0));
}

@compute @workgroup_size(8, 8)
fn down(@builtin(global_invocation_id) gid: vec3u) {
  let dst = textureDimensions(bloomDst);
  if (gid.x >= dst.x || gid.y >= dst.y) { return; }
  let t = 1.0 / vec2f(textureDimensions(bloomSrc));
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dst);
  let e = tap(uv);
  let outer = tap(uv + vec2f(-2.0, -2.0) * t) + tap(uv + vec2f(2.0, -2.0) * t)
            + tap(uv + vec2f(-2.0, 2.0) * t) + tap(uv + vec2f(2.0, 2.0) * t);
  let cross = tap(uv + vec2f(0.0, -2.0) * t) + tap(uv + vec2f(-2.0, 0.0) * t)
            + tap(uv + vec2f(2.0, 0.0) * t) + tap(uv + vec2f(0.0, 2.0) * t);
  let inner = tap(uv + vec2f(-1.0, -1.0) * t) + tap(uv + vec2f(1.0, -1.0) * t)
            + tap(uv + vec2f(-1.0, 1.0) * t) + tap(uv + vec2f(1.0, 1.0) * t);
  let c = e * 0.125 + outer * 0.03125 + cross * 0.0625 + inner * 0.125;
  textureStore(bloomDst, gid.xy, vec4f(c, 1.0));
}

@compute @workgroup_size(8, 8)
fn up(@builtin(global_invocation_id) gid: vec3u) {
  let dst = textureDimensions(bloomDst);
  if (gid.x >= dst.x || gid.y >= dst.y) { return; }
  let t = 1.0 / vec2f(textureDimensions(bloomSrc));
  let uv = (vec2f(gid.xy) + 0.5) / vec2f(dst);
  var c = tap(uv) * 4.0;
  c += (tap(uv + vec2f(-t.x, 0.0)) + tap(uv + vec2f(t.x, 0.0)) + tap(uv + vec2f(0.0, -t.y)) + tap(uv + vec2f(0.0, t.y))) * 2.0;
  c += tap(uv - t) + tap(uv + t) + tap(uv + vec2f(t.x, -t.y)) + tap(uv + vec2f(-t.x, t.y));
  let base = textureLoad(bloomBase, vec2i(gid.xy), 0).rgb;
  textureStore(bloomDst, gid.xy, vec4f(base + c / 16.0, 1.0));
}
