// TAA resolve (ARCH1 4, pass "post", bead P3-06). Composed after common.wgsl (Frame at group 0) and the post
// structs header from passes/post.js (Post, Exposure). One thread per pixel.
//
// Inputs: this frame's jittered HDR, reverse-Z depth, motion (rg16float, unjittered uvCurrent - uvPrevious;
// exactly 0 = not written, so the pixel reprojects from depth and the camera matrices) and last frame's
// resolved history. History alpha holds the view distance (m) of the resolved pixel, so disocclusion
// compares depths without a second history texture.
//
// Steps: 3x3 closest-depth dilation, reprojection, 5-tap Catmull-Rom history fetch, YCoCg variance clip
// in a luma-compressed space (a hot glint cannot smear), depth and screen-edge rejection, and a blend weight
// that rises with motion and depth edges so wires and moving buses leave no trail.

@group(3) @binding(0) var<uniform> post : Post;
@group(3) @binding(1) var hdrIn : texture_2d<f32>;
@group(3) @binding(2) var depthIn : texture_depth_2d;
@group(3) @binding(3) var motionIn : texture_2d<f32>;
@group(3) @binding(4) var historyIn : texture_2d<f32>;
@group(3) @binding(5) var historyOut : texture_storage_2d<rgba16float, write>;
@group(3) @binding(6) var linearClamp : sampler;

const TAA_BLEND_STATIC : f32 = 0.07;     // current-frame weight on a still, converged pixel (about 16 samples)
const TAA_BLEND_MOVING : f32 = 0.22;     // weight at TAA_MOTION_PX of screen motion
const TAA_BLEND_EDGE   : f32 = 0.30;     // weight on a depth edge (wires, bus outlines, roof lines)
const TAA_MOTION_PX    : f32 = 6.0;
const TAA_GAMMA_STATIC : f32 = 1.25;     // variance clip box: mean +- gamma * sigma
const TAA_GAMMA_MOVING : f32 = 1.0;
const TAA_DEPTH_REJECT : vec2f = vec2f(0.02, 0.08);   // relative view-distance mismatch: keep .. drop
const TAA_SKY_M        : f32 = 60000.0;  // view distance stored for sky (fits rgba16float)

fn linearDistance(d: f32) -> f32 {
  // Reverse-Z infinite projection: depth = near / distance.
  return select(TAA_SKY_M, min(TAA_SKY_M, frame.clusterZ.z / d), d > 0.0);
}

fn luma(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

// Luma-compressed YCoCg: c / (1 + luma) bounds every sample below 1, so one sun glint cannot dominate.
fn toTaa(c: vec3f) -> vec3f {
  let k = c / (1.0 + luma(c));
  return vec3f(dot(k, vec3f(0.25, 0.5, 0.25)), dot(k, vec3f(0.5, 0.0, -0.5)), dot(k, vec3f(-0.25, 0.5, -0.25)));
}

fn fromTaa(y: vec3f) -> vec3f {
  let k = max(vec3f(0.0), vec3f(y.x + y.y - y.z, y.x + y.z, y.x - y.y - y.z));
  return k / max(1.0 - luma(k), 1e-4);
}

fn loadHdr(p: vec2i, last: vec2i) -> vec3f {
  let c = textureLoad(hdrIn, clamp(p, vec2i(0), last), 0).rgb;
  // NaN or negative from an upstream pass must never enter the history.
  return select(vec3f(0.0), max(c, vec3f(0.0)), all(c == c));
}

// History colour at uv, 5-tap bilinear Catmull-Rom (corners dropped), clamped to non-negative.
fn sampleHistory(uv: vec2f, size: vec2f) -> vec3f {
  let p = uv * size;
  let base = floor(p - 0.5) + 0.5;
  let f = p - base;
  let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
  let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
  let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
  let w3 = f * f * (-0.5 + 0.5 * f);
  let w12 = w1 + w2;
  let c = (base + w2 / w12) / size;
  let lo = (base - 1.0) / size;
  let hi = (base + 2.0) / size;
  var sum = textureSampleLevel(historyIn, linearClamp, c, 0.0).rgb * (w12.x * w12.y);
  sum += textureSampleLevel(historyIn, linearClamp, vec2f(lo.x, c.y), 0.0).rgb * (w0.x * w12.y);
  sum += textureSampleLevel(historyIn, linearClamp, vec2f(hi.x, c.y), 0.0).rgb * (w3.x * w12.y);
  sum += textureSampleLevel(historyIn, linearClamp, vec2f(c.x, lo.y), 0.0).rgb * (w12.x * w0.y);
  sum += textureSampleLevel(historyIn, linearClamp, vec2f(c.x, hi.y), 0.0).rgb * (w12.x * w3.y);
  let weight = w12.x * w12.y + w0.x * w12.y + w3.x * w12.y + w12.x * w0.y + w12.x * w3.y;
  return max(sum / weight, vec3f(0.0));
}

// Clip q toward the box centre until it lies inside the box (Playdead / Salvi variance clip).
fn clipToBox(q: vec3f, centre: vec3f, extent: vec3f) -> vec3f {
  let d = q - centre;
  let units = abs(d) / max(extent, vec3f(1e-5));
  let m = max(units.x, max(units.y, units.z));
  return select(q, centre + d / m, m > 1.0);
}

@compute @workgroup_size(8, 8)
fn resolve(@builtin(global_invocation_id) gid: vec3u) {
  let size = vec2f(textureDimensions(hdrIn));
  if (f32(gid.x) >= size.x || f32(gid.y) >= size.y) { return; }
  let pixel = vec2i(gid.xy);
  let last = vec2i(size) - 1;
  let current = loadHdr(pixel, last);
  let centreDepth = textureLoad(depthIn, pixel, 0);
  let centreDistance = linearDistance(centreDepth);

  if (post.flags.y != 0u || post.flags.z != 0u) {   // cut, resize, first frame or ?aa=off
    textureStore(historyOut, pixel, vec4f(current, centreDistance));
    return;
  }

  // 3x3 neighbourhood: colour moments in TAA space, the closest depth (reverse-Z: largest) and its pixel.
  var m1 = vec3f(0.0);
  var m2 = vec3f(0.0);
  var closest = pixel;
  var nearDepth = centreDepth;
  var farDepth = centreDepth;
  for (var y = -1; y <= 1; y++) {
    for (var x = -1; x <= 1; x++) {
      let q = clamp(pixel + vec2i(x, y), vec2i(0), last);
      let t = toTaa(loadHdr(q, last));
      m1 += t;
      m2 += t * t;
      let d = textureLoad(depthIn, q, 0);
      if (d > nearDepth) { nearDepth = d; closest = q; }
      farDepth = min(farDepth, d);
    }
  }
  let mean = m1 / 9.0;
  let sigma = sqrt(max(m2 / 9.0 - mean * mean, vec3f(0.0)));

  // Velocity of the closest surface: motion target when a pass wrote it, else camera reprojection.
  let qUv = (vec2f(closest) + 0.5) / size;
  var velocity = textureLoad(motionIn, closest, 0).xy;
  var expected = linearDistance(nearDepth);
  if (all(velocity == vec2f(0.0))) {
    let ndc = vec2f(qUv.x * 2.0 - 1.0, 1.0 - qUv.y * 2.0);
    let world = frame.invViewProj * vec4f(ndc, nearDepth, 1.0);
    // Positions are camera-relative per frame: shift by the camera move to pair with prevViewProj.
    let prev = frame.prevViewProj * vec4f(world.xyz + post.cameraDelta.xyz * world.w, world.w);
    let prevNdc = prev.xy / max(prev.w, 1e-6);
    let prevUv = vec2f(prevNdc.x * 0.5 + 0.5, 0.5 - prevNdc.y * 0.5);
    // The sample sits at the jittered position; its unjittered screen position is uv - jitter.
    let unjittered = qUv - vec2f(frame.jitter.x, -frame.jitter.y) * 0.5;
    velocity = unjittered - prevUv;
    expected = select(TAA_SKY_M, min(TAA_SKY_M, prev.w), nearDepth > 0.0);
  }
  let uv = (vec2f(pixel) + 0.5) / size;
  let historyUv = uv - velocity;

  // Rejection: off screen, or the history stored a different surface there (disocclusion).
  var trust = select(1.0, 0.0, any(historyUv <= vec2f(0.0)) || any(historyUv >= vec2f(1.0)));
  let stored = textureGather(3, historyIn, linearClamp, historyUv);
  let mismatch = abs(stored - vec4f(expected)) / max(expected, 0.05);
  let bestMatch = min(min(mismatch.x, mismatch.y), min(mismatch.z, mismatch.w));
  trust *= 1.0 - smoothstep(TAA_DEPTH_REJECT.x, TAA_DEPTH_REJECT.y, bestMatch);

  let motionPx = length(velocity * size);
  let moving = saturate(motionPx / TAA_MOTION_PX);
  let nearM = linearDistance(nearDepth);
  let farM = linearDistance(farDepth);
  // A depth edge only ghosts when it moves; a still edge keeps the full 16-sample average.
  let edge = smoothstep(0.02, 0.10, (farM - nearM) / max(nearM, 0.05)) * saturate(motionPx);

  let gamma = mix(TAA_GAMMA_STATIC, TAA_GAMMA_MOVING, max(moving, edge));
  let history = clipToBox(toTaa(sampleHistory(historyUv, size)), mean, sigma * gamma);
  let blend = mix(max(mix(TAA_BLEND_STATIC, TAA_BLEND_MOVING, moving), TAA_BLEND_EDGE * edge), 1.0, 1.0 - trust);
  let resolved = fromTaa(mix(history, toTaa(current), blend));
  textureStore(historyOut, pixel, vec4f(resolved, centreDistance));
}
