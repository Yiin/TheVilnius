// Exposure meter and AgX output (ARCH1 4, pass "post", bead P3-06). Composed after common.wgsl (Frame at
// group 0; Frame.city.w is Tyaicoon's toneMappingExposure) and the post structs header from passes/post.js
// (Post, Exposure).
//
// meter (compute, one workgroup of 256): 8,192 centre-weighted samples of the resolved HDR into a 96-bin
// log2-luminance histogram (6 bins per stop, METER_EV_MIN .. +16 stops), the same layout as cdmx-eagle's
// meter.wgsl. The trimmed mean (darkest 12 % and brightest 13 % dropped, so the sky, a glint or a black
// doorway cannot drive it) gives the scene key. The camera then compensates part of the distance to 18 %
// grey, so night stays darker than day, and adapts in time: fast when the scene brightens, slower when it
// darkens, a snap on a teleport. The result is multiplied by Tyaicoon's toneMappingExposure.
//
// vs / fs: resolved HDR + bloom, times exposure, through the AgX 40^3 LUT (built on the CPU by
// passes/post.js, indexed by the AgX log2 shaper), then sRGB encoding when the swap chain is not *-srgb.

@group(3) @binding(0) var<uniform> post : Post;
@group(3) @binding(1) var resolved : texture_2d<f32>;
@group(3) @binding(2) var<storage, read_write> meterOut : Exposure;
@group(3) @binding(3) var bloomIn : texture_2d<f32>;
@group(3) @binding(4) var agxLut : texture_3d<f32>;
@group(3) @binding(5) var linearClamp : sampler;
@group(3) @binding(6) var<storage, read> exposure : Exposure;

const METER_BINS          : u32 = 96u;
const METER_BINS_PER_STOP : f32 = 6.0;
const METER_EV_MIN        : f32 = -12.0;   // log2 luminance of bin 0
const METER_TRIM_LOW      : f32 = 0.12;
const METER_TRIM_HIGH     : f32 = 0.868;
const METER_KEY           : f32 = 0.18;    // middle grey
const METER_COMPENSATION  : f32 = 0.58;    // share of the distance to middle grey the camera corrects
const METER_EV_RANGE      : vec2f = vec2f(-3.0, 1.42);  // compensation limits, stops (keeps night crisp & moody)
const METER_BRIGHTEN_RATE : f32 = 1.4;     // 1/s, scene got darker: open up slowly
const METER_DARKEN_RATE   : f32 = 3.0;     // 1/s, scene got brighter: stop down fast

const AGX_MIN_EV   : f32 = -12.47393;
const AGX_MAX_EV   : f32 = 4.026069;
const AGX_LUT_SIZE : f32 = 40.0;
const BLOOM_LEVELS : f32 = 4.0;
const BLOOM_MIX    : f32 = 0.22;           // restrained cinematic film halo (never washes out roads)

var<workgroup> bins : array<atomic<u32>, 96>;
var<workgroup> total : atomic<u32>;

fn lumaOf(c: vec3f) -> f32 { return dot(c, vec3f(0.2126, 0.7152, 0.0722)); }

@compute @workgroup_size(16, 16)
fn meter(@builtin(local_invocation_id) thread: vec3u, @builtin(local_invocation_index) id: u32) {
  let size = vec2f(textureDimensions(resolved));
  var mass = 0u;
  for (var i = 0u; i < 32u; i++) {
    let cell = vec2u(i % 8u, i / 8u) * 16u + thread.xy;   // 128 x 64 grid
    let uv = (vec2f(cell) + 0.5) / vec2f(128.0, 64.0);
    let d = dot(uv - 0.5, uv - 0.5);
    let w = 1u + u32(7.0 * pow(saturate(1.0 - d * 4.29), 2.0));
    let c = textureLoad(resolved, vec2i(uv * size), 0).rgb;
    let l = select(0.0, lumaOf(max(c, vec3f(0.0))), all(c == c));
    let ev = log2(max(l, 1e-6));
    let bin = u32(clamp((ev - METER_EV_MIN) * METER_BINS_PER_STOP, 0.0, f32(METER_BINS - 1u)));
    atomicAdd(&bins[bin], w);
    mass += w;
  }
  atomicAdd(&total, mass);
  workgroupBarrier();
  if (id != 0u) { return; }

  let n = f32(atomicLoad(&total));
  var before = 0.0;
  var sum = 0.0;
  var accepted = 0.0;
  for (var b = 0u; b < METER_BINS; b++) {
    let after = before + f32(atomicLoad(&bins[b]));
    let count = max(0.0, min(n * METER_TRIM_HIGH, after) - max(n * METER_TRIM_LOW, before));
    sum += count * ((f32(b) + 0.5) / METER_BINS_PER_STOP + METER_EV_MIN);
    accepted += count;
    before = after;
  }
  let measured = sum / max(accepted, 1.0);
  let goal = clamp((log2(METER_KEY) - measured) * METER_COMPENSATION, METER_EV_RANGE.x, METER_EV_RANGE.y);
  let old = meterOut.ev;
  let rate = select(METER_DARKEN_RATE, METER_BRIGHTEN_RATE, goal > old);
  let blend = 1.0 - exp(-post.cameraDelta.w * rate);
  let snap = meterOut.valid == 0.0 || post.flags.w != 0u;
  let ev = select(mix(old, goal, blend), goal, snap);
  meterOut = Exposure(ev, measured, exp2(ev) * frame.city.w, 1.0);
}

struct Varyings {
  @builtin(position) pos : vec4f,
  @location(0) uv : vec2f,
}

@vertex
fn vs(@builtin(vertex_index) i: u32) -> Varyings {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return Varyings(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}

fn agxShaper(c: vec3f) -> vec3f {
  let ev = log2(max(c, vec3f(1e-10)));
  return saturate((ev - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV));
}

fn srgbEncode(c: vec3f) -> vec3f {
  let lo = c * 12.92;
  let hi = 1.055 * pow(c, vec3f(1.0 / 2.4)) - 0.055;
  return select(hi, lo, c <= vec3f(0.0031308));
}

@fragment
fn fs(v: Varyings) -> @location(0) vec4f {
  let pixel = vec2i(v.pos.xy);
  let c = textureLoad(resolved, pixel, 0).rgb;
  let bloom = textureSampleLevel(bloomIn, linearClamp, v.uv, 0.0).rgb * (BLOOM_MIX / BLOOM_LEVELS);
  let exposed = max(c + bloom, vec3f(0.0)) * exposure.scale;
  let uvw = agxShaper(exposed) * ((AGX_LUT_SIZE - 1.0) / AGX_LUT_SIZE) + 0.5 / AGX_LUT_SIZE;
  let display = saturate(textureSampleLevel(agxLut, linearClamp, uvw, 0.0).rgb);
  if (post.params.x == 0.0) { return vec4f(display, 1.0); }   // *-srgb swap chain encodes for us
  // Interleaved gradient noise, +-0.5 of an 8-bit step, breaks banding in the night sky.
  let seed = v.pos.xy + 5.588238 * f32(post.flags.x % 64u);
  let noise = fract(52.9829189 * fract(dot(seed, vec2f(0.06711056, 0.00583715)))) - 0.5;
  return vec4f(srgbEncode(display) + noise / 255.0, 1.0);
}
