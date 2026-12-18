// Overhead trolleybus wires as screen-space ribbons (ARCH1 4 row 9, bead P4-05). Composed after common.wgsl and
// sky-sample.wgsl by engine/shader-lib.js. passes/transit.js owns the pipeline and packs the buffers.
//
// A wire is a few millimetres thick, far below one pixel past ~20 m. Drawn as geometry it breaks into dashes
// and flickers as TAA jitters the samples. Here each wire segment is a quad expanded in screen space:
//   core = max(projected width, WIRE_MIN_PX) pixels, so the ribbon always covers a sample in every jitter phase;
//   alpha is scaled by projected width / core, so a far wire keeps its true (faint) coverage instead of
//   growing darker with distance;
//   a 1 px linear edge on each side gives analytic anti-aliasing.
// The result is a stable, continuous line that TAA resolves without trails or popping.
//
// Positions are chunk-local float32 (500 m chunks, float64 origin on the CPU). The chunk table holds each
// chunk origin relative to this frame's camera. Wires do not move, so last frame's camera-relative position is
// this frame's plus (camera - previous camera), which LineParams.camDelta carries.

struct WireSegment {      // 32 B, group 3 binding 1 (passes/transit.js packWires)
  a      : vec3f,         // chunk-local start (m)
  chunk  : u32,
  b      : vec3f,         // chunk-local end (m)
  radius : f32,           // physical wire radius (m)
}

struct LineParams {       // 64 B, group 3 binding 0
  camDelta : vec4f,       // xyz = camera position - previous camera position (m), w unused
  proj     : vec4f,       // x = focal length in pixels (height / 2 / tan(fovY / 2)), y = min core px, z = quad margin px, w = near w
  wire     : vec4f,       // rgb = linear albedo, w = specular strength
  misc     : vec4f,       // x > 0.5: dynamic camera-relative segments (wireChunks[chunk] = prevDelta)
}

@group(3) @binding(0) var<uniform> lineParams : LineParams;
@group(3) @binding(1) var<storage, read> wireSegments : array<WireSegment>;
@group(3) @binding(2) var<storage, read> wireChunks : array<vec4f>;   // xyz = chunk origin - camera position

struct WireOut {
  @builtin(position) clip : vec4f,
  @location(0) posCam : vec3f,
  // Screen-linear, not perspective-correct: the ribbon is built in pixels, and a segment that runs from near the
  // camera to far away has very different w at its ends. Perspective weighting would pull the zero of `across`
  // towards the near end, so most of the ribbon would read as outside the core and the wire would break into dots.
  @location(1) @interpolate(linear) across : f32,     // signed distance from the centre line (px)
  @location(2) @interpolate(linear) halfCore : f32,   // varies along the segment with the projected width
  @location(3) @interpolate(linear) cover : f32,
  @location(4) side : vec3f,        // world direction across the ribbon
  @location(5) currNj : vec4f,
  @location(6) prevNj : vec4f,
}

struct WireTargets {
  @location(0) color  : vec4f,
  @location(1) motion : vec4f,
}

// Clip-space point of p moved onto the near plane (w = near) along the segment towards q when p is behind it.
fn wireClipNear(p: vec4f, q: vec4f, near: f32) -> vec4f {
  if (p.w >= near) { return p; }
  let t = (near - p.w) / (q.w - p.w);
  return mix(p, q, clamp(t, 0.0, 1.0));
}

// Six vertices per segment (two triangles); instance = segment.
@vertex
fn wireVs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> WireOut {
  let seg = wireSegments[ii];
  let dynamicSeg = lineParams.misc.x > 0.5;
  let chunkVec = wireChunks[seg.chunk].xyz;
  let origin = select(chunkVec, vec3f(0.0), dynamicSeg);
  let a = origin + seg.a;
  let b = origin + seg.b;
  let near = lineParams.proj.w;

  var ca = frame.viewProj * vec4f(a, 1.0);
  var cb = frame.viewProj * vec4f(b, 1.0);
  var o : WireOut;
  if (ca.w < near && cb.w < near) {
    o.clip = vec4f(0.0, 0.0, -2.0, 1.0);    // behind the camera: outside the clip volume
    return o;
  }
  // Parameters along a..b of the visible ends (a or b moved onto the near plane).
  let ta = select(0.0, (near - ca.w) / (cb.w - ca.w), ca.w < near);
  let tb = select(1.0, (near - ca.w) / (cb.w - ca.w), cb.w < near);
  let ca0 = ca;
  ca = wireClipNear(ca, cb, near);
  cb = wireClipNear(cb, ca0, near);

  // corner: 0..5 -> (end, side) for two triangles (0,-) (1,-) (1,+) / (0,-) (1,+) (0,+).
  let corner = vi % 6u;
  let end = select(0.0, 1.0, corner == 1u || corner == 2u || corner == 4u);
  let sgn = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
  let c = mix(ca, cb, end);
  let w = max(c.w, near);

  // Screen-space direction of the segment, in pixels.
  let px = frame.screen.xy * 0.5;
  let sa = ca.xy / ca.w * px;
  let sb = cb.xy / cb.w * px;
  var dir = sb - sa;
  let len = length(dir);
  dir = select(vec2f(1.0, 0.0), dir / len, len > 1e-4);
  let perp = vec2f(-dir.y, dir.x);

  let widthPx = 2.0 * seg.radius * lineParams.proj.x / w;
  let core = max(widthPx, lineParams.proj.y);
  let half = 0.5 * core + lineParams.proj.z;
  let offset = perp * (half * sgn) / px * c.w;
  o.clip = vec4f(c.xy + offset, c.zw);

  // Centre-line point for shading and motion (along the visible part of the segment).
  let pCam = mix(a, b, mix(ta, tb, end));
  o.posCam = pCam;
  o.across = half * sgn;
  o.halfCore = 0.5 * core;
  o.cover = min(widthPx / core, 1.0);
  let along = normalize(b - a);
  o.side = normalize(cross(along, normalize(-pCam)));
  let prevDelta = select(lineParams.camDelta.xyz, chunkVec, dynamicSeg);
  o.currNj = frame.viewProjNoJitter * vec4f(pCam, 1.0);
  o.prevNj = frame.prevViewProj * vec4f(pCam + prevDelta, 1.0);
  return o;
}

@fragment
fn wireFs(i: WireOut) -> WireTargets {
  // Analytic coverage across the ribbon: a 1 px box filter over a strip of half width halfCore.
  let alpha = saturate(i.halfCore + 0.5 - abs(i.across)) * i.cover;
  if (alpha <= 0.002) { discard; }

  // Shade as a thin cylinder: the normal turns from the eye towards the side across the ribbon.
  let v = normalize(-i.posCam);
  let s = clamp(i.across / max(i.halfCore, 1e-3), -1.0, 1.0);
  let n = normalize(i.side * s + v * sqrt(max(1.0 - s * s, 0.0)));
  let albedo = lineParams.wire.rgb;
  var color = albedo * (1.0 / 3.14159265) * skyAmbient(n);
  let l = normalize(frame.sunDir.xyz);
  let nl = dot(n, l);
  if (nl > 0.0 && frame.sunDir.w > 0.0) {
    let h = normalize(l + v);
    let glint = pow(max(dot(n, h), 0.0), 48.0) * lineParams.wire.w;
    color += frame.sunColor.rgb * frame.sunDir.w * nl * (albedo * (1.0 / 3.14159265) + vec3f(glint));
  }
  color = aerial(i.posCam, color);

  let a = i.currNj.xy / max(i.currNj.w, 1e-6) * vec2f(0.5, -0.5);
  let b = i.prevNj.xy / max(i.prevNj.w, 1e-6) * vec2f(0.5, -0.5);
  var o : WireTargets;
  o.color = vec4f(color * alpha, alpha);                       // premultiplied
  o.motion = vec4f(a - b, 0.0, select(0.0, 1.0, alpha >= 0.5)); // replaces motion only where the wire dominates
  return o;
}
