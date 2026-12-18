// Selection outline & landmark/route highlight pass (ARCH1 3.9, 4; bead P5-01A / vilnius-yxl.73).
// Composed after common.wgsl by engine/shader-lib.js. passes/highlight.js owns the pipelines and dynamic buffers.
//
// Two geometry paths run inside one HDR render pass (loadOp 'load' on hdr and depth, depthWrite false):
//   1. Landmark / building highlight meshes (meshVs + meshVisibleFs / meshOccludedFs):
//      camera-relative f64->f32 anchor offset (hl.originOffset.xyz) + reverse-Z depth ('greater-equal' visible,
//      'less' subtle occluded X-ray silhouette). Crisp Fresnel rim + subtle translucent fill so architectural
//      detail stays readable through AgX tonemapping.
//   2. Route ribbons & selection edge outlines (ribbonVs + ribbonVisibleFs / ribbonOccludedFs):
//      instanced screen-space quads with analytic 1 px edge anti-aliasing and a minimum screen-pixel width so
//      bus/trolleybus routes and building rims never break into sub-pixel dots at any zoom level.

struct HighlightParams {
  originOffset : vec4f,   // xyz = anchorWorld - cameraWorld (f64->f32 on CPU), w = unused
  rim          : vec4f,   // x = fresnelPower, y = rimStrength, z = fillStrength, w = occludedAlpha
  ribbon       : vec4f,   // x = focalPx (height / (2 * tan(fovY / 2))), y = aaMarginPx, z = nearW, w = capScale
  flags        : vec4f,   // x = hdrBoost, y = routeBoost, z = minOccludedRim, w = unused
}

struct RibbonSegment {
  a      : vec3f,         // anchor-relative start (m)
  halfW  : f32,           // physical half-width (m), 0 for pure screen-space outline
  b      : vec3f,         // anchor-relative end (m)
  minPx  : f32,           // minimum screen-space full width (px)
  color  : vec4f,         // linear rgb + alpha
}

@group(3) @binding(0) var<uniform> hl : HighlightParams;
@group(3) @binding(1) var<storage, read> segments : array<RibbonSegment>;

// ---------------------------------------------------------------------------
// Path 1: Landmark & building highlight meshes

struct MeshIn {
  @location(0) position : vec3f,   // anchor-relative metres
  @location(1) normal   : vec3f,   // world-space unit normal
  @location(2) color    : vec4f,   // linear RGBA (tint * opacity)
}

struct MeshOut {
  @builtin(position) clip   : vec4f,
  @location(0) posCam       : vec3f,
  @location(1) normal       : vec3f,
  @location(2) color        : vec4f,
}

@vertex
fn meshVs(v : MeshIn) -> MeshOut {
  let posCam = v.position + hl.originOffset.xyz;
  var o : MeshOut;
  o.clip = frame.viewProj * vec4f(posCam, 1.0);
  o.posCam = posCam;
  o.normal = v.normal;
  o.color = v.color;
  return o;
}

@fragment
fn meshVisibleFs(i : MeshOut) -> @location(0) vec4f {
  let nLen = length(i.normal);
  let n = select(vec3f(0.0, 1.0, 0.0), i.normal / nLen, nLen > 1e-4);
  let v = normalize(-i.posCam);
  let ndv = clamp(abs(dot(n, v)), 0.0, 1.0);
  let fresnel = pow(1.0 - ndv, hl.rim.x);

  let fillAlpha = clamp(i.color.a * hl.rim.z, 0.0, 0.85);
  let rimAlpha = clamp(fresnel * hl.rim.y, 0.0, 0.95);
  let alpha = clamp(fillAlpha + rimAlpha * (1.0 - fillAlpha), 0.0, 0.92);
  if (alpha <= 0.002) { discard; }

  let hdrColor = i.color.rgb * (1.0 + fresnel * hl.flags.x);
  return vec4f(hdrColor * alpha, alpha);
}

@fragment
fn meshOccludedFs(i : MeshOut) -> @location(0) vec4f {
  let nLen = length(i.normal);
  let n = select(vec3f(0.0, 1.0, 0.0), i.normal / nLen, nLen > 1e-4);
  let v = normalize(-i.posCam);
  let ndv = clamp(abs(dot(n, v)), 0.0, 1.0);
  let silhouette = pow(1.0 - ndv, hl.rim.x * 1.15);

  let alpha = clamp((hl.flags.z + silhouette * 0.45) * hl.rim.w * i.color.a, 0.0, 0.35);
  if (alpha <= 0.002) { discard; }

  let dimColor = i.color.rgb * 0.85;
  return vec4f(dimColor * alpha, alpha);
}

// ---------------------------------------------------------------------------
// Path 2: Screen-space anti-aliased route ribbons & selection edge outlines

struct RibbonOut {
  @builtin(position) clip              : vec4f,
  @location(0) @interpolate(linear) across   : f32,   // signed distance from centre line (px)
  @location(1) @interpolate(linear) halfCore : f32,   // half width of solid core (px)
  @location(2) color                   : vec4f,       // linear RGBA
}

fn hlClipNear(p : vec4f, q : vec4f, near : f32) -> vec4f {
  if (p.w >= near) { return p; }
  let denom = q.w - p.w;
  let t = select(0.0, (near - p.w) / denom, abs(denom) > 1e-6);
  return mix(p, q, clamp(t, 0.0, 1.0));
}

// Six vertices per segment (two triangles); instance = segment index.
@vertex
fn ribbonVs(@builtin(vertex_index) vi : u32, @builtin(instance_index) ii : u32) -> RibbonOut {
  let seg = segments[ii];
  let a = seg.a + hl.originOffset.xyz;
  let b = seg.b + hl.originOffset.xyz;
  let near = hl.ribbon.z;

  var ca = frame.viewProj * vec4f(a, 1.0);
  var cb = frame.viewProj * vec4f(b, 1.0);
  var o : RibbonOut;
  if (ca.w < near && cb.w < near) {
    o.clip = vec4f(0.0, 0.0, -2.0, 1.0);
    o.across = 0.0;
    o.halfCore = 0.0;
    o.color = vec4f(0.0);
    return o;
  }

  let ca0 = ca;
  ca = hlClipNear(ca, cb, near);
  cb = hlClipNear(cb, ca0, near);

  // Two triangles: (0,-) (1,-) (1,+) / (0,-) (1,+) (0,+)
  let corner = vi % 6u;
  let end = select(0.0, 1.0, corner == 1u || corner == 2u || corner == 4u);
  let sgn = select(-1.0, 1.0, corner == 2u || corner == 4u || corner == 5u);
  let c = mix(ca, cb, end);
  let w = max(c.w, near);

  let halfScreen = frame.screen.xy * 0.5;
  let sa = ca.xy / max(ca.w, near) * halfScreen;
  let sb = cb.xy / max(cb.w, near) * halfScreen;
  var dir = sb - sa;
  let segLen = length(dir);
  dir = select(vec2f(1.0, 0.0), dir / segLen, segLen > 1e-4);
  let perp = vec2f(-dir.y, dir.x);

  let worldPx = 2.0 * seg.halfW * hl.ribbon.x / w;
  let corePx = max(worldPx, seg.minPx);
  let halfCore = 0.5 * corePx;
  let halfQuad = halfCore + hl.ribbon.y;

  // Small end-cap extension along dir closes miter gaps between polyline segments.
  let capDir = select(-1.0, 1.0, end > 0.5);
  let capPx = halfCore * hl.ribbon.w;
  let offsetPx = perp * (halfQuad * sgn) + dir * (capPx * capDir);
  let offsetClip = (offsetPx / halfScreen) * c.w;

  o.clip = vec4f(c.xy + offsetClip, c.zw);
  o.across = halfQuad * sgn;
  o.halfCore = halfCore;
  o.color = seg.color;
  return o;
}

@fragment
fn ribbonVisibleFs(i : RibbonOut) -> @location(0) vec4f {
  let edge = saturate(i.halfCore + 0.5 - abs(i.across));
  let alpha = edge * i.color.a;
  if (alpha <= 0.002) { discard; }

  let coreMask = saturate((i.halfCore - abs(i.across)) / max(i.halfCore, 1.0));
  let boost = mix(1.0, hl.flags.y, coreMask);
  return vec4f(i.color.rgb * boost * alpha, alpha);
}

@fragment
fn ribbonOccludedFs(i : RibbonOut) -> @location(0) vec4f {
  let edge = saturate(i.halfCore + 0.5 - abs(i.across));
  let alpha = edge * i.color.a * hl.rim.w * 0.45;
  if (alpha <= 0.002) { discard; }

  return vec4f(i.color.rgb * 0.75 * alpha, alpha);
}
