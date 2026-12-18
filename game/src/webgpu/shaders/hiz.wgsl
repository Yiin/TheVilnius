// Hierarchical-Z pyramid (bead P3-01, P5-04, ARCH1 3.4, 4 row 4). passes/cull.js builds it in encodeLate from the
// depth the early opaque draws wrote, then phase 2 of the cull reads it, and phase 1 of the next frame reads it
// again as the previous-frame pyramid.
//
// Depth is reverse-Z: 1 at the near plane, 0 at infinity (the clear value). Each texel keeps the MINIMUM depth
// of the texels it covers, so it holds the farthest surface in its footprint. An object is hidden only when
// its nearest point is farther than that.
//
// Mip chain: level 0 is max(1, floor(W / 2)) x max(1, floor(H / 2)) of the depth target, and every level after
// halves with floor, as a WebGPU mip chain does. With floor halving, a destination texel x maps onto source
// texels 2x .. 2x + 1 when the source size is even, but onto 2x .. 2x + 2 when it is odd. We fast-path the
// common even 2x2 quad (4 unrolled loads) and add only the extra 3rd column/row taps when an axis is odd.
//
// One 8x8 thread per destination texel. Two entry points share the storage output:
//   hizFromDepth   depth target  -> level 0     (binding 0 + 2)
//   hizReduce      level L - 1   -> level L     (binding 1 + 2)

@group(0) @binding(0) var depthIn : texture_depth_2d;
@group(0) @binding(1) var hizIn : texture_2d<f32>;
@group(0) @binding(2) var hizOut : texture_storage_2d<r32float, write>;

@compute @workgroup_size(8, 8)
fn hizFromDepth(@builtin(global_invocation_id) id : vec3u) {
  let size = textureDimensions(hizOut);
  if (any(id.xy >= size)) { return; }
  let src = textureDimensions(depthIn);
  let last = src - vec2u(1u);
  let a = min(id.xy * 2u, last);
  let x1 = min(a.x + 1u, last.x);
  let y1 = min(a.y + 1u, last.y);
  let d00 = textureLoad(depthIn, vec2u(a.x, a.y), 0);
  let d10 = textureLoad(depthIn, vec2u(x1, a.y), 0);
  let d01 = textureLoad(depthIn, vec2u(a.x, y1), 0);
  let d11 = textureLoad(depthIn, vec2u(x1, y1), 0);
  var farthest = min(min(d00, d10), min(d01, d11));
  let oddX = (src.x & 1u) != 0u;
  let oddY = (src.y & 1u) != 0u;
  if (oddX) {
    let x2 = min(a.x + 2u, last.x);
    farthest = min(farthest, min(textureLoad(depthIn, vec2u(x2, a.y), 0), textureLoad(depthIn, vec2u(x2, y1), 0)));
  }
  if (oddY) {
    let y2 = min(a.y + 2u, last.y);
    farthest = min(farthest, min(textureLoad(depthIn, vec2u(a.x, y2), 0), textureLoad(depthIn, vec2u(x1, y2), 0)));
    if (oddX) {
      let x2 = min(a.x + 2u, last.x);
      farthest = min(farthest, textureLoad(depthIn, vec2u(x2, y2), 0));
    }
  }
  textureStore(hizOut, id.xy, vec4f(farthest, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn hizReduce(@builtin(global_invocation_id) id : vec3u) {
  let size = textureDimensions(hizOut);
  if (any(id.xy >= size)) { return; }
  let src = textureDimensions(hizIn);
  let last = src - vec2u(1u);
  let a = min(id.xy * 2u, last);
  let x1 = min(a.x + 1u, last.x);
  let y1 = min(a.y + 1u, last.y);
  let d00 = textureLoad(hizIn, vec2u(a.x, a.y), 0).r;
  let d10 = textureLoad(hizIn, vec2u(x1, a.y), 0).r;
  let d01 = textureLoad(hizIn, vec2u(a.x, y1), 0).r;
  let d11 = textureLoad(hizIn, vec2u(x1, y1), 0).r;
  var farthest = min(min(d00, d10), min(d01, d11));
  let oddX = (src.x & 1u) != 0u;
  let oddY = (src.y & 1u) != 0u;
  if (oddX) {
    let x2 = min(a.x + 2u, last.x);
    farthest = min(farthest, min(textureLoad(hizIn, vec2u(x2, a.y), 0).r, textureLoad(hizIn, vec2u(x2, y1), 0).r));
  }
  if (oddY) {
    let y2 = min(a.y + 2u, last.y);
    farthest = min(farthest, min(textureLoad(hizIn, vec2u(a.x, y2), 0).r, textureLoad(hizIn, vec2u(x1, y2), 0).r));
    if (oddX) {
      let x2 = min(a.x + 2u, last.x);
      farthest = min(farthest, textureLoad(hizIn, vec2u(x2, y2), 0).r);
    }
  }
  textureStore(hizOut, id.xy, vec4f(farthest, 0.0, 0.0, 0.0));
}
