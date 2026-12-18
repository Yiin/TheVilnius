// Hierarchical-Z pyramid (bead P3-01, ARCH1 3.4, 4 row 4). passes/cull.js builds it in encodeLate from the
// depth the early opaque draws wrote, then phase 2 of the cull reads it, and phase 1 of the next frame reads it
// again as the previous-frame pyramid.
//
// Depth is reverse-Z: 1 at the near plane, 0 at infinity (the clear value). Each texel keeps the MINIMUM depth
// of the texels it covers, so it holds the farthest surface in its footprint. An object is hidden only when
// its nearest point is farther than that.
//
// Mip chain: level 0 is max(1, floor(W / 2)) x max(1, floor(H / 2)) of the depth target, and every level after
// halves with floor, as a WebGPU mip chain does. With floor halving, a destination texel x maps onto source
// texels 2x .. 2x + 1 when the source size is even, but onto 2x .. 2x + 2 when it is odd (for interior texels,
// not only the last one). So an odd source axis reads 3 taps on that axis, and a thin spire or roof edge in the
// third column can never fall out of the reduction and let something behind it pass as hidden.
//
// One 8x8 thread per destination texel. Two entry points share the storage output:
//   hizFromDepth   depth target  -> level 0     (binding 0 + 2)
//   hizReduce      level L - 1   -> level L     (binding 1 + 2)

@group(0) @binding(0) var depthIn : texture_depth_2d;
@group(0) @binding(1) var hizIn : texture_2d<f32>;
@group(0) @binding(2) var hizOut : texture_storage_2d<r32float, write>;

// Last source texel a destination texel covers on each axis: 2x + 1 for even sizes, 2x + 2 for odd ones.
fn footprintEnd(dst : vec2u, src : vec2u) -> vec2u {
  return min(dst * 2u + 1u + (src & vec2u(1u)), src - 1u);
}

@compute @workgroup_size(8, 8)
fn hizFromDepth(@builtin(global_invocation_id) id : vec3u) {
  let size = textureDimensions(hizOut);
  if (any(id.xy >= size)) { return; }
  let src = textureDimensions(depthIn);
  let a = min(id.xy * 2u, src - 1u);
  let b = footprintEnd(id.xy, src);
  var farthest = 1.0;
  for (var y = a.y; y <= b.y; y++) {
    for (var x = a.x; x <= b.x; x++) {
      farthest = min(farthest, textureLoad(depthIn, vec2u(x, y), 0));
    }
  }
  textureStore(hizOut, id.xy, vec4f(farthest, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn hizReduce(@builtin(global_invocation_id) id : vec3u) {
  let size = textureDimensions(hizOut);
  if (any(id.xy >= size)) { return; }
  let src = textureDimensions(hizIn);
  let a = min(id.xy * 2u, src - 1u);
  let b = footprintEnd(id.xy, src);
  var farthest = 1.0;
  for (var y = a.y; y <= b.y; y++) {
    for (var x = a.x; x <= b.x; x++) {
      farthest = min(farthest, textureLoad(hizIn, vec2u(x, y), 0).r);
    }
  }
  textureStore(hizOut, id.xy, vec4f(farthest, 0.0, 0.0, 0.0));
}
