// Ambient occlusion lookup for lit shaders (ARCH1 3.9). Composed after common.wgsl by engine/shader-lib.js.
// frag is the fragment @builtin(position); bakedAo the interpolated vertex AO in [0, 1]. Returns the factor for
// the ambient (sky and bounce) term.
//
// aoHalfRes (group 2 binding 6) is the `ao` target that passes/ao.js writes: half-res GTAO already fused with
// the baked per-leaf sky visibility. A 1x1 binding means the AO pass is off, and the vertex AO comes back as is.
// The AO pass runs after opaque in the frame graph, so this reads the previous frame's result (one frame late).
//
// The screen-space and vertex AO describe the same contact occluders, so they combine with min, not a product.
// Jimenez et al. 2016 multi-bounce (fit for albedo 0.35, a sunlit Vilnius plaster and paving mean) then gives
// back the light that bounces between the occluding surfaces: deep corners stay lit, never black.
// The file declares only this function, with no var or const lines (tests/webgpu-graph.test.js).

fn ambientOcclusion(frag: vec4f, bakedAo: f32) -> f32 {
  if (textureDimensions(aoHalfRes).x < 2u) {
    return bakedAo;
  }
  let screen = textureSampleLevel(aoHalfRes, clampSampler, frag.xy * frame.screen.zw, 0.0).r;
  let v = min(screen, bakedAo);
  // a = 2.0404 * 0.35 - 0.3324, b = -4.7951 * 0.35 + 0.6417, c = 2.7552 * 0.35 + 0.6903
  return clamp(max(v, ((v * 0.38174 - 1.03659) * v + 1.65462) * v), 0.0, 1.0);
}
