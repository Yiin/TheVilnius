// Ambient occlusion lookup for lit shaders (ARCH1 3.9). Composed after common.wgsl by engine/shader-lib.js.
// P2-09 neutral stub: the baked vertex AO as is. P4-10 (GTAO) replaces this file and keeps the signature.
// frag is the fragment @builtin(position); bakedAo the interpolated vertex AO in [0, 1].

fn ambientOcclusion(frag: vec4f, bakedAo: f32) -> f32 {
  return bakedAo;
}
