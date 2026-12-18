// Sun shadow lookup for lit shaders (ARCH1 3.9). Composed after common.wgsl by engine/shader-lib.js.
// P2-09 neutral stub: fully lit. P3-03 replaces this file and keeps the signature.
// posCam is camera-relative (metres), nrm the world normal, depthVS the positive view depth (metres).
// Returns sun visibility in [0, 1].

fn sunShadow(posCam: vec3f, nrm: vec3f, depthVS: f32) -> f32 {
  return 1.0;
}
