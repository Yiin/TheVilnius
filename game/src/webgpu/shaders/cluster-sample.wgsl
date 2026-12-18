// Clustered local lights for lit shaders (ARCH1 3.7, 3.9). Composed after common.wgsl by engine/shader-lib.js.
// P2-09 neutral stub: no local light. P3-07 replaces this file and keeps the signature.
// posCam is camera-relative (metres), nrm the world normal, v the unit vector to the eye, mat the shaded
// surface (struct Surface from material.wgsl), frag the fragment @builtin(position). Returns radiance added.

fn localLights(posCam: vec3f, nrm: vec3f, v: vec3f, mat: Surface, frag: vec4f) -> vec3f {
  return vec3f(0.0);
}
