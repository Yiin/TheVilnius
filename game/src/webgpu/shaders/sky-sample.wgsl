// Sky sampling for lit shaders (ARCH1 3.9). Composed after common.wgsl by engine/shader-lib.js.
// P2-09 neutral stub: a constant sky ambient and no aerial perspective. P3-02 replaces this file and keeps
// both signatures. posCam is camera-relative (metres).

fn skyAmbient(n: vec3f) -> vec3f {
  return vec3f(0.30, 0.38, 0.50);
}

fn aerial(posCam: vec3f, color: vec3f) -> vec3f {
  return color;
}
