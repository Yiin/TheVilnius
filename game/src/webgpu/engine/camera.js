// Engine camera (ARCH1 3.1, 3.5): reverse-Z infinite projection, 16-sample Halton TAA jitter, float64 world
// position with float32 camera-relative matrices, previous-frame matrices for motion vectors and history-reset
// detection on cuts and teleports. Three-free: engine.js feeds it plain numbers.
//
// Conventions. Matrices are column-major Float64Array(16), as WGSL reads them. View space looks down -Z,
// Y up. Clip depth is reverse-Z in [0, 1]: 1 at the near plane, 0 at infinity, so compare 'greater', clear 0.
// Every matrix here has no world translation: geometry reaches the GPU as origin_world - camera_world
// (float64 on the CPU, float32 after), so precision near the camera does not depend on the distance from the
// city centre. Each frame's matrices pair with positions relative to that frame's own camera:
// viewProj with origins[2i] (current), prevViewProj with origins[2i+1] (previous frame).

export const JITTER_SAMPLES = 16;
// A jump larger than this between frames (metres), a turn larger than CUT_ANGLE_DEG, a field-of-view change
// larger than CUT_FOV_RATIO or a resize resets TAA history: the old frame shows a different place.
export const CUT_DISTANCE_M = 25;
export const CUT_ANGLE_DEG = 30;
export const CUT_FOV_RATIO = 0.01;

/** Radical inverse of `index` in `base`: the Halton sequence, in [0, 1). */
export function halton(index, base) {
  let result = 0, f = 1, i = index;
  while (i > 0) {
    f /= base;
    result += f * (i % base);
    i = Math.floor(i / base);
  }
  return result;
}

// Sub-pixel offsets in pixels, in [-0.5, 0.5). Index 0 uses Halton index 1 (index 0 is the pixel corner).
export const HALTON_16 = Object.freeze(Array.from({length: JITTER_SAMPLES},
  (_, i) => Object.freeze([halton(i + 1, 2) - 0.5, halton(i + 1, 3) - 0.5])));

/** out = a * b, column-major 4x4. */
export function mul4(a, b, out = new Float64Array(16)) {
  const t = new Float64Array(16);
  for (let c = 0; c < 4; c++) {
    for (let r = 0; r < 4; r++) {
      t[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    }
  }
  out.set(t);
  return out;
}

/** Inverse of a column-major 4x4, or null when singular. */
export function invert4(m, out = new Float64Array(16)) {
  const [a00, a01, a02, a03, a10, a11, a12, a13, a20, a21, a22, a23, a30, a31, a32, a33] = m;
  const b00 = a00 * a11 - a01 * a10, b01 = a00 * a12 - a02 * a10, b02 = a00 * a13 - a03 * a10;
  const b03 = a01 * a12 - a02 * a11, b04 = a01 * a13 - a03 * a11, b05 = a02 * a13 - a03 * a12;
  const b06 = a20 * a31 - a21 * a30, b07 = a20 * a32 - a22 * a30, b08 = a20 * a33 - a23 * a30;
  const b09 = a21 * a32 - a22 * a31, b10 = a21 * a33 - a23 * a31, b11 = a22 * a33 - a23 * a32;
  const det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
  if (!det) return null;
  const d = 1 / det;
  out[0] = (a11 * b11 - a12 * b10 + a13 * b09) * d;
  out[1] = (a02 * b10 - a01 * b11 - a03 * b09) * d;
  out[2] = (a31 * b05 - a32 * b04 + a33 * b03) * d;
  out[3] = (a22 * b04 - a21 * b05 - a23 * b03) * d;
  out[4] = (a12 * b08 - a10 * b11 - a13 * b07) * d;
  out[5] = (a00 * b11 - a02 * b08 + a03 * b07) * d;
  out[6] = (a32 * b02 - a30 * b05 - a33 * b01) * d;
  out[7] = (a20 * b05 - a22 * b02 + a23 * b01) * d;
  out[8] = (a10 * b10 - a11 * b08 + a13 * b06) * d;
  out[9] = (a01 * b08 - a00 * b10 - a03 * b06) * d;
  out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * d;
  out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * d;
  out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * d;
  out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * d;
  out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * d;
  out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * d;
  return out;
}

/**
 * Reverse-Z perspective with an infinite far plane. fovY in radians (vertical), aspect = width / height.
 * depth = near / -z_view: 1 at the near plane, 0 at infinity.
 */
export function reverseZInfinite(fovY, aspect, near, out = new Float64Array(16)) {
  const f = 1 / Math.tan(fovY / 2);
  out.fill(0);
  out[0] = f / aspect;
  out[5] = f;
  out[11] = -1;
  out[14] = near;
  return out;
}

/** Shift a projection by (jx, jy) in NDC units: the jitter moves every projected point by exactly that. */
export function jitterProjection(proj, jx, jy, out = new Float64Array(16)) {
  out.set(proj);
  out[8] -= jx;
  out[9] -= jy;
  return out;
}

/**
 * Rotation-only view matrix from a camera-to-world basis given as column-major 4x4 elements (three's
 * matrixWorld.elements). Axis scale is removed; translation is ignored on purpose (camera-relative frame).
 */
export function viewRotation(world, out = new Float64Array(16)) {
  out.fill(0);
  for (let axis = 0; axis < 3; axis++) {
    const x = world[axis * 4], y = world[axis * 4 + 1], z = world[axis * 4 + 2];
    const len = Math.hypot(x, y, z) || 1;
    // Row `axis` of the view matrix is the camera axis in world space.
    out[axis] = x / len;
    out[4 + axis] = y / len;
    out[8 + axis] = z / len;
  }
  out[15] = 1;
  return out;
}

/** Float64 split into float32 hi + float32 lo (hi + lo reproduces the value to about 1e-7 m at city scale). */
export function splitF64(value) {
  const hi = Math.fround(value);
  return [hi, Math.fround(value - hi)];
}

/** Camera-relative float32 position of a float64 world point: computed in float64, rounded once. */
export function relative(world, camera, out = new Float32Array(3), offset = 0) {
  out[offset] = world[0] - camera[0];
  out[offset + 1] = world[1] - camera[1];
  out[offset + 2] = world[2] - camera[2];
  return out;
}

/**
 * Per-frame camera state. update(view) takes:
 *   position [x, y, z]  float64 world metres
 *   world               camera-to-world column-major 4x4 elements (rotation is used)
 *   fovY, aspect, near  radians, width/height, metres
 *   width, height       render target size in pixels (jitter is one pixel of this size)
 *   jitter              false disables TAA jitter (debug, screenshots)
 * and returns the frame state the engine packs into the Frame uniform.
 */
export function createCamera() {
  let index = 0;           // jitter sequence position
  let prev = null;         // previous frame's state
  let cutRequested = true;

  function isCut(view, forward) {
    if (cutRequested || !prev) return true;
    const [x, y, z] = view.position, [px, py, pz] = prev.position;
    if (Math.hypot(x - px, y - py, z - pz) > CUT_DISTANCE_M) return true;
    const dot = forward[0] * prev.forward[0] + forward[1] * prev.forward[1] + forward[2] * prev.forward[2];
    if (dot < Math.cos(CUT_ANGLE_DEG * Math.PI / 180)) return true;
    if (Math.abs(view.fovY / prev.fovY - 1) > CUT_FOV_RATIO) return true;
    return view.width !== prev.width || view.height !== prev.height;
  }

  return {
    /** Force a history reset on the next update (URL jump, intro cut, teleport the thresholds miss). */
    cut() { cutRequested = true; },
    get previous() { return prev; },

    update(view) {
      const {fovY, aspect, near, width, height} = view;
      const position = [view.position[0], view.position[1], view.position[2]];
      const rot = viewRotation(view.world);
      // Camera looks down its -Z axis; in world space that is minus row 2 of the view matrix.
      const forward = [-rot[2], -rot[6], -rot[10]];
      const historyReset = isCut({...view, position}, forward);
      cutRequested = false;

      const [px, py] = view.jitter === false ? [0, 0] : HALTON_16[index % JITTER_SAMPLES];
      index++;
      const jitter = [2 * px / width, 2 * py / height];
      const proj = reverseZInfinite(fovY, aspect, near);
      const viewProjNoJitter = mul4(proj, rot);
      const viewProj = mul4(jitterProjection(proj, jitter[0], jitter[1]), rot);
      const invViewProj = invert4(viewProj);
      const hiLo = position.map(splitF64);

      const state = {
        position, forward, fovY, aspect, near, width, height,
        view: rot, proj, viewProj, viewProjNoJitter, invViewProj,
        // On a cut the previous frame is this one: zero motion, history discarded.
        prevViewProj: historyReset ? viewProjNoJitter : prev.viewProjNoJitter,
        prevPosition: historyReset ? position : prev.position,
        jitter: [jitter[0], jitter[1], historyReset ? jitter[0] : prev.jitter[0], historyReset ? jitter[1] : prev.jitter[1]],
        cameraWorldHi: hiLo.map((p) => p[0]),
        cameraWorldLo: hiLo.map((p) => p[1]),
        historyReset,
        jitterIndex: (index - 1) % JITTER_SAMPLES,
        /** Float32 position of a float64 world point relative to this frame's camera. */
        relative: (world, out, offset) => relative(world, position, out, offset),
      };
      prev = state;
      return state;
    },
  };
}
