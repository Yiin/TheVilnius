// Three.js BufferGeometry -> VT36 / VM16 packed vertices + uint32 indices (ARCH1 3.1, 3.2, 5.2).
//
// Byte layouts come from contract.js (VT36_LAYOUT, VM16_LAYOUT). Positions move to a float64 local
// origin: the centre of the geometry's world-space bounding box. The renderer writes
// f32(origin - camera) per origin each frame, so a vertex 20 km from the city centre still lands
// sub-millimetre in camera space.
//
// Packing is a resumable job (createPacker) so pool.js can spread a large geometry over several
// frames. convertGeometry() runs a job to completion for tests and small one-off meshes.
// No GPU or browser API is used here.

import {VT36_LAYOUT, VM16_LAYOUT} from './contract.js';

export const FORMAT = Object.freeze({VT36: 'VT36', VM16: 'VM16'});
export const STRIDE = Object.freeze({VT36: VT36_LAYOUT.arrayStride, VM16: VM16_LAYOUT.arrayStride});

const offsetOf = (layout) => layout.attributes.map((a) => a.offset);
const [VT_POS, VT_NRM, VT_UV, VT_SLOT, VT_TINT, VT_KEY] = offsetOf(VT36_LAYOUT);
const [VM_POS, VM_COLOR, VM_SLOT] = offsetOf(VM16_LAYOUT);

// ---------------------------------------------------------------------------
// Octahedral normals (snorm16x2). Decode in WGSL:
//   var n = vec3(e.x, e.y, 1 - |e.x| - |e.y|); if (n.z < 0) { n.xy = (1 - |n.yx|) * sign(n.xy); } normalize(n)

const signNotZero = (v) => (v < 0 ? -1 : 1);
const snorm16 = (v) => Math.round(Math.max(-1, Math.min(1, v)) * 32767);

/** Unit normal -> [sx, sy] as snorm16 integers. Degenerate input encodes +Y. */
export function octEncode(x, y, z) {
  const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z);
  if (!(l1 > 0)) return [0, 32767];  // +Y up: (0,1,0) projects to (0, 1)
  let u = x / l1, v = y / l1;
  if (z < 0) [u, v] = [(1 - Math.abs(v)) * signNotZero(u), (1 - Math.abs(u)) * signNotZero(v)];
  return [snorm16(u), snorm16(v)];
}

/** Inverse of octEncode (same maths as the WGSL decode above). */
export function octDecode(sx, sy) {
  const u = Math.max(sx / 32767, -1), v = Math.max(sy / 32767, -1);
  let x = u, y = v;
  const z = 1 - Math.abs(u) - Math.abs(v);
  if (z < 0) [x, y] = [(1 - Math.abs(v)) * signNotZero(u), (1 - Math.abs(u)) * signNotZero(v)];
  const l = Math.hypot(x, y, z);
  return [x / l, y / l, z / l];
}

// ---------------------------------------------------------------------------
// Attribute access. Fast path for plain arrays; getComponent covers interleaved attributes.

const NORM_DIV = new Map([
  [Int8Array, 127], [Uint8Array, 255], [Uint8ClampedArray, 255],
  [Int16Array, 32767], [Uint16Array, 65535], [Int32Array, 2147483647], [Uint32Array, 4294967295],
]);

function reader(attr) {
  if (!attr) return null;
  if (attr.isInterleavedBufferAttribute) return (i, c) => attr.getComponent(i, c);
  const {array, itemSize} = attr;
  const div = attr.normalized ? NORM_DIV.get(array.constructor) : 0;
  if (div) return (i, c) => Math.max(array[i * itemSize + c] / div, -1);
  return (i, c) => array[i * itemSize + c];
}

const unorm8 = (v) => Math.round(Math.max(0, Math.min(1, v)) * 255);

// ---------------------------------------------------------------------------
// Matrices: Three.js Matrix4.elements, column-major, read as float64.

const IDENTITY = Object.freeze([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function normalMatrix(m) {
  // Inverse transpose of the upper 3x3 (cofactor matrix); scale is irrelevant because normals renormalise.
  const [a, b, c, , d, e, f, , g, h, i] = m;  // columns: (a b c) (d e f) (g h i)
  return [
    e * i - f * h, c * h - b * i, b * f - c * e,
    f * g - d * i, a * i - c * g, c * d - a * f,
    d * h - e * g, b * g - a * h, a * e - b * d,
  ];  // row-major rows of cof(M): n' = cof(M) * n
}

/** VM16 when positions are integer (massing); VT36 otherwise. */
export function chooseFormat(geometry) {
  const a = geometry.attributes.position;
  return a.array instanceof Int16Array && !a.normalized ? FORMAT.VM16 : FORMAT.VT36;
}

// ---------------------------------------------------------------------------
// Packer job

/**
 * Create a resumable packing job.
 *
 * opts:
 *   matrix      Matrix4.elements (column-major) taking geometry space to world space. Default identity.
 *               VM16 accepts translation + uniform scale only; the scale becomes posScale.
 *   format      'VT36' | 'VM16'; default chooseFormat(geometry).
 *   slot        material slot: number, or array indexed by geometry.groups[].materialIndex. Default 0.
 *   flags       VT_FLAG_* bits for every vertex. Default 0.
 *   featureKey  u32 for every vertex. Default 0.
 *   tint        [r, g, b] 0..1 used when the geometry has no colour attribute. Default white.
 *   attributes  per-vertex overrides {slot, flags, featureKey, ao}: BufferAttributes, itemSize 1.
 *
 * Steps run in order: 'bounds' -> 'normals' (VT36 without normals) -> 'vertices' -> 'indices'.
 * `phase` names the current step. step(budget, out) does up to `budget` elements of the current step. During 'vertices' and 'indices'
 * it writes into `out` (Uint8Array with room for budget * stride or budget * 4 bytes) and returns
 * {step, first, count, bytes}: `count` elements written to `out` starting at element `first`.
 */
export function createPacker(geometry, opts = {}) {
  const format = opts.format ?? chooseFormat(geometry);
  if (!STRIDE[format]) throw new TypeError(`unknown vertex format ${format}`);
  const m = opts.matrix ?? IDENTITY;
  const n = geometry.attributes.position.count;
  const index = geometry.index;
  const indexCount = index ? index.count : n;
  const stride = STRIDE[format];
  const pos = reader(geometry.attributes.position);
  const origin = new Float64Array(3);
  let posScale = 1;

  if (format === FORMAT.VM16) {
    posScale = Math.hypot(m[0], m[1], m[2]);
    const sy = Math.hypot(m[4], m[5], m[6]), sz = Math.hypot(m[8], m[9], m[10]);
    const offDiag = Math.abs(m[1]) + Math.abs(m[2]) + Math.abs(m[4]) + Math.abs(m[6]) + Math.abs(m[8]) + Math.abs(m[9]);
    if (Math.abs(sy - posScale) > 1e-9 * posScale || Math.abs(sz - posScale) > 1e-9 * posScale || offDiag > 1e-9 * posScale) {
      throw new RangeError('VM16 needs a translation + uniform scale matrix (massing layout)');
    }
    if (geometry.attributes.position.itemSize !== 3) throw new RangeError('VM16 position needs itemSize 3');
    origin.set([m[12], m[13], m[14]]);  // block centre stays the origin: integer positions are kept as-is
  }

  // Per-vertex sources
  const attrs = opts.attributes ?? {};
  const nrm = reader(geometry.attributes.normal);
  const uv = reader(geometry.attributes.uv);
  const colorAttr = geometry.attributes.color;
  const color = reader(colorAttr);
  const colorItems = colorAttr?.itemSize ?? 0;
  const tint = opts.tint ?? [1, 1, 1];
  const slotOf = slotLookup(geometry, opts.slot ?? 0, index, n);
  const slotAttr = reader(attrs.slot), flagAttr = reader(attrs.flags), keyAttr = reader(attrs.featureKey), aoAttr = reader(attrs.ao);
  const flags = opts.flags ?? 0, featureKey = opts.featureKey ?? 0;
  const idx = index ? reader(index) : null;
  const nm = normalMatrix(m);

  const steps = [];
  if (format === FORMAT.VT36) steps.push('bounds');
  let accum = null;  // computed normals (float64 world space) for geometry without a normal attribute
  if (format === FORMAT.VT36 && !nrm) { steps.push('normals'); accum = new Float64Array(3 * n); }
  steps.push('vertices', 'indices');
  let stepAt = 0, cursor = 0;
  const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
  let radius2 = 0;

  const world = (i, out) => {
    const x = pos(i, 0), y = pos(i, 1), z = pos(i, 2);
    out[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
    out[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
    out[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
    return out;
  };
  const w = [0, 0, 0], w1 = [0, 0, 0], w2 = [0, 0, 0];

  const job = {
    format, stride, vertexCount: n, indexCount, origin, get posScale() { return posScale; },
    get phase() { return steps[stepAt] ?? 'done'; },
    get done() { return stepAt >= steps.length; },
    /** Bytes this job uploads in total. */
    bytes: n * stride + indexCount * 4,
    /** Origin-relative bounding sphere [x, y, z, r] in metres; final once done. */
    sphere: new Float32Array(4),
    step(budget, out) {
      const step = steps[stepAt];
      const total = step === 'indices' ? indexCount : step === 'normals' ? indexCount / 3 | 0 : n;
      const first = cursor;
      const count = Math.max(0, Math.min(budget, total - first));
      let bytes = 0;
      if (step === 'bounds') boundsRange(first, count);
      else if (step === 'normals') normalsRange(first, count);
      else if (step === 'vertices') bytes = (format === FORMAT.VT36 ? vt36Range : vm16Range)(first, count, out);
      else if (step === 'indices') bytes = indexRange(first, count, out);
      cursor += count;
      if (cursor >= total) {
        if (step === 'bounds') finishBounds();
        if (step === 'vertices') finishVertices();
        stepAt++;
        cursor = 0;
      }
      return {step, first, count, bytes};
    },
  };

  function boundsRange(first, count) {
    for (let i = first; i < first + count; i++) {
      world(i, w);
      for (let c = 0; c < 3; c++) { if (w[c] < lo[c]) lo[c] = w[c]; if (w[c] > hi[c]) hi[c] = w[c]; }
    }
  }
  function finishBounds() {
    if (n === 0) return;
    for (let c = 0; c < 3; c++) origin[c] = (lo[c] + hi[c]) / 2;
  }

  function normalsRange(first, count) {
    for (let t = first; t < first + count; t++) {
      const a = idx ? idx(3 * t, 0) : 3 * t, b = idx ? idx(3 * t + 1, 0) : 3 * t + 1, c = idx ? idx(3 * t + 2, 0) : 3 * t + 2;
      world(a, w); world(b, w1); world(c, w2);
      const ex = w1[0] - w[0], ey = w1[1] - w[1], ez = w1[2] - w[2];
      const fx = w2[0] - w[0], fy = w2[1] - w[1], fz = w2[2] - w[2];
      const nx = ey * fz - ez * fy, ny = ez * fx - ex * fz, nz = ex * fy - ey * fx;  // area-weighted
      for (const v of [a, b, c]) { accum[3 * v] += nx; accum[3 * v + 1] += ny; accum[3 * v + 2] += nz; }
    }
  }

  function vt36Range(first, count, out) {
    const dv = new DataView(out.buffer, out.byteOffset, count * stride);
    for (let k = 0; k < count; k++) {
      const i = first + k, b = k * stride;
      world(i, w);
      const px = w[0] - origin[0], py = w[1] - origin[1], pz = w[2] - origin[2];
      const r2 = px * px + py * py + pz * pz;
      if (r2 > radius2) radius2 = r2;
      dv.setFloat32(b + VT_POS, px, true);
      dv.setFloat32(b + VT_POS + 4, py, true);
      dv.setFloat32(b + VT_POS + 8, pz, true);
      let nx, ny, nz;
      if (nrm) {
        const x = nrm(i, 0), y = nrm(i, 1), z = nrm(i, 2);
        nx = nm[0] * x + nm[1] * y + nm[2] * z; ny = nm[3] * x + nm[4] * y + nm[5] * z; nz = nm[6] * x + nm[7] * y + nm[8] * z;
      } else { nx = accum[3 * i]; ny = accum[3 * i + 1]; nz = accum[3 * i + 2]; }
      const [ox, oy] = octEncode(nx, ny, nz);
      dv.setInt16(b + VT_NRM, ox, true);
      dv.setInt16(b + VT_NRM + 2, oy, true);
      dv.setFloat32(b + VT_UV, uv ? uv(i, 0) : 0, true);
      dv.setFloat32(b + VT_UV + 4, uv ? uv(i, 1) : 0, true);
      dv.setUint16(b + VT_SLOT, slotAttr ? slotAttr(i, 0) : slotOf(i), true);
      dv.setUint16(b + VT_SLOT + 2, flagAttr ? flagAttr(i, 0) : flags, true);
      for (let c = 0; c < 3; c++) out[b + VT_TINT + c] = unorm8(color ? color(i, c) : tint[c]);
      out[b + VT_TINT + 3] = unorm8(aoAttr ? aoAttr(i, 0) : 1);
      dv.setUint32(b + VT_KEY, keyAttr ? keyAttr(i, 0) : featureKey, true);
    }
    return count * stride;
  }

  function vm16Range(first, count, out) {
    const dv = new DataView(out.buffer, out.byteOffset, count * stride);
    const raw = color && colorAttr.array instanceof Uint8Array && !colorAttr.isInterleavedBufferAttribute ? colorAttr.array : null;
    for (let k = 0; k < count; k++) {
      const i = first + k, b = k * stride;
      const x = pos(i, 0), y = pos(i, 1), z = pos(i, 2);
      const r2 = x * x + y * y + z * z;
      if (r2 > radius2) radius2 = r2;
      dv.setInt16(b + VM_POS, x, true);
      dv.setInt16(b + VM_POS + 2, y, true);
      dv.setInt16(b + VM_POS + 4, z, true);
      dv.setInt16(b + VM_POS + 6, 0, true);
      // Massing colours are raw bytes (rgb + owner byte); copy them bit-exact.
      for (let c = 0; c < 4; c++) {
        out[b + VM_COLOR + c] = raw && c < colorItems ? raw[i * colorItems + c]
          : c < 3 ? unorm8(color ? color(i, c) : tint[c]) : (colorItems > 3 ? unorm8(color(i, 3)) : 0);
      }
      dv.setUint16(b + VM_SLOT, slotAttr ? slotAttr(i, 0) : slotOf(i), true);
      dv.setUint16(b + VM_SLOT + 2, flagAttr ? flagAttr(i, 0) : flags, true);
    }
    return count * stride;
  }

  function finishVertices() {
    job.sphere[3] = Math.sqrt(radius2) * posScale;
  }

  function indexRange(first, count, out) {
    const u32 = new Uint32Array(out.buffer, out.byteOffset, count);
    if (!index) for (let k = 0; k < count; k++) u32[k] = first + k;
    else if (!index.isInterleavedBufferAttribute) u32.set(index.array.subarray(first, first + count));
    else for (let k = 0; k < count; k++) u32[k] = idx(first + k, 0);
    return count * 4;
  }

  return job;
}

function slotLookup(geometry, slot, index, n) {
  if (!Array.isArray(slot)) return () => slot;
  // Material groups address index ranges; map each vertex to the slot of the first group that uses it.
  const perVertex = new Uint16Array(n);
  const idx = index ? reader(index) : null;
  for (const g of geometry.groups ?? []) {
    const s = slot[g.materialIndex ?? 0] ?? 0;
    const end = Math.min(g.start + g.count, index ? index.count : n);
    for (let k = g.start; k < end; k++) perVertex[idx ? idx(k, 0) : k] = s;
  }
  if (!geometry.groups?.length) perVertex.fill(slot[0] ?? 0);
  return (i) => perVertex[i];
}

/** Run a packer to completion. Returns {format, stride, vertexCount, indexCount, vertices (Uint8Array), indices (Uint32Array), origin, posScale, sphere}. */
export function convertGeometry(geometry, opts = {}) {
  const job = createPacker(geometry, opts);
  const vertices = new Uint8Array(job.vertexCount * job.stride);
  const indices = new Uint32Array(job.indexCount);
  while (!job.done) {
    const step = job.phase;
    const out = step === 'vertices' ? vertices : step === 'indices' ? new Uint8Array(indices.buffer) : null;
    // One step call covers the whole range; out views start at element 0.
    job.step(Infinity, out);
  }
  return {
    format: job.format, stride: job.stride, vertexCount: job.vertexCount, indexCount: job.indexCount,
    vertices, indices, origin: job.origin, posScale: job.posScale, sphere: job.sphere,
  };
}

/** Camera-relative origin as the GPU sees it: f32(origin - camera), subtraction in float64. */
export function originToCamera(origin, camera, out = new Float32Array(3), at = 0) {
  out[at] = origin[0] - camera[0];
  out[at + 1] = origin[1] - camera[1];
  out[at + 2] = origin[2] - camera[2];
  return out;
}

