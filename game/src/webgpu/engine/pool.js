// GPU geometry pool: vertex banks per format, uint32 index banks, a coalescing range allocator,
// a budgeted nearest-first upload queue and fence-aware freeing (ARCH1 3.4, 5.2, 5.3).
//
// Per frame:   pool.update({camera})   uploads at most 8 MiB and about 0.55 ms of packing, nearest first.
//              queue.submit(...)
//              pool.afterSubmit()      starts the fence for ranges released this frame.
// A geometry's 'dispose' event (or pool.release) retires its ranges. They rejoin the free list only
// after queue.onSubmittedWorkDone() resolves, so no in-flight draw reads overwritten data.

import {BANK_MAX_BYTES} from './contract.js';
import {track, untrack} from './device.js';
import {chooseFormat, createPacker, STRIDE} from './convert.js';

export const UPLOAD_BYTES_PER_FRAME = 8 * 1024 * 1024;
export const UPLOAD_MS_PER_FRAME = 0.55;
// GPUBufferUsage bit values from the WebGPU spec (the global is browser-only).
export const BUFFER_USAGE = Object.freeze({COPY_DST: 0x8, INDEX: 0x10, VERTEX: 0x20});

const INDEX = 'index';
const UNIT_BYTES = Object.freeze({...STRIDE, [INDEX]: 4});
const MIN_CHUNK = 64;
const MAX_CHUNK = 65536;

// ---------------------------------------------------------------------------
// Range allocator over [0, capacity) units. Best fit; free ranges coalesce with their neighbours.

export function createRangeAllocator(capacity) {
  const free = capacity > 0 ? [{offset: 0, size: capacity}] : [];  // sorted by offset, never adjacent
  let used = 0;

  // First free range with offset > `offset`.
  function after(offset) {
    let lo = 0, hi = free.length;
    while (lo < hi) { const mid = (lo + hi) >> 1; if (free[mid].offset > offset) hi = mid; else lo = mid + 1; }
    return lo;
  }

  return {
    capacity,
    /** Returns the offset of a `size`-unit range, or -1 when no free range is large enough. */
    alloc(size) {
      if (size === 0) return 0;
      let best = -1;
      for (let i = 0; i < free.length; i++) {
        if (free[i].size >= size && (best < 0 || free[i].size < free[best].size)) best = i;
        if (best >= 0 && free[best].size === size) break;
      }
      if (best < 0) return -1;
      const r = free[best];
      const offset = r.offset;
      if (r.size === size) free.splice(best, 1);
      else { r.offset += size; r.size -= size; }
      used += size;
      return offset;
    },
    free(offset, size) {
      if (size === 0) return;
      if (!(offset >= 0 && offset + size <= capacity)) throw new RangeError(`free(${offset}, ${size}) outside 0..${capacity}`);
      const i = after(offset);
      const prev = free[i - 1], next = free[i];
      if ((prev && prev.offset + prev.size > offset) || (next && offset + size > next.offset)) {
        throw new RangeError(`free(${offset}, ${size}) overlaps a free range (double free)`);
      }
      const joinPrev = prev && prev.offset + prev.size === offset;
      const joinNext = next && offset + size === next.offset;
      if (joinPrev && joinNext) { prev.size += size + next.size; free.splice(i, 1); }
      else if (joinPrev) prev.size += size;
      else if (joinNext) { next.offset = offset; next.size += size; }
      else free.splice(i, 0, {offset, size});
      used -= size;
    },
    stats() {
      let largest = 0;
      for (const r of free) if (r.size > largest) largest = r.size;
      return {capacity, used, free: capacity - used, largestFree: largest, fragments: free.length};
    },
  };
}

// ---------------------------------------------------------------------------
// Geometry pool

/**
 * options:
 *   device      GPUDevice (createBuffer, queue.writeBuffer, queue.onSubmittedWorkDone, limits).
 *   bankBytes   bank size; default min(device.limits.maxBufferSize, 256 MiB).
 *   vram        {track, untrack} accounting hooks; default device.js process tracker ("geometry/<kind>").
 *   now         clock in ms; default performance.now.
 *   uploadBytes, uploadMs   per-frame caps; default 8 MiB and 0.55 ms.
 *   onResident(entry), onRelease(entry)   residency callbacks for the draw-record owner.
 */
export function createGeometryPool({
  device,
  bankBytes = Math.min(device.limits?.maxBufferSize ?? BANK_MAX_BYTES, BANK_MAX_BYTES),
  bankBytesByKind = null,
  vram = {track, untrack},
  now = () => performance.now(),
  uploadBytes = UPLOAD_BYTES_PER_FRAME,
  uploadMs = UPLOAD_MS_PER_FRAME,
  onResident,
  onRelease,
} = {}) {
  const banks = {VT36: [], VM16: [], [INDEX]: []};
  const entries = new WeakMap();
  const queue = [];
  let retiring = [];       // ranges released since the last afterSubmit()
  let fenced = 0;          // ranges waiting on onSubmittedWorkDone
  let resident = 0;
  const staging = new Uint8Array(MAX_CHUNK * Math.max(...Object.values(UNIT_BYTES)));
  const msPerElement = {bounds: 2e-4, normals: 5e-4, vertices: 1e-3, indices: 1e-4};  // EMA, refined while running
  let lastFrame = {bytes: 0, ms: 0, steps: 0, completed: 0};
  const maxBufSize = device.limits?.maxBufferSize ?? BANK_MAX_BYTES;

  function bankBytesFor(kind) {
    const custom = bankBytesByKind?.[kind];
    return custom > 0 ? Math.min(maxBufSize, custom) : bankBytes;
  }

  function unitsPerBank(kind) { return Math.floor(bankBytesFor(kind) / UNIT_BYTES[kind]); }

  function addBank(kind) {
    const units = unitsPerBank(kind);
    const size = units * UNIT_BYTES[kind];
    const id = banks[kind].length;
    const usage = BUFFER_USAGE.COPY_DST | (kind === INDEX ? BUFFER_USAGE.INDEX : BUFFER_USAGE.VERTEX);
    const buffer = device.createBuffer({label: `vt:pool:${kind}:${id}`, size, usage});
    vram.track(`geometry/${kind}`, size);
    const bank = {kind, id, buffer, size, alloc: createRangeAllocator(units)};
    banks[kind].push(bank);
    return bank;
  }

  function allocate(kind, units) {
    for (const bank of banks[kind]) {
      const offset = bank.alloc.alloc(units);
      if (offset >= 0) return {bank, offset, units};
    }
    const bank = addBank(kind);
    return {bank, offset: bank.alloc.alloc(units), units};
  }

  function begin(e) {
    e.job = createPacker(e.options?.sourceGeometry ?? e.geometry, e.options);
    e.vertexRange = allocate(e.job.format, e.job.vertexCount);
    e.indexRange = allocate(INDEX, e.job.indexCount);
    Object.assign(e, {
      state: 'uploading',
      format: e.job.format,
      vertexBuffer: e.vertexRange.bank.buffer, vertexBank: e.vertexRange.bank.id, baseVertex: e.vertexRange.offset,
      indexBuffer: e.indexRange.bank.buffer, indexBank: e.indexRange.bank.id, firstIndex: e.indexRange.offset,
      origin: e.job.origin, posScale: e.job.posScale, sphere: e.job.sphere,
    });
  }

  function finish(e) {
    e.state = 'resident';
    e.job = null;
    if (e.options?.sourceGeometry) e.options.sourceGeometry = null;
    resident++;
    onResident?.(e);
  }

  function centreOf(geometry, options) {
    if (options.center) return options.center;
    const m = options.matrix;
    const box = geometry.boundingBox;
    const c = geometry.boundingSphere?.center
      ?? (box ? {x: (box.min.x + box.max.x) / 2, y: (box.min.y + box.max.y) / 2, z: (box.min.z + box.max.z) / 2} : null);
    const x = c?.x ?? 0, y = c?.y ?? 0, z = c?.z ?? 0;
    if (!m) return [x, y, z];
    return [m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13], m[2] * x + m[6] * y + m[10] * z + m[14]];
  }

  const pool = {
    banks,
    bankBytes,

    /**
     * Queue `geometry` for upload (no-op when already known). `options` go to convert.createPacker,
     * plus `center`: float64 world point used for nearest-first order (default bounding sphere centre).
     */
    request(geometry, options = {}) {
      const known = entries.get(geometry);
      if (known) return known;
      const src = options.sourceGeometry ?? geometry;
      const vertexCount = src.attributes.position.count;
      const indexCount = src.index ? src.index.count : vertexCount;
      const kind = options.format ?? chooseFormat(src);
      if (vertexCount > unitsPerBank(kind) || indexCount > unitsPerBank(INDEX)) {
        throw new RangeError(`geometry with ${vertexCount} vertices / ${indexCount} indices exceeds one ${bankBytesFor(kind)}-byte bank`);
      }
      const e = {
        geometry, options, state: 'queued', job: null, center: centreOf(src, options), distance: Infinity,
        vertexCount, indexCount, bytes: vertexCount * UNIT_BYTES[kind] + indexCount * 4,
      };
      e.onDispose = () => pool.release(geometry);
      geometry.addEventListener?.('dispose', e.onDispose);
      entries.set(geometry, e);
      queue.push(e);
      return e;
    },

    get(geometry) { return entries.get(geometry) ?? null; },

    /** Drop `geometry`. Its ranges are freed after the GPU finishes the work submitted before the next afterSubmit(). */
    release(geometry) {
      const e = entries.get(geometry);
      if (!e) return;
      entries.delete(geometry);
      geometry.removeEventListener?.('dispose', e.onDispose);
      const q = queue.indexOf(e);
      if (q >= 0) queue.splice(q, 1);
      const wasResident = e.state === 'resident';
      if (e.vertexRange) retiring.push(e.vertexRange, e.indexRange);
      e.state = e.vertexRange ? 'retiring' : 'released';
      e.job = null;
      if (e.options?.sourceGeometry) e.options.sourceGeometry = null;
      if (wasResident) { resident--; onRelease?.(e); }
    },

    /** Call after each queue.submit(). Retired ranges return to the free list once that work is done. */
    afterSubmit() {
      if (!retiring.length) return null;
      const batch = retiring;
      retiring = [];
      fenced += batch.length;
      return device.queue.onSubmittedWorkDone().then(() => {
        for (const r of batch) r.bank.alloc.free(r.offset, r.units);
        fenced -= batch.length;
      });
    },

    /** Upload work for one frame, nearest to `camera` (float64 world xyz) first. */
    update({camera, uploadMs: frameMs = uploadMs, uploadBytes: frameBytes = uploadBytes} = {}) {
      if (!queue.length) {
        lastFrame = {bytes: 0, ms: 0, steps: 0, completed: 0};
        return lastFrame;
      }
      const start = now();
      let bytes = 0, steps = 0, completed = 0;
      if (camera && queue.length > 1) {
        const cx = camera[0], cy = camera[1], cz = camera[2];
        for (let i = 0; i < queue.length; i++) {
          const e = queue[i];
          const dx = e.center[0] - cx, dy = e.center[1] - cy, dz = e.center[2] - cz;
          e.distance = dx * dx + dy * dy + dz * dz;
        }
        queue.sort((a, b) => a.distance - b.distance);
      }
      while (queue.length) {
        const elapsed = now() - start;
        if (elapsed >= frameMs || bytes >= frameBytes) break;
        const e = queue[0];
        if (!e.job) begin(e);
        const job = e.job;
        const step = job.phase;
        if (step === 'done') { queue.shift(); finish(e); completed++; continue; }
        const unit = step === 'vertices' ? job.stride : step === 'indices' ? 4 : 0;
        let budget = Math.floor((frameMs - elapsed) / msPerElement[step]);
        budget = Math.max(MIN_CHUNK, Math.min(MAX_CHUNK, budget));
        if (unit) budget = Math.min(budget, Math.floor((frameBytes - bytes) / unit));
        if (budget <= 0) break;
        const t0 = now();
        const r = job.step(budget, staging);
        const dt = now() - t0;
        if (r.count > 0) msPerElement[step] = 0.7 * msPerElement[step] + 0.3 * Math.max(dt / r.count, 1e-7);
        if (r.bytes) {
          const range = step === 'vertices' ? e.vertexRange : e.indexRange;
          device.queue.writeBuffer(range.bank.buffer, (range.offset + r.first) * unit, staging, 0, r.bytes);
          bytes += r.bytes;
        }
        steps++;
        if (job.done) { queue.shift(); finish(e); completed++; }
      }
      lastFrame = {bytes, ms: now() - start, steps, completed};
      return lastFrame;
    },

    stats() {
      const out = {queued: queue.length, resident, retiring: retiring.length, fenced, lastFrame, banks: {}};
      for (const [kind, list] of Object.entries(banks)) out.banks[kind] = list.map((b) => ({id: b.id, bytes: b.size, ...b.alloc.stats()}));
      return out;
    },

    /** Destroy every bank and return its bytes to the VRAM tracker. */
    destroy() {
      for (const [kind, list] of Object.entries(banks)) {
        for (const b of list) { b.buffer.destroy?.(); vram.untrack(`geometry/${kind}`, b.size); }
        list.length = 0;
      }
      queue.length = 0;
      retiring = [];
    },
  };
  return pool;
}
