// Stall-free GPU timestamp profiler (ARCH1 6.1). Exposes window.__vtProf.snapshot() and a ?gpuprof=1 HUD.
import {vram} from './device.js';

const BUF_COPY_SRC = 4, BUF_COPY_DST = 8, BUF_MAP_READ = 1, BUF_QUERY_RESOLVE = 0x200;
const MAP_READ = 1;
export const RING = 4;
export const WINDOW = 300;

/** Nearest-rank percentile of an unsorted array. */
export function percentile(values, p) {
  if (!values.length) return 0;
  const s = [...values].sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.ceil((p / 100) * s.length) - 1))];
}

/** Rolling window of samples with avg/p95/p99/max (O(1) zero-GC ring buffer). */
export function createRolling(size = WINDOW) {
  const buf = new Float64Array(size);
  let head = 0, len = 0;
  function values() {
    const out = new Array(len);
    const start = len < size ? 0 : head;
    for (let i = 0; i < len; i++) out[i] = buf[(start + i) % size];
    return out;
  }
  return {
    push(v) {
      buf[head] = v;
      head = (head + 1) % size;
      if (len < size) len++;
    },
    stats() {
      if (!len) return {n: 0, avg: 0, p95: 0, p99: 0, max: 0};
      const vals = values();
      let sum = 0, mx = -Infinity;
      for (let i = 0; i < len; i++) { const x = vals[i]; sum += x; if (x > mx) mx = x; }
      return {n: len, avg: sum / len, p95: percentile(vals, 95), p99: percentile(vals, 99), max: mx};
    },
    values,
  };
}

/** Frame interval stats. 1% low fps = 1000 / mean of the slowest 1% of frames (at least one frame). */
export function frameIntervalStats(intervals) {
  const n = intervals.length;
  if (!n) return {frames: 0, avgMs: 0, p95Ms: 0, p99Ms: 0, fps: 0, onePctLowFps: 0};
  const avg = intervals.reduce((a, b) => a + b, 0) / n;
  const worst = [...intervals].sort((a, b) => b - a).slice(0, Math.max(1, Math.ceil(n * 0.01)));
  const worstAvg = worst.reduce((a, b) => a + b, 0) / worst.length;
  return {frames: n, avgMs: avg, p95Ms: percentile(intervals, 95), p99Ms: percentile(intervals, 99), fps: 1000 / avg, onePctLowFps: 1000 / worstAvg};
}

export function createGpuProfiler({device, maxPasses = 32, window: win = WINDOW} = {}) {
  const hasTs = !!device?.features?.has('timestamp-query');
  const passStats = new Map();
  const cpuStats = new Map();
  const counters = {};
  const intervals = createRolling(win);
  const envelope = createRolling(win);
  let lastNow = null;
  let frameNames = [];
  let dropped = 0;
  let resolved = 0;
  let head = 0;

  let querySet = null, resolveBuf = null, ring = [];
  if (hasTs) {
    const n = maxPasses * 2;
    querySet = device.createQuerySet({type: 'timestamp', count: n});
    resolveBuf = device.createBuffer({size: n * 8, usage: BUF_QUERY_RESOLVE | BUF_COPY_SRC});
    ring = Array.from({length: RING}, () => ({
      buffer: device.createBuffer({size: n * 8, usage: BUF_COPY_DST | BUF_MAP_READ}),
      busy: false,
      names: [],
    }));
  }

  const roll = (map, name) => map.get(name) ?? (map.set(name, createRolling(win)), map.get(name));

  function readSlot(slot) {
    const t = new BigUint64Array(slot.buffer.getMappedRange().slice(0));
    slot.buffer.unmap();
    let lo = Infinity, hi = 0n;
    slot.names.forEach((name, i) => {
      const b = t[i * 2], e = t[i * 2 + 1];
      if (e < b) return; // disjoint/garbage timestamps
      roll(passStats, name).push(Number(e - b) / 1e6);
      if (Number(b) < lo) lo = Number(b);
      if (e > hi) hi = e;
    });
    if (slot.names.length && hi > 0n) envelope.push((Number(hi) - lo) / 1e6);
    resolved++;
  }

  return {
    hasTimestamps: hasTs,
    /** Call once per frame with performance.now(). */
    frame(nowMs) {
      if (lastNow !== null) intervals.push(nowMs - lastNow);
      lastNow = nowMs;
      frameNames = [];
    },
    /** timestampWrites for a render/compute pass descriptor, or undefined (no support / out of slots). */
    passWrites(name) {
      if (!hasTs || frameNames.length >= maxPasses) return undefined;
      const i = frameNames.push(name) - 1;
      return {querySet, beginningOfPassWriteIndex: i * 2, endOfPassWriteIndex: i * 2 + 1};
    },
    recordCpu(name, ms) { roll(cpuStats, name).push(ms); },
    setCounter(name, value) { counters[name] = value; },
    /** Encode resolve and copy into the next ring slot. Returns the slot to hand to submitted(), or null. */
    resolve(encoder) {
      if (!hasTs || !frameNames.length) return null;
      const slot = ring[head];
      if (slot.busy) { dropped++; return null; } // GPU/CPU readback still in flight: skip, never wait
      head = (head + 1) % RING;
      slot.busy = true;
      slot.names = frameNames;
      const bytes = frameNames.length * 16;
      encoder.resolveQuerySet(querySet, 0, frameNames.length * 2, resolveBuf, 0);
      encoder.copyBufferToBuffer(resolveBuf, 0, slot.buffer, 0, bytes);
      return slot;
    },
    /** Call right after queue.submit(). Starts the async readback without awaiting it. */
    submitted(slot) {
      if (!slot) return;
      slot.buffer.mapAsync(MAP_READ).then(() => readSlot(slot)).catch(() => { dropped++; }).finally(() => { slot.busy = false; });
    },
    snapshot() {
      const passes = {};
      for (const [k, r] of passStats) passes[k] = r.stats();
      const cpu = {};
      for (const [k, r] of cpuStats) cpu[k] = r.stats();
      return {
        timestamps: hasTs,
        passes,
        gpuEnvelopeMs: envelope.stats(),
        cpu,
        frame: frameIntervalStats(intervals.values()),
        counters: {...counters},
        uploadBacklog: counters.uploadBacklog ?? 0,
        ring: {size: RING, resolved, dropped},
        vram: vram.snapshot(),
      };
    },
  };
}

const f = (v) => v.toFixed(2);
export function formatHud(s) {
  const lines = [`${f(s.frame.fps)} fps  1%low ${f(s.frame.onePctLowFps)}  p95 ${f(s.frame.p95Ms)}ms`];
  if (!s.timestamps) lines.push('no timestamp-query');
  for (const [k, p] of Object.entries(s.passes)) lines.push(`${k}: avg ${f(p.avg)} p95 ${f(p.p95)} ms`);
  lines.push(`vram ${(s.vram.total / 1e9).toFixed(2)} GB`);
  for (const [k, p] of Object.entries(s.vram.pools)) lines.push(`  ${k}: ${(p.bytes / 1e6).toFixed(0)} MB${p.overCap ? ' OVER' : ''}`);
  for (const [k, v] of Object.entries(s.counters)) lines.push(`${k}: ${v}`);
  return lines.join('\n');
}

/** Install window.__vtProf, and the HUD overlay when the URL has ?gpuprof=1. */
export function installProfiler(profiler, {win = globalThis.window, doc = globalThis.document} = {}) {
  if (!win) return null;
  win.__vtProf = {snapshot: () => profiler.snapshot()};
  if (!/[?&]gpuprof=1(&|$)/.test(win.location?.search ?? '') || !doc) return win.__vtProf;
  const el = doc.createElement('pre');
  el.style.cssText = 'position:fixed;top:4px;left:4px;margin:0;padding:6px 8px;z-index:99999;pointer-events:none;font:11px/1.3 monospace;color:#9f9;background:rgba(0,0,0,.65)';
  doc.body.appendChild(el);
  const timer = win.setInterval(() => { el.textContent = formatHud(profiler.snapshot()); }, 250);
  win.__vtProf.dispose = () => { win.clearInterval(timer); el.remove(); };
  return win.__vtProf;
}
