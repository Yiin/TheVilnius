// WebGPU adapter/device bootstrap and per-pool VRAM accounting (ARCH1 6.1, 4.1).
export const GB = 1e9;
export const VRAM_CEILING = 8 * GB;

// Pool caps from ARCH1 section 4.1 (decimal bytes). The "browser" pool is an allowance, not tracked.
export const POOL_CAPS = Object.freeze({
  geometry: 2.0 * GB,
  materials: 2.2 * GB,
  ground: 0.75 * GB,
  shadows: 0.45 * GB,
  targets: 0.45 * GB,
  water: 0.35 * GB,
  staging: 0.45 * GB,
  drawlists: 0.15 * GB,
});
export const BROWSER_ALLOWANCE = 1.2 * GB;

export const WANTED_FEATURES = Object.freeze([
  'timestamp-query',
  'texture-compression-bc',
  'float32-filterable',
  'indirect-first-instance',
]);
export const WANTED_LIMITS = Object.freeze(['maxStorageBufferBindingSize', 'maxBufferSize']);

/** Pool label is "<pool>" or "<pool>/<detail>"; only the pool part is accounted against caps. */
export function createVramTracker(caps = POOL_CAPS, ceiling = VRAM_CEILING) {
  const pools = new Map(); // pool -> {bytes, labels: Map(label -> bytes)}
  const poolOf = (label) => String(label).split('/')[0];
  let total = 0;
  return {
    track(label, bytes) {
      if (!(bytes >= 0)) throw new RangeError(`track(${label}): bytes must be >= 0`);
      const pool = poolOf(label);
      const p = pools.get(pool) ?? {bytes: 0, labels: new Map()};
      pools.set(pool, p);
      p.bytes += bytes;
      p.labels.set(label, (p.labels.get(label) ?? 0) + bytes);
      total += bytes;
      return this.status(pool);
    },
    untrack(label, bytes) {
      const pool = poolOf(label);
      const p = pools.get(pool);
      const have = p?.labels.get(label) ?? 0;
      if (!(bytes >= 0) || bytes > have) throw new RangeError(`untrack(${label}): ${bytes} exceeds tracked ${have}`);
      p.bytes -= bytes;
      total -= bytes;
      if (have === bytes) p.labels.delete(label);
      else p.labels.set(label, have - bytes);
      return this.status(pool);
    },
    status(pool) {
      const bytes = pools.get(pool)?.bytes ?? 0;
      const cap = caps[pool] ?? null;
      return {pool, bytes, cap, overCap: cap !== null && bytes > cap};
    },
    snapshot() {
      const byPool = {};
      for (const [pool, p] of pools) byPool[pool] = {...this.status(pool), labels: Object.fromEntries(p.labels)};
      return {
        total,
        ceiling,
        browserAllowance: BROWSER_ALLOWANCE,
        overCeiling: total + BROWSER_ALLOWANCE > ceiling,
        pools: byPool,
      };
    },
  };
}

// Process-wide tracker: every GPU allocation in the engine goes through these.
export const vram = createVramTracker();
export const track = (label, bytes) => vram.track(label, bytes);
export const untrack = (label, bytes) => vram.untrack(label, bytes);

/**
 * Acquire adapter and device. Requests every wanted feature the adapter has and the adapter maxima for
 * the wanted limits. Returns null when WebGPU is unavailable (caller falls back to WebGL).
 */
export async function requestEngineDevice({gpu = globalThis.navigator?.gpu, onLost, powerPreference = 'high-performance'} = {}) {
  if (!gpu) return null;
  const adapter = await gpu.requestAdapter({powerPreference});
  if (!adapter) return null;
  const requiredFeatures = WANTED_FEATURES.filter((f) => adapter.features.has(f));
  const requiredLimits = {};
  for (const name of WANTED_LIMITS) if (adapter.limits[name] !== undefined) requiredLimits[name] = adapter.limits[name];
  const device = await adapter.requestDevice({requiredFeatures, requiredLimits});
  const info = {
    features: Object.fromEntries(WANTED_FEATURES.map((f) => [f, requiredFeatures.includes(f)])),
    limits: {...requiredLimits},
    adapter: adapter.info ? {vendor: adapter.info.vendor, architecture: adapter.info.architecture, description: adapter.info.description} : null,
  };
  const lost = device.lost.then((l) => {
    const detail = {reason: l.reason, message: l.message};
    onLost?.(detail);
    return detail;
  });
  return {adapter, device, info, lost, vram};
}
