// Local lights (ARCH1 3.7). P2-09 stub: a CPU registry of dynamic lights with the final API, so vehicle
// headlights (P4-05) can register before clustered lighting lands. Nothing reaches the GPU yet.
// P3-07 replaces this file: resident lamp buffer, per-frame visible cull, clusters. It keeps
// registerDynamic(id, light), remove(id) and the members below.
//
// light: {position: [x, y, z] float64 world metres, colorClass 0-15, intensity, range (m), flags LIGHT_FLAG_*}

export function createLights() {
  const dynamic = new Map();
  return {
    registerDynamic(id, light) { dynamic.set(id, light); },
    remove(id) { return dynamic.delete(id); },
    get(id) { return dynamic.get(id) ?? null; },
    get dynamicCount() { return dynamic.size; },
    /** Per-frame upload and cull hook. The stub uploads nothing. */
    update(frame) {},
    dispose() { dynamic.clear(); },
  };
}
