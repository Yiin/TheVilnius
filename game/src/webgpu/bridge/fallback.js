// Backend choice and the reload to WebGL (ARCH1 2.2, 2.4). No DOM work at import: bootstrap.js passes in
// location, sessionStorage and the window, so Node tests drive these with plain objects.

// Stays 'webgl' until P5-01 flips it to 'auto' after parity passes.
export const DEFAULT_BACKEND = 'webgl';
export const BACKENDS = ['webgl', 'webgpu', 'auto'];
// Set just before the fallback reload and read once by the next boot, so window.__vtBackend says why the
// page runs WebGL and a second failure in the same tab never reloads again.
export const FALLBACK_KEY = 'vt.webgpuFallback';

// 'webgl' or 'webgpu'. ?renderer= wins over the default; 'auto' takes WebGPU only when navigator.gpu exists.
export function pickBackend(search, defaultBackend = DEFAULT_BACKEND, gpu = undefined) {
  const asked = new URLSearchParams(search).get('renderer');
  const choice = BACKENDS.includes(asked) ? asked : defaultBackend;
  if (choice === 'auto') return gpu ? 'webgpu' : 'webgl';
  return choice;
}

// The current URL with renderer=webgl; cam, time, season and date stay as the game wrote them.
export function fallbackUrl(href) {
  const url = new URL(href);
  url.searchParams.set('renderer', 'webgl');
  return url.toString();
}

function readFlag(storage) {
  try { return storage?.getItem(FALLBACK_KEY) ?? null; } catch { return null; }
}

// Reloads once with renderer=webgl. Returns false (and reloads nothing) when this tab already fell back
// and the flag was not consumed yet, which breaks a reload loop.
export function fallBack(reason, {location, storage, win} = {}) {
  const why = String(reason?.message ?? reason ?? 'unknown');
  if (win) win.__vtBackend = {backend: 'webgpu', reason: why, failed: true};
  if (readFlag(storage) !== null) return false;
  try { storage?.setItem(FALLBACK_KEY, why); } catch { /* private mode: the URL alone still stops the loop */ }
  console.warn(`WebGPU renderer failed (${why}); reloading with renderer=webgl.`);
  location.replace(fallbackUrl(location.href));
  return true;
}

// window.__vtBackend for this boot. A WebGL boot that follows a fallback reload reports the failure reason
// and consumes the flag; the bench fails a WebGPU run that reports backend 'webgl'.
export function recordBackend(backend, {storage, win, reason = null} = {}) {
  let why = reason;
  if (backend === 'webgl') {
    const flag = readFlag(storage);
    if (flag !== null) {
      why ??= flag;
      try { storage.removeItem(FALLBACK_KEY); } catch { /* ignore */ }
    }
  }
  const state = {backend, reason: why};
  if (win) win.__vtBackend = state;
  return state;
}
