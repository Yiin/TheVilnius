// Page entry (ARCH1 2.2): pick the renderer backend, install the WebGPU presenter when asked, then start
// Tyaicoon's main.js unchanged. ?renderer=webgl|webgpu|auto; the default is 'auto' (P5-01).
// Any WebGPU failure after presenter creation (before first frame, or unrecovered device loss after it)
// reloads once with renderer=webgl (fallback.js). window.__vtBackend reports {backend, reason}.
import {
  DEFAULT_BACKEND, fallBack, handleDeviceLost, isExplicitWebGPU, isSoftwareAdapter, pickBackend, recordBackend,
} from './webgpu/bridge/fallback.js';

// engine.js arrives with P2-09; until then the presenter clears to sky blue. A glob, not an import, so the
// build works with or without the file. P2-09 contract: export createEngine({adapter, device, canvas,
// context, format}) returning the engine interface documented in bridge/facade.js.
const engines = import.meta.glob('./webgpu/engine/engine.js');

function session() {
  try { return window.sessionStorage; } catch { return null; }
}
const env = {location: window.location, storage: session(), win: window};

async function startWebGPU() {
  const [{requestEngineDevice}, {createClearEngine, createPresenter}, {WebGLRenderer: RealRenderer}] = await Promise.all([
    import('./webgpu/engine/device.js'), import('./webgpu/bridge/facade.js'), import('three-real')]);
  let presenter = null;
  let lostReason = null;
  const gpu = await requestEngineDevice({onLost: detail => {
    handleDeviceLost(detail, {presenter, onEarlyLost: msg => { lostReason ??= msg; }});
  }});
  if (!gpu) throw new Error('no WebGPU adapter');
  if (isSoftwareAdapter(gpu.adapter)) throw new Error('software fallback adapter');
  const {adapter, device} = gpu;
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('no webgpu canvas context');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const load = engines['./webgpu/engine/engine.js'];
  const engine = load ? await (await load()).createEngine({adapter, device, canvas, context, format})
    : createClearEngine({device, context, format});
  if (lostReason) throw new Error(lostReason);
  // If this city ships the 6.5M Medziu_lajos crowns pack (and ?crowns=0 is not set), skip Tyaicoon's
  // redundant CPU vegetation & WebGL impostor atlas bake before main.js builds any tiles.
  const crownsDisabled = new URLSearchParams(window.location.search).get('crowns') === '0';
  if (!crownsDisabled && engine?.renderAssetsReady) {
    try {
      await Promise.race([engine.renderAssetsReady, new Promise(r => setTimeout(r, 800))]);
    } catch {}
    globalThis.__vtCrownsSkipVeg = Boolean(engine.pools?.renderAssets?.crowns);
  } else {
    globalThis.__vtCrownsSkipVeg = false;
  }
  presenter = createPresenter({
    canvas, engine, limits: device.limits,
    // 1x1 WebGL renderer for impostor bakes, read-backs and any member the facade does not handle.
    // A lost helper context drops its in-flight read-backs (the impostor bake), so loading would hang: fall back.
    helper: () => {
      const helperCanvas = document.createElement('canvas');
      helperCanvas.addEventListener('webglcontextlost', () => presenter.fail('helper WebGL context lost'));
      return new RealRenderer({canvas: helperCanvas, antialias: false});
    },
    onFail: reason => fallBack(reason, env),
    onFirstFrame: () => { if (window.__vtBackend) window.__vtBackend.presented = true; },
  });
  // Pipeline or validation errors before the first frame mean the engine cannot draw: fall back.
  device.addEventListener('uncapturederror', event => {
    if (!presenter.presented) presenter.fail(`GPU error: ${event.error?.message}`);
    else console.error('WebGPU error:', event.error?.message);
  });
  globalThis.__vtPresenter = presenter;
  recordBackend('webgpu', env);
  if (lostReason) {
    presenter.fail(lostReason);
    return false;
  }
  return true;
}

async function boot() {
  let backend = pickBackend(window.location.search, DEFAULT_BACKEND, navigator.gpu, env.storage);
  const explicitWebGPU = isExplicitWebGPU(window.location.search);
  let reason = null;
  if (backend === 'webgpu') {
    try {
      const ok = await startWebGPU();
      if (!ok) return;
    } catch (error) {
      delete globalThis.__vtPresenter;
      delete globalThis.__vtCrownsSkipVeg;
      reason = String(error?.message ?? error);
      // Explicit ?renderer=webgpu reloads once with renderer=webgl; auto-detection falls back in-process
      // before main.js starts, avoiding reload flicker and console errors on software-only browsers.
      if (explicitWebGPU) {
        if (fallBack(error, env)) return;
      } else {
        console.warn(`WebGPU unavailable (${reason}); falling back to WebGL.`);
      }
      backend = 'webgl';
    }
  }
  if (backend === 'webgl') recordBackend('webgl', {...env, reason});
  await import('./main.js');
}

boot();
