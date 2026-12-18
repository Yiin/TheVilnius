// Page entry (ARCH1 2.2): pick the renderer backend, install the WebGPU presenter when asked, then start
// Tyaicoon's main.js unchanged. ?renderer=webgl|webgpu|auto; the default stays WebGL until P5-01.
// Any WebGPU failure before the first presented frame, and device loss after it, reloads once with
// renderer=webgl (fallback.js). window.__vtBackend reports {backend, reason}.
import {DEFAULT_BACKEND, fallBack, pickBackend, recordBackend} from './webgpu/bridge/fallback.js';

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
  const gpu = await requestEngineDevice({onLost: ({reason, message}) => {
    if (reason !== 'destroyed') presenter?.fail(`device lost: ${message || reason}`);
  }});
  if (!gpu) throw new Error('no WebGPU adapter');
  if (gpu.adapter.info?.isFallbackAdapter || gpu.adapter.isFallbackAdapter) throw new Error('software fallback adapter');
  const {adapter, device} = gpu;
  const canvas = document.createElement('canvas');
  const context = canvas.getContext('webgpu');
  if (!context) throw new Error('no webgpu canvas context');
  const format = navigator.gpu.getPreferredCanvasFormat();
  const load = engines['./webgpu/engine/engine.js'];
  const engine = load ? await (await load()).createEngine({adapter, device, canvas, context, format})
    : createClearEngine({device, context, format});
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
    onFirstFrame: () => { window.__vtBackend.presented = true; },
  });
  // Pipeline or validation errors before the first frame mean the engine cannot draw: fall back.
  device.addEventListener('uncapturederror', event => {
    if (!presenter.presented) presenter.fail(`GPU error: ${event.error?.message}`);
    else console.error('WebGPU error:', event.error?.message);
  });
  globalThis.__vtPresenter = presenter;
  recordBackend('webgpu', env);
}

async function boot() {
  let backend = pickBackend(window.location.search, DEFAULT_BACKEND, navigator.gpu);
  let reason = null;
  if (backend === 'webgpu') {
    try {
      await startWebGPU();
    } catch (error) {
      console.error(error);
      delete globalThis.__vtPresenter;
      // A reload is on its way; main.js would only start a second renderer.
      if (fallBack(error, env)) return;
      backend = 'webgl';
      reason = String(error?.message ?? error);
    }
  }
  if (backend === 'webgl') recordBackend('webgl', {...env, reason});
  await import('./main.js');
}

boot();
