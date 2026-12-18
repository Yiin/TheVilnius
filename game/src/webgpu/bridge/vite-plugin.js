// The one Vite hook of the WebGPU renderer (ARCH1 2.2): 'three' resolves to three-shim.js and 'three-real'
// to three's own build, so every importer shares one three instance whose WebGLRenderer can be the WebGPU
// facade. Source transforms in TRANSFORMS patch Tyaicoon modules at build time without editing them.
import {fileURLToPath} from 'node:url';
import {materialKeys} from './material-keys.js';
import {webgpuPerf} from './webgpu-perf.js';

const game = new URL('../../../', import.meta.url);
export const THREE_SHIM = fileURLToPath(new URL('src/webgpu/bridge/three-shim.js', game));
export const THREE_REAL = fileURLToPath(new URL('node_modules/three/build/three.module.js', game));

// {name, test: RegExp on the module id, transform(code) -> code | null (anchor missing)}
export const TRANSFORMS = [materialKeys, webgpuPerf];

export function webgpuVite() {
  return {
    name: 'vt-webgpu-bridge',
    enforce: 'pre',
    config: () => ({resolve: {alias: [
      {find: /^three$/, replacement: THREE_SHIM},
      {find: /^three-real$/, replacement: THREE_REAL},
    ]}}),
    transform(code, id) {
      const file = id.split('?')[0];
      let changed = false;
      for (const entry of TRANSFORMS) {
        if (!entry.test.test(file)) continue;
        const patched = entry.transform(code);
        if (patched === null) this.warn(`${entry.name}: anchor not found in ${file}; WebGPU classification degrades`);
        else { code = patched; changed = true; }
      }
      return changed ? {code, map: null} : null;
    },
  };
}
