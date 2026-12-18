// Material texture arrays (ARCH1 3.3, 4.1; pool "materials", cap 2.20 GB).
// P2-09 stub: no texture pack. It holds 1x1 placeholder arrays for group 0 bindings 1-4 and reports
// proceduralOnly, so shaders take the procedural path (FRAME_FLAG_PROCEDURAL_ONLY). P3-05 replaces this file
// with the KTX2 loader and keeps createTextures() and its members.
import {track, untrack} from './device.js';
import {TEXTURE_USAGE} from './targets.js';

export const SURFACE_ARRAYS = Object.freeze(['surf2kAlbedo', 'surf2kNra', 'surf1kAlbedo', 'surf1kNra']);
const PLACEHOLDER_BYTES = 4;

export function createTextures({device, vram = {track, untrack}} = {}) {
  const arrays = {};
  for (const name of SURFACE_ARRAYS) {
    const texture = device.createTexture({label: `vt:textures:${name}`, size: [1, 1, 1], format: 'rgba8unorm',
      usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
    vram.track('materials/placeholder', PLACEHOLDER_BYTES);
    arrays[name] = {texture, view: texture.createView({dimension: '2d-array'})};
  }
  return {
    proceduralOnly: true,
    arrays,
    /** Load the texture pack. The stub has none. */
    async load() { return false; },
    dispose() {
      for (const {texture} of Object.values(arrays)) { texture.destroy?.(); vram.untrack('materials/placeholder', PLACEHOLDER_BYTES); }
    },
  };
}
