// Ground pages (ARCH1 5 item 6, 4.1; pool "ground", cap 0.75 GB with render-assets).
// P2-09 stub: no orthophoto or near-ground pages. It holds 1x1 placeholder arrays for group 0 bindings 11
// (orthophoto, rgba8unorm-srgb) and 12 (near-ground class + tint, rgba8uint). P4-06 replaces this file with the
// page streamer and keeps createGround() and its members.
import {track, untrack} from './device.js';
import {TEXTURE_USAGE} from './targets.js';
import {TEXTURES} from './contract.js';

const PAGES = Object.freeze({orthoPages: TEXTURES.orthoPages.format, nearGroundPages: TEXTURES.nearGroundPages.format});
const PLACEHOLDER_BYTES = 4;

export function createGround({device, vram = {track, untrack}} = {}) {
  const pages = {};
  for (const [name, format] of Object.entries(PAGES)) {
    const texture = device.createTexture({label: `vt:ground:${name}`, size: [1, 1, 1], format,
      usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
    vram.track('ground/placeholder', PLACEHOLDER_BYTES);
    pages[name] = {texture, view: texture.createView({dimension: '2d-array'})};
  }
  return {
    available: false,
    pages,
    /** Stream pages toward the camera within the frame budget. The stub has nothing to stream. */
    update(frame) {},
    dispose() {
      for (const {texture} of Object.values(pages)) { texture.destroy?.(); vram.untrack('ground/placeholder', PLACEHOLDER_BYTES); }
    },
  };
}
