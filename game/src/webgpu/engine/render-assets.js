// Enhanced render-assets (ARCH1 3.8, 5 item 7; pool "ground"). Optional content-addressed assets: tree crowns,
// sky visibility atlas, roof swaps.
// P2-09 stub: nothing loads. It holds a 1x1 white sky-visibility placeholder for group 2 binding 7, so
// lighting sees "open sky" everywhere. P4-08 replaces this file with the loader and keeps
// createRenderAssets() and its members.
import {track, untrack} from './device.js';
import {TEXTURE_USAGE} from './targets.js';
import {TEXTURES} from './contract.js';

const PLACEHOLDER_BYTES = 4;

export function createRenderAssets({device, vram = {track, untrack}} = {}) {
  const texture = device.createTexture({label: 'vt:render-assets:sky-visibility', size: [1, 1],
    format: TEXTURES.skyVisibilityAtlas.format, usage: TEXTURE_USAGE.TEXTURE_BINDING | TEXTURE_USAGE.COPY_DST});
  vram.track('ground/placeholder', PLACEHOLDER_BYTES);
  device.queue?.writeTexture?.({texture}, new Uint8Array([255, 255, 255, 255]), {bytesPerRow: 4}, [1, 1]);
  return {
    available: false,
    crowns: null,
    skyVisibility: {texture, view: texture.createView()},
    /** Read render-assets/index.json. Resolves false when there are no enhanced assets. */
    async load() { return false; },
    dispose() {
      texture.destroy?.();
      vram.untrack('ground/placeholder', PLACEHOLDER_BYTES);
    },
  };
}
