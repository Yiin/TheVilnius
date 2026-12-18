// Render targets (ARCH1 4, 4.1): the screen-sized targets every pass shares, plus the fixed shadow cascade
// array. resize() reallocates the screen-sized set and frees the old one; every allocation is tracked in the
// "targets" pool (cap 0.45 GB) and the cascades in "shadows".

import {DEPTH, TEXTURES} from './contract.js';
import {track, untrack} from './device.js';

// GPUTextureUsage bit values from the WebGPU spec (the global is browser-only).
export const TEXTURE_USAGE = Object.freeze({COPY_SRC: 0x1, COPY_DST: 0x2, TEXTURE_BINDING: 0x4, STORAGE_BINDING: 0x8, RENDER_ATTACHMENT: 0x10});
const U = TEXTURE_USAGE;

export const FORMAT_BYTES = Object.freeze({
  'rgba16float': 8, 'rg16float': 4, 'rgba8unorm': 4, 'r8unorm': 1, 'depth32float': 4,
});

// Screen-sized targets. scale 0.5 = half resolution (AO).
export const SCREEN_TARGETS = Object.freeze({
  hdr: {format: 'rgba16float', usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_SRC},
  motion: {format: 'rg16float', usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING},
  normal: {format: 'rgba8unorm', usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING},   // octahedral normal + roughness
  depth: {format: DEPTH.format, usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING | U.COPY_SRC},
  historyA: {format: 'rgba16float', usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_DST},
  historyB: {format: 'rgba16float', usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING | U.STORAGE_BINDING | U.COPY_DST},
  ao: {format: TEXTURES.aoHalfRes.format, usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING, scale: 0.5},
});

// Coordinator decision (vilnius-yxl.49): 3 uniform 2048² layers, depth32float, 48 MiB.
export const SHADOW_CASCADE_SIZE = 2048;
export const SHADOW_CASCADES = Object.freeze({
  format: TEXTURES.shadowCascades.format, layers: TEXTURES.shadowCascades.layers,
  usage: U.RENDER_ATTACHMENT | U.TEXTURE_BINDING,
});

export const textureBytes = (w, h, format, layers = 1) => w * h * layers * FORMAT_BYTES[format];
const scaled = (n, scale = 1) => Math.max(1, Math.ceil(n * scale));

/**
 * device: GPUDevice. vram: {track, untrack}, default the process tracker.
 * get(name) -> {texture, view, format, width, height, bytes}. Throws for unknown names and before resize().
 */
export function createTargets({device, vram = {track, untrack}} = {}) {
  const maxDim = device.limits?.maxTextureDimension2D ?? 8192;
  let screen = new Map();
  let width = 0, height = 0, generation = 0;

  function allocate(label, pool, {format, usage}, w, h, layers = 1) {
    const size = layers > 1 ? [w, h, layers] : [w, h];
    const texture = device.createTexture({label: `vt:${label}`, size, format, usage});
    const view = texture.createView(layers > 1 ? {dimension: '2d-array'} : undefined);
    const bytes = textureBytes(w, h, format, layers);
    vram.track(`${pool}/${label}`, bytes);
    return {texture, view, format, width: w, height: h, layers, bytes, pool, label};
  }

  function free(t) {
    t.texture.destroy?.();
    vram.untrack(`${t.pool}/${t.label}`, t.bytes);
  }

  function get(name) {
    const t = screen.get(name);
    if (!t) throw new Error(`targets.get(${name}): ${SCREEN_TARGETS[name] ? 'call resize() first' : 'unknown target'}`);
    return t;
  }

  const cascades = allocate('cascades', 'shadows', SHADOW_CASCADES, SHADOW_CASCADE_SIZE, SHADOW_CASCADE_SIZE, SHADOW_CASCADES.layers);

  return {
    get width() { return width; },
    get height() { return height; },
    /** Bumps on every reallocation, so passes can rebuild bind groups that hold target views. */
    get generation() { return generation; },
    names: Object.keys(SCREEN_TARGETS),
    shadowCascades: cascades,

    /** Reallocate the screen-sized targets when the size changes. Returns true when it reallocated. */
    resize(w, h) {
      w = Math.min(maxDim, Math.max(1, Math.floor(w)));
      h = Math.min(maxDim, Math.max(1, Math.floor(h)));
      if (w === width && h === height) return false;
      const next = new Map();
      for (const [name, spec] of Object.entries(SCREEN_TARGETS)) {
        next.set(name, allocate(name, 'targets', spec, scaled(w, spec.scale), scaled(h, spec.scale)));
      }
      for (const t of screen.values()) free(t);
      screen = next;
      width = w; height = h;
      generation++;
      return true;
    },

    get,

    /** TAA history pair for a frame: read last frame's output, write this frame's. */
    history(frameIndex) {
      const even = frameIndex % 2 === 0;
      return {read: get(even ? 'historyB' : 'historyA'), write: get(even ? 'historyA' : 'historyB')};
    },

    bytes() {
      let total = 0;
      for (const t of screen.values()) total += t.bytes;
      return {screen: total, shadows: cascades.bytes};
    },

    dispose() {
      for (const t of screen.values()) free(t);
      screen = new Map();
      free(cascades);
      width = height = 0;
    },
  };
}
