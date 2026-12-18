// Pass "ao" (ARCH1 3.9, 4; bead P4-10): half-res GTAO fused with the baked per-leaf sky visibility into the
// `ao` target (r8unorm, half res), which lit shaders read through ao-sample.wgsl.
// Budget: charged to the opaque row; 0.30 ms on RTX 5090 (ARCH1 4).
//
// GPU work per frame, two profiler scopes (shaders/ao.wgsl has the maths):
//   "ao"    compute: GTAO from the depth and normal targets into a pass-local rgba16float half-res texture
//           (visibility, view depth, bent normal)
//   "ao/2"  render: 3x3 depth-aware bilateral filter plus the sky-visibility fusion into the `ao` target
// Before any pass writes depth, encode() clears `ao` to 1 (no occlusion) and stops.
//
// Sky-visibility pages (harness/sky_visibility.py, one 257x257 RGBA8 page per 500 m leaf) arrive through
// engine/render-assets.js: this pass reads ctx.pools.renderAssets.skyVisibility.pages every frame, shaped as
//   {view, leaves: [{column, row, layer}], version?}
// where view is a GPUTextureView of a 2d-array of pages and layer the page's array layer. Leaf (c, r) covers
// world x in [500 c, 500 (c + 1)) and z likewise (the massing frame, x east, z south). The pass keeps the
// 16 x 16 leaves around the camera in a page table. A leaf without a page reads open sky: plain GTAO there.

import {track, untrack} from '../engine/device.js';
import {TEXTURE_USAGE} from '../engine/targets.js';
import {TEXTURES} from '../engine/contract.js';

const BUFFER = Object.freeze({COPY_DST: 0x8, UNIFORM: 0x40});
const U = TEXTURE_USAGE;

export const AO_PARAMS_BYTES = 160;
export const PAGE_WINDOW = 16;                       // leaves per side of the page table (8 km at 500 m)
export const PAGE_TABLE_BYTES = PAGE_WINDOW * PAGE_WINDOW * 4;
export const LEAF_SIZE_M = 500;
export const PAGE_TEXELS = 257;
export const GTAO_FORMAT = 'rgba16float';
export const AO_SETTINGS = Object.freeze({
  radiusM: 5,            // contact range: full weight to 2 m, fading out to 5 m
  falloff: 0.6,          // share of the radius the falloff spans
  maxRadiusPx: 192,      // full-res pixels, caps the cost and the noise right in front of the camera
  pageOffsetM: 1.5,      // look the page up this far along the bent normal, off the façade into the open
  fadePx: [2, 6],        // half-res radius (px) over which GTAO takes over from the baked contact term
  power: 1.8,            // XeGTAO final power (its default is 2.2; the multi-bounce in ao-sample lifts too)
});
const WG = 8;

/**
 * Page table for the PAGE_WINDOW x PAGE_WINDOW leaves around (x, z). Returns {column, row, table}: the window's
 * north-west leaf and a Uint32Array of layer + 1 per leaf, row-major (0 = no page). Pure, for tests.
 */
export function pageWindow(leaves, x, z, {side = PAGE_WINDOW, leafSize = LEAF_SIZE_M} = {}) {
  const column = Math.floor(x / leafSize) - side / 2;
  const row = Math.floor(z / leafSize) - side / 2;
  const table = new Uint32Array(side * side);
  for (const leaf of leaves ?? []) {
    const i = leaf.column - column, j = leaf.row - row;
    if (i >= 0 && i < side && j >= 0 && j < side && leaf.layer >= 0) table[j * side + i] = leaf.layer + 1;
  }
  return {column, row, table};
}

/**
 * AoParams bytes (layout in shaders/ao.wgsl). cam: the engine camera state (engine/camera.js update()).
 * full: [width, height] of the full-res targets. window: pageWindow() result.
 */
export function packAoParams({cam, full, frameIndex, normals, window, settings = AO_SETTINGS}, out = new ArrayBuffer(AO_PARAMS_BYTES)) {
  const f = new Float32Array(out);
  const u = new Uint32Array(out);
  const v = cam.view;   // column-major rotation: row k = (v[k], v[4 + k], v[8 + k])
  for (let k = 0; k < 3; k++) f.set([v[k], v[4 + k], v[8 + k], 0], k * 4);
  const [w, h] = full;
  const p00 = cam.proj[0], p11 = cam.proj[5];
  f.set([1 / p00, 1 / p11, cam.near, 0], 12);
  f.set([cam.jitter[0], cam.jitter[1], 0, 0], 16);
  f.set([Math.ceil(w / 2), Math.ceil(h / 2), w, h], 20);
  f.set([settings.radiusM, settings.falloff, p00 * w / 2, settings.maxRadiusPx], 24);
  const leaf = LEAF_SIZE_M;
  f.set([cam.position[0] - window.column * leaf, cam.position[2] - window.row * leaf, leaf, PAGE_TEXELS], 28);
  f.set([settings.pageOffsetM, settings.fadePx[0], settings.fadePx[1], settings.power], 32);
  u.set([frameIndex >>> 0, normals ? 1 : 0, PAGE_WINDOW, 0], 36);
  return out;
}

export function createPass(ctx) {
  // GTAO needs compute pipelines and the shader library. Without them the pass is off (a synchronous null).
  if (typeof ctx?.device?.createComputePipeline !== 'function' || !ctx.shaders || !ctx.targets) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, targets, shaders} = ctx;
  await shaders.load(['ao']);
  const module = shaders.createModule(device, 'vt:ao', shaders.compose({name: 'ao'}, {include: []}));
  const gtaoPipe = device.createComputePipeline({label: 'vt:ao:gtao', layout: 'auto', compute: {module, entryPoint: 'gtao'}});
  const resolvePipe = device.createRenderPipeline({label: 'vt:ao:resolve', layout: 'auto',
    vertex: {module, entryPoint: 'vs'},
    fragment: {module, entryPoint: 'resolve', targets: [{format: TEXTURES.aoHalfRes.format}]},
    primitive: {topology: 'triangle-list'}});

  const paramsBuf = device.createBuffer({label: 'vt:ao:params', size: AO_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const tableBuf = device.createBuffer({label: 'vt:ao:pages', size: PAGE_TABLE_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  track('drawlists/ao-uniforms', AO_PARAMS_BYTES + PAGE_TABLE_BYTES);
  const sampler = device.createSampler({label: 'vt:ao:pages', magFilter: 'linear', minFilter: 'linear',
    addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
  // One open-sky page until render-assets provides real ones (the table stays empty, so it is never sampled).
  const placeholder = device.createTexture({label: 'vt:ao:skyvis-placeholder', size: [1, 1, 1], format: 'rgba8unorm',
    usage: U.TEXTURE_BINDING | U.COPY_DST});
  device.queue.writeTexture({texture: placeholder}, new Uint8Array([255, 255, 128, 128]), {bytesPerRow: 4}, [1, 1, 1]);
  const placeholderView = placeholder.createView({dimension: '2d-array'});
  track('ground/ao-skyvis-placeholder', 4);

  const paramsData = new ArrayBuffer(AO_PARAMS_BYTES);
  let gtao = null;            // {texture, view, bytes, width, height}
  let groups = null;          // {key, gtao, resolve}
  let lastTable = null;       // page table key, so the table uploads only when it changes

  function freeGtao() {
    if (!gtao) return;
    gtao.texture.destroy?.();
    untrack('targets/ao-gtao', gtao.bytes);
    gtao = null;
  }

  function ensureGtao() {
    const ao = targets.get('ao');
    if (gtao && gtao.width === ao.width && gtao.height === ao.height) return;
    freeGtao();
    const texture = device.createTexture({label: 'vt:ao:gtao', size: [ao.width, ao.height], format: GTAO_FORMAT,
      usage: U.STORAGE_BINDING | U.TEXTURE_BINDING});
    const bytes = ao.width * ao.height * 8;
    track('targets/ao-gtao', bytes);
    gtao = {texture, view: texture.createView(), bytes, width: ao.width, height: ao.height};
    groups = null;
  }

  const skyPages = () => ctx.pools?.renderAssets?.skyVisibility?.pages ?? null;

  function bindGroups(pages) {
    const key = `${targets.generation}:${gtao.width}x${gtao.height}`;
    const pageView = pages?.view ?? placeholderView;
    if (groups && groups.key === key && groups.pageView === pageView) return groups;
    const bind = (pipeline, entries) => device.createBindGroup({label: 'vt:ao', layout: pipeline.getBindGroupLayout(0),
      entries: entries.map(([binding, resource]) => ({binding, resource}))});
    groups = {
      key, pageView,
      gtao: bind(gtaoPipe, [[0, {buffer: paramsBuf}], [1, targets.get('depth').view], [2, targets.get('normal').view], [3, gtao.view]]),
      resolve: bind(resolvePipe, [[0, {buffer: paramsBuf}], [4, gtao.view], [5, pageView], [6, sampler], [7, {buffer: tableBuf}]]),
    };
    return groups;
  }

  return {
    name: 'ao',
    budgetMs: {laptop: 0.75, rtx5090: 0.3},

    resize() {
      groups = null;   // targets reallocated; the gtao texture follows on the next encode
    },

    prepare() {},

    encode(encoder, frame) {
      const attachment = frame.attach
        ? frame.attach('ao', {loadOp: 'clear', clearValue: {r: 1, g: 1, b: 1, a: 1}})
        : {view: targets.get('ao').view, loadOp: 'clear', clearValue: {r: 1, g: 1, b: 1, a: 1}, storeOp: 'store'};
      if (!frame.camera || !frame.wrote?.has('depth')) {
        encoder.beginRenderPass({label: 'vt:ao:open', colorAttachments: [attachment]}).end();
        return;
      }
      // Uniforms upload here, not in prepare(): frame.wrote says only now whether opaque wrote normals. The queue
      // writes still land before this frame's command buffer runs.
      const pages = skyPages();
      const [x, , z] = frame.camera.position;
      const window = pageWindow(pages?.leaves, x, z);
      const tableKey = `${window.column},${window.row}:${pages?.view ? (pages.version ?? 0) : 'none'}:${pages?.leaves?.length ?? 0}`;
      if (tableKey !== lastTable) {
        device.queue.writeBuffer(tableBuf, 0, window.table);
        lastTable = tableKey;
      }
      packAoParams({cam: frame.camera, full: [targets.width, targets.height], frameIndex: frame.index ?? 0,
        normals: frame.wrote.has('normal'), window}, paramsData);
      device.queue.writeBuffer(paramsBuf, 0, paramsData);
      ensureGtao();
      const g = bindGroups(pages);

      const cp = encoder.beginComputePass({label: 'vt:ao:gtao'});
      cp.setPipeline(gtaoPipe);
      cp.setBindGroup(0, g.gtao);
      cp.dispatchWorkgroups(Math.ceil(gtao.width / WG), Math.ceil(gtao.height / WG));
      cp.end();

      const rp = encoder.beginRenderPass({label: 'vt:ao:resolve', colorAttachments: [attachment]});
      rp.setPipeline(resolvePipe);
      rp.setBindGroup(0, g.resolve);
      rp.draw(3);
      rp.end();
    },

    dispose() {
      freeGtao();
      placeholder.destroy?.();
      untrack('ground/ao-skyvis-placeholder', 4);
      paramsBuf.destroy?.();
      tableBuf.destroy?.();
      untrack('drawlists/ao-uniforms', AO_PARAMS_BYTES + PAGE_TABLE_BYTES);
      groups = null;
    },
  };
}
