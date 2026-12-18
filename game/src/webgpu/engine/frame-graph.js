// Ordered frame graph (ARCH1 3.9, 4). One command encoder per frame:
//   prepareLights(frame) for dynamic light producers (e.g. transit), before clusters.prepare uploads them
//   prepare(frame) for every pass, in order
//   encode(encoder, frame) for early scene passes (cull, shadows, sky, fog, clusters, opaque, foliage, crowns, transit)
//   encodeLate(encoder, frame) for every pass that has it (cull rebuilds Hi-Z and runs phase-2 cull first, then late draws)
//   encode(encoder, frame) for post-late consumers in order: ao, water, highlight, pools.fog.apply, post
//   present fallback when no pass wrote frame.output: HDR blit, or sky-blue clear when nothing drew
//   profiler resolve, submit, profiler readback
// Every GPU pass a pass begins gets profiler timestamps under the pass name ("name", "name/2", ...), and each
// pass's CPU prepare + encode time goes to profiler.recordCpu.

import {assertPass} from './contract.js';
import {PASSES} from '../passes/index.js';

// Passes that read the finished opaque + late depth/normal/HDR targets and must run after encodeLate.
export const POST_LATE_ORDER = Object.freeze(['ao', 'water', 'highlight', 'post']);
const POST_LATE_SET = new Set(POST_LATE_ORDER);

// Linear-light sky blue: what the canvas shows while no pass draws (same colour as the facade's clear).
export const SKY_BLUE = Object.freeze({r: 0.529, g: 0.808, b: 0.922, a: 1});

// Clear values the first writer of a target gets this frame (frame.attach).
const CLEAR = Object.freeze({hdr: {r: 0, g: 0, b: 0, a: 1}, motion: {r: 0, g: 0, b: 0, a: 0}, normal: {r: 0.5, g: 0.5, b: 1, a: 1}});

const BLIT_WGSL = (encode) => `
@group(0) @binding(0) var src : texture_2d<f32>;
struct V { @builtin(position) pos : vec4f, @location(0) uv : vec2f }
@vertex fn vs(@builtin(vertex_index) i : u32) -> V {
  let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
  return V(vec4f(p * 2.0 - 1.0, 0.0, 1.0), vec2f(p.x, 1.0 - p.y));
}
@fragment fn fs(v : V) -> @location(0) vec4f {
  let size = vec2f(textureDimensions(src));
  let c = textureLoad(src, vec2i(min(v.uv * size, size - 1.0)), 0).rgb;
  let m = c / (1.0 + c);   // Reinhard: a placeholder until post.js (P3-06) tone-maps with AgX
  return vec4f(${encode ? 'pow(m, vec3f(1.0 / 2.2))' : 'm'}, 1.0);
}`;

/**
 * Wrap a command encoder so each beginRenderPass/beginComputePass without its own timestampWrites gets a
 * profiler scope named after the pass. Everything else forwards to the real encoder.
 */
export function profiledEncoder(encoder, profiler, name) {
  let count = 0;
  const scoped = (begin) => (descriptor = {}) => {
    if (!descriptor.timestampWrites) {
      count++;
      const writes = profiler?.passWrites(count === 1 ? name : `${name}/${count}`);
      if (writes) descriptor = {...descriptor, timestampWrites: writes};
    }
    return begin.call(encoder, descriptor);
  };
  const begins = {beginRenderPass: scoped(encoder.beginRenderPass), beginComputePass: scoped(encoder.beginComputePass)};
  return new Proxy(encoder, {
    get(target, key) {
      if (key in begins) return begins[key];
      const value = target[key];
      return typeof value === 'function' ? value.bind(target) : value;
    },
  });
}

/**
 * ctx: the pass context {device, contract, targets, pools, profiler, scene, shaders}.
 * passes: [{name, createPass}] in frame order (default passes/index.js).
 * format: the swap-chain format (for the present fallback).
 * now: clock in ms for CPU timings.
 */
export async function createFrameGraph({ctx, passes = PASSES, format, now = () => performance.now()}) {
  const {device, targets, profiler} = ctx;
  const created = await Promise.all(passes.map(async (p) => {
    const pass = assertPass(await p.createPass(ctx));
    return pass && {...p, pass};
  }));
  const live = created.filter(Boolean);
  const earlyPasses = live.filter((p) => !POST_LATE_SET.has(p.name));
  const latePasses = live.filter((p) => typeof p.pass.encodeLate === 'function');
  const postLatePasses = POST_LATE_ORDER.map((name) => live.find((p) => p.name === name)).filter(Boolean);
  const lightPreparers = live.filter((p) => typeof p.pass.prepareLights === 'function');
  const casters = live.filter((p) => typeof p.pass.encodeShadow === 'function').map((p) => p.pass);
  const reflectors = live.filter((p) => typeof p.pass.encodeReflection === 'function').map((p) => p.pass);
  let blit = null;          // {pipeline, layout}, created on first use
  let blitGroup = null, blitGeneration = -1;

  function presentFallback(encoder, frame) {
    const pass = profiledEncoder(encoder, profiler, 'present');
    if (!frame.wrote.has('hdr')) {
      pass.beginRenderPass({label: 'vt:present:clear', colorAttachments: [{
        view: frame.output, clearValue: SKY_BLUE, loadOp: 'clear', storeOp: 'store'}]}).end();
      return;
    }
    if (!blit) {
      const module = device.createShaderModule({label: 'vt:present:blit', code: BLIT_WGSL(!format.endsWith('-srgb'))});
      const pipeline = device.createRenderPipeline({label: 'vt:present:blit', layout: 'auto',
        vertex: {module, entryPoint: 'vs'}, fragment: {module, entryPoint: 'fs', targets: [{format}]},
        primitive: {topology: 'triangle-list'}});
      blit = {pipeline};
    }
    if (blitGeneration !== targets.generation) {
      blitGroup = device.createBindGroup({label: 'vt:present:blit', layout: blit.pipeline.getBindGroupLayout(0),
        entries: [{binding: 0, resource: targets.get('hdr').view}]});
      blitGeneration = targets.generation;
    }
    const rp = pass.beginRenderPass({label: 'vt:present:blit', colorAttachments: [{
      view: frame.output, clearValue: SKY_BLUE, loadOp: 'clear', storeOp: 'store'}]});
    rp.setPipeline(blit.pipeline);
    rp.setBindGroup(0, blitGroup);
    rp.draw(3);
    rp.end();
  }

  function timed(name, fn) {
    const t0 = now();
    fn();
    profiler?.recordCpu?.(name, now() - t0);
  }

  return {
    /** Live pass names in run order (stubs that returned null are absent). */
    get order() { return live.map((p) => p.name); },
    passes: live.map((p) => p.pass),
    casters,
    reflectors,

    /** Reallocate targets on a size change and tell every pass. Returns true when the size changed. */
    resize(width, height) {
      if (!targets.resize(width, height)) return false;
      for (const {pass} of live) pass.resize(targets.width, targets.height);
      return true;
    },

    /**
     * Encode and submit one frame. frame: the engine's per-frame state; the graph adds attach(), wrote,
     * casters, reflectors (passes with encodeReflection), presented and stats. Returns frame.stats.
     */
    run(frame) {
      frame.wrote = new Set();
      frame.presented = false;
      frame.casters = casters;
      frame.reflectors = reflectors;
      frame.stats = frame.stats ?? {calls: 0, triangles: 0};
      // Attachment for a screen target. The first writer this frame clears it, later writers load.
      frame.attach = (name, overrides = {}) => {
        const first = !frame.wrote.has(name);
        frame.wrote.add(name);
        const view = targets.get(name).view;
        if (name === 'depth') {
          return {view, depthClearValue: 0, depthLoadOp: first ? 'clear' : 'load', depthStoreOp: 'store', ...overrides};
        }
        return {view, clearValue: CLEAR[name] ?? {r: 0, g: 0, b: 0, a: 0}, loadOp: first ? 'clear' : 'load', storeOp: 'store', ...overrides};
      };

      // Register dynamic vehicle lights before clusters.prepare uploads the light buffer (0-frame lag).
      for (const {name, pass} of lightPreparers) timed(`${name}:lights`, () => pass.prepareLights(frame));
      for (const {name, pass} of live) timed(`${name}:prepare`, () => pass.prepare(frame));
      const encoder = device.createCommandEncoder({label: `vt:frame:${frame.index}`});
      for (const {name, pass} of earlyPasses) {
        timed(name, () => pass.encode(profiledEncoder(encoder, profiler, name), frame));
      }
      // Rebuild Hi-Z and draw phase-2 disoccluded geometry into hdr/depth/motion/normal before ao, water, fog and post.
      for (const {name, pass} of latePasses) {
        timed(`${name}:late`, () => pass.encodeLate(profiledEncoder(encoder, profiler, `${name}:late`), frame));
      }
      for (const {name, pass} of postLatePasses) {
        // Scene fog composite: after the last HDR + depth writer (highlight), before post's TAA, bloom and AgX.
        if (name === 'post') timed('fog/apply', () => ctx.pools?.fog?.apply?.(profiledEncoder(encoder, profiler, 'fog/apply'), frame));
        timed(name, () => pass.encode(profiledEncoder(encoder, profiler, name), frame));
      }
      if (!frame.presented) presentFallback(encoder, frame);
      const slot = profiler?.resolve(encoder) ?? null;
      device.queue.submit([encoder.finish()]);
      profiler?.submitted(slot);
      return frame.stats;
    },

    dispose() {
      for (const {pass} of live) pass.dispose();
      live.length = 0;
      earlyPasses.length = 0;
      latePasses.length = 0;
      postLatePasses.length = 0;
      lightPreparers.length = 0;
    },
  };
}
