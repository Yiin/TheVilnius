// Ordered frame graph (ARCH1 3.9, 4). One command encoder per frame:
//   prepare(frame) for every pass, in order
//   encode(encoder, frame) for every pass, in order; pools.fog.apply runs right before post
//   encodeLate(encoder, frame) for every pass that has it (cull rebuilds Hi-Z first: it runs first)
//   present fallback when no pass wrote frame.output: HDR blit, or sky-blue clear when nothing drew
//   profiler resolve, submit, profiler readback
// Every GPU pass a pass begins gets profiler timestamps under the pass name ("name", "name/2", ...), and each
// pass's CPU prepare + encode time goes to profiler.recordCpu.

import {assertPass} from './contract.js';
import {PASSES} from '../passes/index.js';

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

      for (const {name, pass} of live) timed(`${name}:prepare`, () => pass.prepare(frame));
      const encoder = device.createCommandEncoder({label: `vt:frame:${frame.index}`});
      for (const {name, pass} of live) {
        // Scene fog composite: after the last HDR + depth writer (highlight), before post's TAA, bloom and AgX.
        if (name === 'post') timed('fog/apply', () => ctx.pools?.fog?.apply?.(profiledEncoder(encoder, profiler, 'fog/apply'), frame));
        timed(name, () => pass.encode(profiledEncoder(encoder, profiler, name), frame));
      }
      for (const {name, pass} of live) {
        if (pass.encodeLate) timed(`${name}:late`, () => pass.encodeLate(profiledEncoder(encoder, profiler, `${name}:late`), frame));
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
    },
  };
}
