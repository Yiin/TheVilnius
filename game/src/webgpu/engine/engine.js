// The WebGPU engine behind the facade (ARCH1 2.3, 3.9, 4). bootstrap.js calls
// createEngine({adapter, device, canvas, context, format}) and hands the result to createPresenter; the facade
// calls the members documented in bridge/facade.js. Each frame: camera update (float64 position, reverse-Z,
// jitter), Frame uniform upload, geometry pool upload slice, frame graph (13 passes in order), pool fence.

import * as contract from './contract.js';
import {FRAME_BYTES, STRUCTS, WGSL_CONSTANTS} from './contract.js';
import {track, untrack} from './device.js';
import {createGpuProfiler, installProfiler} from './profiler.js';
import {createGeometryPool} from './pool.js';
import {createCamera} from './camera.js';
import {aaOffFrom} from '../passes/post.js';
import {createTargets} from './targets.js';
import {createFrameGraph} from './frame-graph.js';
import {createShaderLib} from './shader-lib.js';
import {createTextures} from './textures.js';
import {createGround} from './ground.js';
import {createLights} from './lights.js';
import {createRenderAssets} from './render-assets.js';

// GPUBufferUsage bit values from the WebGPU spec (the global is browser-only).
const BUFFER_UNIFORM = 0x40, BUFFER_COPY_DST = 0x8, BUFFER_COPY_SRC = 0x4;
// Far end of the light clusters' log depth slices (metres). Lamps beyond it do not light the scene.
export const CLUSTER_FAR_M = 5000;
const DEFAULT_FOV_DEG = 50;

const FIELD = Object.fromEntries(STRUCTS.Frame.fields.map(([name, offset]) => [name, offset]));

/**
 * Pack the Frame uniform (common.wgsl struct Frame, 512 B). cam: camera.update() state. env: {sun, time,
 * city, frameIndex, flags}. Returns the ArrayBuffer (reused when `out` is given).
 */
export function packFrame(cam, env = {}, out = new ArrayBuffer(FRAME_BYTES)) {
  const f32 = new Float32Array(out), u32 = new Uint32Array(out);
  const put = (field, values) => f32.set(values, FIELD[field] / 4);
  put('viewProj', cam.viewProj);
  put('viewProjNoJitter', cam.viewProjNoJitter);
  put('prevViewProj', cam.prevViewProj);
  put('invViewProj', cam.invViewProj);
  put('cameraWorldHi', [...cam.cameraWorldHi, 0]);
  put('cameraWorldLo', [...cam.cameraWorldLo, 0]);
  put('jitter', cam.jitter);
  const sun = env.sun ?? {dir: [0, 1, 0], illuminance: 0, color: [1, 1, 1], sky: 1};
  put('sunDir', [...sun.dir, sun.illuminance]);
  put('sunColor', [...sun.color, sun.sky]);
  put('screen', [cam.width, cam.height, 1 / cam.width, 1 / cam.height]);
  put('time', env.time ?? [0, 0, 0, 0]);
  put('city', env.city ?? [0, 0, 0, 1]);
  const slices = WGSL_CONSTANTS.CLUSTER_SLICES, tile = WGSL_CONSTANTS.CLUSTER_TILE_PX;
  u32.set([Math.ceil(cam.width / tile), Math.ceil(cam.height / tile), slices, WGSL_CONSTANTS.CLUSTER_MAX_LIGHTS], FIELD.clusters / 4);
  // slice = log(depth) * scale + bias, so depth `near` maps to slice 0 and CLUSTER_FAR_M to `slices`.
  const logRange = Math.log(CLUSTER_FAR_M / cam.near);
  put('clusterZ', [slices / logRange, -slices * Math.log(cam.near) / logRange, cam.near, CLUSTER_FAR_M]);
  u32[FIELD.frameIndex / 4] = env.frameIndex ?? 0;
  u32[FIELD.flags / 4] = env.flags ?? 0;
  return out;
}

/** The brightest visible DirectionalLight as {dir (towards the sun), illuminance, color, sky}, or null. */
export function sunFrom(lights = []) {
  let best = null;
  for (const light of lights) {
    if (!light.isDirectionalLight || !(light.intensity > 0)) continue;
    if (!best || light.intensity > best.intensity) best = light;
  }
  if (!best) return null;
  const a = best.matrixWorld.elements, b = best.target?.matrixWorld?.elements ?? [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1];
  const d = [a[12] - b[12], a[13] - b[13], a[14] - b[14]];
  const len = Math.hypot(...d) || 1;
  return {dir: d.map((v) => v / len), illuminance: best.intensity, color: [best.color.r, best.color.g, best.color.b], sky: 1};
}

/** Camera view input for camera.update() from a three camera and the render size. */
export function viewFromThree(camera, width, height) {
  const e = camera.matrixWorld.elements;
  const perspective = camera.isPerspectiveCamera;
  const zoom = camera.zoom ?? 1;
  const fovY = 2 * Math.atan(Math.tan(((perspective ? camera.fov : DEFAULT_FOV_DEG) * Math.PI) / 360) / zoom);
  return {
    position: [e[12], e[13], e[14]], world: e, fovY,
    aspect: perspective && camera.aspect > 0 ? camera.aspect : width / height,
    near: camera.near > 0 ? camera.near : 0.1, width, height,
  };
}

/**
 * Build the engine. Async: it loads the shared WGSL modules and lets passes load theirs.
 * Options beyond the bootstrap contract are for tests: passes, shaderRead, now, win, doc.
 */
export async function createEngine({adapter, device, canvas, context, format, passes, shaderRead, now = () => performance.now(),
  win = globalThis.window, doc = globalThis.document}) {
  context.configure({device, format, alphaMode: 'opaque'});
  const profiler = createGpuProfiler({device});
  const prof = installProfiler(profiler, {win, doc});
  const shaders = createShaderLib(shaderRead ? {read: shaderRead} : undefined);
  await shaders.load();

  const pools = {
    geometry: createGeometryPool({device, now}),
    textures: createTextures({device}),
    ground: createGround({device}),
    lights: createLights(),
    renderAssets: createRenderAssets({device}),
  };
  const camera = createCamera();
  const targets = createTargets({device});
  // Mirror of the rendered three scene for the passes. engine/scene-sync.js (P2-08) fills it from P2-10 on.
  const scene = {three: null, camera: null, draws: [], lights: [], sun: null, shadowRefresh: new Set()};
  const uniforms = device.createBuffer({label: 'vt:frame', size: FRAME_BYTES, usage: BUFFER_UNIFORM | BUFFER_COPY_DST | BUFFER_COPY_SRC});
  track('drawlists/frame', FRAME_BYTES);
  const frameData = new ArrayBuffer(FRAME_BYTES);

  const ctx = {device, adapter, contract, targets, pools, profiler, scene, shaders, format};
  const graph = await createFrameGraph({ctx, passes, format, now});

  graph.resize(canvas.width, canvas.height);
  let frameIndex = 0;
  let exposure = 1;
  const aaOff = aaOffFrom(globalThis.location?.search ?? '');   // ?aa=off: no sub-pixel jitter (post.js drops history)
  let last = null;   // last three camera rendered, for settle frames

  function draw(threeCamera) {
    profiler.frame(now());
    const cam = camera.update({...viewFromThree(threeCamera, targets.width, targets.height), jitter: !aaOff});
    const t = now() / 1000;
    packFrame(cam, {sun: scene.sun ?? undefined, time: [t, 0, 0, 0], city: [0, 0, 0, exposure], frameIndex}, frameData);
    device.queue.writeBuffer(uniforms, 0, frameData);
    pools.geometry.update({camera: cam.position});
    pools.lights.update(cam);
    pools.ground.update(cam);
    const frame = {
      index: frameIndex++, time: t, width: targets.width, height: targets.height, camera: cam, uniforms,
      output: context.getCurrentTexture().createView(), format, targets, scene, historyReset: cam.historyReset,
      stats: {calls: 0, triangles: 0},
    };
    const stats = graph.run(frame);
    pools.geometry.afterSubmit();
    scene.shadowRefresh.clear();
    profiler.setCounter('passes', graph.order.length);
    return stats;
  }

  return {
    graph, camera, targets, pools, profiler, shaders, scene,

    frame(threeScene, threeCamera, {draws = [], lights = [], facade} = {}) {
      Object.assign(scene, {three: threeScene, camera: threeCamera, draws, lights, sun: sunFrom(lights)});
      if (facade) exposure = facade.toneMappingExposure ?? 1;
      last = threeCamera;
      return draw(threeCamera);
    },

    /** Settle frame: same scene, next jitter sample, so TAA history converges while the game is idle. */
    present() {
      if (last) draw(last);
    },

    /** Geometry conversion runs in scene-sync (P2-08/P2-10) before Tyaicoon frees the arrays. */
    upload(geometry, object) {
      scene.upload?.(geometry, object);
    },

    /** A shadow refresh three would have rendered: shadows.js (P3-03) reads scene.shadowRefresh. */
    shadow(light) { scene.shadowRefresh.add(light); },

    /** Drawing-buffer size; targets reallocate and the camera resets TAA history on the size change. */
    resize(w, h, pixelRatio = 1) {
      graph.resize(Math.floor(w * pixelRatio), Math.floor(h * pixelRatio));
    },

    /** The frame graph clears targets itself (frame.attach); a facade clear has nothing to do. */
    clear() {},

    /** Cut TAA history on the next frame (URL jumps, intro cuts). */
    cut() { camera.cut(); },

    get memory() {
      return {geometries: pools.geometry.stats().resident, textures: 0};
    },

    dispose() {
      graph.dispose();
      targets.dispose();
      for (const pool of Object.values(pools)) (pool.destroy ?? pool.dispose)?.call(pool);
      uniforms.destroy?.();
      untrack('drawlists/frame', FRAME_BYTES);
      prof?.dispose?.();
      context.unconfigure?.();
    },
  };
}
