// Pass "water" (ARCH1 3.9, 4; bead P4-01): Neris and Vilnele river water (shaders/water.wgsl).
// Budget: 1.55 ms on RTX 4080 Laptop, 0.60 ms on RTX 5090.
//
// Each frame with water on screen:
//   1. Pick the dominant water plane: the visible water draws grouped by elevation (0.5 m), weighted by their
//      apparent size, with hysteresis so the plane does not flip between the Neris and the Vilnele.
//   2. "water"   render a half-resolution planar reflection of that plane, cropped (scissor) to the water's
//                screen box: the sky first, then every pass that exposes encodeReflection(pass, info). The
//                mirror camera uses a reverse-Z oblique near plane at the water, so nothing under it reflects.
//   3. "water/2" .. "water/5"  the 5-mip roughness chain: a 1:3:3:1 binomial per level (cdmx-eagle
//                lake-filter.js), so rough ripples read blurred levels instead of sparkling.
//   4. copy the HDR colour (cropped) and depth: the refraction and shoreline absorption read them.
//   5. "water/6" draw the water meshes over HDR and motion, depth-tested against the scene.
// With no water draw in view the pass records nothing at all.
//
// The opaque pass does not carry draw records yet, so the water meshes come from frame.scene.draws (the
// three meshes the facade projected): a mesh is water when its material has userData.vtKey 'geo:water' (the
// Tyaicoon tile water) or when the draw is a record in BIN_WATER. Positions and indices stay on the CPU
// (tile-build.js frees only normals and UVs), so the pass uploads each water geometry once.
//
// Reflection hook: a pass draws its geometry into the mirror with
//   encodeReflection(renderPass, {viewProj, planeY, frontFace: 'cw', colorFormat, depthFormat, width, height})
// viewProj is camera-relative (Float32Array, column-major, reverse-Z with the oblique clip); mirrored
// triangles wind the other way, hence frontFace 'cw'. The pass looks for it on frame.reflectors (frame.casters when absent).

import {BIN, DEPTH} from '../engine/contract.js';
import {track, untrack} from '../engine/device.js';
import {invert4, mul4, reverseZInfinite} from '../engine/camera.js';
import {skyState} from './sky.js';
import {fogSources} from './fog.js';

const TEXTURE = {COPY_DST: 0x2, TEXTURE_BINDING: 0x4, RENDER_ATTACHMENT: 0x10};
const BUFFER = {INDEX: 0x10, VERTEX: 0x20, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80};

export const WATER_KEY = 'geo:water';
export const MIRROR_MIPS = 5;
export const MIRROR_FOV_PAD = 1.1;        // the mirror sees 10 % more than the screen: ripples look past the edge
export const PLANE_GROUP_M = 0.5;         // water draws within this height share a plane
export const PLANE_HYSTERESIS = 0.8;      // keep the last plane while it holds this share of the best weight
export const SCREEN_MARGIN = 0.04;        // uv margin around the water box for ripple offsets
export const WATER_PARAMS_BYTES = 256;
export const WATER_DRAW_BYTES = 64;
export const WIND = Object.freeze([2.2, 0.7]);   // m/s, the prevailing westerly (fog.js drifts the same way)
export const VRAM = Object.freeze({
  mirror: 'water/mirror', mirrorDepth: 'water/mirror-depth', hdrCopy: 'water/hdr-copy',
  depthCopy: 'water/depth-copy', meshes: 'water/meshes', draws: 'water/draws',
});
const CASCADES_BYTES = 224;   // common.wgsl struct Cascades (fallback when the shadows pass is off)
const SUN_E = 4.0;            // sky.js SKY_SUN_E
const RAD = Math.PI / 180;
const smoothstep = (a, b, x) => {
  const t = Math.min(Math.max((x - a) / (b - a), 0), 1);
  return t * t * (3 - 2 * t);
};

/** True for a draw the water pass shades: Tyaicoon tile water, or a draw record in BIN_WATER. */
export const isWaterDraw = (d) => d?.bin === BIN.WATER || d?.material?.userData?.vtKey === WATER_KEY;

/** Half-resolution mirror size for a w x h screen. */
export const mirrorSize = (w, h) => [Math.max(1, Math.ceil(w / 2)), Math.max(1, Math.ceil(h / 2))];

/** Mip levels of the mirror chain: MIRROR_MIPS, fewer when the mirror is tiny. */
export const mipCount = (w, h) => Math.min(MIRROR_MIPS, 1 + Math.floor(Math.log2(Math.max(1, Math.min(w, h)))));

/** Bytes of every texture the pass owns at screen size w x h. */
export function waterBytes(w, h) {
  const [mw, mh] = mirrorSize(w, h);
  let mirror = 0;
  for (let k = 0; k < mipCount(mw, mh); k++) mirror += Math.max(1, mw >> k) * Math.max(1, mh >> k) * 8;
  return {mirror, mirrorDepth: mw * mh * 4, hdrCopy: w * h * 8, depthCopy: w * h * 4};
}

/** Apparent-size weight of a water draw: (radius / distance)^2, 1 when the camera is inside its sphere. */
export const drawWeight = (dist, radius) => (radius / Math.max(dist, radius, 1e-6)) ** 2;

/**
 * Dominant plane. candidates: [{y, weight}] (world metres). Heights within PLANE_GROUP_M group together;
 * the heaviest group wins unless the previous plane's group still holds PLANE_HYSTERESIS of its weight.
 * Returns {y, weight} or null when there is no candidate.
 */
export function selectPlane(candidates, previousY = null) {
  const groups = [];
  for (const {y, weight} of candidates) {
    if (!(weight > 0)) continue;
    const g = groups.find((c) => Math.abs(c.y - y) < PLANE_GROUP_M);
    if (g) { g.sum += y * weight; g.weight += weight; g.y = g.sum / g.weight; } else groups.push({y, sum: y * weight, weight});
  }
  if (!groups.length) return null;
  let best = groups[0];
  for (const g of groups) if (g.weight > best.weight) best = g;
  if (previousY !== null) {
    const kept = groups.find((g) => Math.abs(g.y - previousY) < PLANE_GROUP_M);
    if (kept && kept.weight >= PLANE_HYSTERESIS * best.weight) return {y: kept.y, weight: kept.weight};
  }
  return {y: best.y, weight: best.weight};
}

/** Reflection about the camera-relative plane y = h (column-major 4x4). */
export function reflectY(h, out = new Float64Array(16)) {
  out.fill(0);
  out[0] = 1; out[5] = -1; out[10] = 1; out[15] = 1;
  out[13] = 2 * h;
  return out;
}

/**
 * Oblique near plane for a reverse-Z infinite projection. plane: (a, b, c, d) in view space, kept side
 * a x + b y + c z + d > 0. Row 2 becomes row3 - s * plane, so the plane maps to depth 1 (the near plane) and
 * points behind it to depth > 1 (clipped). s is the largest scale that keeps every frustum corner at
 * infinity at depth >= 0. Returns null when no corner direction reaches the kept side (nothing to reflect).
 */
export function obliqueReverseZ(proj, plane, out = new Float64Array(16)) {
  const inv = invert4(proj);
  if (!inv) return null;
  let s = Infinity;
  for (const [x, y] of [[-1, -1], [1, -1], [-1, 1], [1, 1]]) {
    // Direction to the far corner (clip z = 0 is infinity in reverse-Z).
    const q = [0, 1, 2, 3].map((r) => inv[r] * x + inv[4 + r] * y + inv[12 + r]);
    const cq = plane[0] * q[0] + plane[1] * q[1] + plane[2] * q[2] + plane[3] * q[3];
    const wq = proj[3] * q[0] + proj[7] * q[1] + proj[11] * q[2] + proj[15] * q[3];
    if (cq > 1e-12) s = Math.min(s, wq / cq);
  }
  if (!(s > 0) || !Number.isFinite(s)) return null;
  out.set(proj);
  for (let c = 0; c < 4; c++) out[c * 4 + 2] = proj[c * 4 + 3] - s * plane[c];
  return out;
}

/**
 * Mirror camera for the camera-relative plane y = h. cam: camera.update() state (view, fovY, aspect, near).
 * Returns {viewProj (oblique P V R, or plain when the clip fails), invPV (inverse of P V: mirror pixel rays),
 * proj (the padded projection), oblique} or null when the camera is not above the plane.
 */
export function mirrorCamera(cam, h, pad = MIRROR_FOV_PAD) {
  if (!(h < -1e-3)) return null;
  const fovY = 2 * Math.atan(pad * Math.tan(cam.fovY / 2));
  const proj = reverseZInfinite(fovY, cam.aspect, cam.near);
  const vr = mul4(cam.view, reflectY(h));
  const pv = mul4(proj, cam.view);
  // World plane (0, 1, 0, -h), kept side above the water, carried into mirror view space: C_u = C_w M^-1.
  const inv = invert4(vr);
  const cw = [0, 1, 0, -h];
  const plane = [0, 1, 2, 3].map((j) => cw[0] * inv[j * 4] + cw[1] * inv[j * 4 + 1] + cw[2] * inv[j * 4 + 2] + cw[3] * inv[j * 4 + 3]);
  const oblique = obliqueReverseZ(proj, plane);
  return {viewProj: mul4(oblique ?? proj, vr), invPV: invert4(pv), proj, oblique: !!oblique, plane};
}

/** Screen uv box [u0, v0, u1, v1] of camera-relative points under viewProj; null when all are off screen. */
export function screenBox(points, viewProj) {
  const m = viewProj;
  const clip = points.map(([x, y, z]) => [
    m[0] * x + m[4] * y + m[8] * z + m[12], m[1] * x + m[5] * y + m[9] * z + m[13],
    m[3] * x + m[7] * y + m[11] * z + m[15]]);
  // Off screen when every corner is outside the same side plane or behind the camera.
  const eps = 1e-4;
  const outside = [([x, , w]) => x < -w, ([x, , w]) => x > w, ([, y, w]) => y < -w, ([, y, w]) => y > w, ([, , w]) => w <= eps];
  if (outside.some((test) => clip.every(test))) return null;
  let visible = clip;
  if (clip.some(([, , w]) => w <= eps)) {
    // Clip the 12 edges of an 8-corner AABB against w = eps so a river extending behind the camera keeps a tight scissor.
    if (clip.length !== 8) return [0, 0, 1, 1];
    visible = [];
    for (let i = 0; i < 8; i++) {
      if (clip[i][2] > eps) visible.push(clip[i]);
      for (const bit of [1, 2, 4]) {
        if (i & bit) continue;
        const a = clip[i], b = clip[i | bit];
        if ((a[2] > eps) !== (b[2] > eps)) {
          const t = (eps - a[2]) / (b[2] - a[2]);
          visible.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), eps]);
        }
      }
    }
    if (!visible.length) return null;
  }
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
  for (const [x, y, w] of visible) {
    const u = (x / w) * 0.5 + 0.5, v = 0.5 - (y / w) * 0.5;
    u0 = Math.min(u0, u); u1 = Math.max(u1, u); v0 = Math.min(v0, v); v1 = Math.max(v1, v);
  }
  const box = [Math.max(u0, 0), Math.max(v0, 0), Math.min(u1, 1), Math.min(v1, 1)];
  return box[0] < box[2] && box[1] < box[3] ? box : null;
}

/** Pixel rect {x, y, w, h} of a uv box on a w x h target, grown by `margin` uv and at least 1 px. */
export function pixelRect([u0, v0, u1, v1], w, h, margin = 0) {
  const x0 = Math.max(0, Math.floor((u0 - margin) * w)), y0 = Math.max(0, Math.floor((v0 - margin) * h));
  const x1 = Math.min(w, Math.ceil((u1 + margin) * w)), y1 = Math.min(h, Math.ceil((v1 + margin) * h));
  return {x: Math.min(x0, w - 1), y: Math.min(y0, h - 1), w: Math.max(1, x1 - x0), h: Math.max(1, y1 - y0)};
}

// World box of a three mesh: [minX, minY, minZ, maxX, maxY, maxZ] from its geometry box and matrixWorld.
// Cached per static object (zero per-frame allocations across 100+ river/pond meshes).
const worldBoxCache = new WeakMap();
const IDENTITY_M4 = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
function worldBox(object) {
  const g = object.geometry;
  if (!g.boundingBox) g.computeBoundingBox?.();
  const b = g.boundingBox;
  if (!b) return null;
  const e = object.matrixWorld?.elements ?? IDENTITY_M4;
  const hit = worldBoxCache.get(object);
  if (hit && hit.g === g && hit.e0 === e[0] && hit.e5 === e[5] && hit.e10 === e[10]
      && hit.e12 === e[12] && hit.e13 === e[13] && hit.e14 === e[14]) {
    return hit.box;
  }
  let x0 = Infinity, y0 = Infinity, z0 = Infinity, x1 = -Infinity, y1 = -Infinity, z1 = -Infinity;
  const minX = b.min.x, minY = b.min.y, minZ = b.min.z, maxX = b.max.x, maxY = b.max.y, maxZ = b.max.z;
  for (let i = 0; i < 8; i++) {
    const x = i & 1 ? maxX : minX, y = i & 2 ? maxY : minY, z = i & 4 ? maxZ : minZ;
    const px = e[0] * x + e[4] * y + e[8] * z + e[12];
    const py = e[1] * x + e[5] * y + e[9] * z + e[13];
    const pz = e[2] * x + e[6] * y + e[10] * z + e[14];
    if (px < x0) x0 = px; if (px > x1) x1 = px;
    if (py < y0) y0 = py; if (py > y1) y1 = py;
    if (pz < z0) z0 = pz; if (pz > z1) z1 = pz;
  }
  const box = [x0, y0, z0, x1, y1, z1];
  worldBoxCache.set(object, {g, e0: e[0], e5: e[5], e10: e[10], e12: e[12], e13: e[13], e14: e[14], box});
  return box;
}

const _corners = Array.from({length: 8}, () => [0, 0, 0]);
const _clipX = new Float64Array(8), _clipY = new Float64Array(8), _clipW = new Float64Array(8);
function fastScreenBox8(wb, camPos, m, out) {
  const px = camPos[0], py = camPos[1], pz = camPos[2];
  const x0 = wb[0] - px, y0 = wb[1] - py, z0 = wb[2] - pz;
  const x1 = wb[3] - px, y1 = wb[4] - py, z1 = wb[5] - pz;
  const eps = 1e-4;
  let allL = true, allR = true, allB = true, allT = true, allBehind = true, anyBehind = false;
  for (let i = 0; i < 8; i++) {
    const x = (i & 1) ? x1 : x0, y = (i & 2) ? y1 : y0, z = (i & 4) ? z1 : z0;
    const cx = m[0] * x + m[4] * y + m[8] * z + m[12];
    const cy = m[1] * x + m[5] * y + m[9] * z + m[13];
    const cw = m[3] * x + m[7] * y + m[11] * z + m[15];
    _clipX[i] = cx; _clipY[i] = cy; _clipW[i] = cw;
    if (cx >= -cw) allL = false;
    if (cx <= cw) allR = false;
    if (cy >= -cw) allB = false;
    if (cy <= cw) allT = false;
    if (cw > eps) allBehind = false; else anyBehind = true;
  }
  if (allL || allR || allB || allT || allBehind) return false;
  let u0 = Infinity, v0 = Infinity, u1 = -Infinity, v1 = -Infinity;
  if (!anyBehind) {
    for (let i = 0; i < 8; i++) {
      const iw = 1 / _clipW[i];
      const u = _clipX[i] * iw * 0.5 + 0.5, v = 0.5 - _clipY[i] * iw * 0.5;
      if (u < u0) u0 = u; if (u > u1) u1 = u;
      if (v < v0) v0 = v; if (v > v1) v1 = v;
    }
  } else {
    let count = 0;
    for (let i = 0; i < 8; i++) {
      if (_clipW[i] > eps) {
        const iw = 1 / _clipW[i];
        const u = _clipX[i] * iw * 0.5 + 0.5, v = 0.5 - _clipY[i] * iw * 0.5;
        if (u < u0) u0 = u; if (u > u1) u1 = u;
        if (v < v0) v0 = v; if (v > v1) v1 = v;
        count++;
      }
      for (let b = 1; b <= 4; b <<= 1) {
        if (i & b) continue;
        const j = i | b;
        const wa = _clipW[i], wb2 = _clipW[j];
        if ((wa > eps) !== (wb2 > eps)) {
          const t = (eps - wa) / (wb2 - wa);
          const u = ((_clipX[i] + t * (_clipX[j] - _clipX[i])) / eps) * 0.5 + 0.5;
          const v = 0.5 - ((_clipY[i] + t * (_clipY[j] - _clipY[i])) / eps) * 0.5;
          if (u < u0) u0 = u; if (u > u1) u1 = u;
          if (v < v0) v0 = v; if (v > v1) v1 = v;
          count++;
        }
      }
    }
    if (!count) return false;
  }
  const bu0 = u0 < 0 ? 0 : u0, bv0 = v0 < 0 ? 0 : v0, bu1 = u1 > 1 ? 1 : u1, bv1 = v1 > 1 ? 1 : v1;
  if (!(bu0 < bu1 && bv0 < bv1)) return false;
  out[0] = bu0; out[1] = bv0; out[2] = bu1; out[3] = bv1;
  return true;
}

const _sbTmp = [0, 0, 0, 0];
/**
 * Visible water of a frame: [{object, box, y, weight, flow}] for the water draws with geometry, plus the
 * screen box of all of them. cam: camera.update() state.
 */
export function visibleWater(draws, cam) {
  const list = [];
  let hasBox = false, bx0 = 1, by0 = 1, bx1 = 0, by1 = 0;
  const px = cam.position[0], py = cam.position[1], pz = cam.position[2];
  const vp = cam.viewProjNoJitter;
  if (draws) {
    for (let i = 0, len = draws.length; i < len; i++) {
      const object = draws[i];
      if (!isWaterDraw(object) || !object.geometry?.attributes?.position) continue;
      const wb = worldBox(object);
      if (!wb) continue;
      if (!fastScreenBox8(wb, cam.position, vp, _sbTmp)) continue;
      if (!hasBox) { bx0 = _sbTmp[0]; by0 = _sbTmp[1]; bx1 = _sbTmp[2]; by1 = _sbTmp[3]; hasBox = true; }
      else {
        if (_sbTmp[0] < bx0) bx0 = _sbTmp[0]; if (_sbTmp[1] < by0) by0 = _sbTmp[1];
        if (_sbTmp[2] > bx1) bx1 = _sbTmp[2]; if (_sbTmp[3] > by1) by1 = _sbTmp[3];
      }
      const dx = wb[3] - wb[0], dy = wb[4] - wb[1], dz = wb[5] - wb[2];
      const cx = (wb[0] + wb[3]) * 0.5 - px, cy = (wb[1] + wb[4]) * 0.5 - py, cz = (wb[2] + wb[5]) * 0.5 - pz;
      const radius = Math.hypot(dx, dy, dz) * 0.5;
      const speed = Math.min(dx, dz) < 60 ? 0.9 : 0.6;
      list.push({object, box: wb, y: (wb[1] + wb[4]) * 0.5, weight: drawWeight(Math.hypot(cx, cy, cz), radius),
        flow: dx >= dz ? [-1, 0, speed] : [0, 1, speed]});
    }
  }
  return {list, box: hasBox ? [bx0, by0, bx1, by1] : null};
}

/** Per-draw record (water.wgsl struct WaterDraw, 64 B): model 3x3 columns, flow, camera-relative origin. */
export function packDraw(object, flow, cameraPos, out, offset) {
  const e = object.matrixWorld?.elements ?? IDENTITY_M4;
  out[offset] = e[0]; out[offset + 1] = e[1]; out[offset + 2] = e[2]; out[offset + 3] = flow[0];
  out[offset + 4] = e[4]; out[offset + 5] = e[5]; out[offset + 6] = e[6]; out[offset + 7] = flow[1];
  out[offset + 8] = e[8]; out[offset + 9] = e[9]; out[offset + 10] = e[10]; out[offset + 11] = flow[2];
  out[offset + 12] = e[12] - cameraPos[0]; out[offset + 13] = e[13] - cameraPos[1]; out[offset + 14] = e[14] - cameraPos[2]; out[offset + 15] = 0;
  return out;
}

/** Pack the WaterParams uniform (water.wgsl struct WaterParams, 256 B). */
export function packParams({mirror, sources, sky, planeY, cam, screenH, mirrorH, mips, seconds, depthValid, rect},
  out = new Float32Array(WATER_PARAMS_BYTES / 4)) {
  out.fill(0);
  if (mirror) { out.set(mirror.viewProj, 0); out.set(mirror.invPV, 16); }
  const el = Math.asin(Math.min(Math.max(sources.sun[1], -1), 1)) / RAD;
  out.set([...sources.sun, SUN_E * smoothstep(-1, 1.5, el)], 32);
  out.set([...sources.moon, sky.moonE], 36);
  const cameraY = cam.position[1];
  out.set([planeY - cameraY, planeY, mirror ? 1 : 0, seconds % 3600], 40);
  out.set([WIND[0], WIND[1], 0.5 * screenH * cam.proj[5], depthValid ? 1 : 0], 44);
  const move = cam.prevPosition ? cam.position.map((p, k) => p - cam.prevPosition[k]) : [0, 0, 0];
  out.set([...move, mirror ? 0.5 * mirrorH * mirror.proj[5] : 1], 48);
  out.set(rect, 52);
  out.set([mips, sky.altitudeKm, sky.night, 0], 56);
  return out;
}

export function createPass(ctx) {
  const device = ctx?.device;
  // No pipelines or samplers (test fakes, the stub contract): the water stays off.
  if (typeof device?.createRenderPipeline !== 'function' || typeof device.createSampler !== 'function' || !ctx.shaders) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, shaders, targets, pools, scene} = ctx;
  const include = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample'];
  await shaders.load([...include, 'water']);
  const module = shaders.createModule(device, 'vt:water', shaders.compose({name: 'water'}, {include}));

  const HDR = 'rgba16float';
  const fullscreen = (label, fs, depthStencil) => device.createRenderPipeline({label: `vt:water:${label}`, layout: 'auto',
    vertex: {module, entryPoint: 'mirrorVs'}, fragment: {module, entryPoint: fs, targets: [{format: HDR}]},
    primitive: {topology: 'triangle-list'}, ...(depthStencil ? {depthStencil} : {})});
  const pipes = {
    sky: fullscreen('mirror-sky', 'mirrorSkyFs', {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'always'}),
    filter: fullscreen('mirror-filter', 'mirrorFilterFs'),
    shade: device.createRenderPipeline({label: 'vt:water:shade', layout: 'auto',
      vertex: {module, entryPoint: 'waterVs', buffers: [{arrayStride: 12, attributes: [{shaderLocation: 0, offset: 0, format: 'float32x3'}]}]},
      fragment: {module, entryPoint: 'waterFs', targets: [{format: HDR}, {format: 'rg16float'}]},
      primitive: {topology: 'triangle-list', cullMode: 'none'},
      depthStencil: {format: DEPTH.format, depthWriteEnabled: true, depthCompare: 'greater'}}),
  };
  const sampler = device.createSampler({label: 'vt:water:mirror', magFilter: 'linear', minFilter: 'linear',
    mipmapFilter: 'linear', addressModeU: 'clamp-to-edge', addressModeV: 'clamp-to-edge'});
  const params = device.createBuffer({label: 'vt:water:params', size: WATER_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const paramData = new Float32Array(WATER_PARAMS_BYTES / 4);

  // Fallbacks for a frame without the shadows or clusters pass (fog.js): no sun shadow, no lamps.
  let fallback = null;
  const fallbacks = () => fallback ??= (() => {
    const depth = device.createTexture({label: 'vt:water:no-shadow', size: [1, 1, 1], format: 'depth32float',
      usage: TEXTURE.TEXTURE_BINDING | TEXTURE.RENDER_ATTACHMENT});
    const storage = () => device.createBuffer({label: 'vt:water:no-lights', size: 16, usage: BUFFER.STORAGE});
    return {
      shadows: {view: depth.createView({dimension: '2d-array'}),
        sampler: device.createSampler({label: 'vt:water:no-shadow', compare: 'greater-equal'}),
        uniforms: device.createBuffer({label: 'vt:water:no-cascades', size: CASCADES_BYTES, usage: BUFFER.UNIFORM})},
      lights: {lights: storage(), cells: storage(), indices: storage()},
      destroy() { depth.destroy?.(); for (const b of [this.shadows.uniforms, ...Object.values(this.lights)]) b.destroy?.(); },
    };
  })();

  // Screen-sized textures. resize() replaces them; generation keys the bind groups.
  let tex = null, generation = 0;
  function allocate(w, h) {
    free();
    const [mw, mh] = mirrorSize(w, h);
    const mips = mipCount(mw, mh);
    const make = (label, size, format, usage, mipLevelCount = 1) =>
      device.createTexture({label: `vt:water:${label}`, size, format, usage, mipLevelCount});
    const mirror = make('mirror', [mw, mh], HDR, TEXTURE.RENDER_ATTACHMENT | TEXTURE.TEXTURE_BINDING, mips);
    const mirrorDepth = make('mirror-depth', [mw, mh], DEPTH.format, TEXTURE.RENDER_ATTACHMENT);
    const hdrCopy = make('hdr-copy', [w, h], HDR, TEXTURE.COPY_DST | TEXTURE.TEXTURE_BINDING);
    const depthCopy = make('depth-copy', [w, h], DEPTH.format, TEXTURE.COPY_DST | TEXTURE.TEXTURE_BINDING);
    const bytes = waterBytes(w, h);
    for (const k of Object.keys(bytes)) track(VRAM[k], bytes[k]);
    tex = {w, h, mw, mh, mips, bytes, mirror, mirrorDepth, hdrCopy, depthCopy,
      mirrorAll: mirror.createView(),
      levels: Array.from({length: mips}, (_, k) => mirror.createView({baseMipLevel: k, mipLevelCount: 1})),
      mirrorDepthView: mirrorDepth.createView(), hdrCopyView: hdrCopy.createView(), depthCopyView: depthCopy.createView()};
    generation++;
  }
  function free() {
    if (!tex) return;
    for (const k of ['mirror', 'mirrorDepth', 'hdrCopy', 'depthCopy']) tex[k].destroy?.();
    for (const k of Object.keys(tex.bytes)) untrack(VRAM[k], tex.bytes[k]);
    tex = null;
  }

  // Water geometry uploads, once per geometry (and again when its position or index version changes).
  // After initial warmup, large river meshes (> 32 KiB) upload in 32 KiB slices per frame so a 745 KiB
  // tile never blocks DawnWire's GetCommandSpace for 90+ ms.
  const WATER_CHUNK_BYTES = 32 * 1024;
  const meshes = new Map();
  let meshBytes = 0;
  function dropMesh(geometry) {
    const m = meshes.get(geometry);
    if (!m) return;
    m.vertex.destroy?.(); m.index?.destroy?.();
    meshBytes -= m.bytes; untrack(VRAM.meshes, m.bytes);
    meshes.delete(geometry);
  }
  function pumpWaterMesh(m, budget) {
    let rem = budget;
    if (m.positions && m.vOff < m.positions.byteLength && rem > 0) {
      const n = Math.min(rem, m.positions.byteLength - m.vOff);
      const aligned = (n & ~3) || Math.min(4, m.positions.byteLength - m.vOff);
      device.queue.writeBuffer(m.vertex, m.vOff, m.positions.buffer, m.positions.byteOffset + m.vOff, aligned);
      m.vOff += aligned;
      rem -= aligned;
    }
    if (m.index && m.indices && m.iOff < m.indices.byteLength && rem > 0) {
      const n = Math.min(rem, m.indices.byteLength - m.iOff);
      const aligned = (n & ~3) || Math.min(4, m.indices.byteLength - m.iOff);
      device.queue.writeBuffer(m.index, m.iOff, m.indices.buffer, m.indices.byteOffset + m.iOff, aligned);
      m.iOff += aligned;
    }
    if ((!m.positions || m.vOff >= m.positions.byteLength) && (!m.index || !m.indices || m.iOff >= m.indices.byteLength)) {
      m.ready = true;
      m.positions = null;
      m.indices = null;
    }
  }
  const WATER_LIVE_CHUNK_BYTES = 16 * 1024;
  function meshOf(geometry, immediate = true, allowUpload = true, budget = null) {
    const pos = geometry.attributes.position, index = geometry.index;
    const have = meshes.get(geometry);
    if (have && have.posVersion === pos.version && have.indexVersion === (index?.version ?? -1)) {
      if (!have.ready && (immediate || (allowUpload && (!budget || budget.rem > 0)))) {
        const cap = immediate ? Infinity : (budget ? budget.rem : WATER_LIVE_CHUNK_BYTES);
        const before = have.vOff + have.iOff;
        pumpWaterMesh(have, cap);
        if (budget && !immediate) budget.rem = Math.max(0, budget.rem - ((have.vOff + have.iOff) - before));
      }
      return have.ready ? have : null;
    }
    if (!pos.array || (index && !index.array)) return have?.ready ? have : null;   // arrays freed after the first upload
    const n = pos.count;
    let positions = pos.array;
    if (!(positions instanceof Float32Array) || pos.itemSize !== 3 || pos.isInterleavedBufferAttribute || positions.length !== n * 3) {
      positions = new Float32Array(n * 3);
      for (let i = 0; i < n; i++) { positions[i * 3] = pos.getX(i); positions[i * 3 + 1] = pos.getY(i); positions[i * 3 + 2] = pos.getZ(i); }
    }
    let indices = null, indexFormat = null;
    if (index) {
      const src = index.array;
      if (src instanceof Uint16Array) {
        indices = src.length % 2 ? Uint16Array.from({length: src.length + 1}, (_, i) => src[i] ?? 0) : src;
        indexFormat = 'uint16';
      } else {
        indices = src instanceof Uint32Array ? src : Uint32Array.from(src);
        indexFormat = 'uint32';
      }
    }
    if (have) dropMesh(geometry);
    const bytes = positions.byteLength + (indices?.byteLength ?? 0);
    const vertex = device.createBuffer({label: 'vt:water:vertices', size: positions.byteLength, usage: BUFFER.VERTEX | BUFFER.COPY_DST});
    const ib = indices && device.createBuffer({label: 'vt:water:indices', size: indices.byteLength, usage: BUFFER.INDEX | BUFFER.COPY_DST});
    meshBytes += bytes; track(VRAM.meshes, bytes);
    const liveCap = budget ? budget.rem : WATER_LIVE_CHUNK_BYTES;
    const syncNow = immediate || (allowUpload && bytes <= liveCap);
    if (syncNow) {
      device.queue.writeBuffer(vertex, 0, positions);
      if (ib) device.queue.writeBuffer(ib, 0, indices);
      if (budget && !immediate) budget.rem = Math.max(0, budget.rem - bytes);
    }
    const m = {vertex, index: ib, indexFormat, count: index ? index.count : n, bytes,
      posVersion: pos.version, indexVersion: index?.version ?? -1,
      ready: syncNow, positions: syncNow ? null : positions, indices: syncNow ? null : indices, vOff: 0, iOff: 0};
    if (!syncNow && allowUpload && liveCap > 0) {
      const before = m.vOff + m.iOff;
      pumpWaterMesh(m, liveCap);
      if (budget) budget.rem = Math.max(0, budget.rem - ((m.vOff + m.iOff) - before));
    }
    if (!have) geometry.addEventListener?.('dispose', function onDispose() {
      geometry.removeEventListener?.('dispose', onDispose);
      dropMesh(geometry);
    });
    meshes.set(geometry, m);
    return m.ready ? m : null;
  }

  // Per-draw records, grown by doubling.
  let drawBuffer = null, drawCapacity = 0, drawData = new Float32Array(0);
  function ensureDraws(n) {
    if (n <= drawCapacity) return;
    if (drawBuffer) { drawBuffer.destroy?.(); untrack(VRAM.draws, drawCapacity * WATER_DRAW_BYTES); }
    drawCapacity = Math.max(16, 2 ** Math.ceil(Math.log2(n)));
    drawBuffer = device.createBuffer({label: 'vt:water:draws', size: drawCapacity * WATER_DRAW_BYTES, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
    track(VRAM.draws, drawCapacity * WATER_DRAW_BYTES);
    drawData = new Float32Array(drawCapacity * WATER_DRAW_BYTES / 4);
  }

  const group = (pipe, index, entries) => device.createBindGroup({label: `vt:water:${index}`,
    layout: pipe.getBindGroupLayout(index), entries: entries.map(([binding, resource]) => ({binding, resource}))});
  const buf = (buffer) => ({buffer});
  const empty = (pipe) => [1, 2].map((i) => group(pipe, i, []));
  let bind = null, bindKey = null;
  const sameKey = (a, b) => a && b && a.length === b.length && a.every((x, k) => x === b[k]);

  function buildGroups(frame, sky, shadows, lights) {
    const shade3 = [[0, buf(params)], [1, buf(drawBuffer)], [2, tex.mirrorAll], [3, tex.hdrCopyView], [4, tex.depthCopyView], [5, sampler]];
    return {
      sky: [group(pipes.sky, 0, [[7, sky.sampler], [9, sky.skyView]]), ...empty(pipes.sky),
        group(pipes.sky, 3, [[0, buf(params)]])],
      filter: tex.levels.slice(0, -1).map((source) => [group(pipes.filter, 0, []), ...empty(pipes.filter),
        group(pipes.filter, 3, [[5, sampler], [6, source]])]),
      shade: [
        group(pipes.shade, 0, [[0, buf(frame.uniforms)], [7, sky.sampler], [8, sky.transmittance], [9, sky.skyView], [10, sky.aerial]]),
        group(pipes.shade, 1, []),
        group(pipes.shade, 2, [[0, shadows.view], [1, shadows.sampler], [2, buf(shadows.uniforms)],
          [3, buf(lights.lights)], [4, buf(lights.cells)], [5, buf(lights.indices)]]),
        group(pipes.shade, 3, shade3)],
    };
  }
  const setGroups = (pass, list) => list.forEach((g, i) => pass.setBindGroup(i, g));

  const sourceCache = {};
  let planeY = null;           // last dominant plane (world y), for hysteresis
  let plan = null;             // this frame's work, or null: nothing to draw
  let cachedMirror = null, cachedRect = null, cachedPlaneY = null, mirrorFrame = -10;
  let lastGen = -1;

  const pass = {
    name: 'water',
    budgetMs: {laptop: 1.55, rtx5090: 0.60},
    resize(w, h) { if (!tex || tex.w !== w || tex.h !== h) allocate(w, h); },

    pendingUploads() {
      let n = 0;
      for (const m of meshes.values()) if (!m.ready) n++;
      return n;
    },
    prepare(frame) {
      plan = null;
      const cam = frame.camera;
      const draws = (frame.scene ?? scene)?.draws;
      if (!cam || !draws?.length) return;
      const {list, box} = visibleWater(draws, cam);
      if (!list.length || !box) return;
      const w = frame.width ?? targets?.width ?? cam.width, h = frame.height ?? targets?.height ?? cam.height;
      pass.resize(w, h);
      const plane = selectPlane(list, planeY);
      planeY = plane.y;
      const mirror = mirrorCamera(cam, plane.y - cam.position[1]);
      // The mirror rect: the water box in mirror uv (the mirror is MIRROR_FOV_PAD wider), plus a margin.
      const m = (u) => 0.5 + (u - 0.5) / MIRROR_FOV_PAD;
      const rect = [m(box[0]) - SCREEN_MARGIN, m(box[1]) - SCREEN_MARGIN, m(box[2]) + SCREEN_MARGIN, m(box[3]) + SCREEN_MARGIN]
        .map((v) => Math.min(Math.max(v, 0), 1));

      const immediate = (frame.index ?? 0) === 0 || Boolean(frame.warmup);
      const allowUpload = !frame.skipAuxUploads;
      const budget = immediate ? null : {rem: WATER_LIVE_CHUNK_BYTES};
      const meshesNow = [];
      for (const d of list) {
        const mesh = meshOf(d.object.geometry, immediate, allowUpload, budget);
        if (mesh) meshesNow.push({mesh, d});
      }
      if (!meshesNow.length) return;
      ensureDraws(meshesNow.length);
      meshesNow.forEach(({d}, i) => packDraw(d.object, d.flow, cam.position, drawData, i * 16));
      device.queue.writeBuffer(drawBuffer, 0, drawData, 0, meshesNow.length * 16);

      const sources = fogSources(frame.scene ?? scene, sourceCache);
      const sky = skyState(sources, cam.position[1]);
      plan = {mirror, rect, screen: pixelRect(box, tex.w, tex.h, SCREEN_MARGIN), draws: meshesNow, planeY: plane.y,
        params: {mirror, sources, sky, planeY: plane.y, cam, screenH: tex.h, mirrorH: tex.mh, mips: tex.mips,
          seconds: frame.time ?? 0, rect}};
    },

    encode(encoder, frame) {
      const sky = pools?.sky;
      if (!plan || !sky || !frame.uniforms) { cachedMirror = null; return; }
      const shadows = frame.shadows?.view ? frame.shadows : fallbacks().shadows;
      const clusterBuffers = pools?.lights?.clusterBuffers;
      const lights = clusterBuffers?.lights ? clusterBuffers : fallbacks().lights;
      const key = [frame.uniforms, sky.skyView, sky.transmittance, sky.aerial, sky.sampler, shadows.view, shadows.uniforms,
        lights.lights, lights.cells, lights.indices, drawBuffer, generation];
      if (!sameKey(key, bindKey)) { bind = buildGroups(frame, sky, shadows, lights); bindKey = key; }

      // Refresh the planar mirror every 3rd frame (75-85 Hz at 225-260 FPS; always on frame 0 / cut / resize / plane jump).
      // On skipped frames, WaterParams keeps the cached mirrorViewProj & rect so reflections stay world-locked.
      const fi = frame.index ?? 0;
      const needMirror = Boolean(plan.mirror) && (
        !cachedMirror || lastGen !== generation || frame.historyReset || fi === 0
        || cachedPlaneY === null || Math.abs(plan.planeY - cachedPlaneY) > 0.5
        || fi < mirrorFrame || (fi - mirrorFrame) >= 3
      );
      if (needMirror) {
        cachedMirror = plan.mirror;
        cachedRect = plan.rect;
        cachedPlaneY = plan.planeY;
        mirrorFrame = fi;
        lastGen = generation;
      } else if (!plan.mirror) {
        cachedMirror = null;
      }
      const activeMirror = plan.mirror ? (needMirror ? plan.mirror : cachedMirror) : null;
      const activeRect = activeMirror ? (needMirror ? plan.rect : cachedRect) : plan.rect;

      // Without scene depth this frame the shader treats the water as deep everywhere.
      device.queue.writeBuffer(params, 0, packParams({
        ...plan.params, mirror: activeMirror, rect: activeRect, depthValid: !!frame.wrote?.has('depth'),
      }, paramData));

      // 1. Mirror: sky, then every pass with a reflection hook, inside the cropped rect.
      if (needMirror) {
        const r = pixelRect(plan.rect, tex.mw, tex.mh);
        const rp = encoder.beginRenderPass({label: 'vt:water:mirror',
          colorAttachments: [{view: tex.levels[0], clearValue: {r: 0, g: 0, b: 0, a: 0}, loadOp: 'clear', storeOp: 'store'}],
          depthStencilAttachment: {view: tex.mirrorDepthView, depthClearValue: 0, depthLoadOp: 'clear', depthStoreOp: 'discard'}});
        rp.setScissorRect(r.x, r.y, r.w, r.h);
        rp.setPipeline(pipes.sky);
        setGroups(rp, bind.sky);
        rp.draw(3);
        frame.stats.calls++;
        const info = {viewProj: Float32Array.from(plan.mirror.viewProj), planeY: plan.planeY, frontFace: 'cw',
          colorFormat: HDR, depthFormat: DEPTH.format, width: tex.mw, height: tex.mh, scissor: r};
        for (const p of frame.reflectors ?? frame.casters ?? []) {
          if (typeof p.encodeReflection === 'function' && p !== pass) p.encodeReflection(rp, info);
        }
        rp.end();

        // 2. Roughness chain: level k from level k - 1, each cropped to the same rect.
        for (let k = 1; k < tex.mips; k++) {
          const lw = Math.max(1, tex.mw >> k), lh = Math.max(1, tex.mh >> k);
          const lr = pixelRect(plan.rect, lw, lh, 2 / Math.min(lw, lh));
          const fp = encoder.beginRenderPass({label: `vt:water:mip${k}`,
            colorAttachments: [{view: tex.levels[k], clearValue: {r: 0, g: 0, b: 0, a: 0}, loadOp: 'clear', storeOp: 'store'}]});
          fp.setScissorRect(lr.x, lr.y, lr.w, lr.h);
          fp.setPipeline(pipes.filter);
          setGroups(fp, bind.filter[k - 1]);
          fp.draw(3);
          fp.end();
        }
      }

      // 3. Scene colour (cropped) and depth for refraction and absorption. Depth copies are whole-texture.
      const s = plan.screen;
      encoder.copyTextureToTexture({texture: targets.get('hdr').texture, origin: [s.x, s.y, 0]},
        {texture: tex.hdrCopy, origin: [s.x, s.y, 0]}, [s.w, s.h, 1]);
      if (frame.wrote?.has('depth')) {
        encoder.copyTextureToTexture({texture: targets.get('depth').texture}, {texture: tex.depthCopy}, [tex.w, tex.h, 1]);
      }

      // 4. The water itself.
      const rp = encoder.beginRenderPass({label: 'vt:water:shade',
        colorAttachments: [frame.attach('hdr'), frame.attach('motion')], depthStencilAttachment: frame.attach('depth')});
      rp.setPipeline(pipes.shade);
      setGroups(rp, bind.shade);
      plan.draws.forEach(({mesh}, i) => {
        rp.setVertexBuffer(0, mesh.vertex);
        if (mesh.index) {
          rp.setIndexBuffer(mesh.index, mesh.indexFormat);
          rp.drawIndexed(mesh.count, 1, 0, 0, i);
        } else rp.draw(mesh.count, 1, 0, i);
        frame.stats.calls++;
        frame.stats.triangles += Math.floor(mesh.count / 3);
      });
      rp.end();
    },

    dispose() {
      free();
      for (const g of [...meshes.keys()]) dropMesh(g);
      if (drawBuffer) { drawBuffer.destroy?.(); untrack(VRAM.draws, drawCapacity * WATER_DRAW_BYTES); drawBuffer = null; }
      params.destroy?.();
      fallback?.destroy();
    },
  };
  if (targets?.width) pass.resize(targets.width, targets.height);
  return pass;
}
