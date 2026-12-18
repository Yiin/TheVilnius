// Pass "transit" (ARCH1 3.9, 4 row 9; bead P4-05): buses, articulated trolleybuses with their poles, cars, and
// the overhead trolleybus wires. Budget: 0.70 ms on RTX 4080 Laptop, 0.25 ms on RTX 5090.
//
// Input: scene.transit (frame.scene first, then ctx.scene), published by the scene sync from the game's vehicles:
//   {vehicles: [{id, kind: 'car' | 'bus' | 'trolleybus', parts: [{position: [x, y, z], dir: [dx, dy, dz], length?}],
//                color?: '#rrggbb' | 0xrrggbb, braking?: bool, spawn?: any, poles?: [{base: [x,y,z], tip: [x,y,z]}]}],
//    wires: {version, lines: [{points: [x, y, z, ...], radius?}]}}
// Positions are float64 world metres; part position is the road point under the part's centre, dir its forward
// direction. parts[0] is the front body; an articulated bus or trolleybus has the rear body as parts[1].
// Trolleybuses without poles get two default poles reaching back and up to the 5.8 m wires.
//
// GPU work, two profiler scopes:
//   "transit"   one render pass: every body part, roof pod and pole, instanced by mesh (shaders/transit.wgsl)
//   "transit/2" one render pass: the wire ribbons (shaders/lines.wgsl), depth-tested, no depth write
// Plus encodeShadow(): the same instances into shadow cascades 0-1 (shadowDynamic).
//
// Motion: each instance carries this frame's transform relative to camera.position and last frame's relative to
// camera.prevPosition (camera.js pairs them with viewProj and prevViewProj). A new vehicle, a respawn (spawn
// changed), a jump longer than TELEPORT_M or a camera cut (frame.historyReset) sets previous = current, so TAA
// never smears a vehicle across the screen.
//
// Lights: at dusk and night the nearest MAX_LIT_VEHICLES within LIT_RANGE_M get a forward-cone headlight spotlight
// ahead of the nose and a red taillight glow behind the tail through pools.lights.registerDynamic. frame-graph.js
// runs transit.prepareLights(frame) before clusters.prepare(frame) so lights track the current frame with 0-frame lag.

import {LIGHT_FLAG} from '../engine/contract.js';
import {CLASS} from '../engine/lights.js';
import {SHADOW} from './shadows.js';

const BUFFER = {VERTEX: 0x20, COPY_DST: 0x8, UNIFORM: 0x40, STORAGE: 0x80};
const STAGE = {VERTEX: 1, FRAGMENT: 2};

export const VEHICLE_INST_BYTES = 128;
export const TRANSIT_PARAMS_BYTES = 32;
export const LINE_PARAMS_BYTES = 64;
export const WIRE_SEGMENT_BYTES = 32;
export const CASTER_BYTES = 96;            // shaders/transit.wgsl TransitCaster (same as shadow.wgsl CasterParams)
const CASTER_STRIDE = 256;
export const VERTEX_STRIDE = 28;           // position f32x3, normal f32x3, part u32
export const WIRE_CHUNK_M = 500;
export const WIRE_MIN_PX = 1.25;
export const WIRE_MARGIN_PX = 1;
export const WIRE_DRAW_M = 1500;           // past this a wire's coverage is below 1/250 of a pixel
export const WIRE_RADIUS_M = 0.006;        // 107 mm² grooved contact wire
export const WIRE_HEIGHT_M = 5.8;
export const POLE_RIBBON_M = 30;           // beyond this distance, trolleybus poles draw via lines.wgsl ribbons
export const POLE_RADIUS_M = 0.025;        // 5 cm pole diameter -> 2.5 cm physical radius
export const TELEPORT_M = 40;
export const MAX_LIT_VEHICLES = 48;
export const LIT_RANGE_M = 150;
export const LIGHTS_ON = 0.2;              // lamp power (engine/lights.js night()) above which headlights cast light
export const DRL = 0.12;                   // daytime running lights, fraction of the night headlight

export const FLAG = Object.freeze({FRONT: 0x1, REAR: 0x2, BRAKE: 0x4, KIND_SHIFT: 8});
export const KIND = Object.freeze({car: 0, bus: 1, trolleybus: 2});
export const PART = Object.freeze({BODY: 0, DARK: 1, METAL: 2, ROOF: 3});

// Body sizes (m): nominal mesh length, roof height, half width.
export const BODY = Object.freeze({
  car: {length: 4.5, height: 1.45, half: 0.9},
  bus: {length: 12, height: 3.0, half: 1.275},
  busFront: {length: 10.4, height: 3.0, half: 1.275},
  busRear: {length: 7.4, height: 3.0, half: 1.275},
  pod: {length: 4, height: 0.35, half: 0.9},
  pole: {length: 1, height: 0.05, half: 0.025},
});
export const MESHES = Object.freeze(['car', 'bus', 'busFront', 'busRear', 'pod', 'pole']);
export const POLE = Object.freeze({length: 6.2, spacing: 0.6, mountBack: 2.6});   // m; mountBack: pod centre from the host's tail

const PAINT = Object.freeze({
  trolleybus: ['#c4122f', '#c4122f', '#c4122f', '#d8a300'],
  bus: ['#c4122f', '#c4122f', '#e3b505', '#1f4e96'],
  car: ['#b8bcc2', '#1b1c1e', '#e9e9e6', '#4a4d52', '#1d2b4a', '#8e1518', '#6f7a83', '#2d3b2e', '#c7c1b3', '#0f3d6e'],
});

// --- Meshes ---------------------------------------------------------------------------------------------------

/** Six faces of a convex hexahedron with corners c[(x << 2) | (y << 1) | z] (each [x, y, z]). */
function hexahedron(out, c, part) {
  const centre = [0, 1, 2].map((k) => c.reduce((s, p) => s + p[k], 0) / 8);
  const faces = [[0, 1, 3, 2], [4, 5, 7, 6], [0, 1, 5, 4], [2, 3, 7, 6], [0, 2, 6, 4], [1, 3, 7, 5]];
  for (const f of faces) {
    let [a, b, d, e] = f.map((i) => c[i]);
    const u = b.map((v, k) => v - a[k]), w = d.map((v, k) => v - a[k]);
    let n = [u[1] * w[2] - u[2] * w[1], u[2] * w[0] - u[0] * w[2], u[0] * w[1] - u[1] * w[0]];
    const mid = [0, 1, 2].map((k) => (a[k] + b[k] + d[k] + e[k]) / 4 - centre[k]);
    if (n[0] * mid[0] + n[1] * mid[1] + n[2] * mid[2] < 0) { [b, e] = [e, b]; n = n.map((v) => -v); }
    const l = Math.hypot(...n) || 1;
    n = n.map((v) => v / l);
    for (const p of [a, b, d, a, d, e]) out.push([p, n, part]);
  }
}

function box(out, [x0, x1], [y0, y1], [z0, z1], part) {
  const c = [];
  for (let i = 0; i < 8; i++) c.push([i & 4 ? x1 : x0, i & 2 ? y1 : y0, i & 1 ? z1 : z0]);
  hexahedron(out, c, part);
}

/** Box whose top face is [tx0, tx1] x [-tz, tz] over a bottom [x0, x1] x [-z, z] (a car's glass house). */
function frustum(out, [x0, x1, z], [tx0, tx1, tz], [y0, y1], part) {
  const c = [];
  for (let i = 0; i < 8; i++) {
    const top = i & 2;
    c.push([i & 4 ? (top ? tx1 : x1) : (top ? tx0 : x0), top ? y1 : y0, (i & 1 ? 1 : -1) * (top ? tz : z)]);
  }
  hexahedron(out, c, part);
}

function wheels(out, xs, r, half, inset = 0.24) {
  for (const x of xs) {
    for (const s of [-1, 1]) {
      const z = s * half;
      box(out, [x - r, x + r], [0, 2 * r], s > 0 ? [z - inset, z + 0.01] : [z - 0.01, z + inset], PART.DARK);
    }
  }
}

/**
 * Procedural meshes in part-local metres (+x forward, +y up, +z side, origin on the road under the centre).
 * Returns {data: ArrayBuffer (VERTEX_STRIDE per vertex), meshes: {name: {first, count}}, vertexCount}.
 */
export function buildMeshes() {
  const lists = {};
  const car = lists.car = [];
  const C = BODY.car;
  box(car, [-2.25, 2.25], [0.32, 0.95], [-C.half, C.half], PART.BODY);
  frustum(car, [-1.55, 1.2, 0.86], [-1.15, 0.5, 0.72], [0.95, C.height], PART.BODY);
  wheels(car, [1.38, -1.38], 0.32, 0.92, 0.22);

  const bus = (L, axles, {bellows = false} = {}) => {
    const out = [];
    const h = BODY.bus.half;
    box(out, [-L / 2, L / 2], [0.3, BODY.bus.height], [-h, h], PART.BODY);
    wheels(out, axles, 0.5, h + 0.005, 0.3);
    if (bellows) box(out, [L / 2, L / 2 + 0.6], [0.4, BODY.bus.height - 0.1], [-h + 0.08, h - 0.08], PART.DARK);
    return out;
  };
  lists.bus = bus(12, [3.3, -2.6]);
  box(lists.bus, [-1.6, 0.8], [3.0, 3.28], [-0.85, 0.85], PART.ROOF);   // air conditioning
  lists.busFront = bus(10.4, [2.5, -3.4]);
  box(lists.busFront, [0.8, 3.0], [3.0, 3.26], [-0.85, 0.85], PART.ROOF);
  lists.busRear = bus(7.4, [-1.9], {bellows: true});

  const pod = lists.pod = [];
  box(pod, [-2, 2], [0, 0.35], [-0.9, 0.9], PART.ROOF);
  box(pod, [-2.3, -1.7], [0.35, 0.5], [-0.5, 0.5], PART.METAL);   // pole bases

  const pole = lists.pole = [];
  box(pole, [0, 1], [-0.025, 0.025], [-0.025, 0.025], PART.METAL);
  box(pole, [0.985, 1.0], [-0.02, 0.07], [-0.05, 0.05], PART.DARK);   // carbon collector shoe

  const vertexCount = MESHES.reduce((n, m) => n + lists[m].length, 0);
  const data = new ArrayBuffer(vertexCount * VERTEX_STRIDE);
  const f32 = new Float32Array(data), u32 = new Uint32Array(data);
  const meshes = {};
  let v = 0;
  for (const name of MESHES) {
    meshes[name] = {first: v, count: lists[name].length};
    for (const [p, n, part] of lists[name]) {
      f32.set(p, v * 7);
      f32.set(n, v * 7 + 3);
      u32[v * 7 + 6] = part;
      v++;
    }
  }
  return {data, meshes, vertexCount};
}

// --- Poses ----------------------------------------------------------------------------------------------------

const hashId = (id) => {
  const s = String(id);
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return h >>> 0;
};

/** rgba8 (r in the low byte, alpha 255) of '#rrggbb', 0xrrggbb or the kind's palette by id. */
export function paintOf(vehicle) {
  let c = vehicle.color;
  if (typeof c === 'string' && /^#?[0-9a-f]{6}$/i.test(c)) c = parseInt(c.replace('#', ''), 16);
  if (typeof c !== 'number') {
    const list = PAINT[vehicle.kind] ?? PAINT.car;
    c = parseInt(list[hashId(vehicle.id) % list.length].slice(1), 16);
  }
  return (((c >> 16) & 255) | (((c >> 8) & 255) << 8) | ((c & 255) << 16) | (255 << 24)) >>> 0;
}

const norm = (v) => { const l = Math.hypot(...v); return l > 1e-9 ? v.map((x) => x / l) : null; };

/** Orthonormal basis from a forward direction: X forward, Y up (as close to +y as X allows), Z = X x Y. */
export function basisOf(dir) {
  const X = norm([dir[0], dir[1] ?? 0, dir[2]]) ?? [1, 0, 0];
  let Y = norm([-X[0] * X[1], 1 - X[1] * X[1], -X[2] * X[1]]) ?? [0, 0, 1];
  const Z = [X[1] * Y[2] - X[2] * Y[1], X[2] * Y[0] - X[0] * Y[2], X[0] * Y[1] - X[1] * Y[0]];
  return {X, Y, Z};
}

/**
 * World-space instances (float64) of one vehicle, in a fixed order so poses match frame to frame.
 * Each: {mesh, pos: [x, y, z], X, Y, Z, scale, dims: [halfLength, height, halfWidth], flags}.
 */
export function vehicleInstances(vehicle) {
  const kind = KIND[vehicle.kind] ?? KIND.car;
  const parts = (vehicle.parts ?? []).filter((p) => p?.position && p?.dir);
  if (!parts.length) return [];
  const out = [];
  const kindBits = kind << FLAG.KIND_SHIFT;
  const brake = vehicle.braking ? FLAG.BRAKE : 0;
  const articulated = kind !== KIND.car && parts.length > 1;
  parts.slice(0, articulated ? 2 : 1).forEach((p, i) => {
    const mesh = kind === KIND.car ? 'car' : articulated ? (i === 0 ? 'busFront' : 'busRear') : 'bus';
    const b = BODY[mesh];
    const length = p.length > 0 ? p.length : b.length;
    const flags = kindBits | brake | (i === 0 && mesh !== 'busRear' ? FLAG.FRONT : 0) |
      (mesh === 'busFront' ? 0 : FLAG.REAR);
    out.push({mesh, pos: [p.position[0], p.position[1], p.position[2]], ...basisOf(p.dir), scale: length / b.length,
      dims: [length / 2, b.height, b.half], flags});
  });
  if (kind === KIND.trolleybus) {
    const host = out[0];
    const podX = -host.dims[0] + POLE.mountBack;   // pod centre on the host's rear half
    const at = (dx, dy, dz) => [0, 1, 2].map((k) => host.pos[k] + host.X[k] * dx + host.Y[k] * dy + host.Z[k] * dz);
    out.push({mesh: 'pod', pos: at(podX, host.dims[1], 0), X: host.X, Y: host.Y, Z: host.Z,
      scale: 1, dims: [BODY.pod.length / 2, BODY.pod.height, BODY.pod.half], flags: kindBits});
    const poles = vehicle.poles?.length ? vehicle.poles : [-1, 1].map((s) => {
      const lift = host.dims[1] + 0.5;               // pole base above the road
      const base = at(podX - 2, lift, s * POLE.spacing / 2);
      const rise = WIRE_HEIGHT_M - lift;
      const reach = Math.sqrt(Math.max(POLE.length ** 2 - rise ** 2, 0));
      return {base, tip: [0, 1, 2].map((k) => base[k] - host.X[k] * reach + host.Y[k] * rise)};
    });
    for (const pole of poles.slice(0, 2)) {
      const d = [0, 1, 2].map((k) => pole.tip[k] - pole.base[k]);
      const length = Math.hypot(...d);
      if (!(length > 0.1)) continue;
      out.push({mesh: 'pole', pos: pole.base, ...basisOf(d), scale: length, dims: [length / 2, 0.05, 0.025], flags: kindBits});
    }
  }
  return out;
}

/** Write the 3x4 rows (x column scaled) of an instance relative to `camera` into f32 at offset o. */
function rows(f32, o, inst, camera) {
  const {pos, X, Y, Z, scale} = inst;
  for (let r = 0; r < 3; r++) {
    f32[o + r * 4] = X[r] * scale;
    f32[o + r * 4 + 1] = Y[r];
    f32[o + r * 4 + 2] = Z[r];
    f32[o + r * 4 + 3] = pos[r] - camera[r];
  }
}

/**
 * Per-vehicle pose history. update(vehicles, {reset}) returns [{vehicle, curr: instances, prev: instances}] with
 * prev = curr for new vehicles, respawns, jumps over TELEPORT_M and on reset (camera cuts). Vehicles not seen
 * this frame are forgotten.
 */
export function createPoseTracker() {
  let last = new Map();
  return {
    get size() { return last.size; },
    update(vehicles, {reset = false} = {}) {
      const next = new Map();
      const out = [];
      for (const vehicle of vehicles) {
        if (vehicle?.id == null) continue;
        const curr = vehicleInstances(vehicle);
        if (!curr.length) continue;
        const old = last.get(vehicle.id);
        let prev = curr;
        if (!reset && old && old.spawn === vehicle.spawn && old.instances.length === curr.length &&
          old.instances.every((p, i) => p.mesh === curr[i].mesh) &&
          Math.hypot(...[0, 1, 2].map((k) => curr[0].pos[k] - old.instances[0].pos[k])) <= TELEPORT_M) {
          prev = old.instances;
        }
        next.set(vehicle.id, {spawn: vehicle.spawn, instances: curr});
        out.push({vehicle, curr, prev});
      }
      last = next;
      return out;
    },
    clear() { last = new Map(); },
  };
}

/**
 * Pack VehicleInst records (shaders/transit.wgsl, 128 B), grouped by mesh. Trolleybus poles beyond poleRibbonM
 * metres from the camera are routed to `poleRibbons` for the anti-aliased lines.wgsl ribbon path so far poles
 * stay continuous instead of breaking into sub-pixel dots.
 * Returns {count, draws: [{mesh, firstInstance, instanceCount}], poleRibbons} and fills `buffer`.
 */
export function packVehicles(tracked, camera, buffer, {poleRibbonM = POLE_RIBBON_M} = {}) {
  const byMesh = new Map(MESHES.map((m) => [m, []]));
  const poleRibbons = [];
  const camPos = camera.position;
  const prevCam = camera.prevPosition ?? camPos;
  const ribbonSq = poleRibbonM * poleRibbonM;
  for (const t of tracked) {
    const seed = hashId(t.vehicle.id) & 0xffff;
    const paint = paintOf(t.vehicle);
    t.curr.forEach((inst, i) => {
      const prev = t.prev[i];
      if (inst.mesh === 'pole' && poleRibbonM < Infinity) {
        const mx = inst.pos[0] + inst.X[0] * inst.scale * 0.5;
        const my = inst.pos[1] + inst.X[1] * inst.scale * 0.5;
        const mz = inst.pos[2] + inst.X[2] * inst.scale * 0.5;
        const dx = mx - camPos[0], dy = my - camPos[1], dz = mz - camPos[2];
        if (dx * dx + dy * dy + dz * dz > ribbonSq) {
          const pmx = prev.pos[0] + prev.X[0] * prev.scale * 0.5;
          const pmy = prev.pos[1] + prev.X[1] * prev.scale * 0.5;
          const pmz = prev.pos[2] + prev.X[2] * prev.scale * 0.5;
          poleRibbons.push({
            a: [inst.pos[0] - camPos[0], inst.pos[1] - camPos[1], inst.pos[2] - camPos[2]],
            b: [
              inst.pos[0] + inst.X[0] * inst.scale - camPos[0],
              inst.pos[1] + inst.X[1] * inst.scale - camPos[1],
              inst.pos[2] + inst.X[2] * inst.scale - camPos[2],
            ],
            prevDelta: [
              (pmx - prevCam[0]) - dx,
              (pmy - prevCam[1]) - dy,
              (pmz - prevCam[2]) - dz,
            ],
            radius: POLE_RADIUS_M,
          });
          return;
        }
      }
      byMesh.get(inst.mesh).push([inst, prev, seed, paint]);
    });
  }
  const f32 = new Float32Array(buffer), u32 = new Uint32Array(buffer);
  const draws = [];
  let n = 0;
  MESHES.forEach((mesh, meshId) => {
    const list = byMesh.get(mesh);
    if (!list.length) return;
    draws.push({mesh, firstInstance: n, instanceCount: list.length});
    for (const [inst, prev, seed, paint] of list) {
      const o = n * 32;
      rows(f32, o, inst, camPos);
      rows(f32, o + 12, prev, prevCam);
      f32.set([inst.dims[0], inst.dims[1], inst.dims[2], inst.scale], o + 24);
      u32.set([paint, inst.flags, seed, meshId], o + 28);
      n++;
    }
  });
  return {count: n, draws, poleRibbons};
}

/** Pack dynamic far trolleybus pole ribbons into WireSegment (32 B) and per-segment prevDelta (16 B) buffers. */
export function packPoleRibbons(poleRibbons, segBuffer, chunkBuffer) {
  const f32 = new Float32Array(segBuffer), u32 = new Uint32Array(segBuffer);
  const c32 = new Float32Array(chunkBuffer);
  for (let i = 0; i < poleRibbons.length; i++) {
    const p = poleRibbons[i];
    const o = i * 8;
    f32.set(p.a, o);
    u32[o + 3] = i;
    f32.set(p.b, o + 4);
    f32[o + 7] = p.radius;
    c32.set([p.prevDelta[0], p.prevDelta[1], p.prevDelta[2], 0], i * 4);
  }
  return poleRibbons.length;
}

export const instanceCount = (tracked) => tracked.reduce((n, t) => n + t.curr.length, 0);

// --- Lights ---------------------------------------------------------------------------------------------------

/**
 * Dynamic lights for the nearest vehicles: [{id, light}] with world positions (float64). Empty by day
 * (night <= LIGHTS_ON).
 */
export function vehicleLights(tracked, cameraPosition, night) {
  if (!(night > LIGHTS_ON) || !cameraPosition) return [];
  const near = [];
  for (const t of tracked) {
    const p = t.curr[0].pos;
    const d = Math.hypot(p[0] - cameraPosition[0], p[1] - cameraPosition[1], p[2] - cameraPosition[2]);
    if (d <= LIT_RANGE_M) near.push([d, t]);
  }
  near.sort((a, b) => a[0] - b[0]);
  const out = [];
  for (const [, t] of near.slice(0, MAX_LIT_VEHICLES)) {
    const bodies = t.curr.filter((i) => i.mesh !== 'pod' && i.mesh !== 'pole');
    const nose = bodies[0], tail = bodies[bodies.length - 1];
    const big = t.vehicle.kind === 'bus' || t.vehicle.kind === 'trolleybus';
    const at = (inst, dx, dy) => [0, 1, 2].map((k) => inst.pos[k] + inst.X[k] * dx + inst.Y[k] * dy);
    out.push({id: `transit:${t.vehicle.id}:head`, light: {
      position: at(nose, nose.dims[0] + 0.35, big ? 0.85 : 0.72),
      dir: nose.X,
      colorClass: CLASS.headlight,
      intensity: 65 * night,
      range: 26,
      flags: LIGHT_FLAG.VEHICLE | LIGHT_FLAG.SPOT,
    }});
    out.push({id: `transit:${t.vehicle.id}:tail`, light: {position: at(tail, -tail.dims[0] - 0.7, big ? 1.0 : 0.85),
      colorClass: CLASS.taillight, intensity: (t.vehicle.braking ? 2.5 : 0.8) * night, range: 5, flags: LIGHT_FLAG.VEHICLE}});
  }
  return out;
}

// --- Wires ----------------------------------------------------------------------------------------------------

/**
 * Wire segments (WireSegment, 32 B) chunked by WIRE_CHUNK_M and sorted by chunk.
 * Returns {data: ArrayBuffer, count, chunks: [{origin: [x, y, z] float64, first, count, centre, radius}]}.
 */
export function packWires(wires) {
  const segs = [];
  for (const line of wires?.lines ?? []) {
    const p = line.points ?? [];
    const radius = line.radius > 0 ? line.radius : WIRE_RADIUS_M;
    for (let i = 0; i + 5 < p.length; i += 3) {
      const a = [p[i], p[i + 1], p[i + 2]], b = [p[i + 3], p[i + 4], p[i + 5]];
      if (Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]) < 1e-3) continue;
      const key = `${Math.floor((a[0] + b[0]) / 2 / WIRE_CHUNK_M)},${Math.floor((a[2] + b[2]) / 2 / WIRE_CHUNK_M)}`;
      segs.push({key, a, b, radius});
    }
  }
  const byChunk = new Map();
  for (const s of segs) (byChunk.get(s.key) ?? byChunk.set(s.key, []).get(s.key)).push(s);
  const data = new ArrayBuffer(Math.max(segs.length, 1) * WIRE_SEGMENT_BYTES);
  const f32 = new Float32Array(data), u32 = new Uint32Array(data);
  const chunks = [];
  let n = 0;
  for (const [key, list] of byChunk) {
    const [cx, cz] = key.split(',').map(Number);
    const origin = [cx * WIRE_CHUNK_M, 0, cz * WIRE_CHUNK_M];
    const chunk = chunks.length;
    chunks.push({origin, first: n, count: list.length,
      centre: [origin[0] + WIRE_CHUNK_M / 2, 0, origin[2] + WIRE_CHUNK_M / 2], radius: WIRE_CHUNK_M * Math.SQRT1_2 + 50});
    for (const s of list) {
      const o = n * 8;
      f32.set(s.a.map((v, k) => v - origin[k]), o);
      u32[o + 3] = chunk;
      f32.set(s.b.map((v, k) => v - origin[k]), o + 4);
      f32[o + 7] = s.radius;
      n++;
    }
  }
  return {data, count: n, chunks};
}

/** Projected wire width in pixels, ribbon core width and alpha scale (shaders/lines.wgsl wireVs/wireFs). */
export function wireCoverage(radius, distance, focalPx) {
  const widthPx = 2 * radius * focalPx / Math.max(distance, 1e-6);
  const core = Math.max(widthPx, WIRE_MIN_PX);
  return {widthPx, core, cover: Math.min(widthPx / core, 1), halfQuad: core / 2 + WIRE_MARGIN_PX};
}

/** LineParams (shaders/lines.wgsl, 64 B) for static overhead wires. */
export function packLineParams(camera, out = new Float32Array(LINE_PARAMS_BYTES / 4)) {
  const prev = camera.prevPosition ?? camera.position;
  out.set([camera.position[0] - prev[0], camera.position[1] - prev[1], camera.position[2] - prev[2], 0], 0);
  const focal = (camera.height ?? 1080) / 2 / Math.tan((camera.fovY ?? 1) / 2);
  out.set([focal, WIRE_MIN_PX, WIRE_MARGIN_PX, camera.near ?? 0.1], 4);
  out.set([0.045, 0.04, 0.035, 0.6], 8);   // weathered copper: dark brown-grey, a soft glint
  out.set([0, 0, 0, 0], 12);
  return out;
}

/** LineParams (shaders/lines.wgsl, 64 B) for dynamic far trolleybus poles (misc.x = 1). */
export function packPoleLineParams(camera, out = new Float32Array(LINE_PARAMS_BYTES / 4)) {
  packLineParams(camera, out);
  out.set([0.42, 0.42, 0.44, 0.8], 8);     // bare steel pole (matches transit.wgsl PART_METAL)
  out.set([1, 0, 0, 0], 12);               // dynamic camera-relative segments with per-segment prevDelta
  return out;
}

// --- Pass -----------------------------------------------------------------------------------------------------

export function createPass(ctx) {
  const device = ctx?.device;
  if (typeof device?.createRenderPipeline !== 'function' || typeof device?.createBindGroupLayout !== 'function' ||
    !ctx.shaders || !ctx.targets) return null;
  return build(ctx);
}

async function build(ctx) {
  const {device, shaders, targets, pools, scene} = ctx;
  const include = ['common', 'sky-sample', 'shadow-sample', 'cluster-sample'];
  await shaders.load([...include, 'transit', 'lines']);
  const module = shaders.createModule(device, 'vt:transit', shaders.compose({name: 'transit'}, {include}));
  const lineModule = shaders.createModule(device, 'vt:lines', shaders.compose({name: 'lines'}, {include: ['common', 'sky-sample']}));

  const mesh = buildMeshes();
  const vertices = device.createBuffer({label: 'vt:transit:vertices', size: mesh.data.byteLength, usage: BUFFER.VERTEX | BUFFER.COPY_DST});
  device.queue.writeBuffer(vertices, 0, mesh.data);
  const vertexLayout = {arrayStride: VERTEX_STRIDE, attributes: [
    {shaderLocation: 0, offset: 0, format: 'float32x3'},
    {shaderLocation: 1, offset: 12, format: 'float32x3'},
    {shaderLocation: 2, offset: 24, format: 'uint32'}]};

  const depthFormat = 'depth32float';
  const main = device.createRenderPipeline({label: 'vt:transit:vehicles', layout: 'auto',
    vertex: {module, entryPoint: 'vehicleVs', buffers: [vertexLayout]},
    fragment: {module, entryPoint: 'vehicleFs', targets: [{format: 'rgba16float'}, {format: 'rg16float'}, {format: 'rgba8unorm'}]},
    primitive: {topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw'},
    depthStencil: {format: depthFormat, depthWriteEnabled: true, depthCompare: 'greater'}});

  const premultiplied = {color: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add'},
    alpha: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add'}};
  const motionBlend = {color: {srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add'},
    alpha: {srcFactor: 'zero', dstFactor: 'one', operation: 'add'}};
  const wirePipe = device.createRenderPipeline({label: 'vt:transit:wires', layout: 'auto',
    vertex: {module: lineModule, entryPoint: 'wireVs'},
    fragment: {module: lineModule, entryPoint: 'wireFs', targets: [{format: 'rgba16float', blend: premultiplied},
      {format: 'rg16float', blend: motionBlend}]},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: depthFormat, depthWriteEnabled: false, depthCompare: 'greater'}});

  // Shadow caster: groups 0-2 empty, group 3 = own caster params + vehicles (shadows.js sets 0, 2 and its own 3).
  const empty = device.createBindGroupLayout({label: 'vt:transit:empty', entries: []});
  const casterG3 = device.createBindGroupLayout({label: 'vt:transit:caster', entries: [
    {binding: 0, visibility: STAGE.VERTEX, buffer: {type: 'uniform'}},
    {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage'}}]});
  const shadowFormat = targets.shadowCascades?.format ?? depthFormat;
  const shadowPipe = device.createRenderPipeline({label: 'vt:transit:shadow',
    layout: device.createPipelineLayout({label: 'vt:transit:shadow', bindGroupLayouts: [empty, empty, empty, casterG3]}),
    vertex: {module, entryPoint: 'vehicleShadowVs', buffers: [vertexLayout]},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: shadowFormat, depthWriteEnabled: true, depthCompare: 'greater', depthBias: 0, depthBiasSlopeScale: -1.0}});
  const emptyGroup = device.createBindGroup({label: 'vt:transit:empty', layout: empty, entries: []});

  const params = device.createBuffer({label: 'vt:transit:params', size: TRANSIT_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const paramData = new Float32Array(TRANSIT_PARAMS_BYTES / 4);
  const caster = device.createBuffer({label: 'vt:transit:caster', size: CASTER_STRIDE * SHADOW.dynamicCascades, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const casterData = new Float32Array(CASTER_BYTES / 4);
  const lineParams = device.createBuffer({label: 'vt:transit:line-params', size: LINE_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const lineData = new Float32Array(LINE_PARAMS_BYTES / 4);
  const poleLineParams = device.createBuffer({label: 'vt:transit:pole-line-params', size: LINE_PARAMS_BYTES, usage: BUFFER.UNIFORM | BUFFER.COPY_DST});
  const poleLineData = new Float32Array(LINE_PARAMS_BYTES / 4);

  let capacity = 0, instances = null, instanceData = new ArrayBuffer(0), casterGroups = [];
  function ensureInstances(n) {
    if (n <= capacity) return;
    capacity = Math.max(64, 2 ** Math.ceil(Math.log2(n)));
    instances?.destroy?.();
    instances = device.createBuffer({label: 'vt:transit:instances', size: capacity * VEHICLE_INST_BYTES, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
    instanceData = new ArrayBuffer(capacity * VEHICLE_INST_BYTES);
    casterGroups = Array.from({length: SHADOW.dynamicCascades}, (_, i) => device.createBindGroup({label: `vt:transit:caster${i}`,
      layout: casterG3, entries: [{binding: 0, resource: {buffer: caster, offset: i * CASTER_STRIDE, size: CASTER_BYTES}},
        {binding: 1, resource: {buffer: instances}}]}));
    bindKey = null;
  }

  let poleCapacity = 0, poleSegments = null, poleChunks = null, poleSegData = new ArrayBuffer(0), poleChunkData = new ArrayBuffer(0);
  function ensurePoles(n) {
    if (n <= poleCapacity) return;
    poleCapacity = Math.max(32, 2 ** Math.ceil(Math.log2(n)));
    poleSegments?.destroy?.(); poleChunks?.destroy?.();
    poleSegments = device.createBuffer({label: 'vt:transit:pole-ribbons', size: poleCapacity * WIRE_SEGMENT_BYTES, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
    poleChunks = device.createBuffer({label: 'vt:transit:pole-deltas', size: poleCapacity * 16, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
    poleSegData = new ArrayBuffer(poleCapacity * WIRE_SEGMENT_BYTES);
    poleChunkData = new ArrayBuffer(poleCapacity * 16);
    poleWireKey = null;
  }

  let wireSource = null, wireVersion, wire = {count: 0, chunks: []}, segments = null, segmentsCap = 0, chunkBuffer = null, chunkCap = 0, chunkData = null;
  function syncWires(wires) {
    if (wires === wireSource && wires?.version === wireVersion) return;
    wireSource = wires; wireVersion = wires?.version;
    wire = packWires(wires);
    if (!wire.count) return;
    const segNeed = wire.data.byteLength;
    if (!segments || segNeed > segmentsCap) {
      segments?.destroy?.();
      segmentsCap = Math.max(4096, 2 ** Math.ceil(Math.log2(segNeed)));
      segments = device.createBuffer({label: 'vt:transit:wires', size: segmentsCap, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
      wireKey = null;
    }
    device.queue.writeBuffer(segments, 0, wire.data);
    const chunkNeed = wire.chunks.length * 16;
    if (!chunkData || chunkData.length < wire.chunks.length * 4) chunkData = new Float32Array(Math.max(16, wire.chunks.length * 4));
    if (!chunkBuffer || chunkNeed > chunkCap) {
      chunkBuffer?.destroy?.();
      chunkCap = Math.max(256, 2 ** Math.ceil(Math.log2(chunkNeed)));
      chunkBuffer = device.createBuffer({label: 'vt:transit:wire-chunks', size: chunkCap, usage: BUFFER.STORAGE | BUFFER.COPY_DST});
      wireKey = null;
    }
  }

  // Fallbacks for a frame without the shadows or clusters pass: splits 0 (sunShadow returns 1), no lamps.
  let fallback = null;
  const fallbacks = () => fallback ??= (() => {
    const depth = device.createTexture({label: 'vt:transit:no-shadow', size: [1, 1, 1], format: 'depth32float', usage: 0x4 | 0x10});
    const storage = () => device.createBuffer({label: 'vt:transit:no-lights', size: 16, usage: BUFFER.STORAGE});
    return {
      shadows: {view: depth.createView({dimension: '2d-array'}),
        sampler: device.createSampler({label: 'vt:transit:no-shadow', compare: 'greater-equal'}),
        uniforms: device.createBuffer({label: 'vt:transit:no-cascades', size: 224, usage: BUFFER.UNIFORM})},
      lights: {lights: storage(), cells: storage(), indices: storage()},
      destroy() { depth.destroy?.(); for (const b of [this.shadows.uniforms, ...Object.values(this.lights)]) b.destroy?.(); },
    };
  })();

  const group = (pipe, index, entries) => device.createBindGroup({label: `vt:transit:${index}`,
    layout: pipe.getBindGroupLayout(index), entries: entries.map(([binding, resource]) => ({binding, resource}))});
  const buf = (buffer) => ({buffer});
  const sameKey = (a, b) => a && b && a.length === b.length && a.every((x, k) => x === b[k]);
  let bind = null, bindKey = null, wireBind = null, wireKey = null, poleWireBind = null, poleWireKey = null;

  const tracker = createPoseTracker();
  let drawn = {count: 0, draws: [], poleRibbons: []};
  let wireDraws = [];
  let poleRibbonCount = 0;
  let lit = new Set();
  let camera = null;
  let preparedFrame = null, preparedTracked = [], preparedNight = 0, preparedInput = null;

  function setLights(list) {
    const lights = pools?.lights;
    if (!lights?.registerDynamic) return;
    const next = new Set();
    for (const {id, light} of list) { lights.registerDynamic(id, light); next.add(id); }
    for (const id of lit) if (!next.has(id)) lights.remove(id);
    lit = next;
  }

  const pass = {
    name: 'transit',
    budgetMs: {laptop: 0.70, rtx5090: 0.25},
    shadowDynamic: true,
    /** Last frame's instance and wire draw counts (tests, debug overlay). */
    get stats() { return {instances: drawn.count, draws: drawn.draws.length, wireChunks: wireDraws.length, vehicles: tracker.size}; },
    /** Count of far trolleybus poles (> POLE_RIBBON_M) routed through lines.wgsl ribbons this frame. */
    get poleRibbons() { return poleRibbonCount; },

    resize() {},

    /**
     * Update vehicle poses and register dynamic headlights/taillights BEFORE clusters.prepare(frame) runs,
     * eliminating the 1-frame light lag. prepare(frame) reuses the tracked poses for the same frame.
     */
    prepareLights(frame) {
      camera = frame.camera ?? null;
      preparedInput = (frame.scene ?? scene)?.transit ?? scene?.transit ?? null;
      preparedNight = pools?.lights?.night?.(frame.scene?.sun ?? scene?.sun) ?? 0;
      if (!camera?.position) {
        preparedTracked = [];
        setLights([]);
      } else {
        preparedTracked = tracker.update(preparedInput?.vehicles ?? [], {reset: !!frame.historyReset});
        setLights(vehicleLights(preparedTracked, camera.position, preparedNight));
      }
      preparedFrame = frame;
    },

    prepare(frame) {
      if (preparedFrame !== frame) pass.prepareLights(frame);
      preparedFrame = null;
      const input = preparedInput;
      const night = preparedNight;
      const tracked = preparedTracked;
      if (!camera?.position) { drawn = {count: 0, draws: [], poleRibbons: []}; wireDraws = []; poleRibbonCount = 0; return; }
      const n = instanceCount(tracked);
      if (n) {
        ensureInstances(n);
        drawn = packVehicles(tracked, camera, instanceData);
        if (drawn.count) device.queue.writeBuffer(instances, 0, instanceData, 0, drawn.count * VEHICLE_INST_BYTES);
      } else drawn = {count: 0, draws: [], poleRibbons: []};

      poleRibbonCount = drawn.poleRibbons.length;
      if (poleRibbonCount) {
        ensurePoles(poleRibbonCount);
        packPoleRibbons(drawn.poleRibbons, poleSegData, poleChunkData);
        device.queue.writeBuffer(poleSegments, 0, poleSegData, 0, poleRibbonCount * WIRE_SEGMENT_BYTES);
        device.queue.writeBuffer(poleChunks, 0, poleChunkData, 0, poleRibbonCount * 16);
        device.queue.writeBuffer(poleLineParams, 0, packPoleLineParams(camera, poleLineData));
      }

      paramData.set([night, DRL, (frame.time ?? 0) % 3600, 0, 0, 0, 0, 0]);
      device.queue.writeBuffer(params, 0, paramData);

      syncWires(input?.wires ?? null);
      wireDraws = [];
      if (wire.count) {
        const p = camera.position;
        wire.chunks.forEach((c, i) => {
          chunkData.set([c.origin[0] - p[0], c.origin[1] - p[1], c.origin[2] - p[2], 0], i * 4);
          if (Math.hypot(c.centre[0] - p[0], c.centre[2] - p[2]) - c.radius <= WIRE_DRAW_M) wireDraws.push(c);
        });
        device.queue.writeBuffer(chunkBuffer, 0, chunkData, 0, wire.chunks.length * 4);
        device.queue.writeBuffer(lineParams, 0, packLineParams(camera, lineData));
      }
    },

    encode(encoder, frame) {
      const sky = pools?.sky;
      if (!sky || !frame.uniforms || (!drawn.count && !wireDraws.length && !poleRibbonCount)) return;
      const shadows = frame.shadows?.view ? frame.shadows : fallbacks().shadows;
      const clusterBuffers = pools?.lights?.clusterBuffers;
      const lights = clusterBuffers?.lights ? clusterBuffers : fallbacks().lights;
      const g0 = [[0, buf(frame.uniforms)], [7, sky.sampler], [9, sky.skyView], [10, sky.aerial]];

      if (drawn.count) {
        const key = [frame.uniforms, sky.sampler, sky.skyView, sky.aerial, shadows.view, shadows.sampler, shadows.uniforms,
          lights.lights, lights.cells, lights.indices, instances];
        if (!sameKey(key, bindKey)) {
          bind = [group(main, 0, g0), group(main, 1, []),
            group(main, 2, [[0, shadows.view], [1, shadows.sampler], [2, buf(shadows.uniforms)],
              [3, buf(lights.lights)], [4, buf(lights.cells)], [5, buf(lights.indices)]]),
            group(main, 3, [[1, buf(instances)], [2, buf(params)]])];
          bindKey = key;
        }
        const rp = encoder.beginRenderPass({label: 'vt:transit:vehicles',
          colorAttachments: [frame.attach('hdr'), frame.attach('motion'), frame.attach('normal')],
          depthStencilAttachment: frame.attach('depth')});
        rp.setPipeline(main);
        bind.forEach((g, i) => rp.setBindGroup(i, g));
        rp.setVertexBuffer(0, vertices);
        for (const d of drawn.draws) {
          const m = mesh.meshes[d.mesh];
          rp.draw(m.count, d.instanceCount, m.first, d.firstInstance);
          frame.stats.calls++;
          frame.stats.triangles += m.count / 3 * d.instanceCount;
        }
        rp.end();
      }

      if (wireDraws.length || poleRibbonCount) {
        const rp = encoder.beginRenderPass({label: 'vt:transit:wires',
          colorAttachments: [frame.attach('hdr'), frame.attach('motion')], depthStencilAttachment: frame.attach('depth')});
        rp.setPipeline(wirePipe);
        if (wireDraws.length) {
          const key = [frame.uniforms, sky.sampler, sky.skyView, sky.aerial, segments, chunkBuffer];
          if (!sameKey(key, wireKey)) {
            wireBind = [group(wirePipe, 0, g0), group(wirePipe, 1, []), group(wirePipe, 2, []),
              group(wirePipe, 3, [[0, buf(lineParams)], [1, buf(segments)], [2, buf(chunkBuffer)]])];
            wireKey = key;
          }
          wireBind.forEach((g, i) => rp.setBindGroup(i, g));
          for (const c of wireDraws) {
            rp.draw(6, c.count, 0, c.first);
            frame.stats.calls++;
            frame.stats.triangles += 2 * c.count;
          }
        }
        if (poleRibbonCount) {
          const key = [frame.uniforms, sky.sampler, sky.skyView, sky.aerial, poleSegments, poleChunks];
          if (!sameKey(key, poleWireKey)) {
            poleWireBind = [group(wirePipe, 0, g0), group(wirePipe, 1, []), group(wirePipe, 2, []),
              group(wirePipe, 3, [[0, buf(poleLineParams)], [1, buf(poleSegments)], [2, buf(poleChunks)]])];
            poleWireKey = key;
          }
          poleWireBind.forEach((g, i) => rp.setBindGroup(i, g));
          rp.draw(6, poleRibbonCount, 0, 0);
          frame.stats.calls++;
          frame.stats.triangles += 2 * poleRibbonCount;
        }
        rp.end();
      }
    },

    /** Dynamic shadow caster into cascades 0-1 (passes/shadows.js). */
    encodeShadow(rp, cascade, viewProj, info = {}) {
      if (!(cascade < SHADOW.dynamicCascades) || !drawn.count || !viewProj) return;
      casterData.set(viewProj, 0);
      const sun = info.sunDir ?? [0, 1, 0];
      casterData.set([sun[0], sun[1], sun[2], (info.texel ?? 0) * SHADOW.normalInsetTexels], 16);
      casterData.set([SHADOW.casterPushMetres, 0, 0, 0], 20);
      device.queue.writeBuffer(caster, cascade * CASTER_STRIDE, casterData);
      rp.setPipeline(shadowPipe);
      rp.setBindGroup(1, emptyGroup);
      rp.setBindGroup(3, casterGroups[cascade]);
      rp.setVertexBuffer(0, vertices);
      for (const d of drawn.draws) {
        const m = mesh.meshes[d.mesh];
        rp.draw(m.count, d.instanceCount, m.first, d.firstInstance);
      }
    },

    dispose() {
      setLights([]);
      for (const b of [vertices, params, caster, lineParams, poleLineParams, instances, segments, chunkBuffer, poleSegments, poleChunks]) b?.destroy?.();
      fallback?.destroy();
    },
  };
  return pass;
}
