// Scene sync (ARCH1 2.3 and 5.1, beads P2-08, yxl.71, yxl.67): mirrors each rendered three scene root into the
// engine's DrawRecord and Instance tables, uploads GPU drawBuffers (records, instances, origins), and publishes
// live scene.transit (buses, articulated trolleybuses, cars and cached overhead trolley wire polylines).
//
//   const sync = createSceneSync({pool, device, target});
//   const out = sync.frame(scene, camera, {draws, renderer});
//
// Discovery walks only dirty subtrees. The first frame of a root walks it whole and patches add() on every
// object it meets, so a tile group Tyaicoon adds later marks itself dirty. Every 60 frames a full walk runs
// anyway, which catches children set by hand and objects moved between roots. Each drawable found is
// classified once (classify.js) and, with a pool, queued for upload.
//
// Draw list: the facade's `draws` when it passes one (it already ran three's projection, layer test and
// onBeforeRender hooks). Without one, sync does that work itself: visibility through ancestors, the camera
// layer test, then each object's onBeforeRender for every material group, so Tyaicoon's vegetation sway
// and transit motion update before the instance tables are read. Frustum culling is left to the GPU cull.
//
// Output, valid until the next frame() call:
//   records     ArrayBuffer of DrawRecord (64 B), sorted by bin; binStart[b]..binStart[b+1] is bin b
//   instances   ArrayBuffer of Instance (64 B)
//   origins     Float64Array, world xyz per record (record i uses origin i)
//   draws       [{object, material, group, slot, slotFlags, lodKind, bin, entry}] in record order
//   skipped     indices not drawn, by reason: classify.js skip reasons, or pending (not yet resident)
//   transit     {vehicles, wires} for passes/transit.js
//   drawBuffers (when a WebGPU device is provided) {records, instances, origins, recordCount, instanceCount, binStart, generation}
//
// Geometry uploads in its local space (pool.request(geometry)). An instance transform is
// matrixWorld x instanceMatrix x T(geometry origin), with its translation relative to the record origin
// (the object's world position), so f32 keeps millimetres 20 km from the city centre.
import {Color, Matrix4, Sphere, Vector3} from 'three';
import {BIN, ORIGIN_BYTES, SLOT, STRUCTS} from './contract.js';
import {classifyPart, eachMaterial} from './classify.js';
import {track, untrack} from './device.js';
import {LOD_KIND, LOD_KIND_SHIFT} from '../passes/foliage.js';

export const FULL_WALK_FRAMES = 60;
export const WALK_BUDGET_NODES = 256;

const BUFFER_STORAGE = 0x80, BUFFER_COPY_DST = 0x8;
const MIN_GPU_SLOTS = 64;
const WIRE_SLOT = SLOT['wire'];
const WIRE_CHAIN_EPS2 = 1e-4; // 1 cm squared tolerance for chaining consecutive wire quad segments

const RECORD = offsets(STRUCTS.DrawRecord);
const INSTANCE = offsets(STRUCTS.Instance);
const RECORD_BYTES = STRUCTS.DrawRecord.size;
const INSTANCE_BYTES = STRUCTS.Instance.size;

function offsets(struct) {
  return Object.fromEntries(struct.fields.map(([name, offset]) => [name, offset]));
}

const isDrawable = object => Boolean(object.isMesh || object.isLine || object.isPoints || object.isSprite);

/**
 * Foliage LOD kind encoded into DrawRecord.slotFlags bits 24-25 (passes/foliage.js LOD_KIND):
 *   0 CROWN    (<form> overview, Trunks, <form> branches, Tree pits)
 *   1 CARDS    (<form> leaf sprays)
 *   2 IMPOSTOR (<form> impostors)
 */
export function foliageLodKind(object, material = null) {
  const explicit = object?.userData?.lodKind ?? material?.userData?.lodKind;
  if (explicit === LOD_KIND.CROWN || explicit === LOD_KIND.CARDS || explicit === LOD_KIND.IMPOSTOR) return explicit;
  const name = String(object?.name ?? '').toLowerCase();
  if (name.endsWith(' impostors') || name.includes('impostor')) return LOD_KIND.IMPOSTOR;
  if (name.endsWith(' leaf sprays') || name.includes('spray') || name.includes('card')) return LOD_KIND.CARDS;
  return LOD_KIND.CROWN;
}

// Growable byte table with cached typed views for zero-overhead float32/uint32 packing.
function table(stride) {
  let buffer = new ArrayBuffer(stride * 256);
  let view = new DataView(buffer);
  let f32 = new Float32Array(buffer);
  let u32 = new Uint32Array(buffer);
  return {
    get buffer() { return buffer; },
    get view() { return view; },
    get f32() { return f32; },
    get u32() { return u32; },
    reserve(count) {
      if (count * stride <= buffer.byteLength) return;
      let size = buffer.byteLength;
      while (size < count * stride) size *= 2;
      const next = new ArrayBuffer(size);
      new Uint8Array(next).set(new Uint8Array(buffer));
      buffer = next;
      view = new DataView(buffer);
      f32 = new Float32Array(buffer);
      u32 = new Uint32Array(buffer);
    },
  };
}

// rgba8 of a three Color (linear) or an instanceColor attribute entry.
function rgba8(r, g, b) {
  const c = v => Math.max(0, Math.min(255, Math.round(v * 255)));
  return (c(r) | c(g) << 8 | c(b) << 16 | 255 << 24) >>> 0;
}

// --- Wire polyline extraction (Tyaicoon street-space.js wire strips and Line/LineSegments) --------------------

const _vA = new Vector3(), _vB = new Vector3(), _vC = new Vector3(), _vD = new Vector3();

function appendSegment(lines, ax, ay, az, bx, by, bz) {
  const dx = bx - ax, dy = by - ay, dz = bz - az;
  if (dx * dx + dy * dy + dz * dz < 1e-6) return;
  const last = lines.length ? lines[lines.length - 1] : null;
  if (last) {
    const p = last.points;
    const n = p.length;
    const ex = p[n - 3] - ax, ey = p[n - 2] - ay, ez = p[n - 1] - az;
    if (ex * ex + ey * ey + ez * ez <= WIRE_CHAIN_EPS2) {
      p.push(bx, by, bz);
      return;
    }
  }
  lines.push({points: [ax, ay, az, bx, by, bz]});
}

function readPos(attr, idx, target) {
  target.set(attr.getX(idx), attr.getY(idx), attr.getZ(idx));
}

/**
 * Extract world-space overhead trolley wire polylines from a Three.js wire drawable:
 *   - LineSegments: vertex pairs (2k, 2k+1)
 *   - Line: continuous polyline (0..count-1)
 *   - Mesh (Tyaicoon street-space.js strip('wire')): 6-vertex quads [a0, a1, b0, a1, b1, b0] whose
 *     centreline runs from (a0 + a1) / 2 to (b0 + b1) / 2; consecutive segments chain into polylines.
 */
export function extractWireLines(object) {
  const geometry = object?.geometry;
  const pos = geometry?.attributes?.position;
  if (!pos || pos.count < 2) return [];
  const index = geometry.index;
  const total = index ? index.count : pos.count;
  const start = Math.max(0, geometry.drawRange?.start ?? 0);
  const end = Math.min(total, start + (geometry.drawRange?.count ?? Infinity));
  if (end - start < 2) return [];
  const at = (i) => (index ? index.getX(i) : i);
  const m = object.matrixWorld;
  const lines = [];

  if (object.isLineSegments) {
    for (let i = start; i + 1 < end; i += 2) {
      readPos(pos, at(i), _vA); _vA.applyMatrix4(m);
      readPos(pos, at(i + 1), _vB); _vB.applyMatrix4(m);
      appendSegment(lines, _vA.x, _vA.y, _vA.z, _vB.x, _vB.y, _vB.z);
    }
    return lines;
  }

  if (object.isLine) {
    const pts = [];
    for (let i = start; i < end; i++) {
      readPos(pos, at(i), _vA); _vA.applyMatrix4(m);
      pts.push(_vA.x, _vA.y, _vA.z);
    }
    return pts.length >= 6 ? [{points: pts}] : [];
  }

  // Tyaicoon street-space.js emits each wire segment as 2 triangles (6 vertices): [a0, a1, b0, a1, b1, b0].
  for (let i = start; i + 5 < end; i += 6) {
    readPos(pos, at(i), _vA);
    readPos(pos, at(i + 1), _vB);
    readPos(pos, at(i + 2), _vC);
    readPos(pos, at(i + 4), _vD);
    _vA.add(_vB).multiplyScalar(0.5).applyMatrix4(m);
    _vC.add(_vD).multiplyScalar(0.5).applyMatrix4(m);
    appendSegment(lines, _vA.x, _vA.y, _vA.z, _vC.x, _vC.y, _vC.z);
  }
  return lines;
}

// --- Transit pose extraction helpers --------------------------------------------------------------------------

const _tmpColor = new Color();

function isBodySegment(obj) {
  if (!obj || obj.isMesh || obj.name === 'joint') return false;
  for (const c of obj.children) {
    if (c.isMesh && c.material?.blending !== 2) return true; // skip AdditiveBlending beamOrigin group
  }
  return false;
}

function segmentLength(group) {
  let minX = Infinity, maxX = -Infinity;
  for (const c of group.children) {
    if (!c.isMesh || !c.geometry?.attributes?.position) continue;
    if (c.name === 'head' || c.name === 'tail' || c.name === 'indicatorLeft' || c.name === 'indicatorRight') continue;
    if (!c.geometry.boundingBox) c.geometry.computeBoundingBox();
    const b = c.geometry.boundingBox;
    if (!b) continue;
    const ox = c.position.x;
    if (b.min.x + ox < minX) minX = b.min.x + ox;
    if (b.max.x + ox > maxX) maxX = b.max.x + ox;
  }
  return maxX > minX ? maxX - minX : 0;
}

function maxLocalY(root) {
  let top = -Infinity;
  const walk = (o, yOff) => {
    const y = yOff + (o.position?.y ?? 0);
    if (o.isMesh && o.geometry?.attributes?.position) {
      if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
      if (o.geometry.boundingBox && o.geometry.boundingBox.max.y + y > top) top = o.geometry.boundingBox.max.y + y;
    }
    for (const c of o.children) walk(c, y);
  };
  walk(root, 0);
  return top;
}

function inspectScheduled(root) {
  const joint = root.getObjectByName?.('joint') ?? null;
  let frontSeg = null, rearSeg = null;
  if (joint) {
    frontSeg = root.children.find((c) => c !== joint && isBodySegment(c)) ?? root;
    rearSeg = joint.children.find(isBodySegment) ?? joint;
  } else {
    frontSeg = root.children.find(isBodySegment) ?? root;
  }
  let paintMesh = null, tailMesh = null;
  const findMeshes = (o) => {
    if (o.isMesh) {
      if (!paintMesh && o.name === 'paint') paintMesh = o;
      if (!tailMesh && o.name === 'tail') tailMesh = o;
    }
    for (const c of o.children) findMeshes(c);
  };
  findMeshes(root);

  let kind = root.userData?.vehicleKind ?? root.userData?.transitKind ?? null;
  if (kind !== 'bus' && kind !== 'trolleybus') {
    const inspected = root.userData?.inspectMoving?.()?.read?.()?.properties?.kind;
    if (inspected === 'bus' || inspected === 'trolleybus') kind = inspected;
  }
  if (kind !== 'bus' && kind !== 'trolleybus') {
    const lower = String(root.name ?? '').toLowerCase();
    kind = lower.includes('trolley') || maxLocalY(root) > 4.2 ? 'trolleybus' : 'bus';
  }

  return {
    id: root.name.startsWith('Scheduled ') ? root.name.slice(10) || root.uuid : root.uuid,
    kind,
    frontSeg,
    rearSeg,
    frontLen: frontSeg ? segmentLength(frontSeg) : 0,
    rearLen: rearSeg ? segmentLength(rearSeg) : 0,
    paintMesh,
    tailMesh,
  };
}

function writePartFromMatrix(part, e, length) {
  part.position[0] = e[12];
  part.position[1] = e[13];
  part.position[2] = e[14];
  const dx = e[0], dy = e[1], dz = e[2];
  const l = Math.hypot(dx, dy, dz);
  if (l > 1e-6) {
    part.dir[0] = dx / l;
    part.dir[1] = dy / l;
    part.dir[2] = dz / l;
  } else {
    part.dir[0] = 1;
    part.dir[1] = 0;
    part.dir[2] = 0;
  }
  part.length = length > 0 ? length : undefined;
}

// Double-buffered vehicle slot pool so passes/transit.js PoseTracker can keep last frame's references
// untouched while this frame writes new poses with zero per-frame object allocations.
function createVehiclePool() {
  const makeBank = () => ({single: [], singleUsed: 0, artic: [], articUsed: 0, list: []});
  const banks = [makeBank(), makeBank()];
  let parity = 0;

  return {
    begin() {
      parity ^= 1;
      const bank = banks[parity];
      bank.singleUsed = 0;
      bank.articUsed = 0;
      bank.list.length = 0;
      return bank;
    },
    allocSingle(bank) {
      let v = bank.single[bank.singleUsed];
      if (!v) {
        v = {id: '', kind: 'car', parts: [{position: [0, 0, 0], dir: [1, 0, 0], length: undefined}],
          color: undefined, braking: false, spawn: undefined, poles: undefined};
        bank.single[bank.singleUsed] = v;
      }
      bank.singleUsed++;
      bank.list.push(v);
      return v;
    },
    allocArtic(bank) {
      let v = bank.artic[bank.articUsed];
      if (!v) {
        v = {id: '', kind: 'bus', parts: [
          {position: [0, 0, 0], dir: [1, 0, 0], length: undefined},
          {position: [0, 0, 0], dir: [1, 0, 0], length: undefined},
        ], color: undefined, braking: false, spawn: undefined, poles: undefined};
        bank.artic[bank.articUsed] = v;
      }
      bank.articUsed++;
      bank.list.push(v);
      return v;
    },
  };
}

function cameraPosOf(camera, cameraState) {
  if (cameraState?.position) return cameraState.position;
  const e = camera?.matrixWorld?.elements;
  if (e) return [e[12], e[13], e[14]];
  const p = camera?.position;
  return p ? [p.x ?? p[0] ?? 0, p.y ?? p[1] ?? 0, p.z ?? p[2] ?? 0] : [0, 0, 0];
}

function nextCap(needed, current) {
  let cap = Math.max(MIN_GPU_SLOTS, current || MIN_GPU_SLOTS);
  while (cap < needed) cap *= 2;
  return cap;
}

/**
 * options:
 *   pool       engine/pool.js geometry pool. Without one, records point at geometry-local ranges (tests, census).
 *   classify   (object, material) -> {slot, bin} | {skip}; default classify.js classifyPart.
 *   device     optional GPUDevice for allocating/uploading scene.drawBuffers.{records, instances, origins}.
 *   target     optional engine scene object on which drawBuffers and transit are published every frame.
 *   vram       optional VRAM tracker ({track, untrack}); defaults to engine/device.js.
 */
export function createSceneSync({pool = null, classify = classifyPart, device = null, target = null, vram = null} = {}) {
  const roots = new WeakMap();   // scene root -> {drawables, frame}
  const added = new Set();       // objects added through a patched add() since they were last walked
  const watched = new WeakSet();
  const records = table(RECORD_BYTES);
  const instances = table(INSTANCE_BYTES);
  let origins = new Float64Array(3 * 256);
  let originsF32 = new Float32Array(8 * 256);
  const world = new Matrix4(), local = new Matrix4(), shift = new Matrix4(), sphere = new Sphere();
  const bins = Array.from({length: BIN.COUNT}, () => []);
  const rangeOut = [0, 0];
  const originTmp = [0, 0, 0];

  // Transit extraction state: pooled vehicles (0 per-frame GC) and cached static wire polylines.
  const vehiclePool = createVehiclePool();
  const scheduledMeta = new WeakMap();
  const scheduledSeen = new Set();
  const roadTrafficSeen = new Set();
  const farTrafficSeen = [];
  const wireSeen = [];
  const wireObjectCache = new WeakMap(); // object -> {geometry, matrix: Float64Array(16), lines}
  let lastWireObjects = [];
  let wireVersion = 0;
  let wireCache = {version: 0, lines: []};
  const transitOut = {vehicles: [], wires: wireCache};

  // GPU drawBuffers state (records, instances, origins).
  const trackVram = (label, bytes) => (vram ? vram.track(label, bytes) : track(label, bytes));
  const untrackVram = (label, bytes) => (vram ? vram.untrack(label, bytes) : untrack(label, bytes));
  let gpuDevice = null;
  let gpuRecords = null, capRecords = 0;
  let gpuInstances = null, capInstances = 0;
  let gpuOrigins = null, capOrigins = 0;
  let gpuGeneration = 0;
  let prevOrigins = new WeakMap(); // object -> [x, y, z] float64 world origin last frame
  let prevCamPos = null;

  function freeGpuBuffers() {
    if (gpuRecords) { gpuRecords.destroy?.(); untrackVram('drawlists/records', capRecords * RECORD_BYTES); gpuRecords = null; capRecords = 0; }
    if (gpuInstances) { gpuInstances.destroy?.(); untrackVram('drawlists/instances', capInstances * INSTANCE_BYTES); gpuInstances = null; capInstances = 0; }
    if (gpuOrigins) { gpuOrigins.destroy?.(); untrackVram('drawlists/origins', capOrigins * ORIGIN_BYTES); gpuOrigins = null; capOrigins = 0; }
    gpuDevice = null;
  }

  function ensureGpuBuffers(dev, recCount, instCount) {
    let changed = false;
    if (gpuDevice && gpuDevice !== dev) { freeGpuBuffers(); changed = true; }
    gpuDevice = dev;
    const needRec = Math.max(1, recCount);
    const needInst = Math.max(1, instCount);
    if (!gpuRecords || capRecords < needRec) {
      if (gpuRecords) { gpuRecords.destroy?.(); untrackVram('drawlists/records', capRecords * RECORD_BYTES); }
      capRecords = nextCap(needRec, capRecords);
      const bytes = capRecords * RECORD_BYTES;
      gpuRecords = dev.createBuffer({label: 'vt:scene:records', size: bytes, usage: BUFFER_STORAGE | BUFFER_COPY_DST});
      trackVram('drawlists/records', bytes);
      changed = true;
    }
    if (!gpuInstances || capInstances < needInst) {
      if (gpuInstances) { gpuInstances.destroy?.(); untrackVram('drawlists/instances', capInstances * INSTANCE_BYTES); }
      capInstances = nextCap(needInst, capInstances);
      const bytes = capInstances * INSTANCE_BYTES;
      gpuInstances = dev.createBuffer({label: 'vt:scene:instances', size: bytes, usage: BUFFER_STORAGE | BUFFER_COPY_DST});
      trackVram('drawlists/instances', bytes);
      changed = true;
    }
    if (!gpuOrigins || capOrigins < needRec) {
      if (gpuOrigins) { gpuOrigins.destroy?.(); untrackVram('drawlists/origins', capOrigins * ORIGIN_BYTES); }
      capOrigins = nextCap(needRec, capOrigins);
      const bytes = capOrigins * ORIGIN_BYTES;
      gpuOrigins = dev.createBuffer({label: 'vt:scene:origins', size: bytes, usage: BUFFER_STORAGE | BUFFER_COPY_DST});
      trackVram('drawlists/origins', bytes);
      changed = true;
    }
    if (changed) gpuGeneration++;
  }

  function syncBuffers(dev, out, cam = null, targetScene = null) {
    ensureGpuBuffers(dev, out.recordCount, out.instanceCount);
    const camPos = cameraPosOf(cam, cam?.position ? cam : null);
    const prevCam = cam?.prevPosition ?? prevCamPos ?? camPos;
    const nRec = out.recordCount;
    const nInst = out.instanceCount;
    if (nRec > 0) {
      if (originsF32.length < nRec * 8) {
        let size = originsF32.length;
        while (size < nRec * 8) size *= 2;
        originsF32 = new Float32Array(size);
      }
      for (let i = 0; i < nRec; i++) {
        const ox = out.origins[i * 3], oy = out.origins[i * 3 + 1], oz = out.origins[i * 3 + 2];
        const obj = out.draws[i]?.object;
        let po = obj ? prevOrigins.get(obj) : null;
        const px = po ? po[0] : ox, py = po ? po[1] : oy, pz = po ? po[2] : oz;
        const o = i * 8;
        originsF32[o] = ox - camPos[0];
        originsF32[o + 1] = oy - camPos[1];
        originsF32[o + 2] = oz - camPos[2];
        originsF32[o + 3] = 0;
        originsF32[o + 4] = px - prevCam[0];
        originsF32[o + 5] = py - prevCam[1];
        originsF32[o + 6] = pz - prevCam[2];
        originsF32[o + 7] = 0;
        if (obj) {
          if (!po) { po = new Float64Array(3); prevOrigins.set(obj, po); }
          po[0] = ox; po[1] = oy; po[2] = oz;
        }
      }
      dev.queue.writeBuffer(gpuRecords, 0, out.records, 0, nRec * RECORD_BYTES);
      dev.queue.writeBuffer(gpuOrigins, 0, originsF32.buffer, 0, nRec * ORIGIN_BYTES);
    }
    if (nInst > 0) {
      dev.queue.writeBuffer(gpuInstances, 0, out.instances, 0, nInst * INSTANCE_BYTES);
    }
    prevCamPos = [camPos[0], camPos[1], camPos[2]];
    const drawBuffers = {
      records: gpuRecords,
      instances: gpuInstances,
      origins: gpuOrigins,
      recordCount: nRec,
      instanceCount: nInst,
      binStart: out.binStart,
      generation: gpuGeneration,
    };
    if (targetScene) {
      targetScene.drawBuffers = drawBuffers;
      if (out.transit) targetScene.transit = out.transit;
    }
    return drawBuffers;
  }

  function watch(object) {
    if (watched.has(object)) return;
    watched.add(object);
    const add = object.add;
    object.add = function (...children) {
      const result = add.apply(this, children);
      for (const child of children) if (child?.parent === this) added.add(child);
      return result;
    };
  }

  function discover(object, state) {
    watch(object);
    if (isDrawable(object)) state.drawables.add(object);
    for (const child of object.children) discover(child, state);
  }

  function rootOf(object) {
    let o = object;
    while (o.parent) o = o.parent;
    return o;
  }

  // Dirty subtrees of `scene`; adds that landed under another root wait for that root's frame.
  // Periodic full walks are amortized across frames (<= WALK_BUDGET_NODES per frame) so large city trees never stall.
  function stepAmortizedWalk(scene, state) {
    const stack = state.walkStack;
    const next = state.walkNext;
    let steps = 0;
    while (stack.length && steps < WALK_BUDGET_NODES) {
      const node = stack.pop();
      steps++;
      watch(node);
      if (isDrawable(node)) next.add(node);
      const children = node.children;
      for (let i = children.length - 1; i >= 0; i--) stack.push(children[i]);
    }
    if (!stack.length) {
      state.drawables = next;
      state.walkStack = null;
      state.walkNext = null;
      for (const object of added) if (rootOf(object) === scene) added.delete(object);
    }
  }

  function refresh(scene, state) {
    if (state.frame === 0) {
      state.drawables.clear();
      discover(scene, state);
      for (const object of added) if (rootOf(object) === scene) added.delete(object);
      return;
    }
    if (state.frame % FULL_WALK_FRAMES === 0 && !state.walkStack) {
      state.walkStack = [scene];
      state.walkNext = new Set();
    }
    if (state.walkStack) {
      stepAmortizedWalk(scene, state);
    }
    for (const object of added) {
      const root = rootOf(object);
      if (root === scene) {
        discover(object, state);
        if (state.walkNext) {
          const stack = [object];
          while (stack.length) {
            const o = stack.pop();
            if (isDrawable(o)) state.walkNext.add(o);
            for (const c of o.children) stack.push(c);
          }
        }
        added.delete(object);
      } else if (!object.parent) {
        added.delete(object); // detached again before any frame saw it
      }
    }
  }

  // three's projectObject without the frustum test: visible through ancestors, then the layer test.
  function drawn(object, scene, camera) {
    if (!object.layers.test(camera.layers)) return false;
    for (let o = object; o; o = o.parent) {
      if (o.visible === false) return false;
      if (o === scene) return true;
    }
    return false; // removed from this root
  }

  function project(scene, camera, state, renderer) {
    const draws = [];
    for (const object of state.drawables) {
      if (!drawn(object, scene, camera)) {
        if (rootOf(object) !== scene) state.drawables.delete(object);
        continue;
      }
      draws.push(object);
      eachMaterial(object, (material, group) => {
        if (material.visible !== false) object.onBeforeRender(renderer, scene, camera, object.geometry, material, group);
      });
    }
    return draws;
  }

  // Index range three would draw for (object, group), in the geometry's own index space (reuses rangeOut).
  function range(object, group) {
    const geometry = object.geometry;
    const total = geometry.index ? geometry.index.count : geometry.attributes.position?.count ?? 0;
    let start = Math.max(0, geometry.drawRange?.start ?? 0);
    let end = Math.min(total, start + (geometry.drawRange?.count ?? Infinity));
    if (group) { start = Math.max(start, group.start); end = Math.min(end, group.start + group.count); }
    rangeOut[0] = start;
    rangeOut[1] = Math.max(0, end - start);
    return rangeOut;
  }

  function writeInstance(at, matrix, origin, originIndex, slot, color) {
    const v = instances.view, b = at * INSTANCE_BYTES + INSTANCE.transform, e = matrix.elements;
    // mat3x4 as three rows of the affine matrix (row r = e[r], e[r+4], e[r+8], e[r+12] - origin[r]).
    v.setFloat32(b, e[0], true); v.setFloat32(b + 4, e[4], true); v.setFloat32(b + 8, e[8], true); v.setFloat32(b + 12, e[12] - origin[0], true);
    v.setFloat32(b + 16, e[1], true); v.setFloat32(b + 20, e[5], true); v.setFloat32(b + 24, e[9], true); v.setFloat32(b + 28, e[13] - origin[1], true);
    v.setFloat32(b + 32, e[2], true); v.setFloat32(b + 36, e[6], true); v.setFloat32(b + 40, e[10], true); v.setFloat32(b + 44, e[14] - origin[2], true);
    const base = at * INSTANCE_BYTES;
    v.setUint32(base + INSTANCE.originIndex, originIndex, true);
    v.setUint32(base + INSTANCE.featureKey, 0, true);
    v.setUint32(base + INSTANCE.slotFlags, slot, true);
    v.setUint32(base + INSTANCE.color, color, true);
  }

  // Fast path for non-instanced meshes: avoids Matrix4 copy/multiply since origin === [e[12], e[13], e[14]].
  function writeSingleInstance(at, e, ox, oy, oz, originIndex, slot, color) {
    const v = instances.view, b = at * INSTANCE_BYTES + INSTANCE.transform;
    v.setFloat32(b, e[0], true); v.setFloat32(b + 4, e[4], true); v.setFloat32(b + 8, e[8], true);
    v.setFloat32(b + 12, e[0] * ox + e[4] * oy + e[8] * oz, true);
    v.setFloat32(b + 16, e[1], true); v.setFloat32(b + 20, e[5], true); v.setFloat32(b + 24, e[9], true);
    v.setFloat32(b + 28, e[1] * ox + e[5] * oy + e[9] * oz, true);
    v.setFloat32(b + 32, e[2], true); v.setFloat32(b + 36, e[6], true); v.setFloat32(b + 40, e[10], true);
    v.setFloat32(b + 44, e[2] * ox + e[6] * oy + e[10] * oz, true);
    const base = at * INSTANCE_BYTES;
    v.setUint32(base + INSTANCE.originIndex, originIndex, true);
    v.setUint32(base + INSTANCE.featureKey, 0, true);
    v.setUint32(base + INSTANCE.slotFlags, slot, true);
    v.setUint32(base + INSTANCE.color, color, true);
  }

  function matrixMatches(cached, elements) {
    for (let i = 0; i < 16; i++) if (cached[i] !== elements[i]) return false;
    return true;
  }

  // Retain discovered wire meshes across frustum rotations until they detach or dispose: transit.js already
  // frustum-culls wire chunks per frame, so dropping wires on camera pan/orbit would needlessly rebuild GPU buffers.
  const residentWires = new Set();
  const wireDisposed = new WeakSet();
  const wireDisposeAttached = new WeakSet();

  function trackWireDispose(obj) {
    const g = obj.geometry;
    if (!g || wireDisposeAttached.has(g)) return;
    wireDisposeAttached.add(g);
    g.addEventListener?.('dispose', () => wireDisposed.add(g));
  }

  function isAttachedToScene(obj, scene) {
    if (scene?.isScene) {
      for (let cur = obj; cur; cur = cur.parent) if (cur === scene) return true;
      return false;
    }
    let cur = obj;
    while (cur.parent) cur = cur.parent;
    return cur !== obj && Boolean(cur.isScene || cur.children?.length);
  }

  function updateWires(scene) {
    let changed = false;
    for (let i = 0; i < wireSeen.length; i++) {
      const obj = wireSeen[i];
      if (!residentWires.has(obj)) {
        residentWires.add(obj);
        trackWireDispose(obj);
        changed = true;
      }
    }
    for (const obj of residentWires) {
      if (!obj.geometry || wireDisposed.has(obj.geometry) || (!isAttachedToScene(obj, scene) && !wireSeen.includes(obj))) {
        residentWires.delete(obj);
        changed = true;
        continue;
      }
      if (!changed) {
        const entry = wireObjectCache.get(obj);
        if (!entry || entry.geometry !== obj.geometry || !matrixMatches(entry.matrix, obj.matrixWorld.elements)) {
          changed = true;
        }
      }
    }
    if (!changed) return wireCache;

    const lines = [];
    for (const obj of residentWires) {
      let entry = wireObjectCache.get(obj);
      const elems = obj.matrixWorld.elements;
      if (!entry || entry.geometry !== obj.geometry || !matrixMatches(entry.matrix, elems)) {
        const matrix = entry ? entry.matrix : new Float64Array(16);
        for (let k = 0; k < 16; k++) matrix[k] = elems[k];
        entry = {geometry: obj.geometry, matrix, lines: extractWireLines(obj)};
        wireObjectCache.set(obj, entry);
      }
      for (let j = 0; j < entry.lines.length; j++) lines.push(entry.lines[j]);
    }
    wireVersion++;
    wireCache = {version: wireVersion, lines};
    return wireCache;
  }

  function updateTransit(scene) {
    const bank = vehiclePool.begin();

    // 1. Scheduled buses and trolleybuses (near detailed models: 'Scheduled <id>' groups).
    for (const root of scheduledSeen) {
      let meta = scheduledMeta.get(root);
      if (!meta) scheduledMeta.set(root, meta = inspectScheduled(root));
      const color = meta.paintMesh?.material?.color ? meta.paintMesh.material.color.getHex() : undefined;
      const braking = Boolean(root.userData?.braking ?? ((meta.tailMesh?.material?.emissiveIntensity ?? 0) >= 2.0));
      const poles = Array.isArray(root.userData?.poles) ? root.userData.poles : undefined;
      if (meta.rearSeg) {
        const v = vehiclePool.allocArtic(bank);
        v.id = meta.id;
        v.kind = meta.kind;
        v.color = color;
        v.braking = braking;
        v.spawn = root.userData?.spawn;
        v.poles = poles;
        writePartFromMatrix(v.parts[0], meta.frontSeg.matrixWorld.elements, meta.frontLen);
        writePartFromMatrix(v.parts[1], meta.rearSeg.matrixWorld.elements, meta.rearLen);
      } else {
        const v = vehiclePool.allocSingle(bank);
        v.id = meta.id;
        v.kind = meta.kind;
        v.color = color;
        v.braking = braking;
        v.spawn = root.userData?.spawn;
        v.poles = poles;
        writePartFromMatrix(v.parts[0], meta.frontSeg.matrixWorld.elements, meta.frontLen);
      }
    }

    // 2. Near road traffic cars ('Road traffic <key>' groups of InstancedMeshes).
    for (const group of roadTrafficSeen) {
      let primary = null, tailMesh = null;
      for (let i = 0; i < group.children.length; i++) {
        const c = group.children[i];
        if (!c.isInstancedMesh || !c.count) continue;
        if (c.name === 'paint') primary = c;
        else if (!primary) primary = c;
        if (c.name === 'tail') tailMesh = c;
      }
      if (!primary) continue;
      const ic = primary.instanceColor?.array;
      const tailIc = tailMesh?.instanceColor?.array;
      const ids = group.userData?.ids;
      for (let i = 0; i < primary.count; i++) {
        primary.getMatrixAt(i, local);
        world.multiplyMatrices(primary.matrixWorld, local);
        const v = vehiclePool.allocSingle(bank);
        v.id = ids?.[i] ?? `${group.name}:${i}`;
        v.kind = 'car';
        v.color = ic ? _tmpColor.setRGB(ic[i * 3], ic[i * 3 + 1], ic[i * 3 + 2]).getHex() : undefined;
        // Tyaicoon road-traffic.js paints braking tails '#ff3a22' (linear r=1.0, g=0.0423, b=0.0160) vs
        // dusk tail '#ff3426' (g=0.0343, b=0.0194) and day tail '#7b261c' (r=0.198).
        v.braking = tailIc ? (tailIc[i * 3] > 0.9 && tailIc[i * 3 + 1] > 0.038 && tailIc[i * 3 + 2] < 0.018) : false;
        v.spawn = undefined;
        v.poles = undefined;
        writePartFromMatrix(v.parts[0], world.elements, 0);
      }
    }

    // 3. Far road traffic & far scheduled buses/trolleybuses ('Far road traffic <family>' InstancedMeshes).
    for (let m = 0; m < farTrafficSeen.length; m++) {
      const mesh = farTrafficSeen[m];
      const family = mesh.name.slice(17); // 'Far road traffic '.length === 17
      const ic = mesh.instanceColor?.array;
      const lightsAttr = mesh.geometry?.attributes?.trafficLights?.array;
      const ids = mesh.userData?.ids;
      for (let i = 0; i < mesh.count; i++) {
        mesh.getMatrixAt(i, local);
        world.multiplyMatrices(mesh.matrixWorld, local);
        const e = world.elements;
        const len = Math.hypot(e[0], e[1], e[2]);
        const kind = family === 'trolleybus' ? 'trolleybus'
          : (family === 'bus' || (family === 'speck' && len >= 8.5)) ? 'bus'
            : 'car';
        const v = vehiclePool.allocSingle(bank);
        v.id = ids?.[i] ?? `${mesh.name}:${i}`;
        v.kind = kind;
        v.color = ic ? _tmpColor.setRGB(ic[i * 3], ic[i * 3 + 1], ic[i * 3 + 2]).getHex() : undefined;
        v.braking = lightsAttr ? lightsAttr[i * 4 + 1] > 0.5 : false;
        v.spawn = undefined;
        v.poles = undefined;
        writePartFromMatrix(v.parts[0], e, len > 1 ? len : 0);
      }
    }

    transitOut.vehicles = bank.list;
    transitOut.wires = updateWires(scene);
    return transitOut;
  }

  function tagTransitSource(object) {
    if (object.isInstancedMesh && object.name.startsWith('Far road traffic ')) {
      if (object.count > 0) farTrafficSeen.push(object);
      return;
    }
    for (let o = object.parent; o; o = o.parent) {
      const name = o.name;
      if (!name) continue;
      if (name.startsWith('Scheduled ')) { scheduledSeen.add(o); return; }
      if (name.startsWith('Road traffic ')) { roadTrafficSeen.add(o); return; }
    }
  }

  function frame(scene, camera, {draws = null, renderer = null, device: frameDevice = null, target: frameTarget = null, cameraState = null} = {}) {
    if (!draws) {
      let state = roots.get(scene);
      if (!state) roots.set(scene, state = {drawables: new Set(), frame: 0, walkStack: null, walkNext: null});
      refresh(scene, state);
      state.frame++;
      if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
      draws = project(scene, camera, state, renderer);
    }

    scheduledSeen.clear();
    roadTrafficSeen.clear();
    farTrafficSeen.length = 0;
    wireSeen.length = 0;

    for (let b = 0; b < BIN.COUNT; b++) bins[b].length = 0;
    const skipped = {};
    for (let di = 0; di < draws.length; di++) {
      const object = draws[di];
      if (!object.geometry?.attributes?.position) continue;
      const entry = pool ? pool.request(object.geometry) : null;
      let transitTagged = false, wireTagged = false;
      eachMaterial(object, (material, group) => {
        if (material.visible === false) return;
        const c = classify(object, material);
        const rng = range(object, group);
        const start = rng[0], count = rng[1];
        if (c.skip) { skipped[c.skip] = (skipped[c.skip] ?? 0) + count; return; }
        if (!count || (object.isInstancedMesh && !object.count)) return;
        if (c.bin === BIN.TRANSIT && !transitTagged) { tagTransitSource(object); transitTagged = true; }
        if (c.slot === WIRE_SLOT && !wireTagged) { wireSeen.push(object); wireTagged = true; }
        if (entry && entry.state !== 'resident') { skipped.pending = (skipped.pending ?? 0) + count; return; }
        bins[c.bin].push({object, material, group, slot: c.slot, bin: c.bin, entry, start, count});
      });
    }

    let recordCount = 0, instanceCount = 0;
    const binStart = new Uint32Array(BIN.COUNT + 1);
    const out = [];
    for (let b = 0; b < BIN.COUNT; b++) {
      binStart[b] = recordCount;
      const list = bins[b];
      for (let li = 0; li < list.length; li++) {
        const d = list[li];
        const {object, entry} = d;
        const isInst = Boolean(object.isInstancedMesh);
        const n = isInst ? object.count : 1;
        const at = recordCount++;
        records.reserve(recordCount);
        instances.reserve(instanceCount + n);
        if (origins.length < recordCount * 3) { const next = new Float64Array(origins.length * 2); next.set(origins); origins = next; }

        const e = object.matrixWorld.elements;
        const origX = e[12], origY = e[13], origZ = e[14];
        origins[at * 3] = origX;
        origins[at * 3 + 1] = origY;
        origins[at * 3 + 2] = origZ;
        const o = entry?.origin;
        const ox = o ? o[0] : 0, oy = o ? o[1] : 0, oz = o ? o[2] : 0;
        const tint = d.material.color;
        const base = tint ? rgba8(tint.r, tint.g, tint.b) : 0xffffffff;
        if (!isInst) {
          writeSingleInstance(instanceCount, e, ox, oy, oz, at, d.slot, base);
        } else {
          const ic = object.instanceColor?.array;
          const im = object.instanceMatrix?.array;
          const isPureTrans = im && e[0] === 1 && e[5] === 1 && e[10] === 1
            && e[1] === 0 && e[2] === 0 && e[4] === 0 && e[6] === 0 && e[8] === 0 && e[9] === 0;
          if (isPureTrans) {
            const f32 = instances.f32, u32 = instances.u32;
            const slotU32 = d.slot & 0xffff;
            const hasShift = ox !== 0 || oy !== 0 || oz !== 0;
            for (let i = 0; i < n; i++) {
              const m = i * 16;
              const o4 = (instanceCount + i) * 16;
              const m0 = im[m], m1 = im[m + 1], m2 = im[m + 2];
              const m4 = im[m + 4], m5 = im[m + 5], m6 = im[m + 6];
              const m8 = im[m + 8], m9 = im[m + 9], m10 = im[m + 10];
              f32[o4] = m0; f32[o4 + 1] = m4; f32[o4 + 2] = m8;
              f32[o4 + 3] = hasShift ? (im[m + 12] + m0 * ox + m4 * oy + m8 * oz) : im[m + 12];
              f32[o4 + 4] = m1; f32[o4 + 5] = m5; f32[o4 + 6] = m9;
              f32[o4 + 7] = hasShift ? (im[m + 13] + m1 * ox + m5 * oy + m9 * oz) : im[m + 13];
              f32[o4 + 8] = m2; f32[o4 + 9] = m6; f32[o4 + 10] = m10;
              f32[o4 + 11] = hasShift ? (im[m + 14] + m2 * ox + m6 * oy + m10 * oz) : im[m + 14];
              u32[o4 + 12] = at;
              u32[o4 + 13] = slotU32;
              u32[o4 + 14] = ic ? rgba8(ic[i * 3], ic[i * 3 + 1], ic[i * 3 + 2]) : base;
              u32[o4 + 15] = 0;
            }
          } else {
            originTmp[0] = origX; originTmp[1] = origY; originTmp[2] = origZ;
            shift.makeTranslation(ox, oy, oz);
            for (let i = 0; i < n; i++) {
              world.copy(object.matrixWorld);
              object.getMatrixAt(i, local);
              world.multiply(local);
              world.multiply(shift);
              const color = ic ? rgba8(ic[i * 3], ic[i * 3 + 1], ic[i * 3 + 2]) : base;
              writeInstance(instanceCount + i, world, originTmp, at, d.slot, color);
            }
          }
        }

        if (isInst) {
          if (!object.boundingSphere) {
            const im = object.instanceMatrix?.array;
            if (im && n > 32) {
              let minX = Infinity, minY = Infinity, minZ = Infinity;
              let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
              for (let i = 0; i < n; i++) {
                const m = i * 16;
                const tx = im[m + 12], ty = im[m + 13], tz = im[m + 14];
                if (tx < minX) minX = tx; if (tx > maxX) maxX = tx;
                if (ty < minY) minY = ty; if (ty > maxY) maxY = ty;
                if (tz < minZ) minZ = tz; if (tz > maxZ) maxZ = tz;
              }
              const pad = entry?.sphere?.[3] ?? object.geometry.boundingSphere?.radius ?? 25;
              sphere.center.set((minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5);
              sphere.radius = Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5 + pad;
              object.boundingSphere = sphere.clone();
            } else {
              object.computeBoundingSphere();
              sphere.copy(object.boundingSphere);
            }
          } else {
            sphere.copy(object.boundingSphere);
          }
        } else if (object.geometry.boundingSphere) {
          sphere.copy(object.geometry.boundingSphere);
        } else if (entry?.sphere && entry.sphere[3] > 0) {
          const eo = entry.origin ?? [0, 0, 0];
          sphere.center.set(eo[0] + entry.sphere[0], eo[1] + entry.sphere[1], eo[2] + entry.sphere[2]);
          sphere.radius = entry.sphere[3];
        } else {
          object.geometry.computeBoundingSphere();
          sphere.copy(object.geometry.boundingSphere);
        }
        const sc = sphere.center;
        const sx = e[0] * sc.x + e[4] * sc.y + e[8] * sc.z;
        const sy = e[1] * sc.x + e[5] * sc.y + e[9] * sc.z;
        const sz = e[2] * sc.x + e[6] * sc.y + e[10] * sc.z;
        const m0 = e[0] * e[0] + e[1] * e[1] + e[2] * e[2];
        const m1 = e[4] * e[4] + e[5] * e[5] + e[6] * e[6];
        const m2 = e[8] * e[8] + e[9] * e[9] + e[10] * e[10];
        const maxScale = Math.sqrt(m0 >= m1 ? (m0 >= m2 ? m0 : m2) : (m1 >= m2 ? m1 : m2));

        const lodKind = d.bin === BIN.FOLIAGE ? foliageLodKind(object, d.material) : 0;
        const slotFlags = ((d.slot & 0xffff) | ((lodKind & 0x3) << LOD_KIND_SHIFT)) >>> 0;

        const v = records.view, r = at * RECORD_BYTES;
        v.setFloat32(r + RECORD.sphere, sx, true);
        v.setFloat32(r + RECORD.sphere + 4, sy, true);
        v.setFloat32(r + RECORD.sphere + 8, sz, true);
        v.setFloat32(r + RECORD.sphere + 12, sphere.radius * maxScale, true);
        v.setUint32(r + RECORD.originIndex, at, true);
        v.setUint32(r + RECORD.firstIndex, (entry?.firstIndex ?? 0) + d.start, true);
        v.setUint32(r + RECORD.indexCount, d.count, true);
        v.setInt32(r + RECORD.baseVertex, entry?.baseVertex ?? 0, true);
        v.setUint32(r + RECORD.firstInst, instanceCount, true);
        v.setUint32(r + RECORD.instCount, n, true);
        v.setUint32(r + RECORD.bin, d.bin, true);
        v.setUint32(r + RECORD.slotFlags, slotFlags, true);
        v.setUint32(r + RECORD.featureKey, 0, true);
        v.setFloat32(r + RECORD.lodError, 0, true);
        v.setUint32(r + RECORD.prevOrigin, at, true);
        v.setFloat32(r + RECORD.posScale, entry?.posScale ?? 1, true);
        instanceCount += n;
        out.push({object, material: d.material, group: d.group, slot: d.slot, slotFlags, lodKind, bin: d.bin, entry});
      }
    }
    binStart[BIN.COUNT] = recordCount;

    const transit = updateTransit(scene);
    const result = {
      records: records.buffer, recordCount, instances: instances.buffer, instanceCount,
      origins: origins.subarray(0, recordCount * 3), binStart, draws: out, skipped, transit,
    };

    const activeDevice = frameDevice ?? device;
    const activeTarget = frameTarget ?? target;
    if (activeDevice) {
      result.drawBuffers = syncBuffers(activeDevice, result, cameraState ?? camera, activeTarget);
    } else if (activeTarget) {
      activeTarget.transit = transit;
    }
    return result;
  }

  function dispose() {
    freeGpuBuffers();
    if (target) {
      if (target.drawBuffers) target.drawBuffers = null;
      if (target.transit === transitOut) target.transit = null;
    }
    lastWireObjects = [];
    wireCache = {version: wireVersion, lines: []};
    prevOrigins = new WeakMap();
    prevCamPos = null;
  }

  // Drawables known for `scene`, for tests and the profiler overlay.
  const known = scene => roots.get(scene)?.drawables.size ?? 0;
  return {frame, syncBuffers, known, dispose};
}
