// Scene sync (ARCH1 2.3 and 5.1, bead P2-08): mirrors each rendered three scene root into the engine's
// DrawRecord and Instance tables.
//
//   const sync = createSceneSync({pool});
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
//   draws       [{object, material, group, slot, bin, entry}] in record order
//   skipped     indices not drawn, by reason: classify.js skip reasons, or pending (not yet resident)
//
// Geometry uploads in its local space (pool.request(geometry)). An instance transform is
// matrixWorld x instanceMatrix x T(geometry origin), with its translation relative to the record origin
// (the object's world position), so f32 keeps millimetres 20 km from the city centre.
import {Matrix4, Sphere} from 'three';
import {BIN, STRUCTS} from './contract.js';
import {classifyPart, eachMaterial} from './classify.js';

export const FULL_WALK_FRAMES = 60;

const RECORD = offsets(STRUCTS.DrawRecord);
const INSTANCE = offsets(STRUCTS.Instance);
const RECORD_BYTES = STRUCTS.DrawRecord.size;
const INSTANCE_BYTES = STRUCTS.Instance.size;

function offsets(struct) {
  return Object.fromEntries(struct.fields.map(([name, offset]) => [name, offset]));
}

const isDrawable = object => Boolean(object.isMesh || object.isLine || object.isPoints || object.isSprite);

// Growable byte table.
function table(stride) {
  let buffer = new ArrayBuffer(stride * 256);
  let view = new DataView(buffer);
  return {
    get buffer() { return buffer; },
    get view() { return view; },
    reserve(count) {
      if (count * stride <= buffer.byteLength) return;
      let size = buffer.byteLength;
      while (size < count * stride) size *= 2;
      const next = new ArrayBuffer(size);
      new Uint8Array(next).set(new Uint8Array(buffer));
      buffer = next;
      view = new DataView(buffer);
    },
  };
}

// rgba8 of a three Color (linear) or an instanceColor attribute entry.
function rgba8(r, g, b) {
  const c = v => Math.max(0, Math.min(255, Math.round(v * 255)));
  return (c(r) | c(g) << 8 | c(b) << 16 | 255 << 24) >>> 0;
}

/**
 * options:
 *   pool       engine/pool.js geometry pool. Without one, records point at geometry-local ranges (tests, census).
 *   classify   (object, material) -> {slot, bin} | {skip}; default classify.js classifyPart.
 */
export function createSceneSync({pool = null, classify = classifyPart} = {}) {
  const roots = new WeakMap();   // scene root -> {drawables, frame}
  const added = new Set();       // objects added through a patched add() since they were last walked
  const watched = new WeakSet();
  const records = table(RECORD_BYTES);
  const instances = table(INSTANCE_BYTES);
  let origins = new Float64Array(3 * 256);
  const world = new Matrix4(), local = new Matrix4(), shift = new Matrix4(), sphere = new Sphere();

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
  function refresh(scene, state) {
    if (state.frame % FULL_WALK_FRAMES === 0) {
      state.drawables.clear();
      discover(scene, state);
      for (const object of added) if (rootOf(object) === scene) added.delete(object);
      return;
    }
    for (const object of added) {
      const root = rootOf(object);
      if (root === scene) { discover(object, state); added.delete(object); }
      else if (!object.parent) added.delete(object); // detached again before any frame saw it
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

  // Index range three would draw for (object, group), in the geometry's own index space.
  function range(object, group) {
    const geometry = object.geometry;
    const total = geometry.index ? geometry.index.count : geometry.attributes.position?.count ?? 0;
    let start = Math.max(0, geometry.drawRange?.start ?? 0);
    let end = Math.min(total, start + (geometry.drawRange?.count ?? Infinity));
    if (group) { start = Math.max(start, group.start); end = Math.min(end, group.start + group.count); }
    return [start, Math.max(0, end - start)];
  }

  function writeInstance(at, matrix, origin, originIndex, slot, color) {
    const v = instances.view, b = at * INSTANCE_BYTES + INSTANCE.transform, e = matrix.elements;
    // mat3x4 as three rows of the affine matrix (row r = e[r], e[r+4], e[r+8], e[r+12] - origin[r]).
    for (let r = 0; r < 3; r++) {
      v.setFloat32(b + r * 16, e[r], true);
      v.setFloat32(b + r * 16 + 4, e[r + 4], true);
      v.setFloat32(b + r * 16 + 8, e[r + 8], true);
      v.setFloat32(b + r * 16 + 12, e[r + 12] - origin[r], true);
    }
    v.setUint32(at * INSTANCE_BYTES + INSTANCE.originIndex, originIndex, true);
    v.setUint32(at * INSTANCE_BYTES + INSTANCE.featureKey, 0, true);
    v.setUint32(at * INSTANCE_BYTES + INSTANCE.slotFlags, slot, true);
    v.setUint32(at * INSTANCE_BYTES + INSTANCE.color, color, true);
  }

  function frame(scene, camera, {draws = null, renderer = null} = {}) {
    let state = roots.get(scene);
    if (!state) roots.set(scene, state = {drawables: new Set(), frame: 0});
    refresh(scene, state);
    state.frame++;
    if (!draws) {
      if (scene.matrixWorldAutoUpdate === true) scene.updateMatrixWorld();
      draws = project(scene, camera, state, renderer);
    }

    const bins = Array.from({length: BIN.COUNT}, () => []);
    const skipped = {};
    for (const object of draws) {
      if (!object.geometry?.attributes?.position) continue;
      const entry = pool ? pool.request(object.geometry) : null;
      eachMaterial(object, (material, group) => {
        if (material.visible === false) return;
        const c = classify(object, material);
        const [start, count] = range(object, group);
        if (c.skip) { skipped[c.skip] = (skipped[c.skip] ?? 0) + count; return; }
        if (!count || (object.isInstancedMesh && !object.count)) return;
        if (entry && entry.state !== 'resident') { skipped.pending = (skipped.pending ?? 0) + count; return; }
        bins[c.bin].push({object, material, group, slot: c.slot, bin: c.bin, entry, start, count});
      });
    }

    let recordCount = 0, instanceCount = 0;
    const binStart = new Uint32Array(BIN.COUNT + 1);
    const out = [];
    for (let b = 0; b < BIN.COUNT; b++) {
      binStart[b] = recordCount;
      for (const d of bins[b]) {
        const {object, entry} = d;
        const n = object.isInstancedMesh ? object.count : 1;
        const at = recordCount++;
        records.reserve(recordCount);
        instances.reserve(instanceCount + n);
        if (origins.length < recordCount * 3) { const next = new Float64Array(origins.length * 2); next.set(origins); origins = next; }

        const e = object.matrixWorld.elements;
        const origin = [e[12], e[13], e[14]];
        origins.set(origin, at * 3);
        const o = entry?.origin ?? [0, 0, 0];
        shift.makeTranslation(o[0], o[1], o[2]);
        const tint = d.material.color;
        const base = tint ? rgba8(tint.r, tint.g, tint.b) : 0xffffffff;
        for (let i = 0; i < n; i++) {
          world.copy(object.matrixWorld);
          let color = base;
          if (object.isInstancedMesh) {
            object.getMatrixAt(i, local);
            world.multiply(local);
            const ic = object.instanceColor?.array;
            if (ic) color = rgba8(ic[i * 3], ic[i * 3 + 1], ic[i * 3 + 2]);
          }
          world.multiply(shift);
          writeInstance(instanceCount + i, world, origin, at, d.slot, color);
        }

        if (object.isInstancedMesh) {
          if (!object.boundingSphere) object.computeBoundingSphere();
          sphere.copy(object.boundingSphere);
        } else {
          if (!object.geometry.boundingSphere) object.geometry.computeBoundingSphere();
          sphere.copy(object.geometry.boundingSphere);
        }
        sphere.applyMatrix4(object.matrixWorld);

        const v = records.view, r = at * RECORD_BYTES;
        v.setFloat32(r + RECORD.sphere, sphere.center.x - origin[0], true);
        v.setFloat32(r + RECORD.sphere + 4, sphere.center.y - origin[1], true);
        v.setFloat32(r + RECORD.sphere + 8, sphere.center.z - origin[2], true);
        v.setFloat32(r + RECORD.sphere + 12, sphere.radius, true);
        v.setUint32(r + RECORD.originIndex, at, true);
        v.setUint32(r + RECORD.firstIndex, (entry?.firstIndex ?? 0) + d.start, true);
        v.setUint32(r + RECORD.indexCount, d.count, true);
        v.setInt32(r + RECORD.baseVertex, entry?.baseVertex ?? 0, true);
        v.setUint32(r + RECORD.firstInst, instanceCount, true);
        v.setUint32(r + RECORD.instCount, n, true);
        v.setUint32(r + RECORD.bin, d.bin, true);
        v.setUint32(r + RECORD.slotFlags, d.slot, true); // object-level slot override, no flags
        v.setUint32(r + RECORD.featureKey, 0, true);
        v.setFloat32(r + RECORD.lodError, 0, true);
        v.setUint32(r + RECORD.prevOrigin, at, true);
        v.setFloat32(r + RECORD.posScale, entry?.posScale ?? 1, true);
        instanceCount += n;
        out.push({object, material: d.material, group: d.group, slot: d.slot, bin: d.bin, entry});
      }
    }
    binStart[BIN.COUNT] = recordCount;
    return {
      records: records.buffer, recordCount, instances: instances.buffer, instanceCount,
      origins: origins.subarray(0, recordCount * 3), binStart, draws: out, skipped,
    };
  }

  // Drawables known for `scene`, for tests and the profiler overlay.
  const known = scene => roots.get(scene)?.drawables.size ?? 0;
  return {frame, known};
}
