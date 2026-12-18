// Light cull and cluster assignment (ARCH1 3.7, 4 row 5). Composed after common.wgsl by passes/clusters.js.
//
// One compute pass, three dispatches:
//   lightHistogram  per resident light: cull, then count survivors per importance bin (key >> 24).
//   lightCompact    per resident light: cull again and append the survivors of the strongest bins that fit
//                   VISIBLE_LIGHT_CAP to the visible list, camera-relative and scaled by the lamp power.
//   clusterAssign   per 32x32 px tile: gather the visible lights whose screen box covers the tile, sort them by key
//                   (strongest first), then give each of the 24 depth slices its first CLUSTER_MAX_LIGHTS lights
//                   whose sphere touches the cluster's view-space box (exact sphere vs AABB, so far slices keep
//                   only the lamps that reach them).
// The key is the light's importance (top 15 bits of its f32) above its 17-bit resident index. Keys are unique, so
// which lights a full cluster keeps never depends on thread order. Everything dropped is counted in `counters`.

struct CullParams {
  viewX  : vec4f,   // world-to-view rotation rows; the view looks down -Z
  viewY  : vec4f,
  viewZ  : vec4f,
  offset : vec4f,   // resident origin - camera (metres), w = lamp power 0-1
  proj   : vec4f,   // x scale (f / aspect), y scale (f), smallest kept radius (px), unused
  counts : vec4u,   // resident lights, visible cap, unused, unused
}

// counters[] slots. The pass copies the first 8 to a readback ring for the profiler.
const CNT_VISIBLE      : u32 = 0u;   // lights appended to the visible list
const CNT_VISIBLE_DROP : u32 = 1u;   // lights that passed the cull but did not fit VISIBLE_LIGHT_CAP
const CNT_CLUSTER_DROP : u32 = 2u;   // light-cluster pairs beyond CLUSTER_MAX_LIGHTS
const CNT_TILE_DROP    : u32 = 3u;   // light-tile pairs beyond TILE_CANDIDATES
const CNT_CULLED_IN    : u32 = 4u;   // lights that passed the cull
const CNT_HIST         : u32 = 8u;   // 256 importance bins
const HIST_BINS        : u32 = 256u;
const TILE_CANDIDATES  : u32 = 256u;

@group(1) @binding(0) var<uniform> params : CullParams;
@group(1) @binding(1) var<storage, read> resident : array<Light>;
@group(1) @binding(2) var<storage, read_write> visibleLights : array<Light>;
@group(1) @binding(3) var<storage, read_write> visibleRects : array<u32>;       // tile x0, x1, y0, y1 (u8 each)
@group(1) @binding(4) var<storage, read_write> visibleMeta : array<vec2<u32>>;  // slice lo | hi << 8, key
@group(1) @binding(5) var<storage, read_write> counters : array<atomic<u32>>;
@group(1) @binding(6) var<storage, read_write> cells : array<ClusterCell>;
@group(1) @binding(7) var<storage, read_write> cellIndices : array<u32>;      // u16 pairs

struct Culled {
  keep   : bool,
  pos    : vec3f,
  packed : u32,
  rect   : u32,
  slices : u32,
  key    : u32,
}

fn depthSlice(z: f32) -> u32 {
  let s = log(max(z, 1e-4)) * frame.clusterZ.x + frame.clusterZ.y;
  return u32(clamp(s, 0.0, f32(frame.clusters.z - 1u)));
}

// Squared distance from a view-space point (x, y, depth) to a view-space box lo..hi.
fn boxDistSq(p: vec3f, lo: vec3f, hi: vec3f) -> f32 {
  let d = max(max(lo - p, p - hi), vec3f(0.0));
  return dot(d, d);
}

fn cullLight(index: u32) -> Culled {
  var c : Culled;
  c.keep = false;
  let light = resident[index];
  let power = params.offset.w;
  let code = (light.packed >> 4u) & 0xfffu;
  let r = f32((light.packed >> 16u) & 0xffu) * 0.25;
  if (code == 0u || r <= 0.0 || power <= 0.0) { return c; }

  let p = light.pos + params.offset.xyz;
  let vx = dot(params.viewX.xyz, p);
  let vy = dot(params.viewY.xyz, p);
  let depth = -dot(params.viewZ.xyz, p);
  let near = frame.clusterZ.z;
  if (depth + r < near || depth - r > frame.clusterZ.w) { return c; }
  // Too small to matter: the pool's radius on screen is under params.proj.z pixels.
  if (depth > r && r * params.proj.y * frame.screen.y * 0.5 < params.proj.z * depth) { return c; }

  // Conservative NDC box of the sphere: x / z over the sphere's bounding box peaks at its corners.
  var lo = vec2f(-1.0);
  var hi = vec2f(1.0);
  if (depth - r > near) {
    let zs = vec4f(depth - r, depth + r, depth - r, depth + r);
    let xs = vec4f(vx - r, vx - r, vx + r, vx + r) / zs * params.proj.x;
    let ys = vec4f(vy - r, vy - r, vy + r, vy + r) / zs * params.proj.y;
    lo = vec2f(min(min(xs.x, xs.y), min(xs.z, xs.w)), min(min(ys.x, ys.y), min(ys.z, ys.w)));
    hi = vec2f(max(max(xs.x, xs.y), max(xs.z, xs.w)), max(max(ys.x, ys.y), max(ys.z, ys.w)));
  }
  if (any(hi < vec2f(-1.0)) || any(lo > vec2f(1.0))) { return c; }

  // Pixel rows run down from the top, so NDC y flips.
  let size = frame.screen.xy;
  let pxLo = vec2f(lo.x * 0.5 + 0.5, 0.5 - hi.y * 0.5) * size;
  let pxHi = vec2f(hi.x * 0.5 + 0.5, 0.5 - lo.y * 0.5) * size;
  let last = vec2f(min(frame.clusters.xy - 1u, vec2u(255u)));
  let t0 = vec2u(clamp(floor(pxLo / f32(CLUSTER_TILE_PX)), vec2f(0.0), last));
  let t1 = vec2u(clamp(floor(pxHi / f32(CLUSTER_TILE_PX)), vec2f(0.0), last));
  c.rect = t0.x | (t1.x << 8u) | (t0.y << 16u) | (t1.y << 24u);
  c.slices = depthSlice(max(depth - r, near)) | (depthSlice(depth + r) << 8u);

  // Importance: intensity times the pool's share of the view, about I * (r / distance)^2.
  let intensity = exp2((f32(code) - 2048.0) / 128.0) * power;
  let importance = clamp(intensity * r * r / max(dot(p, p), 1.0), 1e-30, 1e30);
  c.key = ((bitcast<u32>(importance) << 1u) & 0xfffe0000u) | (index & 0x1ffffu);

  // Lamp power dims the light through its log intensity code (128 steps per stop).
  let dimmed = clamp(i32(code) + i32(round(log2(power) * 128.0)), 1, 4095);
  c.packed = (light.packed & 0xffff000fu) | (u32(dimmed) << 4u);
  c.pos = p;
  c.keep = true;
  return c;
}

var<workgroup> binCounts : array<atomic<u32>, HIST_BINS>;

@compute @workgroup_size(64)
fn lightHistogram(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  for (var b = lid; b < HIST_BINS; b += 64u) { atomicStore(&binCounts[b], 0u); }
  workgroupBarrier();
  if (gid.x < params.counts.x) {
    let c = cullLight(gid.x);
    if (c.keep) { atomicAdd(&binCounts[c.key >> 24u], 1u); }
  }
  workgroupBarrier();
  for (var b = lid; b < HIST_BINS; b += 64u) {
    let n = atomicLoad(&binCounts[b]);
    if (n != 0u) {
      atomicAdd(&counters[CNT_HIST + b], n);
      atomicAdd(&counters[CNT_CULLED_IN], n);
    }
  }
}

var<workgroup> keepFromBin : u32;
var<workgroup> groupCount : atomic<u32>;
var<workgroup> groupBase : u32;

// Lowest bin kept so that the kept bins (it and every stronger one) fit `cap`. hist: CNT_HIST-based counts.
fn cutoffBin(cap: u32) -> u32 {
  var bin = HIST_BINS;
  var sum = 0u;
  loop {
    if (bin == 0u) { break; }
    let n = atomicLoad(&counters[CNT_HIST + bin - 1u]);
    if (sum + n > cap) { break; }
    sum += n;
    bin -= 1u;
  }
  return bin;
}

@compute @workgroup_size(64)
fn lightCompact(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_index) lid: u32) {
  let cap = min(params.counts.y, VISIBLE_LIGHT_CAP);
  if (lid == 0u) {
    keepFromBin = cutoffBin(cap);
    atomicStore(&groupCount, 0u);
  }
  let keepFrom = workgroupUniformLoad(&keepFromBin);
  var c : Culled;
  c.keep = false;
  if (gid.x < params.counts.x) { c = cullLight(gid.x); }
  var keep = c.keep && (c.key >> 24u) >= keepFrom;
  if (c.keep && !keep) { atomicAdd(&counters[CNT_VISIBLE_DROP], 1u); }
  var slot = 0u;
  if (keep) { slot = atomicAdd(&groupCount, 1u); }
  workgroupBarrier();
  if (lid == 0u) {
    let n = atomicLoad(&groupCount);
    groupBase = select(0u, atomicAdd(&counters[CNT_VISIBLE], n), n != 0u);
  }
  let base = workgroupUniformLoad(&groupBase);
  if (keep) {
    let at = base + slot;
    if (at < cap) {
      visibleLights[at] = Light(c.pos, c.packed);
      visibleRects[at] = c.rect;
      visibleMeta[at] = vec2u(c.slices, c.key);
    } else {
      atomicAdd(&counters[CNT_VISIBLE_DROP], 1u);   // guard only: the cutoff keeps the total within cap
    }
  }
}

var<workgroup> candKey : array<u32, TILE_CANDIDATES>;
var<workgroup> candInfo : array<u32, TILE_CANDIDATES>;   // visible index | slice lo << 14 | slice hi << 19
var<workgroup> candPosR : array<vec4f, TILE_CANDIDATES>; // view-space xyz, radius w (precomputed once for all 24 slices)
var<workgroup> candCount : atomic<u32>;
var<workgroup> candTotal : u32;
var<workgroup> tileBins : array<atomic<u32>, HIST_BINS>;
var<workgroup> tileKeepFrom : u32;

fn coversTile(rect: u32, tile: vec2u) -> bool {
  let x0 = rect & 0xffu;
  let x1 = (rect >> 8u) & 0xffu;
  let y0 = (rect >> 16u) & 0xffu;
  let y1 = rect >> 24u;
  return tile.x >= x0 && tile.x <= x1 && tile.y >= y0 && tile.y <= y1;
}

fn addCandidate(i: u32, keepFrom: u32) {
  let m = visibleMeta[i];
  if ((m.y >> 24u) < keepFrom) { return; }
  let n = atomicAdd(&candCount, 1u);
  if (n < TILE_CANDIDATES) {
    candKey[n] = m.y;
    candInfo[n] = i | ((m.x & 31u) << 14u) | (((m.x >> 8u) & 31u) << 19u);
  }
}

@compute @workgroup_size(64)
fn clusterAssign(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) lid: u32) {
  let tile = wg.xy;
  let visible = min(atomicLoad(&counters[CNT_VISIBLE]), min(params.counts.y, VISIBLE_LIGHT_CAP));
  for (var b = lid; b < HIST_BINS; b += 64u) { atomicStore(&tileBins[b], 0u); }
  if (lid == 0u) { atomicStore(&candCount, 0u); }
  workgroupBarrier();

  // 1. Gather the lights whose screen box covers this tile.
  for (var i = lid; i < visible; i += 64u) {
    if (coversTile(visibleRects[i], tile)) {
      atomicAdd(&tileBins[visibleMeta[i].y >> 24u], 1u);
      addCandidate(i, 0u);
    }
  }
  workgroupBarrier();
  if (lid == 0u) { candTotal = atomicLoad(&candCount); }
  let total = workgroupUniformLoad(&candTotal);

  // 2. Too many for the tile: keep only whole importance bins that fit, so the kept set is deterministic.
  if (total > TILE_CANDIDATES) {
    if (lid == 0u) {
      var bin = HIST_BINS;
      var sum = 0u;
      loop {
        if (bin == 0u) { break; }
        let n = atomicLoad(&tileBins[bin - 1u]);
        if (sum + n > TILE_CANDIDATES) { break; }
        sum += n;
        bin -= 1u;
      }
      tileKeepFrom = bin;
      atomicStore(&candCount, 0u);
      atomicAdd(&counters[CNT_TILE_DROP], total - sum);
    }
    let keepFrom = workgroupUniformLoad(&tileKeepFrom);
    for (var i = lid; i < visible; i += 64u) {
      if (coversTile(visibleRects[i], tile)) { addCandidate(i, keepFrom); }
    }
    workgroupBarrier();
    if (lid == 0u) { candTotal = atomicLoad(&candCount); }
  }
  let n = min(workgroupUniformLoad(&candTotal), TILE_CANDIDATES);

  // 3. Bitonic sort, strongest key first. Padding keys are 0 and sort last.
  if (n > 1u) {
    var size = 2u;
    while (size < n) { size <<= 1u; }
    for (var i = n + lid; i < size; i += 64u) { candKey[i] = 0u; }
    workgroupBarrier();
    for (var k = 2u; k <= size; k <<= 1u) {
      for (var j = k >> 1u; j > 0u; j >>= 1u) {
        for (var t = lid; t < size / 2u; t += 64u) {
          let a = (t / j) * 2u * j + t % j;
          let b = a + j;
          let ka = candKey[a];
          let kb = candKey[b];
          if ((ka < kb) == ((a & k) == 0u)) {
            candKey[a] = kb;
            candKey[b] = ka;
            let ia = candInfo[a];
            candInfo[a] = candInfo[b];
            candInfo[b] = ia;
          }
        }
        workgroupBarrier();
      }
    }
  }

  // 3b. Pre-transform sorted candidate positions into view space once across all 64 threads (saves 24x global reads).
  for (var c = lid; c < n; c += 64u) {
    let id = candInfo[c] & 0x3fffu;
    let lamp = visibleLights[id];
    let rr = f32((lamp.packed >> 16u) & 0xffu) * 0.25;
    let vp = vec3f(dot(params.viewX.xyz, lamp.pos), dot(params.viewY.xyz, lamp.pos), -dot(params.viewZ.xyz, lamp.pos));
    candPosR[c] = vec4f(vp, rr);
  }
  workgroupBarrier();

  // 4. One thread per depth slice takes its first CLUSTER_MAX_LIGHTS lights in key order.
  let grid = frame.clusters;
  if (lid < grid.z) {
    // This cluster's view-space box: the tile's pixel rect on the slice's near and far depth planes.
    let sliceScale = frame.clusterZ.x;
    let zn = select(0.0, exp((f32(lid) - frame.clusterZ.y) / sliceScale), lid > 0u);
    let zf = select(exp((f32(lid + 1u) - frame.clusterZ.y) / sliceScale), 1e9, lid + 1u >= grid.z);
    let size = frame.screen.xy;
    let px0 = vec2f(tile) * f32(CLUSTER_TILE_PX);
    let px1 = min(px0 + f32(CLUSTER_TILE_PX), size);
    let nx = vec2f(px0.x, px1.x) / size.x * 2.0 - 1.0;
    let ny = 1.0 - vec2f(px1.y, px0.y) / size.y * 2.0;
    let xs = vec4f(nx.x * zn, nx.x * zf, nx.y * zn, nx.y * zf) / params.proj.x;
    let ys = vec4f(ny.x * zn, ny.x * zf, ny.y * zn, ny.y * zf) / params.proj.y;
    let boxLo = vec3f(min(min(xs.x, xs.y), min(xs.z, xs.w)), min(min(ys.x, ys.y), min(ys.z, ys.w)), zn);
    let boxHi = vec3f(max(max(xs.x, xs.y), max(xs.z, xs.w)), max(max(ys.x, ys.y), max(ys.z, ys.w)), zf);
    let cid = (lid * grid.y + tile.y) * grid.x + tile.x;
    let base = cid * CLUSTER_MAX_LIGHTS;
    var m = 0u;
    var word = 0u;
    for (var c = 0u; c < n; c++) {
      let info = candInfo[c];
      if (lid < ((info >> 14u) & 31u) || lid > ((info >> 19u) & 31u)) { continue; }
      let pr = candPosR[c];
      let vp = pr.xyz;
      let rr = pr.w;
      if (boxDistSq(vp, boxLo, boxHi) > rr * rr) { continue; }
      let id = info & 0x3fffu;
      if (m < CLUSTER_MAX_LIGHTS) {
        if ((m & 1u) == 0u) {
          word = id;
        } else {
          cellIndices[(base + m) >> 1u] = word | (id << 16u);
        }
      }
      m++;
    }
    let kept = min(m, CLUSTER_MAX_LIGHTS);
    if ((kept & 1u) == 1u) { cellIndices[(base + kept) >> 1u] = word; }
    cells[cid] = ClusterCell(base, kept);
    if (m > CLUSTER_MAX_LIGHTS) { atomicAdd(&counters[CNT_CLUSTER_DROP], m - CLUSTER_MAX_LIGHTS); }
  }
}
