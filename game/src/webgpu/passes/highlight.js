// Pass "highlight" (ARCH1 3.9, 4; bead P5-01A / vilnius-yxl.73): Selection outline & landmark/route highlight pass.
// Budget: 0.05 ms on RTX 4080 Laptop, 0.02 ms on RTX 5090 when active; 0.000 ms GPU work when idle.
//
// Discovers visible Tyaicoon selection highlights from ctx.scene.highlights (if explicitly provided),
// ctx.scene.draws + top-level scene children, or a cached scene traversal when scene.version is present:
//   - Landmark selection meshes (userData.landmarkHighlight or userData.unhighlightedMaterial)
//   - Building selection glow meshes (selection-glow.js buildGlow: vertexColors + transparent + !toneMapped)
//   - Route ribbons & street highlights (userData.route or streetLineMaterial quad ribbons, plus Line/LineSegments)
//   - Selection edge outlines (LineSegments / Line with toneMapped === false outside scene contexts)
//
// All positions are anchored in float64 to an origin near the active selection; only the 64 B uniform buffer
// updates per frame while the selection is unchanged. Dynamic GPU buffers are tracked under 'drawlists/highlight'
// and untracked cleanly to 0 on dispose().

import {DEPTH, FRAME_BYTES} from '../engine/contract.js';
import {vram as defaultVram} from '../engine/device.js';

const BUFFER = Object.freeze({VERTEX: 0x20, STORAGE: 0x80, UNIFORM: 0x40, COPY_DST: 0x8});
const STAGE = Object.freeze({VERTEX: 0x1, FRAGMENT: 0x2});

export const HIGHLIGHT_PARAMS_BYTES = 64;
export const MESH_VERTEX_FLOATS = 10;          // pos3 + normal3 + color4
export const MESH_VERTEX_BYTES = MESH_VERTEX_FLOATS * 4;     // 40 B
export const RIBBON_SEGMENT_FLOATS = 12;       // a3 + halfW + b3 + minPx + color4
export const RIBBON_SEGMENT_BYTES = RIBBON_SEGMENT_FLOATS * 4; // 48 B

// Default Vilnius lamp amber (#e9c88a in sRGB -> linear RGB).
export const DEFAULT_ACCENT_LINEAR = Object.freeze([0.815, 0.584, 0.254]);
// Lifted architectural teal for Tyaicoon's LANDMARK_HIGHLIGHT_EMISSIVE (0x1a2924).
export const LANDMARK_TEAL_LINEAR = Object.freeze([0.22, 0.68, 0.56]);

export const HIGHLIGHT_DEFAULTS = Object.freeze({
  fresnelPower: 2.6,
  rimStrength: 0.85,
  fillStrength: 0.30,
  occludedAlpha: 0.32,
  aaMarginPx: 1.0,
  capScale: 0.35,
  hdrBoost: 1.15,
  routeBoost: 1.30,
  minOccludedRim: 0.08,
  routeMinPx: 3.0,
  outlineMinPx: 1.85,
  routeDefaultHalfW: 0.6,
});

// Named scene subtrees that hold ordinary scene lines (never selection outlines).
const SCENE_CONTEXTS = ['Vegetation', 'Street space', 'Fountains', 'Outdoor advertising', 'Business signs',
  'City massing (M)', 'Base layer (L0)', 'Scheduled ', 'Road traffic', 'Far road traffic', 'Far traffic',
  'Provisional water', 'Lighting ', 'Tiles'];

function hasSceneContext(object) {
  for (let o = object?.parent; o; o = o.parent) {
    const name = o.name;
    if (!name) continue;
    for (const prefix of SCENE_CONTEXTS) if (name.startsWith(prefix)) return true;
  }
  return false;
}

function isAncestorVisible(object) {
  for (let o = object; o; o = o.parent) {
    if (o.visible === false) return false;
  }
  return true;
}

function hasPositions(object) {
  const pos = object?.geometry?.attributes?.position;
  return Boolean(pos && pos.count > 0);
}

/**
 * Classify a Three.js object as a highlight entry: 'landmark', 'glow', 'route', 'outline', or null.
 * When `explicit` is true (from scene.highlights), any visible mesh/line with positions is accepted.
 */
export function classifyHighlight(object, {explicit = false} = {}) {
  if (!object || object.visible === false) return null;
  if (!(object.isMesh || object.isLine || object.isLineSegments)) return null;
  if (!hasPositions(object)) return null;

  const user = object.userData ?? {};
  const mat = Array.isArray(object.material) ? object.material[0] : object.material;
  if (mat && mat.visible === false) return null;

  if (user.route) return 'route';
  if (user.landmarkHighlight || user.unhighlightedMaterial) return 'landmark';
  if (user.selectionOutline) return (object.isLine || object.isLineSegments) ? 'outline' : 'landmark';

  if (object.isLine || object.isLineSegments) {
    if (explicit) return 'outline';
    if (mat?.toneMapped === false && !hasSceneContext(object)) return 'outline';
    return null;
  }

  // Building selection glow (Tyaicoon hud/selection-glow.js buildGlow)
  if (mat?.toneMapped === false && mat?.transparent === true && mat?.depthWrite === false &&
      mat?.vertexColors === true && object.geometry?.attributes?.color) {
    return 'glow';
  }

  // Street highlight ribbon (Tyaicoon main.js streetLineMaterial)
  if (object.renderOrder === 2 && mat?.toneMapped === false && mat?.transparent === true &&
      mat?.polygonOffset === true && !object.name) {
    return 'route';
  }

  return explicit ? 'landmark' : null;
}

/**
 * Discover active highlight objects from engine scene state.
 * Fast paths:
 *   1. Explicit `scene.highlights` array (O(k), zero scene walk).
 *   2. `scene.draws` flat list + top-level `scene.three.children` (avoids deep scene walk).
 *   3. Full traversal of `scene.three` (cached when `scene.version` is provided and unchanged).
 */
export function collectHighlights(scene, cache = null) {
  if (!scene) return [];

  if (Array.isArray(scene.highlights)) {
    const out = [];
    for (const obj of scene.highlights) {
      const kind = classifyHighlight(obj, {explicit: true});
      if (kind && isAncestorVisible(obj)) out.push({object: obj, kind});
    }
    return out;
  }

  const hasVersion = scene.version !== undefined && scene.version !== null;
  if (cache && hasVersion && cache.three === scene.three && cache.version === scene.version &&
      (!scene.draws || scene.draws.length === 0)) {
    return cache.items;
  }

  let found = null;
  let seen = null;
  const consider = (obj) => {
    if (!obj || obj.visible === false) return;
    // Fast O(1) rejection for ordinary opaque scene meshes (99.9% of draws): avoids Set allocation & deep checks.
    const u = obj.userData;
    if (!(obj.isLine || obj.isLineSegments)) {
      if (!obj.isMesh) return;
      if (!u?.route && !u?.landmarkHighlight && !u?.unhighlightedMaterial && !u?.selectionOutline) {
        const m = Array.isArray(obj.material) ? obj.material[0] : obj.material;
        if (m?.toneMapped !== false || m?.transparent !== true) return;
      }
    }
    if (seen?.has(obj)) return;
    const kind = classifyHighlight(obj);
    if (kind && isAncestorVisible(obj)) {
      (seen ??= new Set()).add(obj);
      (found ??= []).push({object: obj, kind});
    }
  };

  // Facade draw list is already flat and frustum-culled; also check top-level scene children for
  // frustumCulled=false overlays (route ribbons, glow, outlines).
  if (Array.isArray(scene.draws) && scene.draws.length > 0) {
    const draws = scene.draws;
    for (let i = 0; i < draws.length; i++) consider(draws[i]?.object ?? draws[i]);
    const top = scene.three?.children;
    if (top) {
      for (let i = 0; i < top.length; i++) consider(top[i]);
    }
  } else if (scene.three) {
    const walk = (node) => {
      if (!node || node.visible === false) return;
      consider(node);
      const children = node.children;
      if (children) {
        for (let i = 0; i < children.length; i++) walk(children[i]);
      }
    };
    walk(scene.three);
  }

  const out = found ?? [];
  if (cache && hasVersion) {
    cache.three = scene.three;
    cache.version = scene.version;
    cache.items = out;
  }
  return out;
}

// Convert a hex integer or CSS #rrggbb string to linear RGB.
function srgbToLinear(c) {
  return c <= 0.04045 ? c / 12.92 : Math.pow((c + 0.055) / 1.055, 2.4);
}

function parseHexColor(hex) {
  if (typeof hex === 'string') {
    const m = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
    if (!m) return null;
    hex = parseInt(m[1], 16);
  }
  if (typeof hex !== 'number' || !Number.isFinite(hex)) return null;
  return [
    srgbToLinear(((hex >> 16) & 255) / 255),
    srgbToLinear(((hex >> 8) & 255) / 255),
    srgbToLinear((hex & 255) / 255),
  ];
}

/** Resolve linear [r, g, b, a] highlight color for an object and its kind. */
export function resolveColor(object, kind) {
  const user = object.userData ?? {};
  const mat = Array.isArray(object.material) ? object.material[0] : object.material;
  const opacity = typeof mat?.opacity === 'number' ? Math.max(0.05, Math.min(1, mat.opacity)) : (kind === 'route' ? 0.9 : 0.85);

  if (Array.isArray(user.highlightColor) && user.highlightColor.length >= 3) {
    return [user.highlightColor[0], user.highlightColor[1], user.highlightColor[2], user.highlightColor[3] ?? opacity];
  }
  if (user.highlightColor !== undefined) {
    const parsed = parseHexColor(user.highlightColor);
    if (parsed) return [...parsed, opacity];
  }

  // Landmark highlight meshes in Tyaicoon use MeshStandardMaterial with a dim emissive (0x1a2924).
  if (kind === 'landmark' && mat?.emissive) {
    const e = mat.emissive;
    const maxE = Math.max(e.r ?? 0, e.g ?? 0, e.b ?? 0);
    if (maxE > 1e-4) {
      if (maxE < 0.12) {
        // Lift dark emissive hue to a crisp luminous linear highlight while preserving its tint.
        const scale = 0.68 / maxE;
        return [e.r * scale, e.g * scale, e.b * scale, opacity];
      }
      return [e.r, e.g, e.b, opacity];
    }
    return [...LANDMARK_TEAL_LINEAR, opacity];
  }

  if (mat?.color && typeof mat.color.r === 'number') {
    const c = mat.color;
    const maxC = Math.max(c.r, c.g, c.b);
    if (maxC > 1e-4) return [c.r, c.g, c.b, opacity];
  }

  return [...(kind === 'landmark' ? LANDMARK_TEAL_LINEAR : DEFAULT_ACCENT_LINEAR), opacity];
}

const IDENTITY_4 = Object.freeze([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

function matrixOf(object) {
  object.updateWorldMatrix?.(true, false);
  const e = object.matrixWorld?.elements;
  return e && e.length === 16 ? e : IDENTITY_4;
}

// Transform point (x, y, z) by column-major 4x4 matrix `m` in float64.
function transformPoint(m, x, y, z, out) {
  out[0] = m[0] * x + m[4] * y + m[8] * z + m[12];
  out[1] = m[1] * x + m[5] * y + m[9] * z + m[13];
  out[2] = m[2] * x + m[6] * y + m[10] * z + m[14];
}

function transformNormal(m, x, y, z, out) {
  const nx = m[0] * x + m[4] * y + m[8] * z;
  const ny = m[1] * x + m[5] * y + m[9] * z;
  const nz = m[2] * x + m[6] * y + m[10] * z;
  const len = Math.hypot(nx, ny, nz);
  if (len > 1e-6) {
    out[0] = nx / len; out[1] = ny / len; out[2] = nz / len;
  } else {
    out[0] = 0; out[1] = 1; out[2] = 0;
  }
}

function getAttrXYZ(attr, i, out) {
  if (typeof attr.getX === 'function') {
    out[0] = attr.getX(i); out[1] = attr.getY(i); out[2] = attr.getZ(i);
  } else {
    const s = attr.itemSize ?? 3;
    out[0] = attr.array[i * s]; out[1] = attr.array[i * s + 1]; out[2] = attr.array[i * s + 2];
  }
}

function getAttrRGBA(attr, i, fallbackAlpha, out) {
  const s = attr.itemSize ?? 3;
  if (typeof attr.getX === 'function') {
    out[0] = attr.getX(i); out[1] = attr.getY(i); out[2] = attr.getZ(i);
    out[3] = s >= 4 && typeof attr.getW === 'function' ? attr.getW(i) : fallbackAlpha;
  } else {
    out[0] = attr.array[i * s]; out[1] = attr.array[i * s + 1]; out[2] = attr.array[i * s + 2];
    out[3] = s >= 4 ? attr.array[i * s + 3] : fallbackAlpha;
  }
}

function getIndex(indexAttr, i) {
  return typeof indexAttr.getX === 'function' ? indexAttr.getX(i) : indexAttr.array[i];
}

// Detect Tyaicoon's 6-vertex-per-segment flat route/street ribbon quad mesh:
// (v0, v1, v2, v3, v4, v5) where v0 == v3 and v2 == v4.
function isQuadStripRibbon(geometry) {
  if (geometry.index) return false;
  const pos = geometry.attributes?.position;
  if (!pos || pos.count < 6 || pos.count % 6 !== 0) return false;
  const p0 = [0, 0, 0], p2 = [0, 0, 0], p3 = [0, 0, 0], p4 = [0, 0, 0];
  getAttrXYZ(pos, 0, p0);
  getAttrXYZ(pos, 2, p2);
  getAttrXYZ(pos, 3, p3);
  getAttrXYZ(pos, 4, p4);
  const d03 = Math.hypot(p0[0] - p3[0], p0[1] - p3[1], p0[2] - p3[2]);
  const d24 = Math.hypot(p2[0] - p4[0], p2[1] - p4[1], p2[2] - p4[2]);
  return d03 < 1e-4 && d24 < 1e-4;
}

/**
 * Pack discovered highlight objects into anchor-relative mesh vertices (40 B/vert) and ribbon segments (48 B/seg).
 * Pure CPU function; returns {anchor: [ox, oy, oz], meshData: Float32Array, meshVertexCount, ribbonData: Float32Array,
 * ribbonSegmentCount}.
 */
export function packHighlights(items, settings = HIGHLIGHT_DEFAULTS) {
  if (!items || items.length === 0) {
    return {anchor: [0, 0, 0], meshData: new Float32Array(0), meshVertexCount: 0, ribbonData: new Float32Array(0), ribbonSegmentCount: 0};
  }

  // First pass: find float64 anchor (first valid vertex in world space) and count outputs.
  let anchor = null;
  let totalMeshVerts = 0;
  let totalRibbonSegs = 0;
  const plans = [];
  const tmp = [0, 0, 0];

  for (const {object, kind} of items) {
    const geom = object.geometry;
    const pos = geom?.attributes?.position;
    if (!pos || pos.count === 0) continue;
    const index = geom.index ?? null;
    const total = index ? index.count : pos.count;
    const start = Math.max(0, geom.drawRange?.start ?? 0);
    const end = Math.min(total, start + (geom.drawRange?.count ?? Infinity));
    const count = end - start;
    if (count <= 0) continue;

    const m = matrixOf(object);
    if (!anchor) {
      const firstIdx = index ? getIndex(index, start) : start;
      getAttrXYZ(pos, firstIdx, tmp);
      anchor = [0, 0, 0];
      transformPoint(m, tmp[0], tmp[1], tmp[2], anchor);
    }

    const color = resolveColor(object, kind);
    if (object.isLineSegments) {
      const segs = Math.floor(count / 2);
      if (segs > 0) {
        totalRibbonSegs += segs;
        plans.push({mode: 'lineSegments', object, kind, geom, pos, index, start, count: segs * 2, m, color});
      }
    } else if (object.isLine) {
      const segs = Math.max(0, count - 1) + (object.isLineLoop && count >= 2 ? 1 : 0);
      if (segs > 0) {
        totalRibbonSegs += segs;
        plans.push({mode: 'lineStrip', object, kind, geom, pos, index, start, count, loop: Boolean(object.isLineLoop), m, color});
      }
    } else if (kind === 'route' && start === 0 && count === pos.count && isQuadStripRibbon(geom)) {
      const segs = Math.floor(count / 6);
      if (segs > 0) {
        totalRibbonSegs += segs;
        plans.push({mode: 'quadRibbon', object, kind, geom, pos, start, count: segs * 6, m, color});
      }
    } else {
      const tris = Math.floor(count / 3);
      if (tris > 0) {
        totalMeshVerts += tris * 3;
        plans.push({mode: 'mesh', object, kind, geom, pos, index, start, count: tris * 3, m, color});
      }
    }
  }

  if (!anchor || (totalMeshVerts === 0 && totalRibbonSegs === 0)) {
    return {anchor: [0, 0, 0], meshData: new Float32Array(0), meshVertexCount: 0, ribbonData: new Float32Array(0), ribbonSegmentCount: 0};
  }

  const [ax, ay, az] = anchor;
  const meshData = new Float32Array(totalMeshVerts * MESH_VERTEX_FLOATS);
  const ribbonData = new Float32Array(totalRibbonSegs * RIBBON_SEGMENT_FLOATS);
  let mo = 0;
  let ro = 0;

  const p0 = [0, 0, 0], p1 = [0, 0, 0], p2 = [0, 0, 0], p5 = [0, 0, 0];
  const w0 = [0, 0, 0], w1 = [0, 0, 0], w2 = [0, 0, 0], w5 = [0, 0, 0];
  const n0 = [0, 1, 0], n1 = [0, 1, 0], n2 = [0, 1, 0];
  const c0 = [0, 0, 0, 1], c1 = [0, 0, 0, 1], c2 = [0, 0, 0, 1];

  for (const plan of plans) {
    const {mode, kind, geom, pos, index, start, count, m, color} = plan;
    const isRoute = kind === 'route';
    const minPx = isRoute ? settings.routeMinPx : settings.outlineMinPx;
    const halfW = isRoute ? settings.routeDefaultHalfW : 0;

    if (mode === 'lineSegments') {
      for (let i = 0; i < count; i += 2) {
        const i0 = index ? getIndex(index, start + i) : start + i;
        const i1 = index ? getIndex(index, start + i + 1) : start + i + 1;
        getAttrXYZ(pos, i0, p0); getAttrXYZ(pos, i1, p1);
        transformPoint(m, p0[0], p0[1], p0[2], w0);
        transformPoint(m, p1[0], p1[1], p1[2], w1);
        ribbonData[ro++] = w0[0] - ax; ribbonData[ro++] = w0[1] - ay; ribbonData[ro++] = w0[2] - az;
        ribbonData[ro++] = halfW;
        ribbonData[ro++] = w1[0] - ax; ribbonData[ro++] = w1[1] - ay; ribbonData[ro++] = w1[2] - az;
        ribbonData[ro++] = minPx;
        ribbonData[ro++] = color[0]; ribbonData[ro++] = color[1]; ribbonData[ro++] = color[2]; ribbonData[ro++] = color[3];
      }
    } else if (mode === 'lineStrip') {
      const segs = count - 1 + (plan.loop ? 1 : 0);
      for (let i = 0; i < segs; i++) {
        const aIdx = start + i;
        const bIdx = start + ((i + 1) % count);
        const i0 = index ? getIndex(index, aIdx) : aIdx;
        const i1 = index ? getIndex(index, bIdx) : bIdx;
        getAttrXYZ(pos, i0, p0); getAttrXYZ(pos, i1, p1);
        transformPoint(m, p0[0], p0[1], p0[2], w0);
        transformPoint(m, p1[0], p1[1], p1[2], w1);
        ribbonData[ro++] = w0[0] - ax; ribbonData[ro++] = w0[1] - ay; ribbonData[ro++] = w0[2] - az;
        ribbonData[ro++] = halfW;
        ribbonData[ro++] = w1[0] - ax; ribbonData[ro++] = w1[1] - ay; ribbonData[ro++] = w1[2] - az;
        ribbonData[ro++] = minPx;
        ribbonData[ro++] = color[0]; ribbonData[ro++] = color[1]; ribbonData[ro++] = color[2]; ribbonData[ro++] = color[3];
      }
    } else if (mode === 'quadRibbon') {
      for (let i = 0; i < count; i += 6) {
        getAttrXYZ(pos, start + i, p0);
        getAttrXYZ(pos, start + i + 1, p1);
        getAttrXYZ(pos, start + i + 2, p2);
        getAttrXYZ(pos, start + i + 5, p5);
        transformPoint(m, p0[0], p0[1], p0[2], w0);
        transformPoint(m, p1[0], p1[1], p1[2], w1);
        transformPoint(m, p2[0], p2[1], p2[2], w2);
        transformPoint(m, p5[0], p5[1], p5[2], w5);
        const midAx = 0.5 * (w0[0] + w1[0]), midAy = 0.5 * (w0[1] + w1[1]), midAz = 0.5 * (w0[2] + w1[2]);
        const midBx = 0.5 * (w2[0] + w5[0]), midBy = 0.5 * (w2[1] + w5[1]), midBz = 0.5 * (w2[2] + w5[2]);
        const segHalfW = 0.5 * Math.hypot(w1[0] - w0[0], w1[1] - w0[1], w1[2] - w0[2]);
        ribbonData[ro++] = midAx - ax; ribbonData[ro++] = midAy - ay; ribbonData[ro++] = midAz - az;
        ribbonData[ro++] = segHalfW > 1e-4 ? segHalfW : settings.routeDefaultHalfW;
        ribbonData[ro++] = midBx - ax; ribbonData[ro++] = midBy - ay; ribbonData[ro++] = midBz - az;
        ribbonData[ro++] = settings.routeMinPx;
        ribbonData[ro++] = color[0]; ribbonData[ro++] = color[1]; ribbonData[ro++] = color[2]; ribbonData[ro++] = color[3];
      }
    } else {
      const nrmAttr = geom.attributes?.normal ?? null;
      const mat = Array.isArray(plan.object.material) ? plan.object.material[0] : plan.object.material;
      const colAttr = mat?.vertexColors && geom.attributes?.color ? geom.attributes.color : null;
      for (let i = 0; i < count; i += 3) {
        const i0 = index ? getIndex(index, start + i) : start + i;
        const i1 = index ? getIndex(index, start + i + 1) : start + i + 1;
        const i2 = index ? getIndex(index, start + i + 2) : start + i + 2;
        getAttrXYZ(pos, i0, p0); getAttrXYZ(pos, i1, p1); getAttrXYZ(pos, i2, p2);
        transformPoint(m, p0[0], p0[1], p0[2], w0);
        transformPoint(m, p1[0], p1[1], p1[2], w1);
        transformPoint(m, p2[0], p2[1], p2[2], w2);

        if (nrmAttr) {
          getAttrXYZ(nrmAttr, i0, p0); transformNormal(m, p0[0], p0[1], p0[2], n0);
          getAttrXYZ(nrmAttr, i1, p1); transformNormal(m, p1[0], p1[1], p1[2], n1);
          getAttrXYZ(nrmAttr, i2, p2); transformNormal(m, p2[0], p2[1], p2[2], n2);
        } else {
          const ex = w1[0] - w0[0], ey = w1[1] - w0[1], ez = w1[2] - w0[2];
          const fx = w2[0] - w0[0], fy = w2[1] - w0[1], fz = w2[2] - w0[2];
          const cx = ey * fz - ez * fy, cy = ez * fx - ex * fz, cz = ex * fy - ey * fx;
          const cl = Math.hypot(cx, cy, cz);
          const nx = cl > 1e-6 ? cx / cl : 0, ny = cl > 1e-6 ? cy / cl : 1, nz = cl > 1e-6 ? cz / cl : 0;
          n0[0] = n1[0] = n2[0] = nx;
          n0[1] = n1[1] = n2[1] = ny;
          n0[2] = n1[2] = n2[2] = nz;
        }

        if (colAttr) {
          getAttrRGBA(colAttr, i0, color[3], c0);
          getAttrRGBA(colAttr, i1, color[3], c1);
          getAttrRGBA(colAttr, i2, color[3], c2);
        } else {
          c0[0] = c1[0] = c2[0] = color[0];
          c0[1] = c1[1] = c2[1] = color[1];
          c0[2] = c1[2] = c2[2] = color[2];
          c0[3] = c1[3] = c2[3] = color[3];
        }

        meshData[mo++] = w0[0] - ax; meshData[mo++] = w0[1] - ay; meshData[mo++] = w0[2] - az;
        meshData[mo++] = n0[0]; meshData[mo++] = n0[1]; meshData[mo++] = n0[2];
        meshData[mo++] = c0[0]; meshData[mo++] = c0[1]; meshData[mo++] = c0[2]; meshData[mo++] = c0[3];

        meshData[mo++] = w1[0] - ax; meshData[mo++] = w1[1] - ay; meshData[mo++] = w1[2] - az;
        meshData[mo++] = n1[0]; meshData[mo++] = n1[1]; meshData[mo++] = n1[2];
        meshData[mo++] = c1[0]; meshData[mo++] = c1[1]; meshData[mo++] = c1[2]; meshData[mo++] = c1[3];

        meshData[mo++] = w2[0] - ax; meshData[mo++] = w2[1] - ay; meshData[mo++] = w2[2] - az;
        meshData[mo++] = n2[0]; meshData[mo++] = n2[1]; meshData[mo++] = n2[2];
        meshData[mo++] = c2[0]; meshData[mo++] = c2[1]; meshData[mo++] = c2[2]; meshData[mo++] = c2[3];
      }
    }
  }

  return {anchor, meshData, meshVertexCount: totalMeshVerts, ribbonData, ribbonSegmentCount: totalRibbonSegs};
}

/**
 * Pack HighlightParams (64 B) for the current frame.
 * anchor: float64 [ox, oy, oz]. cam: engine camera state {position, proj, height, near}.
 */
export function packHighlightParams({anchor, cam, settings = HIGHLIGHT_DEFAULTS}, out = new ArrayBuffer(HIGHLIGHT_PARAMS_BYTES)) {
  const f = new Float32Array(out);
  const cp = cam?.position ?? [0, 0, 0];
  f[0] = anchor[0] - cp[0];
  f[1] = anchor[1] - cp[1];
  f[2] = anchor[2] - cp[2];
  f[3] = 0;

  f[4] = settings.fresnelPower;
  f[5] = settings.rimStrength;
  f[6] = settings.fillStrength;
  f[7] = settings.occludedAlpha;

  const height = cam?.height ?? 1080;
  const p11 = cam?.proj?.[5] ?? 2.1445069; // 1 / tan(25 deg)
  const focalPx = 0.5 * height * p11;
  f[8] = focalPx;
  f[9] = settings.aaMarginPx;
  f[10] = Math.max(cam?.near ?? 0.1, 1e-3);
  f[11] = settings.capScale;

  f[12] = settings.hdrBoost;
  f[13] = settings.routeBoost;
  f[14] = settings.minOccludedRim;
  f[15] = 0;
  return out;
}

function fingerprint(items) {
  if (!items.length) return '';
  let key = `${items.length}`;
  for (let i = 0; i < items.length; i++) {
    const {object, kind} = items[i];
    const g = object.geometry;
    const pv = g?.attributes?.position?.version ?? 0;
    const pc = g?.attributes?.position?.count ?? 0;
    const m = object.matrixWorld?.elements;
    const tx = m ? m[12] : 0, ty = m ? m[13] : 0, tz = m ? m[14] : 0;
    key += `|${kind}:${g?.uuid ?? i}:${pv}:${pc}:${tx.toFixed(3)},${ty.toFixed(3)},${tz.toFixed(3)}`;
  }
  return key;
}

function nextPow2Bytes(bytes, minBytes) {
  let cap = minBytes;
  while (cap < bytes) cap *= 2;
  return cap;
}

export function createPass(ctx) {
  const device = ctx?.device;
  if (typeof device?.createRenderPipeline !== 'function' || typeof device?.createBindGroupLayout !== 'function' ||
      typeof device?.createPipelineLayout !== 'function' || !ctx.shaders || !ctx.targets) {
    return null;
  }
  return build(ctx);
}

async function build(ctx) {
  const {device, shaders, scene} = ctx;
  const tracker = ctx.vram ?? defaultVram;
  const settings = {...HIGHLIGHT_DEFAULTS, ...(ctx.highlightSettings ?? {})};

  await shaders.load(['highlight']);
  const module = shaders.createModule(device, 'vt:highlight', shaders.compose({name: 'highlight'}, {include: ['common']}));

  const frameBgl = device.createBindGroupLayout({
    label: 'vt:highlight:frame-bgl',
    entries: [{binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform', minBindingSize: FRAME_BYTES}}],
  });
  const emptyBgl = device.createBindGroupLayout({label: 'vt:highlight:empty-bgl', entries: []});
  const localBgl = device.createBindGroupLayout({
    label: 'vt:highlight:local-bgl',
    entries: [
      {binding: 0, visibility: STAGE.VERTEX | STAGE.FRAGMENT, buffer: {type: 'uniform', minBindingSize: HIGHLIGHT_PARAMS_BYTES}},
      {binding: 1, visibility: STAGE.VERTEX, buffer: {type: 'read-only-storage', minBindingSize: RIBBON_SEGMENT_BYTES}},
    ],
  });
  const pipelineLayout = device.createPipelineLayout({
    label: 'vt:highlight:layout',
    bindGroupLayouts: [frameBgl, emptyBgl, emptyBgl, localBgl],
  });

  const premulBlend = {
    color: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add'},
    alpha: {srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add'},
  };
  const hdrTarget = [{format: 'rgba16float', blend: premulBlend}];

  const meshBufferLayout = [{
    arrayStride: MESH_VERTEX_BYTES,
    stepMode: 'vertex',
    attributes: [
      {shaderLocation: 0, offset: 0, format: 'float32x3'},
      {shaderLocation: 1, offset: 12, format: 'float32x3'},
      {shaderLocation: 2, offset: 24, format: 'float32x4'},
    ],
  }];

  const meshVisiblePipe = device.createRenderPipeline({
    label: 'vt:highlight:mesh-visible',
    layout: pipelineLayout,
    vertex: {module, entryPoint: 'meshVs', buffers: meshBufferLayout},
    fragment: {module, entryPoint: 'meshVisibleFs', targets: hdrTarget},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'greater-equal', depthBias: 2, depthBiasSlopeScale: 1.5},
  });

  const meshOccludedPipe = device.createRenderPipeline({
    label: 'vt:highlight:mesh-occluded',
    layout: pipelineLayout,
    vertex: {module, entryPoint: 'meshVs', buffers: meshBufferLayout},
    fragment: {module, entryPoint: 'meshOccludedFs', targets: hdrTarget},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'less'},
  });

  const ribbonVisiblePipe = device.createRenderPipeline({
    label: 'vt:highlight:ribbon-visible',
    layout: pipelineLayout,
    vertex: {module, entryPoint: 'ribbonVs'},
    fragment: {module, entryPoint: 'ribbonVisibleFs', targets: hdrTarget},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'greater-equal', depthBias: 4, depthBiasSlopeScale: 2.0},
  });

  const ribbonOccludedPipe = device.createRenderPipeline({
    label: 'vt:highlight:ribbon-occluded',
    layout: pipelineLayout,
    vertex: {module, entryPoint: 'ribbonVs'},
    fragment: {module, entryPoint: 'ribbonOccludedFs', targets: hdrTarget},
    primitive: {topology: 'triangle-list', cullMode: 'none'},
    depthStencil: {format: DEPTH.format, depthWriteEnabled: false, depthCompare: 'less'},
  });

  const paramsBuf = device.createBuffer({
    label: 'vt:highlight:params',
    size: HIGHLIGHT_PARAMS_BYTES,
    usage: BUFFER.UNIFORM | BUFFER.COPY_DST,
  });
  tracker.track('drawlists/highlight', HIGHLIGHT_PARAMS_BYTES);

  // Minimal 1-segment storage buffer so bind group 3 is valid from creation.
  let ribbonBuf = device.createBuffer({
    label: 'vt:highlight:ribbons',
    size: RIBBON_SEGMENT_BYTES,
    usage: BUFFER.STORAGE | BUFFER.COPY_DST,
  });
  let ribbonCapBytes = RIBBON_SEGMENT_BYTES;
  tracker.track('drawlists/highlight', ribbonCapBytes);

  let meshBuf = null;
  let meshCapBytes = 0;

  const emptyGroup = device.createBindGroup({label: 'vt:highlight:empty-bg', layout: emptyBgl, entries: []});
  let localGroup = device.createBindGroup({
    label: 'vt:highlight:local-bg',
    layout: localBgl,
    entries: [
      {binding: 0, resource: {buffer: paramsBuf}},
      {binding: 1, resource: {buffer: ribbonBuf}},
    ],
  });
  let frameGroup = null;
  let frameUniformsRef = null;

  const paramsData = new ArrayBuffer(HIGHLIGHT_PARAMS_BYTES);
  const discoveryCache = {three: null, version: null, items: []};
  let lastKey = '';
  let lastObjects = [];
  let anchor = [0, 0, 0];
  let meshVertexCount = 0;
  let ribbonSegmentCount = 0;
  let disposed = false;

  function ensureMeshBuffer(bytes) {
    if (meshBuf && bytes <= meshCapBytes) return;
    const nextCap = nextPow2Bytes(bytes, 4096);
    if (meshBuf) {
      meshBuf.destroy?.();
      tracker.untrack('drawlists/highlight', meshCapBytes);
    }
    meshBuf = device.createBuffer({
      label: 'vt:highlight:mesh',
      size: nextCap,
      usage: BUFFER.VERTEX | BUFFER.COPY_DST,
    });
    meshCapBytes = nextCap;
    tracker.track('drawlists/highlight', meshCapBytes);
  }

  function ensureRibbonBuffer(bytes) {
    if (bytes <= ribbonCapBytes) return;
    const nextCap = nextPow2Bytes(bytes, 4096);
    ribbonBuf.destroy?.();
    tracker.untrack('drawlists/highlight', ribbonCapBytes);
    ribbonBuf = device.createBuffer({
      label: 'vt:highlight:ribbons',
      size: nextCap,
      usage: BUFFER.STORAGE | BUFFER.COPY_DST,
    });
    ribbonCapBytes = nextCap;
    tracker.track('drawlists/highlight', ribbonCapBytes);
    localGroup = device.createBindGroup({
      label: 'vt:highlight:local-bg',
      layout: localBgl,
      entries: [
        {binding: 0, resource: {buffer: paramsBuf}},
        {binding: 1, resource: {buffer: ribbonBuf}},
      ],
    });
  }

  function sameObjects(items) {
    if (items.length !== lastObjects.length) return false;
    for (let i = 0; i < items.length; i++) {
      if (items[i].object !== lastObjects[i]) return false;
    }
    return true;
  }

  return {
    name: 'highlight',
    budgetMs: {laptop: 0.05, rtx5090: 0.02},

    resize() {},

    prepare(frame) {
      const currentScene = frame?.scene ?? scene;
      const items = collectHighlights(currentScene, discoveryCache);
      if (items.length === 0) {
        meshVertexCount = 0;
        ribbonSegmentCount = 0;
        lastKey = '';
        lastObjects = [];
        return;
      }

      const key = fingerprint(items);
      if (key !== lastKey || !sameObjects(items)) {
        const packed = packHighlights(items, settings);
        anchor = packed.anchor;
        meshVertexCount = packed.meshVertexCount;
        ribbonSegmentCount = packed.ribbonSegmentCount;
        if (meshVertexCount > 0) {
          ensureMeshBuffer(packed.meshData.byteLength);
          device.queue.writeBuffer(meshBuf, 0, packed.meshData);
        }
        if (ribbonSegmentCount > 0) {
          ensureRibbonBuffer(packed.ribbonData.byteLength);
          device.queue.writeBuffer(ribbonBuf, 0, packed.ribbonData);
        }
        lastKey = key;
        lastObjects = items.map((it) => it.object);
      }

      if (meshVertexCount > 0 || ribbonSegmentCount > 0) {
        packHighlightParams({anchor, cam: frame?.camera, settings}, paramsData);
        device.queue.writeBuffer(paramsBuf, 0, paramsData);
      }
    },

    encode(encoder, frame) {
      // Strict 0.000 ms GPU work when idle.
      if (meshVertexCount === 0 && ribbonSegmentCount === 0) return;

      if (frame.uniforms && frame.uniforms !== frameUniformsRef) {
        frameUniformsRef = frame.uniforms;
        frameGroup = device.createBindGroup({
          label: 'vt:highlight:frame-bg',
          layout: frameBgl,
          entries: [{binding: 0, resource: {buffer: frame.uniforms}}],
        });
      }
      if (!frameGroup) return;

      const pass = encoder.beginRenderPass({
        label: 'vt:highlight',
        colorAttachments: [frame.attach('hdr')],
        depthStencilAttachment: frame.attach('depth'),
      });
      pass.setBindGroup(0, frameGroup);
      pass.setBindGroup(1, emptyGroup);
      pass.setBindGroup(2, emptyGroup);
      pass.setBindGroup(3, localGroup);

      const occluded = settings.occludedAlpha > 0;

      if (meshVertexCount > 0 && meshBuf) {
        pass.setVertexBuffer(0, meshBuf);
        if (occluded) {
          pass.setPipeline(meshOccludedPipe);
          pass.draw(meshVertexCount);
          frame.stats.calls++;
          frame.stats.triangles += meshVertexCount / 3;
        }
        pass.setPipeline(meshVisiblePipe);
        pass.draw(meshVertexCount);
        frame.stats.calls++;
        frame.stats.triangles += meshVertexCount / 3;
      }

      if (ribbonSegmentCount > 0) {
        if (occluded) {
          pass.setPipeline(ribbonOccludedPipe);
          pass.draw(6, ribbonSegmentCount);
          frame.stats.calls++;
          frame.stats.triangles += ribbonSegmentCount * 2;
        }
        pass.setPipeline(ribbonVisiblePipe);
        pass.draw(6, ribbonSegmentCount);
        frame.stats.calls++;
        frame.stats.triangles += ribbonSegmentCount * 2;
      }

      pass.end();
    },

    dispose() {
      if (disposed) return;
      disposed = true;
      paramsBuf.destroy?.();
      tracker.untrack('drawlists/highlight', HIGHLIGHT_PARAMS_BYTES);
      if (ribbonBuf) {
        ribbonBuf.destroy?.();
        tracker.untrack('drawlists/highlight', ribbonCapBytes);
        ribbonBuf = null;
        ribbonCapBytes = 0;
      }
      if (meshBuf) {
        meshBuf.destroy?.();
        tracker.untrack('drawlists/highlight', meshCapBytes);
        meshBuf = null;
        meshCapBytes = 0;
      }
      meshVertexCount = 0;
      ribbonSegmentCount = 0;
    },
  };
}
