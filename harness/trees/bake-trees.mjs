#!/usr/bin/env node
// Deterministic Lithuanian tree archetype baker (ARCH1 section 3.3 and 3.8, bead vilnius-yxl.30).
// Per archetype and variant it writes VT36 meshes (LOD0 near, LOD1 mid crown cards), one leaf card
// atlas per species (albedo + normal/roughness/alpha) and an 8x8 octahedral impostor atlas
// (albedo/alpha + normal/depth), plus manifest.json with exact sizes and SHA-256 hashes.
// No dependencies, no Math.random, no clocks: the same config and seeds give the same bytes.
import { createHash } from 'node:crypto';
import { deflateSync } from 'node:zlib';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, '..', '..');
const NEAR_CELLS = 12; // leaf atlas cells 0-11 are close-up clusters, 12-15 are large sprays for LOD1
const FLAG_DOUBLE_SIDED = 1 << 7;
const SLOT_GROUND = 36;

// ---------------------------------------------------------------- utilities
const sha256 = (buf) => createHash('sha256').update(buf).digest('hex');
const clamp = (x, a, b) => (x < a ? a : x > b ? b : x);
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };

function hashStr(s) {
  let h = 2166136261 >>> 0;
  for (const c of Buffer.from(s)) { h ^= c; h = Math.imul(h, 16777619) >>> 0; }
  return h;
}
function makeRng(seed) { // sfc32
  let a = hashStr(seed + '/a'), b = hashStr(seed + '/b'), c = hashStr(seed + '/c'), d = hashStr(seed + '/d');
  const next = () => {
    a >>>= 0; b >>>= 0; c >>>= 0; d >>>= 0;
    let t = (a + b) | 0;
    a = b ^ (b >>> 9); b = (c + (c << 3)) | 0; c = (c << 21) | (c >>> 11);
    d = (d + 1) | 0; t = (t + d) | 0; c = (c + t) | 0;
    return (t >>> 0) / 4294967296;
  };
  for (let i = 0; i < 12; i++) next();
  next.range = (lo, hi) => lo + (hi - lo) * next();
  next.int = (lo, hi) => lo + Math.floor(next() * (hi - lo + 1));
  next.unit = () => { // uniform point on the sphere
    const z = next() * 2 - 1, th = next() * Math.PI * 2, r = Math.sqrt(1 - z * z);
    return [r * Math.cos(th), z, r * Math.sin(th)];
  };
  return next;
}
function hash2(ix, iy, seed) {
  let h = Math.imul(ix, 374761393) ^ Math.imul(iy, 668265263) ^ Math.imul(seed, 1442695041);
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
}
function noise2(x, y, seed) {
  const ix = Math.floor(x), iy = Math.floor(y), fx = x - ix, fy = y - iy;
  const u = fx * fx * (3 - 2 * fx), v = fy * fy * (3 - 2 * fy);
  return lerp(lerp(hash2(ix, iy, seed), hash2(ix + 1, iy, seed), u), lerp(hash2(ix, iy + 1, seed), hash2(ix + 1, iy + 1, seed), u), v);
}
const fbm = (x, y, seed) => 0.5 * noise2(x, y, seed) + 0.3 * noise2(x * 2.1, y * 2.1, seed + 7) + 0.2 * noise2(x * 4.3, y * 4.3, seed + 13);

const V = {
  add: (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]],
  sub: (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]],
  mul: (a, s) => [a[0] * s, a[1] * s, a[2] * s],
  dot: (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
  cross: (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]],
  len: (a) => Math.hypot(a[0], a[1], a[2]),
  norm: (a) => { const l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; },
  mix: (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)],
};
function perpBasis(d) {
  const ref = Math.abs(d[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0];
  const u = V.norm(V.cross(d, ref));
  return [u, V.cross(d, u)];
}
const hex = (s) => [parseInt(s.slice(1, 3), 16), parseInt(s.slice(3, 5), 16), parseInt(s.slice(5, 7), 16)];
const mixc = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];

// ---------------------------------------------------------------- PNG
const CRC = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
function crc32(buf) { let c = 0xffffffff; for (let i = 0; i < buf.length; i++) c = CRC[(c ^ buf[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; }
function pngChunk(type, data) {
  const out = Buffer.alloc(12 + data.length);
  out.writeUInt32BE(data.length, 0); out.write(type, 4, 'ascii'); Buffer.from(data.buffer ? data : data).copy(out, 8);
  out.writeUInt32BE(crc32(out.subarray(4, 8 + data.length)), 8 + data.length);
  return out;
}
function encodePng(w, h, rgba) {
  const stride = w * 4, raw = Buffer.alloc(h * (stride + 1));
  for (let y = 0; y < h; y++) { // Sub filter
    const o = y * (stride + 1), s = y * stride;
    raw[o] = 1;
    for (let x = 0; x < stride; x++) raw[o + 1 + x] = (rgba[s + x] - (x >= 4 ? rgba[s + x - 4] : 0)) & 255;
  }
  const ihdr = Buffer.alloc(13);
  ihdr.writeUInt32BE(w, 0); ihdr.writeUInt32BE(h, 4); ihdr[8] = 8; ihdr[9] = 6;
  return Buffer.concat([Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]), pngChunk('IHDR', ihdr), pngChunk('IDAT', deflateSync(raw, { level: 9 })), pngChunk('IEND', Buffer.alloc(0))]);
}

// ---------------------------------------------------------------- leaf atlas
function leafPixels(leaf, card) { return Math.max(8, leaf.length_cm / (card * 100)); } // fraction of cell side

function makeCell(S) {
  const n = S * S;
  return { S, r: new Float32Array(n), g: new Float32Array(n), b: new Float32Array(n), a: new Float32Array(n), nx: new Float32Array(n), ny: new Float32Array(n), ro: new Float32Array(n) };
}
const SS = [[-1 / 3, -1 / 3], [0, -1 / 3], [1 / 3, -1 / 3], [-1 / 3, 0], [0, 0], [1 / 3, 0], [-1 / 3, 1 / 3], [0, 1 / 3], [1 / 3, 1 / 3]];
// sample(x,y) returns null outside the shape, else {r,g,b,nx,ny,ro}; coverage by 3x3 supersampling.
function paint(cell, x0, y0, x1, y1, sample) {
  const S = cell.S;
  for (let y = Math.max(0, Math.floor(y0)); y <= Math.min(S - 1, Math.ceil(y1)); y++) {
    for (let x = Math.max(0, Math.floor(x0)); x <= Math.min(S - 1, Math.ceil(x1)); x++) {
      let hits = 0, sh = null;
      for (const [ox, oy] of SS) { const s = sample(x + 0.5 + ox, y + 0.5 + oy); if (s) { hits++; if (!sh) sh = s; } }
      if (!hits) continue;
      const c = hits / 9, i = y * S + x, a0 = cell.a[i], a = c + a0 * (1 - c), w0 = a0 * (1 - c) / a, w1 = c / a;
      cell.r[i] = cell.r[i] * w0 + sh.r * w1; cell.g[i] = cell.g[i] * w0 + sh.g * w1; cell.b[i] = cell.b[i] * w0 + sh.b * w1;
      cell.nx[i] = cell.nx[i] * w0 + sh.nx * w1; cell.ny[i] = cell.ny[i] * w0 + sh.ny * w1; cell.ro[i] = cell.ro[i] * w0 + sh.ro * w1;
      cell.a[i] = a;
    }
  }
}
function capsule(cell, p0, p1, w0, w1, colorAt) {
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], l2 = dx * dx + dy * dy || 1, wm = Math.max(w0, w1);
  const nxx = dy / Math.sqrt(l2), nyy = -dx / Math.sqrt(l2);
  paint(cell, Math.min(p0[0], p1[0]) - wm, Math.min(p0[1], p1[1]) - wm, Math.max(p0[0], p1[0]) + wm, Math.max(p0[1], p1[1]) + wm, (x, y) => {
    const t = clamp(((x - p0[0]) * dx + (y - p0[1]) * dy) / l2, 0, 1);
    const w = lerp(w0, w1, t) * 0.5, px = p0[0] + dx * t - x, py = p0[1] + dy * t - y, d = Math.hypot(px, py);
    if (d > w) return null;
    const side = (px * nxx + py * nyy) / w; // round tube normal
    const c = colorAt(t, d / w);
    return { r: c[0], g: c[1], b: c[2], nx: -side * 0.7, ny: 0, ro: 0.6 };
  });
}

function leafSampler(leaf, pal, cx, cy, ang, len, rng) {
  const sh = leaf.shape, ca = Math.cos(ang), sa = Math.sin(ang), seed = Math.floor(rng() * 1e6);
  const ratio = leaf.width_ratio, hwMax = 0.5 * len * ratio;
  let fmax = 1;
  if (sh.a !== undefined) { const s = sh.a / (sh.a + sh.b); fmax = Math.pow(s, sh.a) * Math.pow(1 - s, sh.b); }
  const R = len * 0.5, lobeAng = [0, 0.95, -0.95, 1.9, -1.9];
  const tone = rng.range(-0.08, 0.08);
  const nv = Math.round(len / 5.5);
  return {
    box: len * 0.75 + 4,
    sample(x, y) {
      const dx = x - cx, dy = y - cy, lx = dx * ca + dy * sa, ly = -dx * sa + dy * ca;
      let t, s;
      if (sh.palmate) {
        const ex = lx - R, r = Math.hypot(ex, ly), phi = Math.atan2(ly, ex);
        let m = 0; for (const la of lobeAng) m = Math.max(m, Math.exp(-(((phi - la) / 0.4) ** 2)));
        const saw = 1 + sh.palmate.serration * (((Math.atan2(ly, ex) * 14) % 1 + 1) % 1 - 0.5) * 2;
        const rr = R * (1 - sh.palmate.depth * (1 - m)) * saw;
        if (r > rr || r < 1e-6) return null;
        t = ly / Math.max(1e-6, rr * Math.abs(Math.sin(phi)) + 1); s = clamp((lx) / len, 0, 1);
        const vein = Math.abs(((phi * 5 / Math.PI) % 1 + 1) % 1 - 0.5) > 0.44 && r > R * 0.12;
        const base = mixc(mixc(pal.dark, pal.base, 0.5 + tone + 0.4 * (noise2(x * 0.15, y * 0.15, seed) - 0.5)), pal.light, clamp(r / R * 0.5, 0, 1) * 0.6);
        const c = vein ? mixc(base, pal.vein, 0.7) : base;
        return { r: c[0], g: c[1], b: c[2], nx: (ex / R) * -0.3, ny: (ly / R) * -0.3, ro: 0.5 };
      }
      s = lx / len;
      if (s < 0 || s > 1) return null;
      let w = Math.pow(s, sh.a) * Math.pow(1 - s, sh.b) / fmax;
      if (sh.tip) w *= 1 - sh.tip * smooth(0.65, 1, s);
      if (sh.serration) w *= 1 + sh.serration.amp * ((((s * sh.serration.freq) % 1) + 1) % 1 - 0.5) * 2;
      if (sh.lobes) w *= 1 - sh.lobes.depth * (1 - Math.pow(Math.abs(Math.cos(Math.PI * sh.lobes.n * s)), 0.6));
      const hw = hwMax * w;
      if (Math.abs(ly) > hw) return null;
      t = ly / Math.max(hw, 1e-6);
      const mid = Math.abs(ly) < 0.7 + len * 0.006;
      const vp = s * nv - Math.abs(t) * 1.1, vd = Math.abs(vp - Math.round(vp));
      const vein = mid || (vd < 0.07 && Math.abs(t) < 0.9 && s > 0.08);
      const shade = 0.5 + tone + 0.5 * (noise2(x * 0.12, y * 0.12, seed) - 0.5) + 0.25 * (0.6 - Math.abs(t));
      let c = mixc(mixc(pal.dark, pal.base, clamp(shade, 0, 1)), pal.light, clamp(shade - 0.55, 0, 1) * 1.4);
      if (vein) c = mixc(c, pal.vein, mid ? 0.65 : 0.4);
      const nyl = -0.45 * t + (vein && !mid ? 0.12 * Math.sign(t) : 0), nxl = 0;
      return { r: c[0], g: c[1], b: c[2], nx: nxl * ca - nyl * sa, ny: nxl * sa + nyl * ca, ro: 0.45 };
    },
  };
}

function drawBroadleafCell(cell, leaf, pal, px, rng, spray) {
  const S = cell.S, twigCol = [96, 80, 52];
  const twigs = spray ? rng.int(5, 7) : rng.int(2, 3);
  for (let k = 0; k < twigs; k++) {
    const baseA = spray ? -Math.PI / 2 + (k - (twigs - 1) / 2) * rng.range(0.28, 0.42) : -Math.PI / 2 + rng.range(-0.12, 0.12);
    const bx = S * (spray ? 0.5 + (k - (twigs - 1) / 2) * 0.03 : 0.5), by = S * 0.97, tl = S * (spray ? rng.range(0.7, 0.9) : 0.84), sway = rng.range(-0.18, 0.18);
    const tw = (t) => [bx + Math.cos(baseA) * tl * t + sway * S * t * t, by + Math.sin(baseA) * tl * t];
    const segs = 8;
    for (let i = 0; i < segs; i++) capsule(cell, tw(i / segs), tw((i + 1) / segs), 3.4 * (1 - i / segs * 0.6) * (spray ? 0.7 : 1), 3.4 * (1 - (i + 1) / segs * 0.6) * (spray ? 0.7 : 1), () => twigCol);
    const n = spray ? rng.int(16, 24) : rng.int(...leaf.cluster.leaves);
    const items = [];
    for (let i = 0; i < n; i++) {
      const t = 0.2 + 0.8 * (i + rng() * 0.6) / n, p = tw(t), p2 = tw(Math.min(1, t + 0.02));
      const tang = Math.atan2(p2[1] - p[1], p2[0] - p[0]);
      const side = i % 2 ? 1 : -1, a = tang + side * (rng.range(...leaf.cluster.angle) * Math.PI / 180);
      items.push({ p, a, len: px * rng.range(0.82, 1.12) * (1 - 0.25 * t) });
    }
    const tipP = tw(1), tp2 = tw(0.98);
    items.push({ p: tipP, a: Math.atan2(tipP[1] - tp2[1], tipP[0] - tp2[0]), len: px * 0.95 });
    for (let i = items.length - 1; i > 0; i--) { const j = rng.int(0, i); [items[i], items[j]] = [items[j], items[i]]; }
    for (const it of items) {
      const pet = it.len * 0.08, bxp = it.p[0] + Math.cos(it.a) * pet, byp = it.p[1] + Math.sin(it.a) * pet;
      if (pet > 1.5) capsule(cell, it.p, [bxp, byp], 1.8, 1.4, () => [110, 120, 70]);
      const L = leafSampler(leaf, pal, bxp, byp, it.a, it.len, rng);
      paint(cell, bxp - L.box, byp - L.box, bxp + L.box, byp + L.box, L.sample);
    }
  }
}

function drawSprayCell(cell, leaf, pal, rng, spray, cardM) {
  const S = cell.S, nl = Math.max(13, leaf.length_cm / (cardM * 100) * S), nw = Math.max(1.8, leaf.width_mm / (cardM * 1000) * S * 1.6);
  const needleCol = (t) => mixc(mixc(pal.light, pal.base, clamp(t * 1.5, 0, 1)), pal.dark, clamp(t - 0.35, 0, 1) * 0.6);
  const needles = (p0, ang, len, n) => {
    for (let i = 0; i < n; i++) {
      const t = 0.05 + 0.95 * (i + rng()) / n, a = ang + (rng() < 0.5 ? -1 : 1) * rng.range(0.55, 1.5), l = nl * rng.range(0.8, 1.25) * (1 - 0.3 * t), tone = rng.range(0, 0.4);
      const p = [p0[0] + Math.cos(ang) * len * t, p0[1] + Math.sin(ang) * len * t], e = [p[0] + Math.cos(a) * l, p[1] + Math.sin(a) * l];
      capsule(cell, p, e, nw, nw * 0.3, (u) => needleCol(u * 0.6 + tone));
    }
  };
  const twig = (p0, ang, len, w, n) => {
    const p1 = [p0[0] + Math.cos(ang) * len, p0[1] + Math.sin(ang) * len];
    capsule(cell, p0, p1, w, w * 0.5, () => [88, 66, 44]);
    needles(p0, ang, len, n);
    // forward needles at the tip
    for (let k = 0; k < 5; k++) { const a = ang + rng.range(-0.5, 0.5); capsule(cell, p1, [p1[0] + Math.cos(a) * nl, p1[1] + Math.sin(a) * nl], nw, nw * 0.3, (u) => needleCol(0.4 + u * 0.4)); }
  };
  const mains = spray ? rng.int(3, 4) : 1;
  for (let k = 0; k < mains; k++) {
    const baseA = -Math.PI / 2 + (mains > 1 ? (k - (mains - 1) / 2) * rng.range(0.35, 0.5) : rng.range(-0.08, 0.08));
    const base = [S * 0.5, S * 0.97], tl = S * (spray ? rng.range(0.7, 0.88) : 0.82), nSide = spray ? rng.int(7, 10) : rng.int(...leaf.cluster.leaves) / 22;
    const sides = [];
    for (let i = 0; i < nSide; i++) { const t = 0.12 + 0.86 * (i + 0.5) / nSide; sides.push({ t, side: i % 2 ? 1 : -1 }); }
    for (const sd of sides) {
      const p = [base[0] + Math.cos(baseA) * tl * sd.t, base[1] + Math.sin(baseA) * tl * sd.t], a = baseA + sd.side * rng.range(...leaf.cluster.angle) * Math.PI / 180;
      twig(p, a, tl * 0.46 * (1 - 0.72 * sd.t) * rng.range(0.85, 1.1), 2.6, spray ? 9 : 14);
    }
    twig(base, baseA, tl, 4.2, spray ? 28 : 36);
  }
}

function drawNeedleCell(cell, leaf, pal, rng, spray, cardM) {
  const S = cell.S, tuft = leaf.kind === 'needle_tuft';
  const nlen = Math.max(spray ? 10 : (tuft ? 26 : 9), leaf.length_cm / (cardM * 100) * S);
  const nw = Math.max(1.5, leaf.width_mm / (cardM * 1000) * S * 1.5);
  const needleCol = (t) => mixc(mixc(pal.light, pal.base, clamp(t * 1.4, 0, 1)), pal.dark, clamp(t - 0.4, 0, 1) * 0.5);
  const twigs = spray ? rng.int(3, 5) : 1, twigCol = [88, 66, 44];
  for (let k = 0; k < twigs; k++) {
    const baseA = -Math.PI / 2 + (spray ? (k - (twigs - 1) / 2) * rng.range(0.3, 0.45) : rng.range(-0.1, 0.1));
    const bx = S * 0.5, by = S * 0.97, tl = S * (spray ? rng.range(0.6, 0.85) : 0.8);
    const tw = (t) => [bx + Math.cos(baseA) * tl * t, by + Math.sin(baseA) * tl * t];
    capsule(cell, tw(0), tw(1), 4, 2, () => twigCol);
    const nSide = tuft ? (spray ? 16 : rng.int(...leaf.cluster.leaves) / 2) : rng.int(...leaf.cluster.leaves) / (spray ? 1.2 : 1);
    const items = [];
    for (let i = 0; i < nSide; i++) {
      const t = (tuft ? 0.35 : 0.08) + (tuft ? 0.65 : 0.92) * (i + rng()) / nSide, p = tw(t);
      const reps = tuft ? 2 : 1;
      for (let r = 0; r < reps; r++) {
        const side = r ? 1 : -1, off = (tuft ? rng.range(leaf.cluster.angle[0], leaf.cluster.angle[1]) : rng.range(leaf.cluster.angle[0], leaf.cluster.angle[1])) * Math.PI / 180;
        const a = baseA + (tuft ? side * off + rng.range(-0.25, 0.25) : (rng() < 0.5 ? -1 : 1) * off + rng.range(-0.3, 0.3));
        const l = nlen * rng.range(0.8, 1.2) * (tuft ? 1 : 1 - 0.35 * t);
        items.push({ p, a, l });
      }
    }
    // twig tip tuft: needles fan out forward
    if (tuft) for (let i = 0; i < (spray ? 6 : 8); i++) items.push({ p: tw(1), a: baseA + rng.range(-0.6, 0.6), l: nlen * rng.range(0.8, 1.15) });
    for (let i = items.length - 1; i > 0; i--) { const j = rng.int(0, i); [items[i], items[j]] = [items[j], items[i]]; }
    for (const it of items) {
      const mid = [it.p[0] + Math.cos(it.a + 0.08) * it.l * 0.5, it.p[1] + Math.sin(it.a + 0.08) * it.l * 0.5];
      const end = [it.p[0] + Math.cos(it.a + 0.14) * it.l, it.p[1] + Math.sin(it.a + 0.14) * it.l], tone = rng.range(0, 0.35);
      capsule(cell, it.p, mid, nw, nw * 0.95, (t) => needleCol(t * 0.5 + tone));
      capsule(cell, mid, end, nw * 0.95, nw * 0.3, (t) => needleCol(0.5 + t * 0.5 + tone));
    }
  }
}

function dilateCell(cell, passes) {
  const S = cell.S;
  for (let p = 0; p < passes; p++) {
    const snap = [Float32Array.from(cell.r), Float32Array.from(cell.g), Float32Array.from(cell.b), Float32Array.from(cell.a)];
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const i = y * S + x;
      if (snap[3][i] > 0.001) continue;
      let r = 0, g = 0, b = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= S || yy >= S) continue;
        const j = yy * S + xx; if (snap[3][j] > 0.001) { r += snap[0][j]; g += snap[1][j]; b += snap[2][j]; n++; }
      }
      if (n) { cell.r[i] = r / n; cell.g[i] = g / n; cell.b[i] = b / n; cell.ro[i] = 0.5; cell.a[i] = 0.0005; }
    }
  }
}

function bakeLeafAtlas(cfg, arch) {
  const A = cfg.atlas, leaf = arch.leaf, G = A.leaf_grid, S = A.leaf_size / G, N = A.leaf_size;
  const pal = Object.fromEntries(Object.entries(leaf.palette).map(([k, v]) => [k, hex(v)]));
  const rng = makeRng(arch.seed + '/leaf-atlas');
  const albedo = new Uint8Array(N * N * 4), nra = new Uint8Array(N * N * 4);
  const mid0 = (leaf.card0_m[0] + leaf.card0_m[1]) / 2;
  for (let c = 0; c < G * G; c++) {
    const cell = makeCell(S), spray = c >= NEAR_CELLS, card = spray ? leaf.card1_m : mid0;
    if (leaf.kind === 'leaf') {
      const px = Math.max(spray ? 11 : 20, leaf.length_cm / (card * 100) * S);
      drawBroadleafCell(cell, leaf, pal, px, rng, spray);
    } else if (leaf.kind === 'needle_spray') drawSprayCell(cell, leaf, pal, rng, spray, card);
    else drawNeedleCell(cell, leaf, pal, rng, spray, card);
    dilateCell(cell, cfg.atlas.dilate_px);
    const ox = (c % G) * S, oy = Math.floor(c / G) * S;
    for (let y = 0; y < S; y++) for (let x = 0; x < S; x++) {
      const i = y * S + x, o = ((oy + y) * N + ox + x) * 4, a = cell.a[i] > 0.5 ? 1 : cell.a[i] * 2 > 1 ? 1 : cell.a[i] * 2;
      const ar = cell.a[i] < 0.001 ? 0 : clamp(cell.a[i], 0, 1);
      albedo[o] = clamp(Math.round(cell.r[i]), 0, 255); albedo[o + 1] = clamp(Math.round(cell.g[i]), 0, 255); albedo[o + 2] = clamp(Math.round(cell.b[i]), 0, 255);
      albedo[o + 3] = Math.round(ar * 255);
      nra[o] = clamp(Math.round((cell.nx[i] * 0.5 + 0.5) * 255), 0, 255); nra[o + 1] = clamp(Math.round((cell.ny[i] * 0.5 + 0.5) * 255), 0, 255);
      nra[o + 2] = clamp(Math.round((cell.ro[i] || 0.5) * 255), 0, 255); nra[o + 3] = albedo[o + 3];
      void a;
    }
  }
  return { size: N, grid: G, albedo, nra };
}

// ---------------------------------------------------------------- skeleton
function envelopeAt(env, h) {
  if (h <= env[0][0]) return env[0][1];
  for (let i = 1; i < env.length; i++) if (h <= env[i][0]) return lerp(env[i - 1][1], env[i][1], (h - env[i - 1][0]) / (env[i][0] - env[i - 1][0]));
  return env[env.length - 1][1];
}

function growBranch(o, rng) {
  const N = o.sections, step = o.length / N, pts = [];
  let p = o.origin, d = V.norm(o.dir);
  for (let i = 0; i <= N; i++) {
    const t = i / N;
    let r = o.r0 * (1 - (1 - o.tipRatio) * Math.pow(t, 0.85));
    if (o.flare) r += o.r0 * o.flare * Math.exp(-t * N * 0.55);
    pts.push({ p, r });
    if (i === N) break;
    const g = V.mul(rng.unit(), o.gnarl);
    d = V.norm(V.add(V.add(d, g), [0, (o.up * (1 - t) - o.droop * t * t) * 0.12 + (o.lean || 0) * 0.02, 0]));
    p = V.add(p, V.mul(d, step));
  }
  return pts;
}
function atPoint(pts, t) {
  const f = clamp(t, 0, 1) * (pts.length - 1), i = Math.min(pts.length - 2, Math.floor(f)), u = f - i;
  const a = pts[i], b = pts[i + 1];
  return { p: V.mix(a.p, b.p, u), r: lerp(a.r, b.r, u), dir: V.norm(V.sub(b.p, a.p)) };
}

function growTree(arch, seed) {
  const rng = makeRng(seed), H = arch.ref_height_m, branches = [];
  const tr = arch.trunk, trunkLen = H * tr.length_frac, cbY = H * arch.crown_base;
  const lean = V.norm([rng.range(-1, 1) * tr.lean, 1, rng.range(-1, 1) * tr.lean]);
  const trunk = { level: 0, pts: growBranch({ origin: [0, 0, 0], dir: lean, length: trunkLen, r0: arch.trunk_radius_m, tipRatio: tr.tip_ratio, sections: tr.sections, gnarl: tr.gnarl, up: 0, droop: 0, flare: tr.flare, lean: 0 }, rng), wind: 0, phase: rng.int(0, 65535) };
  branches.push(trunk);
  const spawn = (parent, lv, level) => {
    const plen = parent.pts.reduce((s, p, i, a) => (i ? s + V.len(V.sub(p.p, a[i - 1].p)) : 0), 0);
    parent.len = plen;
    const n = lv.count !== undefined ? lv.count : Math.max(1, Math.round(lv.per_m * plen));
    const [u, v] = perpBasis(atPoint(parent.pts, 0.5).dir);
    for (let i = 0; i < n; i++) {
      const t = lv.start + (lv.end - lv.start) * (n === 1 ? 0.5 : (i + rng.range(0.1, 0.9)) / n);
      const at = atPoint(parent.pts, t), az = i * 2.399963 + rng.range(-0.5, 0.5), ang = rng.range(...lv.angle) * Math.PI / 180;
      const side = V.add(V.mul(u, Math.cos(az)), V.mul(v, Math.sin(az)));
      // rebuild a basis perpendicular to the local direction so children leave the parent at the stated angle
      const ref = Math.abs(at.dir[1]) < 0.95 ? [0, 1, 0] : [1, 0, 0], su = V.norm(V.cross(at.dir, ref)), sv = V.cross(at.dir, su);
      const sd = V.add(V.mul(su, Math.cos(az)), V.mul(sv, Math.sin(az)));
      void side;
      const dir = V.norm(V.add(V.mul(at.dir, Math.cos(ang)), V.mul(sd, Math.sin(ang))));
      let length;
      if (level === 1) {
        const rel = clamp((at.p[1] - cbY) / Math.max(1, H - cbY), 0, 1);
        length = arch.ref_crown_radius_m * envelopeAt(arch.envelope, rel) * lv.length_scale * rng.range(0.82, 1.15) / Math.max(0.3, Math.sin(ang) * 0.9 + 0.1);
        length = Math.max(0.6, Math.min(length, arch.ref_crown_radius_m * 2.2));
      } else length = Math.max(0.25, parent.len * lv.length_ratio * (1 - 0.55 * t) * rng.range(0.75, 1.15));
      const r0 = Math.max(0.006, Math.min(at.r * lv.radius_ratio * 1.2, at.r * 0.85));
      const pts = growBranch({ origin: at.p, dir, length, r0, tipRatio: lv.tip_ratio, sections: lv.sections, gnarl: lv.gnarl, up: lv.up, droop: lv.droop, flare: 0 }, rng);
      const wp = parent.wind + (1 - parent.wind) * Math.pow(t, 1.2) * 0.5;
      const br = { level, pts, wind: clamp(wp, 0, 0.95), phase: (parent.phase + rng.int(0, 4000)) & 65535, lv, radial: lv.radial };
      branches.push(br);
      if (level < arch.levels.length) spawn(br, arch.levels[level], level + 1);
    }
  };
  trunk.lv = tr; trunk.radial = tr.radial;
  spawn(trunk, arch.levels[0], 1);

  // Fit the grown skeleton to the stated reference proportions.
  let maxY = 0; const rad = [];
  for (const b of branches) for (const q of b.pts) { maxY = Math.max(maxY, q.p[1]); if (b.level > 0) rad.push(Math.hypot(q.p[0], q.p[2])); }
  rad.sort((a, b) => a - b);
  const rp = rad[Math.floor(rad.length * 0.96)] || 1, sy = H / maxY, sxz = arch.ref_crown_radius_m / rp, sr = Math.sqrt(sxz * sy);
  for (const b of branches) for (const q of b.pts) {
    q.p = [q.p[0] * (b.level ? sxz : 1), q.p[1] * sy, q.p[2] * (b.level ? sxz : 1)];
    if (b.level) q.r *= sr;
  }
  for (const b of branches) b.len = b.pts.reduce((s, p, i, a) => (i ? s + V.len(V.sub(p.p, a[i - 1].p)) : 0), 0);
  return { branches, cbY, crownC: [0, cbY + (H - cbY) / 2, 0], crownR: [arch.ref_crown_radius_m, (H - cbY) / 2, arch.ref_crown_radius_m] };
}

// ---------------------------------------------------------------- mesh building
class MeshBuilder {
  constructor() { this.pos = []; this.nrm = []; this.uv = []; this.slot = []; this.flags = []; this.tint = []; this.key = []; this.idx = []; this.subs = []; }
  vert(p, n, uv, slot, flags, tint, ao, key) {
    this.pos.push(p[0], p[1], p[2]); this.nrm.push(n[0], n[1], n[2]); this.uv.push(uv[0], uv[1]);
    this.slot.push(slot); this.flags.push(flags);
    this.tint.push(clamp(Math.round(tint[0] * 255), 0, 255), clamp(Math.round(tint[1] * 255), 0, 255), clamp(Math.round(tint[2] * 255), 0, 255), clamp(Math.round(ao * 255), 0, 255));
    this.key.push(key >>> 0);
    return this.slot.length - 1;
  }
  beginSub(slot) { this.subs.push({ slot, first: this.idx.length, count: 0 }); }
  endSub() { const s = this.subs[this.subs.length - 1]; s.count = this.idx.length - s.first; }
  finish() {
    const n = this.slot.length;
    return {
      count: n, pos: Float32Array.from(this.pos), nrm: Float32Array.from(this.nrm), uv: Float32Array.from(this.uv),
      slot: Uint16Array.from(this.slot), flags: Uint16Array.from(this.flags), tint: Uint8Array.from(this.tint), key: Uint32Array.from(this.key),
      idx: Uint32Array.from(this.idx), subs: this.subs.filter((s) => s.count > 0),
    };
  }
}
const windKey = (wind, level, phase) => ((Math.round(clamp(wind, 0, 1) * 255) & 255) | ((level & 255) << 8) | ((phase & 65535) << 16)) >>> 0;
const aoAt = (sk, p) => { // darker deep inside the crown, open near the outer shell and the ground
  const q = [(p[0] - sk.crownC[0]) / sk.crownR[0], (p[1] - sk.crownC[1]) / sk.crownR[1], (p[2] - sk.crownC[2]) / sk.crownR[2]];
  return lerp(0.5, 1, smooth(0.05, 1.0, V.len(q)));
};

function addWood(mb, arch, sk, opt) {
  const slot = 54, tw = arch.bark.twig_tint, tile = arch.bark.tile_m;
  mb.beginSub(slot);
  for (const b of sk.branches) {
    if (b.level > opt.maxLevel) continue;
    const radial = Math.max(opt.minRadial, Math.round((b.radial || 4) * opt.radialScale));
    const stepPts = opt.pointStride > 1 && b.level > 0 ? b.pts.filter((_, i) => i % opt.pointStride === 0 || i === b.pts.length - 1) : b.pts;
    const rb = Math.max(b.pts[0].r, 0.01), circ = 2 * Math.PI * rb;
    let T = V.norm(V.sub(stepPts[1].p, stepPts[0].p)), [U, W] = perpBasis(T);
    let arc = 0, prevRing = -1;
    const lv = Math.min(b.level, 3), tintF = b.level === 0 ? [1, 1, 1] : [lerp(1, tw[0], smooth(0, 2, b.level)), lerp(1, tw[1], smooth(0, 2, b.level)), lerp(1, tw[2], smooth(0, 2, b.level))];
    for (let i = 0; i < stepPts.length; i++) {
      const q = stepPts[i];
      const tNext = i + 1 < stepPts.length ? V.norm(V.sub(stepPts[i + 1].p, q.p)) : T;
      const tPrev = i > 0 ? V.norm(V.sub(q.p, stepPts[i - 1].p)) : tNext;
      const Tn = V.norm(V.add(tPrev, tNext));
      // parallel transport the frame
      U = V.norm(V.sub(U, V.mul(Tn, V.dot(U, Tn)))); W = V.cross(Tn, U); T = Tn;
      if (i > 0) arc += V.len(V.sub(q.p, stepPts[i - 1].p));
      const frac = i / (stepPts.length - 1), wind = b.wind + (1 - b.wind) * Math.pow(frac, 1.3) * (b.level === 0 ? 0.35 : 0.6);
      const ao = aoAt(sk, q.p), key = windKey(wind, lv, b.phase);
      const r = i === stepPts.length - 1 ? q.r * 0.15 : q.r;
      const base = mb.slot.length;
      for (let k = 0; k <= radial; k++) {
        const a = (k / radial) * Math.PI * 2, c = Math.cos(a), s = Math.sin(a);
        const n = V.add(V.mul(U, c), V.mul(W, s));
        mb.vert(V.add(q.p, V.mul(n, r)), n, [(k / radial) * circ / tile, arc / tile], slot, 0, tintF, b.level === 0 ? lerp(0.85, 1, smooth(0, 3, q.p[1])) : ao, key);
      }
      if (prevRing >= 0) {
        for (let k = 0; k < radial; k++) {
          const a0 = prevRing + k, a1 = prevRing + k + 1, b0 = base + k, b1 = base + k + 1;
          mb.idx.push(a0, b0, a1, a1, b0, b1);
        }
      }
      prevRing = base;
    }
  }
  mb.endSub();
}

function addCards(mb, arch, sk, opt, rng) {
  const leaf = arch.leaf, G = 4, slot = leaf.slot, cells = opt.cells, count = opt.count;
  const cand = sk.branches.filter((b) => b.level >= opt.minLevel && b.len > 0.05);
  const cum = []; let tot = 0;
  for (const b of cand) { tot += b.len * (1 + b.level * 0.5); cum.push(tot); }
  const aspect = leaf.orient === 'hang' ? 0.6 : leaf.orient === 'along' ? 1.0 : 0.85;
  mb.beginSub(slot);
  for (let i = 0; i < count; i++) {
    const pick = rng() * tot; let lo = 0, hi = cum.length - 1;
    while (lo < hi) { const m = (lo + hi) >> 1; if (cum[m] < pick) lo = m + 1; else hi = m; }
    const b = cand[lo], t = lerp(leaf.t_range[0], leaf.t_range[1], Math.sqrt(rng())), at = atPoint(b.pts, t);
    const off = V.mul(rng.unit(), opt.spread * rng()), p0 = V.add(at.p, off);
    const outward = V.norm([(p0[0] - sk.crownC[0]) / sk.crownR[0] ** 2, (p0[1] - sk.crownC[1]) / sk.crownR[1] ** 2, (p0[2] - sk.crownC[2]) / sk.crownR[2] ** 2]);
    const h = opt.size(rng), w = h * aspect;
    let a, n;
    if (leaf.orient === 'along') {
      a = V.norm(V.add(at.dir, [rng.range(-0.15, 0.15), -0.1 + rng.range(-0.15, 0.1), rng.range(-0.15, 0.15)]));
      const up = V.norm(V.add([0, 1, 0], V.mul(rng.unit(), 0.45)));
      n = V.norm(V.sub(up, V.mul(a, V.dot(up, a))));
    } else if (leaf.orient === 'hang') {
      a = V.norm(V.add([rng.range(-0.25, 0.25), -1, rng.range(-0.25, 0.25)], V.mul(at.dir, 0.15)));
      const o = V.norm(V.add(outward, V.mul(rng.unit(), 0.8)));
      n = V.norm(V.sub(o, V.mul(a, V.dot(o, a))));
    } else {
      const n0 = V.norm(V.add(V.add(V.mul(outward, 0.5), [0, 0.45, 0]), V.mul(rng.unit(), 0.9)));
      const pref = V.norm(V.add([0, 0.7, 0], V.mul(rng.unit(), 0.8)));
      a = V.norm(V.sub(pref, V.mul(n0, V.dot(pref, n0)))); n = n0;
    }
    if (!isFinite(n[0] + a[0]) || V.len(n) < 0.5 || V.len(a) < 0.5) { n = [0, 0, 1]; a = [0, 1, 0]; }
    const bV = V.cross(a, n), c = V.add(p0, V.mul(a, h * 0.42));
    const cell = cells[rng.int(0, cells.length - 1)], cx = cell % G, cy = Math.floor(cell / G), eps = 0.002;
    const u0 = cx / G + eps, u1 = (cx + 1) / G - eps, v0 = cy / G + eps, v1 = (cy + 1) / G - eps;
    const vn = V.norm(V.add(V.mul(n, 0.35), V.mul(outward, 0.65)));
    const tt = lerp(leaf.tint[0], leaf.tint[1], rng()), tint = [tt, tt * rng.range(0.96, 1.02), tt * rng.range(0.9, 1.0)];
    const ao = aoAt(sk, p0) * rng.range(0.9, 1.0), key = windKey(clamp(b.wind + 0.3, 0, 1), 4, b.phase + i * 37);
    const hb = V.mul(a, h / 2), wb = V.mul(bV, w / 2), f = FLAG_DOUBLE_SIDED;
    const i0 = mb.vert(V.sub(V.sub(c, wb), hb), vn, [u0, v1], slot, f, tint, ao, key);
    const i1 = mb.vert(V.sub(V.add(c, wb), hb), vn, [u1, v1], slot, f, tint, ao, key);
    const i2 = mb.vert(V.add(V.add(c, wb), hb), vn, [u1, v0], slot, f, tint, ao, key);
    const i3 = mb.vert(V.add(V.sub(c, wb), hb), vn, [u0, v0], slot, f, tint, ao, key);
    mb.idx.push(i0, i1, i2, i0, i2, i3);
  }
  mb.endSub();
}

function buildMeshes(arch, sk, seed) {
  const lod = arch.lod, leaf = arch.leaf, near = Array.from({ length: NEAR_CELLS }, (_, i) => i), far = [12, 13, 14, 15];
  const size0 = (r) => lerp(leaf.card0_m[0], leaf.card0_m[1], r()), size1 = (r) => leaf.card1_m * r.range(0.8, 1.15);
  const make = (kind) => {
    const mb = new MeshBuilder(), rng = makeRng(seed + '/cards/' + kind);
    if (kind === 'lod1') {
      addWood(mb, arch, sk, { maxLevel: 1, radialScale: 0.55, minRadial: 4, pointStride: 2 });
      addCards(mb, arch, sk, { count: lod.leaf_cards1, cells: far, size: size1, minLevel: 1, spread: leaf.card1_m * 0.3 }, rng);
    } else {
      addWood(mb, arch, sk, { maxLevel: 9, radialScale: 1, minRadial: 3, pointStride: 1 });
      const n = kind === 'imp' ? Math.round(lod.leaf_cards0 * 1.5) : lod.leaf_cards0;
      addCards(mb, arch, sk, { count: n, cells: near, size: size0, minLevel: leaf.min_level, spread: leaf.spread_m }, rng);
    }
    return mb.finish();
  };
  return { lod0: make('lod0'), lod1: make('lod1'), impostor: make('imp') };
}

// ---------------------------------------------------------------- VT36 file
const VT36_HEADER = 128;
function octEncode(n) {
  const l = Math.abs(n[0]) + Math.abs(n[1]) + Math.abs(n[2]) || 1;
  let x = n[0] / l, y = n[1] / l;
  if (n[2] < 0) { const ox = (1 - Math.abs(y)) * (x >= 0 ? 1 : -1), oy = (1 - Math.abs(x)) * (y >= 0 ? 1 : -1); x = ox; y = oy; }
  return [Math.round(clamp(x, -1, 1) * 32767), Math.round(clamp(y, -1, 1) * 32767)];
}
function packVt36(mesh) {
  const n = mesh.count, ni = mesh.idx.length, big = n > 65535, ib = ni * (big ? 4 : 2);
  const total = VT36_HEADER + n * 36 + ib + ((4 - (ib % 4)) % 4);
  const buf = Buffer.alloc(total), dv = new DataView(buf.buffer, buf.byteOffset, total);
  buf.write('VT36', 0, 'ascii'); dv.setUint32(4, 1, true); dv.setUint32(8, n, true); dv.setUint32(12, ni, true); dv.setUint32(16, 36, true); dv.setUint32(20, big ? 32 : 16, true);
  const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let i = 0; i < n; i++) for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], mesh.pos[i * 3 + k]); mx[k] = Math.max(mx[k], mesh.pos[i * 3 + k]); }
  for (let k = 0; k < 3; k++) { dv.setFloat32(24 + k * 4, mn[k], true); dv.setFloat32(36 + k * 4, mx[k], true); }
  dv.setUint32(48, mesh.subs.length, true);
  mesh.subs.forEach((s, i) => { dv.setUint32(52 + i * 12, s.slot, true); dv.setUint32(56 + i * 12, s.first, true); dv.setUint32(60 + i * 12, s.count, true); });
  let o = VT36_HEADER;
  for (let i = 0; i < n; i++, o += 36) {
    for (let k = 0; k < 3; k++) dv.setFloat32(o + k * 4, mesh.pos[i * 3 + k], true);
    const [ox, oy] = octEncode([mesh.nrm[i * 3], mesh.nrm[i * 3 + 1], mesh.nrm[i * 3 + 2]]);
    dv.setInt16(o + 12, ox, true); dv.setInt16(o + 14, oy, true);
    dv.setFloat32(o + 16, mesh.uv[i * 2], true); dv.setFloat32(o + 20, mesh.uv[i * 2 + 1], true);
    dv.setUint16(o + 24, mesh.slot[i], true); dv.setUint16(o + 26, mesh.flags[i], true);
    for (let k = 0; k < 4; k++) buf[o + 28 + k] = mesh.tint[i * 4 + k];
    dv.setUint32(o + 32, mesh.key[i], true);
  }
  for (let i = 0; i < ni; i++) { if (big) dv.setUint32(o + i * 4, mesh.idx[i], true); else dv.setUint16(o + i * 2, mesh.idx[i], true); }
  return { buf, bounds: { min: mn, max: mx } };
}
function verifyVt36(buf, expect) { // self-check: re-parse the file we just wrote
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.length);
  if (buf.toString('ascii', 0, 4) !== 'VT36') throw new Error('bad magic');
  const n = dv.getUint32(8, true), ni = dv.getUint32(12, true), big = dv.getUint32(20, true) === 32;
  if (n !== expect.count || ni !== expect.idx.length || dv.getUint32(16, true) !== 36) throw new Error('header mismatch');
  const io = VT36_HEADER + n * 36;
  if (buf.length < io + ni * (big ? 4 : 2)) throw new Error('file too short');
  for (let i = 0; i < ni; i++) if ((big ? dv.getUint32(io + i * 4, true) : dv.getUint16(io + i * 2, true)) >= n) throw new Error('index out of range');
  if (ni % 3 !== 0) throw new Error('index count is not a multiple of 3');
  let covered = 0; for (let i = 0; i < dv.getUint32(48, true); i++) covered += dv.getUint32(60 + i * 12, true);
  if (covered !== ni) throw new Error('submesh ranges do not cover the index buffer');
}

// ---------------------------------------------------------------- bark colour (also drives impostors and previews)
function makeBark(arch, seed) {
  const b = arch.bark, base = hex(b.base), dark = hex(b.dark), light = hex(b.light), s = hashStr(seed) & 0xffff;
  const upper = b.upper ? { c: hex(b.upper.color), l: hex(b.upper.light) } : null, fis = b.fissure ? hex(b.fissure) : null, H = arch.ref_height_m;
  return (u, v, y) => {
    if (b.pattern === 'birch') {
      let c = mixc(base, light, noise2(u * 3, v * 3, s) * 0.6);
      const len = noise2(u * 2.2, v * 11, s + 3), dash = len > 0.66 ? smooth(0.66, 0.74, len) : 0;
      c = mixc(c, dark, dash * 0.9);
      const low = 1 - smooth(b.fissure_height_m * 0.6, b.fissure_height_m, y);
      if (low > 0) { const f = fbm(u * 6, v * 1.2, s + 9); c = mixc(c, mixc(fis, dark, f), low * 0.9); }
      return c;
    }
    const f = fbm(u * b.freq[0], v * b.freq[1], s), ridge = Math.pow(1 - Math.abs(2 * f - 1), b.contrast);
    let c = mixc(mixc(dark, base, smooth(0.2, 0.75, ridge)), light, smooth(0.7, 0.98, ridge) * 0.7);
    if (b.pattern === 'plates') { const pl = noise2(u * 3.5, v * 0.7, s + 5); c = mixc(c, light, smooth(0.6, 0.85, pl) * 0.25); }
    if (upper) { const t = smooth(b.upper.from_frac * H, b.upper.from_frac * H + H * 0.12, y); c = mixc(c, mixc(upper.c, upper.l, noise2(u * 5, v * 1.5, s + 2)), t * 0.95); }
    return c;
  };
}

// ---------------------------------------------------------------- rasterizer (G-buffer)
function bilinear(atlas, u, v, out) {
  const N = atlas.size, x = clamp(u * N - 0.5, 0, N - 1), y = clamp(v * N - 0.5, 0, N - 1), x0 = Math.floor(x), y0 = Math.floor(y), x1 = Math.min(N - 1, x0 + 1), y1 = Math.min(N - 1, y0 + 1), fx = x - x0, fy = y - y0;
  const A = atlas.albedo;
  for (let k = 0; k < 4; k++) {
    out[k] = lerp(lerp(A[(y0 * N + x0) * 4 + k], A[(y0 * N + x1) * 4 + k], fx), lerp(A[(y1 * N + x0) * 4 + k], A[(y1 * N + x1) * 4 + k], fx), fy);
  }
}

function rasterize(mesh, ctx, g) {
  const { W, H, persp } = ctx, tex = [0, 0, 0, 0];
  const P = new Float64Array(mesh.count * 4);
  for (let i = 0; i < mesh.count; i++) {
    const q = ctx.project([mesh.pos[i * 3], mesh.pos[i * 3 + 1], mesh.pos[i * 3 + 2]]);
    P[i * 4] = q[0]; P[i * 4 + 1] = q[1]; P[i * 4 + 2] = q[2]; P[i * 4 + 3] = q[3];
  }
  for (let t = 0; t < mesh.idx.length; t += 3) {
    const i0 = mesh.idx[t], i1 = mesh.idx[t + 1], i2 = mesh.idx[t + 2];
    const x0 = P[i0 * 4], y0 = P[i0 * 4 + 1], x1 = P[i1 * 4], y1 = P[i1 * 4 + 1], x2 = P[i2 * 4], y2 = P[i2 * 4 + 1];
    const area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
    if (Math.abs(area) < 1e-9) continue;
    const minX = Math.max(0, Math.floor(Math.min(x0, x1, x2))), maxX = Math.min(W - 1, Math.ceil(Math.max(x0, x1, x2)));
    const minY = Math.max(0, Math.floor(Math.min(y0, y1, y2))), maxY = Math.min(H - 1, Math.ceil(Math.max(y0, y1, y2)));
    if (minX > maxX || minY > maxY) continue;
    const slot = mesh.slot[i0], flags = mesh.flags[i0], inv = 1 / area;
    const d0 = P[i0 * 4 + 2], d1 = P[i1 * 4 + 2], d2 = P[i2 * 4 + 2], w0i = P[i0 * 4 + 3], w1i = P[i1 * 4 + 3], w2i = P[i2 * 4 + 3];
    for (let y = minY; y <= maxY; y++) for (let x = minX; x <= maxX; x++) {
      const px = x + 0.5, py = y + 0.5;
      let b0 = ((x1 - px) * (y2 - py) - (x2 - px) * (y1 - py)) * inv, b1 = ((x2 - px) * (y0 - py) - (x0 - px) * (y2 - py)) * inv, b2 = 1 - b0 - b1;
      if (b0 < 0 || b1 < 0 || b2 < 0) continue;
      let z;
      if (persp) { const iw = b0 * w0i + b1 * w1i + b2 * w2i; z = -1 / iw; b0 *= w0i / iw; b1 *= w1i / iw; b2 = 1 - b0 - b1; }
      else z = b0 * d0 + b1 * d1 + b2 * d2;
      const pi = y * W + x;
      if (z <= g.z[pi]) continue;
      const at = (arr, k, c) => arr[i0 * c + k] * b0 + arr[i1 * c + k] * b1 + arr[i2 * c + k] * b2;
      const u = at(mesh.uv, 0, 2), v = at(mesh.uv, 1, 2), py3 = at(mesh.pos, 1, 3);
      const ti = (arr, k) => (arr[i0 * 4 + k] * b0 + arr[i1 * 4 + k] * b1 + arr[i2 * 4 + k] * b2) / 255;
      let r, gg, bb;
      if (slot === 54) { const c = ctx.bark(u, v, py3); r = c[0] * ti(mesh.tint, 0); gg = c[1] * ti(mesh.tint, 1); bb = c[2] * ti(mesh.tint, 2); }
      else if (slot === SLOT_GROUND) { const c = 60 + 30 * noise2(at(mesh.pos, 0, 3) * 0.6, at(mesh.pos, 2, 3) * 0.6, 5); r = c * 0.8; gg = c * 1.1; bb = c * 0.6; }
      else {
        bilinear(ctx.atlas, u, v, tex);
        if (tex[3] < 128) continue;
        r = tex[0] * ti(mesh.tint, 0); gg = tex[1] * ti(mesh.tint, 1); bb = tex[2] * ti(mesh.tint, 2);
      }
      let nx = at(mesh.nrm, 0, 3), ny = at(mesh.nrm, 1, 3), nz = at(mesh.nrm, 2, 3);
      const nl = Math.hypot(nx, ny, nz) || 1; nx /= nl; ny /= nl; nz /= nl;
      if (flags & FLAG_DOUBLE_SIDED && nx * ctx.toCam[0] + ny * ctx.toCam[1] + nz * ctx.toCam[2] < 0) { nx = -nx; ny = -ny; nz = -nz; }
      const ao = ti(mesh.tint, 3);
      g.z[pi] = z; g.hit[pi] = 1;
      g.alb[pi * 3] = r; g.alb[pi * 3 + 1] = gg; g.alb[pi * 3 + 2] = bb; g.nrm[pi * 3] = nx; g.nrm[pi * 3 + 1] = ny; g.nrm[pi * 3 + 2] = nz; g.ao[pi] = ao;
    }
  }
}
const newG = (W, H) => ({ z: new Float32Array(W * H).fill(-Infinity), hit: new Uint8Array(W * H), alb: new Float32Array(W * H * 3), nrm: new Float32Array(W * H * 3), ao: new Float32Array(W * H) });

// ---------------------------------------------------------------- impostor atlas
function octDecodeY(u, v) { // octahedral map with +Y as the pole, so the horizon rings stay compact
  let x = u, z = v; const y = 1 - Math.abs(u) - Math.abs(v);
  if (y < 0) { x = (1 - Math.abs(v)) * (u >= 0 ? 1 : -1); z = (1 - Math.abs(u)) * (v >= 0 ? 1 : -1); }
  return V.norm([x, y, z]);
}
function bakeImpostor(mesh, atlas, bark, cfg) {
  const A = cfg.atlas, N = A.impostor_size, G = A.impostor_grid, C = N / G, ss = A.impostor_supersample, SW = C * ss;
  const mn = [1e9, 1e9, 1e9], mx = [-1e9, -1e9, -1e9];
  for (let i = 0; i < mesh.count; i++) for (let k = 0; k < 3; k++) { mn[k] = Math.min(mn[k], mesh.pos[i * 3 + k]); mx[k] = Math.max(mx[k], mesh.pos[i * 3 + k]); }
  const center = [(mn[0] + mx[0]) / 2, (mn[1] + mx[1]) / 2, (mn[2] + mx[2]) / 2];
  let R = 0; for (let i = 0; i < mesh.count; i++) R = Math.max(R, Math.hypot(mesh.pos[i * 3] - center[0], mesh.pos[i * 3 + 1] - center[1], mesh.pos[i * 3 + 2] - center[2]));
  R *= 1.02;
  const color = new Uint8Array(N * N * 4), nd = new Uint8Array(N * N * 4);
  for (let j = 0; j < G; j++) for (let i = 0; i < G; i++) {
    const d = octDecodeY(((i + 0.5) / G) * 2 - 1, ((j + 0.5) / G) * 2 - 1), f = V.mul(d, -1);
    const up0 = Math.abs(d[1]) > 0.9999 ? [0, 0, -1] : [0, 1, 0], right = V.norm(V.cross(f, up0)), up = V.cross(right, f);
    const ctx = {
      W: SW, H: SW, persp: false, atlas, bark, toCam: d,
      project: (p) => { const q = V.sub(p, center); return [(V.dot(q, right) / R * 0.5 + 0.5) * SW, (0.5 - V.dot(q, up) / R * 0.5) * SW, V.dot(q, d), 1]; },
    };
    const g = newG(SW, SW);
    rasterize(mesh, ctx, g);
    for (let y = 0; y < C; y++) for (let x = 0; x < C; x++) {
      let n = 0, r = 0, gg = 0, b = 0, nx = 0, ny = 0, nz = 0, dz = 0;
      for (let sy = 0; sy < ss; sy++) for (let sx = 0; sx < ss; sx++) {
        const pi = (y * ss + sy) * SW + x * ss + sx;
        if (!g.hit[pi]) continue;
        const ao = lerp(0.72, 1, g.ao[pi]);
        n++; r += g.alb[pi * 3] * ao; gg += g.alb[pi * 3 + 1] * ao; b += g.alb[pi * 3 + 2] * ao;
        nx += g.nrm[pi * 3]; ny += g.nrm[pi * 3 + 1]; nz += g.nrm[pi * 3 + 2]; dz += (R - g.z[pi]) / (2 * R);
      }
      const o = ((j * C + y) * N + i * C + x) * 4;
      if (!n) { nd[o] = 128; nd[o + 1] = 255; nd[o + 2] = 128; nd[o + 3] = 255; continue; }
      const nl = Math.hypot(nx, ny, nz) || 1;
      color[o] = clamp(Math.round(r / n), 0, 255); color[o + 1] = clamp(Math.round(gg / n), 0, 255); color[o + 2] = clamp(Math.round(b / n), 0, 255); color[o + 3] = Math.round(255 * n / (ss * ss));
      nd[o] = Math.round((nx / nl * 0.5 + 0.5) * 255); nd[o + 1] = Math.round((ny / nl * 0.5 + 0.5) * 255); nd[o + 2] = Math.round((nz / nl * 0.5 + 0.5) * 255); nd[o + 3] = clamp(Math.round(dz / n * 255), 0, 255);
    }
  }
  // dilate colour into the transparent texels (3 px) so bilinear taps never pull in black
  for (let pass = 0; pass < 3; pass++) {
    const src = Uint8Array.from(color);
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const o = (y * N + x) * 4; if (src[o + 3] > 0) continue;
      let r = 0, gg = 0, b = 0, n = 0;
      for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) {
        const xx = x + dx, yy = y + dy; if (xx < 0 || yy < 0 || xx >= N || yy >= N || Math.floor(xx / C) !== Math.floor(x / C) || Math.floor(yy / C) !== Math.floor(y / C)) continue;
        const q = (yy * N + xx) * 4; if (src[q + 3] > 0) { r += src[q]; gg += src[q + 1]; b += src[q + 2]; n++; }
      }
      if (n) { color[o] = Math.round(r / n); color[o + 1] = Math.round(gg / n); color[o + 2] = Math.round(b / n); }
    }
  }
  return { color, nd, size: N, center, radius: R };
}

// ---------------------------------------------------------------- lit preview
function renderLit(mesh, atlas, bark, arch, cfg, dist, camTarget, W, H, ss) {
  const az = 0.62, el = 0.12, dirTo = [Math.sin(az) * Math.cos(el), Math.sin(el), Math.cos(az) * Math.cos(el)], fov = 0.5;
  const eye = V.add(camTarget, V.mul(dirTo, dist)), f = V.norm(V.sub(camTarget, eye)), right = V.norm(V.cross(f, [0, 1, 0])), up = V.cross(right, f);
  const SW = W * ss, SH = H * ss, focal = SH / 2 / Math.tan(fov / 2);
  const ctx = {
    W: SW, H: SH, persp: true, atlas, bark, toCam: V.mul(f, -1),
    project: (p) => { const q = V.sub(p, eye), zc = V.dot(q, f); return [SW / 2 + V.dot(q, right) / zc * focal, SH / 2 - V.dot(q, up) / zc * focal, zc, 1 / zc]; },
  };
  const g = newG(SW, SH);
  const gm = new MeshBuilder(), gs = dist * 0.6;
  const gv = [[-gs, 0, -gs], [gs, 0, -gs], [gs, 0, gs], [-gs, 0, gs]].map((p) => gm.vert(p, [0, 1, 0], [0, 0], SLOT_GROUND, 0, [1, 1, 1], 1, 0));
  gm.idx.push(gv[0], gv[2], gv[1], gv[0], gv[3], gv[2]);
  rasterize(gm.finish(), ctx, g); rasterize(mesh, ctx, g);
  const sun = V.norm([0.5, 0.75, 0.35]), out = new Uint8Array(W * H * 4), lin = (c) => Math.pow(c / 255, 2.2);
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    let r = 0, gg = 0, b = 0;
    for (let sy = 0; sy < ss; sy++) for (let sx = 0; sx < ss; sx++) {
      const pi = (y * ss + sy) * SW + x * ss + sx;
      if (!g.hit[pi]) { const t = (y * ss + sy) / SH; r += lerp(0.36, 0.72, t) ; gg += lerp(0.55, 0.82, t); b += lerp(0.85, 0.95, t); continue; }
      const n = [g.nrm[pi * 3], g.nrm[pi * 3 + 1], g.nrm[pi * 3 + 2]], ao = lerp(0.35, 1, g.ao[pi]);
      const amb = lerp(0.12, 0.38, n[1] * 0.5 + 0.5) * ao, dif = Math.max(0, V.dot(n, sun)) * (0.45 + 0.55 * ao);
      for (let k = 0; k < 3; k++) {
        const a = lin(g.alb[pi * 3 + k]), lightC = amb * [0.85, 0.95, 1.1][k] + dif * [1.55, 1.4, 1.15][k] * 0.8;
        const v = Math.pow(clamp(a * lightC * 1.9, 0, 1), 1 / 2.2);
        if (k === 0) r += v; else if (k === 1) gg += v; else b += v;
      }
    }
    const o = (y * W + x) * 4, inv = 255 / (ss * ss);
    out[o] = clamp(Math.round(r * inv), 0, 255); out[o + 1] = clamp(Math.round(gg * inv), 0, 255); out[o + 2] = clamp(Math.round(b * inv), 0, 255); out[o + 3] = 255;
  }
  return out;
}
function blit(dst, DW, src, SW, SH, ox, oy, scale) { // box-filter downscale (scale is an integer divisor) over a solid backdrop
  for (let y = 0; y < SH / scale; y++) for (let x = 0; x < SW / scale; x++) {
    let r = 0, g = 0, b = 0;
    for (let sy = 0; sy < scale; sy++) for (let sx = 0; sx < scale; sx++) {
      const q = ((y * scale + sy) * SW + x * scale + sx) * 4, a = src[q + 3] / 255, bg = 90;
      r += src[q] * a + bg * (1 - a); g += src[q + 1] * a + bg * (1 - a); b += src[q + 2] * a + bg * (1 - a);
    }
    const o = ((oy + y) * DW + ox + x) * 4, k = scale * scale;
    dst[o] = Math.round(r / k); dst[o + 1] = Math.round(g / k); dst[o + 2] = Math.round(b / k); dst[o + 3] = 255;
  }
}
function previewSheet(arch, cfg, atlas, meshes, bark, imp) {
  const P = cfg.preview, W = P.width, H = P.height, SIDE = 512, TW = W * 2 + SIDE, buf = new Uint8Array(TW * H * 4).fill(255);
  const target = [0, arch.ref_height_m * 0.46, 0], dist = arch.ref_height_m * 0.62 / Math.tan(0.25) + arch.ref_crown_radius_m;
  const a = renderLit(meshes.lod0, atlas, bark, arch, cfg, dist, target, W, H, P.supersample);
  const b = renderLit(meshes.lod1, atlas, bark, arch, cfg, dist, target, W, H, P.supersample);
  buf.set(a.subarray(0, W * H * 4).length === W * H * 4 ? [] : []); // (no-op, keeps linters quiet)
  for (let y = 0; y < H; y++) { buf.set(a.subarray(y * W * 4, (y + 1) * W * 4), y * TW * 4); buf.set(b.subarray(y * W * 4, (y + 1) * W * 4), (y * TW + W) * 4); }
  blit(buf, TW, atlas.albedo, atlas.size, atlas.size, W * 2, 0, atlas.size / SIDE);
  blit(buf, TW, imp.color, imp.size, imp.size, W * 2, SIDE, imp.size / SIDE);
  return { w: TW, h: H, rgba: buf };
}

// ---------------------------------------------------------------- bake orchestration
function loadConfig(file) {
  const cfg = JSON.parse(fs.readFileSync(file, 'utf8'));
  const crowns = JSON.parse(fs.readFileSync(path.resolve(REPO, cfg.crowns_config), 'utf8'));
  for (const [id, a] of Object.entries(cfg.archetypes)) {
    if (crowns.archetypes[id] !== a.name) throw new Error(`archetype ${id} is "${a.name}" here but "${crowns.archetypes[id]}" in ${cfg.crowns_config}`);
  }
  return cfg;
}

function bakeArchetype(cfg, id, opts) {
  const arch = cfg.archetypes[id], files = [], previews = [], info = { id: Number(id), name: arch.name, latin: arch.latin, common: arch.common, variants: [] };
  const atlas = bakeLeafAtlas(cfg, arch);
  const add = (name, kind, buf, extra = {}) => { files.push({ name, kind, buf }); return { path: name, bytes: buf.length, sha256: sha256(buf), ...extra }; };
  info.leaf_atlas = {
    albedo: add(`${arch.name}.leaf-albedo.png`, 'png', encodePng(atlas.size, atlas.size, atlas.albedo), { content_sha256: sha256(atlas.albedo), size: atlas.size, grid: atlas.grid }),
    nra: add(`${arch.name}.leaf-nra.png`, 'png', encodePng(atlas.size, atlas.size, atlas.nra), { content_sha256: sha256(atlas.nra), channels: 'R=normal.x G=normal.y B=roughness A=alpha' }),
  };
  for (let v = 0; v < arch.variants; v++) {
    const seed = `${arch.seed}/v${v}`, sk = growTree(arch, seed), meshes = buildMeshes(arch, sk, seed), bark = makeBark(arch, seed);
    const entry = { variant: v, seed, ref_height_m: arch.ref_height_m, ref_crown_radius_m: arch.ref_crown_radius_m, lod: {} };
    for (const [key, m, budget] of [['lod0', meshes.lod0, arch.lod.lod0_tri_budget], ['lod1', meshes.lod1, arch.lod.lod1_tri_budget]]) {
      const packed = packVt36(m); verifyVt36(packed.buf, m);
      const tris = m.idx.length / 3;
      if (tris > budget) throw new Error(`${arch.name} v${v} ${key}: ${tris} triangles exceed the ${budget} budget`);
      entry.lod[key] = add(`${arch.name}.v${v}.${key}.vt36`, 'vt36', packed.buf, {
        vertices: m.count, triangles: tris, triangle_budget: budget, bounds: packed.bounds, content_sha256: sha256(packed.buf),
        submeshes: m.subs.map((s) => ({ slot: s.slot, first_index: s.first, index_count: s.count })),
      });
    }
    const imp = bakeImpostor(meshes.impostor, atlas, bark, cfg);
    entry.impostor = {
      grid: cfg.atlas.impostor_grid, size: imp.size, center: imp.center.map((x) => +x.toFixed(4)), radius: +imp.radius.toFixed(4), mapping: 'octahedral, +Y pole, cell (i,j) from ((i+.5)/8*2-1, (j+.5)/8*2-1); ortho view looks at center from direction d, framing +-radius',
      color: add(`${arch.name}.v${v}.impostor-color.png`, 'png', encodePng(imp.size, imp.size, imp.color), { content_sha256: sha256(imp.color), channels: 'RGB=albedo A=coverage' }),
      normal_depth: add(`${arch.name}.v${v}.impostor-nd.png`, 'png', encodePng(imp.size, imp.size, imp.nd), { content_sha256: sha256(imp.nd), channels: 'RGB=world normal*0.5+0.5 A=depth (0 near, 1 far, over 2*radius)' }),
    };
    info.variants.push(entry);
    if (opts.preview && v === 0) {
      const sheet = previewSheet(arch, cfg, atlas, meshes, bark, imp);
      previews.push({ name: `${arch.name}.preview.png`, buf: encodePng(sheet.w, sheet.h, sheet.rgba) });
    }
  }
  return { info, files, previews };
}

function parseArgs(argv) {
  const o = { out: null, species: null, seedCheck: false, preview: null, config: path.join(REPO, 'configs', 'vilnius-tree-archetypes.json') };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--out') o.out = argv[++i];
    else if (a === '--species') o.species = argv[++i].split(',');
    else if (a === '--seed-check') o.seedCheck = true;
    else if (a === '--preview-dir') o.preview = argv[++i];
    else if (a === '--config') o.config = argv[++i];
    else if (a === '--offline' || a === '--force') { /* accepted so `./city render-assets trees` can pass them */ }
    else if (a === '--cache') i++;
    else if (a === '--help' || a === '-h') { console.log('usage: bake-trees.mjs [--out DIR] [--species pine,oak] [--seed-check] [--preview-dir DIR] [--config FILE]'); process.exit(0); }
    else throw new Error(`unknown argument ${a}`);
  }
  return o;
}

function bakeAll(cfg, o) {
  const ids = Object.keys(cfg.archetypes).filter((id) => !o.species || o.species.includes(cfg.archetypes[id].name) || o.species.includes(id));
  if (!ids.length) throw new Error('no archetype matches --species');
  return ids.map((id) => bakeArchetype(cfg, id, { preview: !!o.preview }));
}

function main() {
  const o = parseArgs(process.argv.slice(2)), cfg = loadConfig(o.config);
  if (o.seedCheck) {
    const t0 = Date.now(), a = bakeAll(cfg, o), b = bakeAll(cfg, o);
    let bad = 0, n = 0;
    a.forEach((r, i) => r.files.forEach((f, k) => { n++; if (sha256(f.buf) !== sha256(b[i].files[k].buf)) { bad++; console.error(`MISMATCH ${f.name}`); } }));
    const hashes = new Set(a.flatMap((r) => r.files.map((f) => sha256(f.buf)))), distinct = hashes.size === n;
    for (const r of a) { const v = r.info.variants; if (v.length > 1 && v[0].lod.lod0.sha256 === v[1].lod.lod0.sha256) { bad++; console.error(`variants of ${r.info.name} are identical`); } }
    console.log(`seed-check: ${n} files across ${a.length} archetypes, ${bad} problems, ${distinct ? 'all' : 'not all'} distinct, ${((Date.now() - t0) / 1000).toFixed(1)} s`);
    process.exit(bad ? 1 : 0);
  }
  const cache = process.env.CITY_CACHE || path.join(process.env.XDG_DATA_HOME || path.join(os.homedir(), '.local', 'share'), 'vilnius-tycoon', 'sources');
  const out = path.resolve(o.out || path.join(cache, 'render-assets', 'trees'));
  fs.mkdirSync(out, { recursive: true });
  const results = bakeAll(cfg, o), manifest = { version: 1, kind: 'tree-archetype-bake', config_sha256: sha256(fs.readFileSync(o.config)), vertex_format: 'VT36', files_header_bytes: VT36_HEADER, wind_key: 'featureKey bits 0-7 bend weight, 8-15 branch level (0 trunk .. 3, 4 leaf card), 16-31 phase', archetypes: {}, totals: { files: 0, bytes: 0 } };
  for (const r of results) {
    for (const f of r.files) { fs.writeFileSync(path.join(out, f.name), f.buf); manifest.totals.files++; manifest.totals.bytes += f.buf.length; }
    manifest.archetypes[r.info.id] = r.info;
    if (o.preview) { fs.mkdirSync(o.preview, { recursive: true }); for (const p of r.previews) fs.writeFileSync(path.join(o.preview, p.name), p.buf); }
  }
  fs.writeFileSync(path.join(out, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
  console.log(`baked ${results.length} archetypes, ${manifest.totals.files} files, ${manifest.totals.bytes} bytes -> ${out}`);
  for (const r of results) for (const v of r.info.variants) console.log(`${r.info.name} v${v.variant}: lod0 ${v.lod.lod0.triangles} tris ${v.lod.lod0.bytes} B, lod1 ${v.lod.lod1.triangles} tris ${v.lod.lod1.bytes} B, impostor ${v.impostor.color.bytes + v.impostor.normal_depth.bytes} B`);
}

main();
