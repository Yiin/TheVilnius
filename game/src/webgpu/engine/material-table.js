// Material table (ARCH1 3.3, bead P3-04): the 64 MaterialSlot records in group 0 binding 5.
//
// contract.js fixes each slot's layer, procedural kind, weathering bits, emissive class and tint mix. This file
// adds what shaders/material.wgsl needs on top:
//   - tileMetres: the physical size of one texture repeat, from configs/vilnius-materials.json (the measured
//     scale of each source scan). The contract's round numbers only stand in for untextured slots.
//   - a 24-bit payload in MaterialSlot.pad, stored as an exact integer-valued float (0 decodes to defaults):
//       bits  0-3  metallic, n / 15
//       bits  4-7  dielectric F0, n * 0.01 (0 = 0.04)
//       bits  8-11 snow affinity, n / 15
//       bits 12-15 weathering strength, n / 15 (scales moss, streaks, soot, edge wear)
//       bits 16-19 family (FAMILY): procedural fallback look and texture projection
//       bits 20-23 window class (WINDOW): night window pattern and colour
//     material.wgsl reads it with u32(m.pad). A float, not a bitcast, so no payload can turn into a NaN or a
//     denormal on the way.
//
// createMaterialTable({device, textures}) owns the storage buffer. sync() repacks when the texture pack changes
// (a layer the loaded arrays lack falls back to procedural instead of sampling past the array).
// packMaterialTable() and resolveSlots() are pure, for tests.

import {MATERIAL_SLOTS, MATERIAL_TABLE_BYTES, LAYER, packMaterialTable as packContractTable} from './contract.js';

// tile_metres per tier and layer, copied from configs/vilnius-materials.json (tests/webgpu-material.test.js
// checks the copy). The browser bundle cannot read configs/, so the numbers live here.
export const TILE_METRES = Object.freeze({
  surf2k: Object.freeze([1.0, 1.8, 2.5, 2.0, 8.0, 2.6, 1.5, 2.3, 3.0, 2.0, 2.0, 1.9]),
  surf1k: Object.freeze([2.0, 1.5, 2.3, 0.5, 0.5, 2.0, 1.3, 3.0, 2.0, 1.2, 1.0, 1.0, 1.0, 1.0, 2.2, 0.6]),
});

// Mirrors the MATF_* constants in material.wgsl (the test checks both).
export const FAMILY = Object.freeze({
  GENERIC: 0, PLASTER: 1, BRICK: 2, CONCRETE: 3, RENDER: 4, ROOF_TILE: 5, METAL: 6, GLASS: 7,
  SETTS: 8, PAVING: 9, ASPHALT: 10, VEGETATION: 11, LOOSE: 12, TIMBER: 13, BARK: 14, STONE: 15,
});
// Families projected on the world XZ plane (paving and ground). The rest use a frame aligned with the wall or
// roof slope, so courses stay horizontal and roof tiles run down the slope.
export const GROUND_FAMILIES = Object.freeze([FAMILY.SETTS, FAMILY.PAVING, FAMILY.ASPHALT, FAMILY.VEGETATION, FAMILY.LOOSE]);

// Mirrors the WIN_* constants in material.wgsl.
export const WINDOW = Object.freeze({NONE: 0, RESIDENTIAL: 1, OFFICE: 2, HERITAGE: 3, PANEL: 4, INDUSTRIAL: 5});

const F = FAMILY;
const W = WINDOW;
const extra = (family, o = {}) => Object.freeze({family, metallic: o.metal ?? 0, spec: o.spec ?? 0,
  snow: o.snow ?? 0, weather: o.weather ?? 0, window: o.window ?? W.NONE});

// Per slot: family, window class, metallic, F0, snow affinity and weathering strength (all n / 15 except F0).
export const SLOT_EXTRAS = Object.freeze({
  1: extra(F.PLASTER, {window: W.HERITAGE, weather: 10, snow: 2}),
  2: extra(F.PLASTER, {window: W.HERITAGE, weather: 13, snow: 2}),
  3: extra(F.PLASTER, {window: W.RESIDENTIAL, weather: 8, snow: 2}),
  4: extra(F.BRICK, {window: W.HERITAGE, weather: 9, snow: 2}),
  5: extra(F.BRICK, {window: W.RESIDENTIAL, weather: 7, snow: 2}),
  6: extra(F.CONCRETE, {window: W.PANEL, weather: 10, snow: 2}),
  7: extra(F.RENDER, {window: W.PANEL, weather: 8, snow: 2}),
  8: extra(F.GLASS, {window: W.OFFICE, weather: 2}),
  9: extra(F.CONCRETE, {window: W.OFFICE, weather: 9, snow: 2}),
  10: extra(F.TIMBER, {window: W.RESIDENTIAL, weather: 9, snow: 2}),
  11: extra(F.METAL, {metal: 12, window: W.INDUSTRIAL, weather: 5, snow: 2}),
  16: extra(F.ROOF_TILE, {weather: 11, snow: 15}),
  17: extra(F.METAL, {metal: 15, weather: 12, snow: 13}),
  18: extra(F.METAL, {metal: 15, weather: 6, snow: 13}),
  19: extra(F.ASPHALT, {weather: 6, snow: 15}),
  20: extra(F.CONCRETE, {weather: 9, snow: 15}),
  24: extra(F.STONE, {window: W.HERITAGE, weather: 8, snow: 3, spec: 5}),
  25: extra(F.PLASTER, {window: W.HERITAGE, weather: 6, snow: 3}),
  26: extra(F.METAL, {metal: 15, weather: 12, snow: 10}),
  32: extra(F.ASPHALT, {weather: 8, snow: 7}),
  33: extra(F.SETTS, {weather: 9, snow: 9, spec: 5}),
  34: extra(F.PAVING, {weather: 7, snow: 9}),
  35: extra(F.PAVING, {weather: 5, snow: 9, spec: 5}),
  36: extra(F.VEGETATION, {weather: 4, snow: 15}),
  37: extra(F.LOOSE, {weather: 3, snow: 12}),
  38: extra(F.LOOSE, {weather: 3, snow: 10}),
  39: extra(F.LOOSE, {weather: 3, snow: 12}),
  40: extra(F.STONE, {weather: 12, snow: 6, spec: 5}),
  41: extra(F.LOOSE, {weather: 3, snow: 10}),
  54: extra(F.BARK, {weather: 6, snow: 3}),
  57: extra(F.GLASS),
  60: extra(F.METAL, {metal: 15}),
});

const NIBBLE = (n, name) => {
  if (!Number.isInteger(n) || n < 0 || n > 15) throw new Error(`material table: ${name} ${n} is not 0..15`);
  return n;
};

/** 24-bit payload for MaterialSlot.pad (see the header). */
export function packPayload(e) {
  return NIBBLE(e.metallic, 'metallic') | NIBBLE(e.spec, 'spec') << 4 | NIBBLE(e.snow, 'snow') << 8
    | NIBBLE(e.weather, 'weather') << 12 | NIBBLE(e.family, 'family') << 16 | NIBBLE(e.window, 'window') << 20;
}

/** Inverse of packPayload, with decoded physical values (mirrors matPayload in material.wgsl). */
export function unpackPayload(p) {
  const n = (shift) => (p >>> shift) & 0xf;
  return {metallic: n(0) / 15, f0: n(4) === 0 ? 0.04 : n(4) * 0.01, snow: n(8) / 15, weather: n(12) / 15,
    family: n(16), window: n(20)};
}

/**
 * Contract slots with physical tile scale and payload. layers: {surf2k, surf1k} array layer counts actually
 * loaded (default: the full manifest); a slot whose layer is missing becomes untextured.
 */
export function resolveSlots(slots = MATERIAL_SLOTS, layers = {surf2k: TILE_METRES.surf2k.length, surf1k: TILE_METRES.surf1k.length}) {
  return slots.map((s, i) => {
    let layer = s.layer;
    let tileMetres = s.tileMetres;
    if (!(layer & (LAYER.UNTEXTURED | LAYER.PASS_ARRAY))) {
      const tier = layer & LAYER.TIER_1K ? 'surf1k' : 'surf2k';
      const index = layer & LAYER.INDEX_MASK;
      // Bark slot 54 samples base layer + species 0..4, so it needs the whole bark range.
      const span = i === 54 ? 5 : 1;
      if (index + span > layers[tier]) layer |= LAYER.UNTEXTURED;
      else tileMetres = TILE_METRES[tier][index];
    }
    const e = SLOT_EXTRAS[i] ?? extra(F.GENERIC);
    return Object.freeze({...s, layer, tileMetres, ...e, pad: packPayload(e)});
  });
}

/** The 2048-byte table: the contract packing plus the payload in `pad`. */
export function packMaterialTable(resolved = resolveSlots()) {
  const buf = packContractTable(resolved);
  const dv = new DataView(buf);
  resolved.forEach((s, i) => dv.setFloat32(i * 32 + 28, s.pad, true));
  return buf;
}

// GPUBufferUsage bits (the global is browser-only).
const STORAGE = 0x80;
const COPY_DST = 0x8;

/**
 * GPU material table. textures: engine/textures.js instance (optional). Returns {buffer, slots, sync(), dispose()}.
 * Call sync() once per frame; it rewrites the buffer only when textures.version changes.
 */
export function createMaterialTable({device, textures = null}) {
  const buffer = device.createBuffer({label: 'vt:materials', size: MATERIAL_TABLE_BYTES, usage: STORAGE | COPY_DST});
  let version = -1;
  const table = {buffer, slots: resolveSlots(), sync, dispose: () => buffer.destroy?.()};
  function sync() {
    const v = textures?.version ?? 0;
    if (v === version) return false;
    version = v;
    const arrays = textures?.arrays;
    const loaded = textures && !textures.proceduralOnly && arrays
      ? {surf2k: Math.min(arrays.surf2kAlbedo.layers, arrays.surf2kNra.layers),
        surf1k: Math.min(arrays.surf1kAlbedo.layers, arrays.surf1kNra.layers)}
      : undefined;
    table.slots = resolveSlots(MATERIAL_SLOTS, loaded);
    device.queue.writeBuffer(buffer, 0, packMaterialTable(table.slots));
    return true;
  }
  sync();
  return table;
}
