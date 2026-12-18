# Tree archetype baker

`bake-trees.mjs` builds the eight Lithuanian tree archetypes the city renders: Scots pine, Norway spruce, silver birch, small-leaved linden, English oak, Norway maple, willow and poplar. It has no dependencies, no `Math.random` and no clock. The same config and seeds give the same bytes.

Archetype ids 1 to 8 match `configs/vilnius-tree-crowns.json`. Species settings live in `configs/vilnius-tree-archetypes.json`.

## Run

```
node harness/trees/bake-trees.mjs                    # all species into $CITY_CACHE/render-assets/trees
node harness/trees/bake-trees.mjs --out DIR          # other output directory
node harness/trees/bake-trees.mjs --species pine,oak # subset (names or ids)
node harness/trees/bake-trees.mjs --preview-dir DIR  # also write preview PNGs
node harness/trees/bake-trees.mjs --seed-check       # bake twice, compare every hash
```

Without `$CITY_CACHE` the output goes to `~/.local/share/vilnius-tycoon/sources/render-assets/trees`.

A full bake takes about 2.5 minutes. `--seed-check` takes about twice that. Run both on a leased fleet host (`dev-hosts pick --size cpu`), not on `yiin-lt`.

Never commit the output. It is about 120 MB.

## Output per species

Each species has two variants (seeds differ, so no two trees look the same).

- `<species>.v<N>.lod0.vt36`: near mesh. Wood plus leaf cards, wind-ready.
- `<species>.v<N>.lod1.vt36`: mid mesh. Wood plus large crown cards.
- `<species>.leaf-albedo.png` and `<species>.leaf-nra.png`: 4x4 leaf card atlas. Albedo with alpha, and normal/roughness/alpha. Cells 0 to 11 are close clusters. Cells 12 to 15 are large sprays for LOD1.
- `<species>.v<N>.impostor-color.png` and `<species>.v<N>.impostor-nd.png`: 8x8 octahedral impostor atlas for distant canopy. Colour with alpha, and normal with depth.
- `manifest.json`: every file with exact bytes and SHA-256, triangle counts and bounds, plus the config hash.

Triangle budgets are in the config. The baker fails if a mesh goes over its budget. It re-parses every VT36 file it writes.

## Vertex format

VT36 files use the shared WebGPU data contract (36-byte vertices). The wind key in `featureKey` packs bend weight in bits 0 to 7, branch level in bits 8 to 15 (0 trunk to 3, 4 leaf card) and phase in bits 16 to 31.

## Config

Per archetype: reference height and crown radius in metres, crown envelope, trunk and branch level presets, bark and leaf palettes, real leaf sizes, LOD budgets and card counts. The runtime scales an instance by crown height over `ref_height_m` and crown radius over `ref_crown_radius_m`.
