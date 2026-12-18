# Credits

Third-party material that the Vilnius render-assets pipeline fetches, builds or reads. Binary copies are not committed. The pipeline downloads them into `CITY_CACHE`. `configs/vilnius-materials.json` pins each source file by SHA-256.

## Texture scans (CC0)

CC0 needs no credit. We list the authors anyway.

### Poly Haven (CC0 1.0, <https://polyhaven.com/license>)

Textures by the Poly Haven contributors, <https://polyhaven.com>. Fetched at build time, never redistributed from this repository.

- `white_plaster_rough_01` (surf2k layer 0, lime plaster): <https://polyhaven.com/a/white_plaster_rough_01>
- `worn_plaster_wall` (surf2k layer 1, weathered plaster): <https://polyhaven.com/a/worn_plaster_wall>
- `clay_roof_tiles_02` (surf2k layer 2, clay roof tile): <https://polyhaven.com/a/clay_roof_tiles_02>
- `medieval_red_brick` (surf2k layer 3, Gothic brick): <https://polyhaven.com/a/medieval_red_brick>
- `concrete_panels` (surf2k layer 4, precast panel concrete): <https://polyhaven.com/a/concrete_panels>
- `pebble_embedded_concrete` (surf2k layer 5, pebble-dash): <https://polyhaven.com/a/pebble_embedded_concrete>
- `cobblestone_floor_04` (surf2k layer 6, granite setts): <https://polyhaven.com/a/cobblestone_floor_04>
- `granite_tile` (surf2k layer 7, granite slab): <https://polyhaven.com/a/granite_tile>
- `asphalt_02` (surf2k layer 8, asphalt): <https://polyhaven.com/a/asphalt_02>
- `concrete_pavers_02` (surf2k layer 9, concrete pavers): <https://polyhaven.com/a/concrete_pavers_02>
- `leafy_grass` (surf2k layer 10, grass): <https://polyhaven.com/a/leafy_grass>
- `granite_wall` (surf2k layer 11, embankment granite): <https://polyhaven.com/a/granite_wall>
- `yellow_plaster` (surf1k layer 0, yellow plaster): <https://polyhaven.com/a/yellow_plaster>
- `castle_brick_02_red` (surf1k layer 1, red castle brick): <https://polyhaven.com/a/castle_brick_02_red>
- `concrete_slab_wall` (surf1k layer 2, concrete slab wall): <https://polyhaven.com/a/concrete_slab_wall>
- `gravel_floor_02` (surf1k layer 5, gravel): <https://polyhaven.com/a/gravel_floor_02>
- `brown_mud_02` (surf1k layer 6, mud): <https://polyhaven.com/a/brown_mud_02>
- `forest_leaves_02` (surf1k layer 7, forest floor): <https://polyhaven.com/a/forest_leaves_02>
- `pine_bark` (surf1k layer 8, pine bark): <https://polyhaven.com/a/pine_bark>
- `bark_brown_02` (surf1k layer 11, linden and maple bark): <https://polyhaven.com/a/bark_brown_02>
- `bark_willow` (surf1k layer 12, willow bark): <https://polyhaven.com/a/bark_willow>
- `cobblestone_square` (surf1k layer 13, cobblestone square): <https://polyhaven.com/a/cobblestone_square>
- `road_damaged` (surf1k layer 14, damaged asphalt): <https://polyhaven.com/a/road_damaged>

### ambientCG (CC0 1.0 Universal, <https://docs.ambientcg.com/license/>)

Materials by Lennart Demes and the ambientCG contributors, <https://ambientcg.com>.

- `Metal047A` (surf1k layer 3, copper (micro-normal)): <https://ambientcg.com/view?id=Metal047A>
- `Metal057A` (surf1k layer 4, zinc (micro-normal)): <https://ambientcg.com/view?id=Metal057A>
- `Bark014` (surf1k layer 9, fir bark): <https://ambientcg.com/view?id=Bark014>
- `Bark012` (surf1k layer 10, oak bark): <https://ambientcg.com/view?id=Bark012>
- `Granite004A` (surf1k layer 15, granite wall): <https://ambientcg.com/view?id=Granite004A>

Planned for the leaf, needle and tree-bark atlases (beads P4-03 and P3-05), same licence and same pipeline: ambientCG `LeafSet016`, `LeafSet027`, `LeafSet019`, `LeafSet023`, `LeafSet024`, `PineNeedles001`. Poly Haven `pine_tree_01` and `fir_tree_01` serve as visual bake references only.

## Tools

- **EZ-Tree** by Daniel Greenheck, MIT licence. Generates the tree skeletons for the impostor bake. <https://github.com/dgreenheck/ez-tree>
- **cdmx-eagle** by nim442, MIT licence. Reference renderer for the visual quality bar and for the WebGPU techniques this project studies. <https://github.com/nim442/cdmx-eagle>
- **KTX-Software 4.4.2** by The Khronos Group (`ktx create`), a build-host encoder only. It ships several licence files, none ships to players. <https://github.com/KhronosGroup/KTX-Software>
- **Basis Universal** by Binomial LLC, Apache-2.0. The transcoder that turns the KTX2 arrays into BC7 in the browser. <https://github.com/BinomialLLC/basis_universal>

## Lithuanian datasets

Terms are summarised from `docs/PUBLIC-DATA-TERMS.md`. Where a layer states no licence, we say so. We make no claim beyond what the source states.

- **Medžių lajos (`Medziu_lajos`) tree crowns and trunks**, Vilnius city GIS (opencity.idvilnius.lt). The service carries no licence text. The city portal FAQ grants CC BY 4.0 for portal datasets. <https://opencity.idvilnius.lt/gis/rest/services/Aplinka/Medziu_lajos/MapServer>
- **Tree inventory, layer 117 (`Zaliasis_Vilnius_public`)**, Vilnius city GIS. Covered by the same portal FAQ finding. <https://gis.vplanas.lt/arcgis/rest/services/Interaktyvus_zemelapis2/Zaliasis_Vilnius_public/MapServer/117>
- **Pastatai_3D, Vilnius_mesh_2022, Orto_2024_LKS, Naktinis_orto and heritage layers**, Vilnius city GIS. Licence text per layer not yet read. <https://opencity.idvilnius.lt/gis/rest/services>
- **ORT10LT orthophoto and Lidar_DR_LT**, Nacionalinė žemės tarnyba (National Land Service). The owner saw CC BY on the order page. The version is unconfirmed.
- **Vilniaus apšvietimas street-lighting services**. The layers name no licence. Onward distribution is not established.
- **api.meteo.lt hydrology data**, Lietuvos hidrometeorologijos tarnyba (Lithuanian Hydrometeorological Service). CC BY-SA 4.0. Name the source when you show water levels. <https://api.meteo.lt/>
- **UETK water cadastre WFS**. A CC BY 4.0 resource covers lakes and reservoirs. River extracts are unconfirmed. <https://gis.biip.lt/qgisserver/uetk_geoportal>
- **National 1 m DTM (HNIT-Baltic)**. The item terms allow non-commercial use inside Esri ArcGIS only. Do not redistribute derived terrain without clearing this.
- **Mapzen Skadi terrain tiles**. Credits depend on the underlying source. <https://registry.opendata.aws/terrain-tiles/>
- **Heritage portal 3D models and measured drawings** (paveldas.vilnius.lt). Per-file terms not read. Direct requests returned 403, so none is used.

Map data from OpenStreetMap contributors (ODbL) is credited in `docs/PUBLIC-DATA-TERMS.md` and in the viewer.
