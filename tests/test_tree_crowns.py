import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from harness import tree_crowns as tc
from harness.context import BuildContext

CONFIG = tc.load_config()
TABLE = tc.species_table(CONFIG)
FRAME = tc.frame_of(CONFIG)


def ring(x, z, half=2.0):
    """A square crown ring around metric (x, z), as lon/lat."""
    pts = [(x - half, z - half), (x + half, z - half), (x + half, z + half), (x - half, z + half), (x - half, z - half)]
    return [list(FRAME.unproject(*p)) for p in pts]


def feature(oid, x, z, rusis=207, height=12.0, **extra):
    attrs = dict(OBJECTID=oid, RUSIS=rusis, Lajos_aukstis=height, SHAPE_Area=16.0, BUKLE=1, SVARBUS=2, YRA=1,
                 INV_globalid="", Pagrindo_altitude=0)
    attrs.update(extra)
    return dict(attributes=attrs, geometry=dict(rings=[ring(x, z)]))


class SpeciesTest(unittest.TestCase):
    def test_core_species_map_to_distinct_archetypes(self):
        names = {a: n for a, n in CONFIG["archetypes"].items()}
        for code, name in [(207, "pine"), (9, "pine"), (8, "spruce"), (202, "birch"), (2, "birch"), (201, "linden"),
                           (205, "oak"), (3, "maple"), (4, "maple"), (209, "willow"), (208, "poplar"), (13, "poplar")]:
            self.assertEqual(names[str(tc.archetype_of(code, CONFIG, TABLE)[0])], name, code)

    def test_unknown_and_missing_codes_fall_back(self):
        self.assertEqual(tc.archetype_of(198, CONFIG, TABLE), (CONFIG["fallback_archetype"], True))
        self.assertEqual(tc.archetype_of(None, CONFIG, TABLE), (CONFIG["fallback_archetype"], True))
        self.assertFalse(tc.archetype_of(207, CONFIG, TABLE)[1])

    def test_duplicate_code_is_rejected(self):
        bad = json.loads(json.dumps(CONFIG))
        bad["species"]["2"].append(207)
        with self.assertRaises(ValueError):
            tc.species_table(bad)

    def test_every_listed_archetype_is_declared(self):
        self.assertTrue(set(CONFIG["species"]) <= set(CONFIG["archetypes"]))


class RecordTest(unittest.TestCase):
    def test_record_is_16_bytes_and_round_trips(self):
        crown, why = tc.parse_feature(feature(41, 500.0, 700.0, rusis=202, height=10.4), FRAME, CONFIG, TABLE)
        self.assertIsNone(why)
        blob = tc.pack_record(crown, 0, 0, CONFIG)
        self.assertEqual(len(blob), 16)
        back = tc.unpack_record(blob, 0, 0, CONFIG)
        self.assertAlmostEqual(back["x"], 500.0, delta=0.15)
        self.assertAlmostEqual(back["z"], 700.0, delta=0.15)
        self.assertAlmostEqual(back["height_m"], 10.5, delta=0.13)
        self.assertAlmostEqual(back["radius_m"], 2.3, delta=0.1)
        self.assertEqual(back["archetype"], 3)
        self.assertTrue(back["flags"] & tc.GROUND_UNRESOLVED)

    def test_flags_and_defaults(self):
        crown, _ = tc.parse_feature(feature(1, 10, 10, rusis=198, height=0, SVARBUS=1, INV_globalid="77"),
                                    FRAME, CONFIG, TABLE)
        want = tc.SPECIES_FALLBACK | tc.HEIGHT_DEFAULTED | tc.GROUND_UNRESOLVED | tc.PROTECTED | tc.LINKED
        self.assertEqual(crown["flags"], want)
        self.assertEqual(crown["height_m"], CONFIG["limits"]["default_height_m"])

    def test_values_clamp_to_their_byte_ranges(self):
        crown, _ = tc.parse_feature(feature(2, 10, 10, height=500, SHAPE_Area=1e6), FRAME, CONFIG, TABLE)
        back = tc.unpack_record(tc.pack_record(crown, 0, 0, CONFIG), 0, 0, CONFIG)
        self.assertEqual(back["height_m"], 63.75)
        self.assertEqual(back["radius_m"], 25.5)

    def test_dead_absent_and_empty_features_are_dropped(self):
        for item, reason in [(feature(1, 5, 5, rusis=200), "dead"), (feature(2, 5, 5, BUKLE=5), "dead"),
                             (feature(3, 5, 5, YRA=0), "absent"),
                             (dict(attributes=dict(OBJECTID=4), geometry=None), "no-geometry"),
                             (dict(attributes={}, geometry=dict(rings=[ring(5, 5)])), "no-geometry")]:
            self.assertEqual(tc.parse_feature(item, FRAME, CONFIG, TABLE), (None, reason))


class ChunkTest(unittest.TestCase):
    def test_grid_matches_massing_frame(self):
        massing = json.loads((tc.ROOT / "configs" / "vilnius-massing.json").read_text())
        city = json.loads((tc.ROOT / "configs" / "vilnius.json").read_text())
        self.assertEqual(CONFIG["grid"]["chunk_size_m"], massing["chunk_size_m"])
        self.assertEqual(CONFIG["grid"]["origin"], city["origin"])

    def test_frame_matches_scene_tiles_when_importable(self):
        try:
            from harness.scene_tiles import Frame
        except ImportError:
            self.skipTest("scene_tiles needs modules this checkout does not ship")
        other = Frame(CONFIG["grid"]["origin"], 2000)
        self.assertEqual(FRAME.project(25.3, 54.75), other.project(25.3, 54.75))
        self.assertEqual(FRAME.unproject(1234.5, -987.6), other.unproject(1234.5, -987.6))

    def test_chunk_bounds_round_trip_the_grid(self):
        for column, row in [(0, 0), (-3, 2), (4, -1)]:
            w, s, e, n = tc.chunk_bounds_lonlat(FRAME, column, row)
            x0, z0 = FRAME.project(w, n)
            x1, z1 = FRAME.project(e, s)
            self.assertAlmostEqual(x0, column * 2000, delta=0.02)
            self.assertAlmostEqual(z0, row * 2000, delta=0.02)
            self.assertAlmostEqual(x1 - x0, 2000, delta=0.05)
            self.assertAlmostEqual(z1 - z0, 2000, delta=0.05)

    def test_encoded_chunk_decodes_and_is_deterministic_and_sorted(self):
        crowns = [tc.parse_feature(feature(oid, x, z), FRAME, CONFIG, TABLE)[0]
                  for oid, x, z in [(9, 1900, 1900), (3, 50, 60), (5, 60, 50), (4, 400, 100)]]
        data = tc.encode_chunk(crowns, 0, 0, CONFIG)
        self.assertEqual(data, tc.encode_chunk(list(reversed(crowns)), 0, 0, CONFIG))
        column, row, raw = tc.decode_chunk(data)
        self.assertEqual((column, row, len(raw), len(data)), (0, 0, 4, 16 + 4 * 16))
        cells = [(int(r["z"] // 125), int(r["x"] // 125)) for r in (tc.unpack_record(b, 0, 0, CONFIG) for b in raw)]
        self.assertEqual(cells, sorted(cells))

    def test_negative_chunk_offsets_stay_in_range(self):
        crown, _ = tc.parse_feature(feature(1, -1999.0, -1.0), FRAME, CONFIG, TABLE)
        back = tc.unpack_record(tc.pack_record(crown, -1, -1, CONFIG), -1, -1, CONFIG)
        self.assertAlmostEqual(back["x"], -1999.0, delta=0.15)

    def test_decode_rejects_damage(self):
        good = tc.encode_chunk([tc.parse_feature(feature(1, 5, 5), FRAME, CONFIG, TABLE)[0]], 0, 0, CONFIG)
        for bad in (good[:10], good[:-1], b"XXXX" + good[4:]):
            with self.assertRaises(ValueError):
                tc.decode_chunk(bad)


class PagingTest(unittest.TestCase):
    """build_crowns over a fake service: two pages for chunk (0, 0), border crown seen by two chunks."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache, self.out = Path(self.tmp.name, "cache"), Path(self.tmp.name, "out")
        self.calls = []
        self.config = json.loads(json.dumps(CONFIG))
        self.config["source"]["page_size"] = 2
        self.config["grid"]["bbox"] = list(tc.chunk_bounds_lonlat(FRAME, 0, 0))
        self.config["grid"]["bbox"][0] += 0.0001
        self.config["grid"]["bbox"][1] += 0.0001
        self.config["grid"]["bbox"][2] -= 0.0001
        self.config["grid"]["bbox"][3] -= 0.0001

    def fake_download(self, path, url, data, headers):
        self.calls.append(url)
        offset = int(parse_qs(urlsplit(url).query)["resultOffset"][0])
        mine = [feature(1, 100, 100), feature(2, 200, 200, rusis=8), feature(3, 300, 300, rusis=200),
                feature(2, 200, 200, rusis=8), feature(4, 2001, 100)]  # OBJECTID 2 repeats, 4 belongs to chunk 1
        page = mine[offset:offset + 2]
        path.write_text(json.dumps(dict(features=page, exceededTransferLimit=offset + 2 < len(mine))))

    def run_build(self, offline=False):
        with mock.patch.object(BuildContext, "_download", staticmethod(self.fake_download)):
            return tc.build_crowns(self.cache, self.out, config=self.config, offline=offline, roots=[])

    def test_build_pages_dedupes_and_writes_chunk(self):
        manifest = self.run_build()
        self.assertEqual(manifest["crowns"], 2)
        self.assertEqual(manifest["dropped"], {"dead": 1})
        self.assertEqual(manifest["archetype_counts"], {"pine": 1, "spruce": 1})
        self.assertEqual(len(self.calls), 3)
        chunk = manifest["chunks"][0]
        data = (self.out / chunk["file"]).read_bytes()
        self.assertEqual(hashlib.sha256(data).hexdigest(), chunk["sha256"])
        self.assertEqual(chunk["bytes"], 16 + 2 * 16)
        self.assertEqual(json.loads((self.out / "manifest.json").read_text())["crowns"], 2)

    def test_pages_have_receipts(self):
        self.run_build()
        receipts = list((self.cache / ".receipts" / "tree-crowns" / "pages").rglob("*.json"))
        self.assertEqual(len(receipts), 3)
        self.assertIn("sha256", json.loads(receipts[0].read_text()))

    def test_offline_replay_is_identical_and_needs_no_network(self):
        first = self.run_build()
        self.calls.clear()
        again = self.run_build(offline=True)
        self.assertEqual(self.calls, [])
        self.assertEqual(first, again)

    def test_offline_without_cache_fails_clearly(self):
        with self.assertRaises(FileNotFoundError):
            self.run_build(offline=True)

    def test_tampered_cache_page_is_rejected(self):
        self.run_build()
        page = next((self.cache / "tree-crowns" / "pages").rglob("o0.json"))
        page.write_text(json.dumps(dict(features=[])))
        with self.assertRaises(ValueError):
            self.run_build(offline=True)

    def test_service_error_page_raises(self):
        def broken(path, url, data, headers):
            path.write_text(json.dumps(dict(error=dict(code=500, message="boom"))))
        with mock.patch.object(BuildContext, "_download", staticmethod(broken)):
            with self.assertRaisesRegex(ValueError, "Medziu_lajos error"):
                tc.build_crowns(self.cache, self.out, config=self.config, roots=[])

    def test_page_url_is_stable(self):
        url = tc.page_url(self.config, [25.0, 54.0, 25.1, 54.1], 4000)
        query = parse_qs(urlsplit(url).query)
        self.assertEqual(query["resultOffset"], ["4000"])
        self.assertEqual(query["orderByFields"], ["OBJECTID"])
        self.assertEqual(url, tc.page_url(self.config, [25.0, 54.0, 25.1, 54.1], 4000))


if __name__ == "__main__":
    unittest.main()
