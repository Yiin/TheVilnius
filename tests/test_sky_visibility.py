import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from harness import sky_visibility as sv

LEAF, SIZE, REACH = 64, 33, 32.0


def rect(x0, z0, x1, z1):
    return np.array([[x0, z0], [x1, z0], [x1, z1], [x0, z1]], dtype=float)


def bake(prisms, column=0, row=0):
    rgba, floats = sv.bake_leaf(prisms, column, row, LEAF, SIZE, REACH)
    return rgba, floats


def at(floats, key, x, z):
    return floats[key].reshape(SIZE, SIZE)[z, x]


class SkyVisibilityTest(unittest.TestCase):
    def test_open_ground_sees_the_whole_sky(self):
        rgba, floats = bake([])
        self.assertTrue(np.all(floats["sky_vis"] > 0.999))
        self.assertTrue(np.all(floats["contact_ao"] > 0.999))
        self.assertTrue(np.allclose(floats["bent"], [0, 1, 0], atol=1e-6))
        sky, ao, bent = sv.decode_page(rgba)
        self.assertTrue(np.all(sky == 1.0))
        self.assertTrue(np.all(bent[:, 1] > 0.99))

    def test_canyon_is_dark_and_bends_toward_the_open_end(self):
        # Two 30 m walls 12 m apart along z. The canyon opens to the sky overhead and stays open along z.
        walls = [sv.prism_from_object(rect(-40, -40, 20, 164), [], 30), sv.prism_from_object(rect(32, -40, 100, 164), [], 30)]
        _, floats = bake(walls)
        mid = SIZE // 2  # x = 32 is a wall edge, so read the street centre at x = 26
        street_x = int(26 / (LEAF / (SIZE - 1)))
        sky = at(floats, "sky_vis", street_x, mid)
        self.assertLess(sky, 0.45)
        self.assertGreater(at(floats, "sky_vis", int(-0 + 2), 2), 0.0)
        bent = floats["bent"].reshape(SIZE, SIZE, 3)[mid, street_x]
        self.assertGreater(bent[1], 0.8)
        # A courtyard (a hole in a ring) is darker than open ground.
        ring = rect(-20, -20, 84, 84)
        court = sv.prism_from_object(ring, [rect(20, 20, 44, 44)], 25)
        _, f2 = bake([court])
        centre = f2["sky_vis"].reshape(SIZE, SIZE)[SIZE // 2, SIZE // 2]
        self.assertLess(centre, 0.7)
        self.assertLess(f2["contact_ao"].reshape(SIZE, SIZE)[SIZE // 2, int(21 / 2) + 1], 0.9)

    def test_bent_normal_tilts_away_from_a_single_wall(self):
        wall = sv.prism_from_object(rect(-30, -40, 14, 120), [], 40)  # wall on the west side
        _, floats = bake([wall])
        bent = floats["bent"].reshape(SIZE, SIZE, 3)[SIZE // 2, int(18 / 2)]
        self.assertGreater(bent[0], 0.05)  # leans east, away from the wall
        self.assertGreater(bent[1], 0.5)

    def test_adjacent_leaves_agree_on_the_seam(self):
        prisms = [sv.prism_from_object(rect(40, 10, 90, 50), [], 22), sv.prism_from_object(rect(70, 70, 120, 140), [], 35)]
        a, fa = bake(prisms, 0, 0)
        b, fb = bake(prisms, 1, 0)
        c, fc = bake(prisms, 0, 1)
        self.assertTrue(np.array_equal(a[:, -1], b[:, 0]))
        self.assertTrue(np.array_equal(a[-1, :], c[0, :]))
        self.assertLess(fa["sky_vis"].min(), 0.9)  # the seam test must not pass on an empty page

    def test_manifest_and_hashes_are_deterministic(self):
        prisms = [sv.prism_from_object(rect(10, 10, 40, 40), [rect(20, 20, 30, 30)], 18)]
        outputs = []
        for _ in range(2):
            with tempfile.TemporaryDirectory() as tmp:
                index = sv.build_skyvis(prisms, [(1, 0), (0, 0)], tmp, leaf_size=LEAF, size=SIZE, reach=REACH)
                text = (Path(tmp) / "index.json").read_text()
                self.assertEqual(json.loads(text), index)
                for item in index["items"]:
                    data = (Path(tmp) / item["file"]).read_bytes()
                    self.assertEqual(len(data), item["bytes"])
                    self.assertEqual(len(data), SIZE * SIZE * 4)
                    self.assertEqual(hashlib.sha256(data).hexdigest(), item["sha256"])
                outputs.append(text)
        self.assertEqual(outputs[0], outputs[1])
        self.assertEqual([i["key"] for i in json.loads(outputs[0])["items"]], ["0,0", "1,0"])

    def test_octahedral_round_trip(self):
        v = np.random.default_rng(3).normal(size=(200, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        self.assertTrue(np.allclose(sv.octahedral_decode(sv.octahedral(v)), v, atol=1e-9))

    def test_chunk_decoder_builds_prisms_with_courtyard_holes(self):
        import struct
        outer = [(-100, -100), (100, -100), (100, 100), (-100, 100)]
        hole = [(-30, -30), (-30, 30), (30, 30), (30, -30)]
        verts = [(x, z, 150) for x, z in outer + hole]
        record = struct.pack("<HHBBBBh3B3BHhhBBI", 8, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 150, -32768, -32768, 0, 1, 0)
        blob = struct.pack("<4sHBBiiIIII", b"VTMS", 1, 1, 0, 0, 0, 1, 8, 0, 2) + record
        blob += struct.pack("<2H", 4, 4) + b"".join(struct.pack("<3h", *v) for v in verts)
        prisms = sv.decode_chunk(blob, [0, 0, 2000, 2000])
        self.assertEqual(len(prisms), 1)
        self.assertEqual(len(prisms[0]["holes"]), 1)
        self.assertAlmostEqual(prisms[0]["height"], 15.0)
        self.assertAlmostEqual(prisms[0]["outer"][:, 0].min(), 990.0)


if __name__ == "__main__":
    unittest.main()
