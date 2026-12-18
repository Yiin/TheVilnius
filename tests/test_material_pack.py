import argparse
import copy
import io
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from harness import material_pack as mp
from harness import render_assets

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

SIZE = 16
FIXTURE = {
    "version": 1,
    "ktx": {"version": "4.4.2"},
    "tiers": {"tiny": {"size": SIZE, "layers": 2, "source_resolution": "1k"}},
    "arrays": {
        "tiny_albedo": {"tier": "tiny", "pack": "albedo", "format": "R8G8B8_SRGB",
                        "ktx_args": ["--assign-primaries", "bt709", "--assign-tf", "srgb",
                                     "--encode", "basis-lz", "--clevel", "1", "--qlevel", "64"]},
        "tiny_nra": {"tier": "tiny", "pack": "nra", "format": "R8G8B8A8_UNORM",
                     "ktx_args": ["--assign-primaries", "bt709", "--assign-tf", "linear",
                                  "--encode", "uastc", "--uastc-quality", "0", "--zstd", "3"]},
    },
    "surfaces": [
        {"tier": "tiny", "layer": 0, "name": "plaster", "source": "polyhaven", "id": "fake_plaster",
         "resolution": "1k", "tile_metres": 1.0, "sha256": {}},
        {"tier": "tiny", "layer": 1, "name": "bark", "source": "ambientcg", "id": "FakeBark001",
         "resolution": "1k", "tile_metres": 0.5, "sha256": {}},
    ],
}


def jpeg(colour, size=SIZE * 2):
    out = io.BytesIO()
    Image.new("RGB", (size, size), colour).save(out, "JPEG")
    return out.getvalue()


def fake_sources():
    """File name -> bytes for the two fixture surfaces. The ambientCG zip has no AO map."""
    zipped = io.BytesIO()
    with zipfile.ZipFile(zipped, "w") as archive:
        archive.writestr("FakeBark001_1K-JPG_Color.jpg", jpeg((120, 80, 40)))
        archive.writestr("FakeBark001_1K-JPG_NormalGL.jpg", jpeg((128, 128, 255)))
        archive.writestr("FakeBark001_1K-JPG_Roughness.jpg", jpeg((200, 200, 200)))
    return {"fake_plaster_diff_1k.jpg": jpeg((230, 220, 200)), "fake_plaster_nor_gl_1k.jpg": jpeg((128, 128, 255)),
            "fake_plaster_arm_1k.jpg": jpeg((250, 90, 0)), "FakeBark001_1K-JPG.zip": zipped.getvalue()}


def fixture_fetch(sources):
    calls = []

    def fetch(url):
        calls.append(url)
        return sources[url.rsplit("/", 1)[-1].split("file=")[-1]]
    fetch.calls = calls
    return fetch


class RealManifestTests(unittest.TestCase):
    def setUp(self):
        self.manifest = mp.load_manifest()

    def test_28_surfaces_with_fixed_layers_and_hashes(self):
        mp.validate_manifest(self.manifest)
        hero, second = mp.surfaces_of(self.manifest, "surf2k"), mp.surfaces_of(self.manifest, "surf1k")
        self.assertEqual((len(hero), len(second)), (12, 16))
        self.assertEqual([s["layer"] for s in hero], list(range(12)))
        self.assertEqual([s["layer"] for s in second], list(range(16)))
        self.assertEqual(hero[3]["id"], "medieval_red_brick")   # blueprint 3.3: layer 3 Gothic brick
        self.assertEqual(hero[8]["id"], "asphalt_02")           # layer 8 asphalt
        self.assertEqual(second[3]["name"].split()[0], "copper")
        self.assertEqual({s["resolution"] for s in hero}, {"2k"})
        self.assertEqual({s["resolution"] for s in second}, {"1k"})

    def test_four_arrays_use_etc1s_albedo_and_uastc_nra(self):
        arrays = self.manifest["arrays"]
        self.assertEqual(sorted(arrays), ["surf1k_albedo", "surf1k_nra", "surf2k_albedo", "surf2k_nra"])
        for name, spec in arrays.items():
            self.assertIn("basis-lz" if name.endswith("albedo") else "uastc", spec["ktx_args"])

    def test_hero_nra_ships_as_two_six_layer_files_with_rdo_and_zstd(self):
        spec = self.manifest["arrays"]["surf2k_nra"]
        self.assertEqual(spec["parts"], 2)
        self.assertEqual(mp.array_files("surf2k_nra", 2), ["surf2k_nra_0", "surf2k_nra_1"])
        self.assertEqual(mp.array_files("surf1k_nra", 1), ["surf1k_nra"])
        for flag in ("--uastc-rdo", "--uastc-rdo-l", "--zstd"):
            self.assertIn(flag, spec["ktx_args"])

    def test_parts_must_divide_the_layer_count(self):
        broken = json.loads(json.dumps(self.manifest))
        broken["arrays"]["surf2k_nra"]["parts"] = 5
        with self.assertRaisesRegex(mp.MaterialError, "parts must divide"):
            mp.validate_manifest(broken)

    def test_encoder_passes_the_manifest_flags_and_refuses_a_file_over_the_cap(self):
        spec = FIXTURE["arrays"]["tiny_nra"]
        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "a.ktx2"
            for size, ok in ((mp.FILE_CAP - 1, True), (mp.FILE_CAP, False)):
                def fake(command, **_):
                    self.assertEqual(command[:2], ["ktx", "create"])
                    self.assertIn("--zstd", command)
                    Path(command[-1]).write_bytes(b"x" * size)
                    return subprocess.CompletedProcess(command, 0, "", "")
                with patch("subprocess.run", side_effect=fake):
                    if ok:
                        mp.encode_array("ktx", spec, [Path("l0.png")], out)
                        self.assertTrue(out.is_file())
                    else:
                        out.unlink()
                        with self.assertRaisesRegex(mp.MaterialError, "Cloudflare file cap"):
                            mp.encode_array("ktx", spec, [Path("l0.png")], out)
                        self.assertFalse(out.exists())
                        self.assertFalse(out.with_name(out.name + ".part").exists())

    def test_every_source_url_stays_on_the_two_cc0_hosts(self):
        for s in self.manifest["surfaces"]:
            for url, _ in mp.source_files(s).values():
                self.assertTrue(url.startswith(("https://dl.polyhaven.org/", "https://ambientcg.com/")), url)

    def test_rejects_duplicate_layer_bad_hash_and_wrong_tier_resolution(self):
        for mutate in (lambda m: m["surfaces"][1].update(layer=0),
                       lambda m: m["surfaces"][0]["sha256"].update(diff="zz"),
                       lambda m: m["surfaces"][0].update(resolution="1k"),
                       lambda m: m["surfaces"].append(copy.deepcopy(m["surfaces"][0]))):
            broken = copy.deepcopy(self.manifest)
            mutate(broken)
            with self.assertRaises(mp.MaterialError):
                mp.validate_manifest(broken)


@unittest.skipIf(Image is None, "Pillow is not installed")
class FixtureTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache = Path(self.tmp.name) / "cache"
        self.sources = fake_sources()
        self.manifest_path = Path(self.tmp.name) / "materials.json"
        self.manifest_path.write_text(json.dumps(FIXTURE))
        mp.lock_manifest(self.manifest_path, self.cache, fetch=fixture_fetch(self.sources), log=lambda _: None)
        self.manifest = mp.load_manifest(self.manifest_path)

    def test_lock_records_sha256_of_every_source_file(self):
        self.assertEqual(sorted(self.manifest["surfaces"][0]["sha256"]), ["arm", "diff", "nor_gl"])
        self.assertEqual(self.manifest["surfaces"][1]["sha256"]["zip"], mp.sha256_bytes(self.sources["FakeBark001_1K-JPG.zip"]))

    def test_offline_replays_from_cache_and_never_downloads(self):
        def refuse(url):
            raise AssertionError(f"downloaded {url}")
        for surface in self.manifest["surfaces"]:
            paths = mp.fetch_surface(surface, self.cache / "materials", offline=True, fetch=refuse)
            self.assertTrue(all(p.is_file() for p in paths.values()))

    def test_offline_fails_clearly_on_an_empty_cache(self):
        with self.assertRaisesRegex(mp.MaterialError, "--offline"):
            mp.fetch_surface(self.manifest["surfaces"][0], Path(self.tmp.name) / "empty", offline=True)

    def test_changed_file_fails_the_hash_check(self):
        path = next((self.cache / "materials" / "src" / "polyhaven" / "fake_plaster").glob("*diff*"))
        path.write_bytes(b"tampered")
        with self.assertRaisesRegex(mp.MaterialError, "does not match"):
            mp.fetch_surface(self.manifest["surfaces"][0], self.cache / "materials", offline=True)

    def test_pack_surface_puts_normal_roughness_and_ao_in_nra(self):
        surface = self.manifest["surfaces"][0]
        paths = mp.fetch_surface(surface, self.cache / "materials", offline=True)
        albedo, nra = mp.pack_surface(surface, paths, SIZE)
        self.assertEqual((albedo.mode, albedo.size, nra.mode, nra.size), ("RGB", (SIZE,) * 2, "RGBA", (SIZE,) * 2))
        r, g, b, a = nra.getpixel((3, 3))
        self.assertTrue(abs(r - 128) < 4 and abs(g - 128) < 4)
        self.assertTrue(abs(b - 90) < 6 and abs(a - 250) < 6)   # ARM green is roughness, red is AO

    def test_zip_without_ao_gets_white_ao(self):
        surface = self.manifest["surfaces"][1]
        _, nra = mp.pack_surface(surface, mp.fetch_surface(surface, self.cache / "materials", offline=True), SIZE)
        self.assertEqual(nra.getpixel((0, 0))[3], 255)

    def test_split_array_encodes_one_file_per_half_of_the_layers(self):
        manifest = copy.deepcopy(self.manifest)
        manifest["arrays"]["tiny_nra"]["parts"] = 2
        seen = {}

        def fake_encode(ktx, spec, layers, out):
            seen[out.name] = [p.name for p in layers]
            out.write_bytes(b"k")
        with patch.object(mp, "find_ktx", return_value="ktx"), patch.object(mp, "ktx_version", return_value="4.4.2"), \
                patch.object(mp, "encode_array", side_effect=fake_encode):
            receipts = mp.build(manifest, self.cache, offline=True, log=lambda _: None)
        self.assertEqual(sorted(receipts["arrays"]), ["tiny_albedo", "tiny_nra_0", "tiny_nra_1"])
        self.assertEqual(seen["tiny_nra_0.ktx2"], ["layer_00.png"])
        self.assertEqual(seen["tiny_nra_1.ktx2"], ["layer_01.png"])
        self.assertEqual(receipts["arrays"]["tiny_nra_1"]["first_layer"], 1)

    def test_build_without_ktx_names_the_fix(self):
        with patch.object(mp, "find_ktx", return_value=None):
            with self.assertRaisesRegex(mp.MaterialError, "KTX-Software 4.4.2"):
                mp.build(self.manifest, self.cache, offline=True)

    def test_encodes_two_ktx2_arrays_and_replays_offline(self):
        ktx = mp.find_ktx()
        if not ktx:
            self.skipTest("ktx (KTX-Software) is not installed")
        if mp.ktx_version(ktx) != "4.4.2":
            self.skipTest("KTX-Software 4.4.2 is required")
        receipts = mp.build(self.manifest, self.cache, offline=True, log=lambda _: None)
        self.assertEqual(sorted(receipts["arrays"]), ["tiny_albedo", "tiny_nra"])
        for name in receipts["arrays"]:
            data = (self.cache / "materials" / f"{name}.ktx2").read_bytes()
            self.assertEqual(data[:12], b"\xabKTX 20\xbb\r\n\x1a\n")
            width, height, depth, layers = struct.unpack_from("<4I", data, 20)
            self.assertEqual((width, height, layers), (SIZE, SIZE, 2))
        first = {n: r["sha256"] for n, r in receipts["arrays"].items()}
        messages = []
        again = mp.build(self.manifest, self.cache, offline=True, log=messages.append)
        self.assertEqual({n: r["sha256"] for n, r in again["arrays"].items()}, first)
        self.assertTrue(all("up to date" in m for m in messages))
        forced = mp.build(self.manifest, self.cache, offline=True, force=True, log=lambda _: None)
        self.assertEqual({n: r["sha256"] for n, r in forced["arrays"].items()}, first)   # deterministic encode


class DispatcherTests(unittest.TestCase):
    def test_registry_lists_the_five_kinds(self):
        self.assertEqual(render_assets.KINDS, ("materials", "crowns", "trees", "roofs", "skyvis"))

    def test_unbuilt_kind_reports_its_bead_and_fails(self):
        args = argparse.Namespace(kind="crowns", cache="x", offline=False, passthrough=[])
        with tempfile.TemporaryDirectory() as root, patch("sys.stderr", new_callable=io.StringIO) as err:
            self.assertEqual(render_assets.run_external("crowns", args, root=root), 2)
        self.assertIn("P2-06", err.getvalue())
        self.assertIn("harness/tree_crowns.py", err.getvalue())

    def test_built_kind_runs_as_its_own_program_with_passthrough(self):
        args = argparse.Namespace(kind="skyvis", cache="/c", offline=True, passthrough=["--district", "x"])
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "harness").mkdir()
            (Path(root) / "harness/sky_visibility.py").write_text("")
            with patch("subprocess.call", return_value=0) as call:
                self.assertEqual(render_assets.run_external("skyvis", args, root=root), 0)
        command = call.call_args.args[0]
        self.assertEqual(command[1:3], ["-m", "harness.sky_visibility"])
        self.assertEqual(command[-5:], ["--cache", "/c", "--offline", "--district", "x"])


if __name__ == "__main__":
    unittest.main()
