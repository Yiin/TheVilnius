import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
import scene_assets  # noqa: E402


def make_zip(path, files):
    with ZipFile(path, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return path


class SceneAssetsTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.store = self.root / "store"
        self.store.mkdir()
        self.lock = self.root / "scene.lock.json"
        self.lock.write_text(json.dumps({"version": 1, "release": "scene-test", "source": None, "assets": []}))
        archive = make_zip(self.store / "vilnius-tiles.zip", {"scene.json": b'{"v":3}\n', "near-ground/ng-0_0-x.bin": b"map"})
        self.entry, self.named = scene_assets.lock_archive(archive, "generated/vilnius-tiles", None, self.lock)

    def tearDown(self):
        self.temp.cleanup()

    def test_lock_names_the_archive_by_its_hash_and_records_size(self):
        data = self.named.read_bytes()
        self.assertEqual(self.named.name, f"vilnius-tiles-{hashlib.sha256(data).hexdigest()[:16]}.zip")
        lock = scene_assets.read_lock(self.lock)
        self.assertEqual(lock["assets"], [{"name": self.named.name, "target": "generated/vilnius-tiles",
                                           "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}])
        # Locking again for the same folder replaces the entry, never adds a second one.
        again = make_zip(self.store / "vilnius-tiles.zip", {"scene.json": b'{"v":3,"x":1}\n'})
        scene_assets.lock_archive(again, "generated/vilnius-tiles", None, self.lock)
        self.assertEqual(len(scene_assets.read_lock(self.lock)["assets"]), 1)

    def test_fetch_verifies_and_unpacks(self):
        dest = self.root / "dist"
        scene_assets.fetch(str(self.store), dest, None, self.lock)
        self.assertEqual((dest / "generated/vilnius-tiles/scene.json").read_bytes(), b'{"v":3}\n')
        self.assertEqual((dest / "generated/vilnius-tiles/near-ground/ng-0_0-x.bin").read_bytes(), b"map")

    def test_a_changed_byte_or_a_missing_archive_stops_the_fetch(self):
        data = bytearray(self.named.read_bytes())
        data[-30] ^= 1
        self.named.write_bytes(bytes(data))
        with self.assertRaises(ValueError):
            scene_assets.fetch(str(self.store), self.root / "dist", None, self.lock)
        self.named.unlink()
        with self.assertRaises(FileNotFoundError):
            scene_assets.fetch(str(self.store), self.root / "dist", None, self.lock)
        self.assertEqual(scene_assets.main(["fetch", "--source", str(self.store), "--dest", str(self.root / "dist"),
                                            "--lock", str(self.lock)]), 1)

    def test_lock_refuses_targets_outside_generated_and_names_without_hash(self):
        lock = json.loads(self.lock.read_text())
        lock["assets"][0]["target"] = "../outside"
        self.lock.write_text(json.dumps(lock))
        with self.assertRaises(ValueError):
            scene_assets.read_lock(self.lock)
        lock["assets"][0]["target"] = "generated/vilnius-tiles"
        lock["assets"][0]["name"] = "vilnius-tiles.zip"
        self.lock.write_text(json.dumps(lock))
        with self.assertRaises(ValueError):
            scene_assets.read_lock(self.lock)

    def test_an_archive_entry_cannot_escape_its_folder(self):
        bad = make_zip(self.store / "evil.zip", {"../escape.txt": b"x"})
        with self.assertRaises(ValueError):
            scene_assets.unpack(bad, self.root / "dist" / "generated" / "x")

    def test_pack_folder_is_deterministic(self):
        folder = self.root / "massing"
        (folder / "sub").mkdir(parents=True)
        (folder / "massing.json").write_text("{}")
        (folder / "sub" / "a.bin").write_bytes(b"abc")
        one = scene_assets.pack_folder(folder, self.root / "one.zip").read_bytes()
        two = scene_assets.pack_folder(folder, self.root / "two.zip").read_bytes()
        self.assertEqual(one, two)


def render_pack(folder, files):
    """A render-assets folder with index.json naming `files` ({key: bytes}); the first key per kind is its manifest."""
    items, kinds = [], {}
    for key, data in files.items():
        path = folder / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        items.append({"key": key, "kind": key.split("/")[0], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
        kinds.setdefault(key.split("/")[0], {"manifest": key})
    index = {"version": 1, "kind": "render-assets", "kinds": kinds, "items": items,
             "totals": {"files": len(items), "bytes": sum(i["bytes"] for i in items)}}
    (folder / "index.json").write_text(json.dumps(index))
    return index


class RenderAssetsClosureTest(unittest.TestCase):
    FILES = {"skyvis/index.json": b"{}", "skyvis/skyvis-0-0-aaaa.bin": b"page", "trees/manifest.json": b"{}",
             "trees/pine.lod0.bin": b"mesh"}

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.folder = Path(self.temp.name) / "render-assets"
        self.index = render_pack(self.folder, self.FILES)

    def tearDown(self):
        self.temp.cleanup()

    def rewrite(self, change):
        index = json.loads((self.folder / "index.json").read_text())
        change(index)
        (self.folder / "index.json").write_text(json.dumps(index))

    def test_a_whole_pack_passes_and_the_cli_prints_the_index_hash(self):
        self.assertEqual(scene_assets.check_render_assets(self.folder)["totals"], {"files": 4, "bytes": 12})
        self.assertEqual(scene_assets.main(["check-render-assets", str(self.folder)]), 0)

    def test_a_flipped_byte_a_short_file_or_a_missing_file_fails(self):
        (self.folder / "trees/pine.lod0.bin").write_bytes(b"mesH")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            scene_assets.check_render_assets(self.folder)
        (self.folder / "trees/pine.lod0.bin").write_bytes(b"me")
        with self.assertRaisesRegex(ValueError, "bytes"):
            scene_assets.check_render_assets(self.folder)
        (self.folder / "trees/pine.lod0.bin").unlink()
        with self.assertRaises(FileNotFoundError):
            scene_assets.check_render_assets(self.folder)
        self.assertEqual(scene_assets.main(["check-render-assets", str(self.folder)]), 1)

    def test_keys_that_escape_repeat_or_skip_a_kind_are_refused(self):
        for bad in ("../outside.bin", "/abs/x.bin", "skyvis/../../x.bin", "roofs/x.bin", "index.json", "skyvis\\x.bin"):
            self.rewrite(lambda index: index["items"][1].update(key=bad))
            with self.assertRaisesRegex(ValueError, "Unexpected render-assets key"):
                scene_assets.check_render_assets(self.folder)
        self.rewrite(lambda index: index["items"][1].update(key="skyvis/index.json"))
        with self.assertRaisesRegex(ValueError, "twice"):
            scene_assets.check_render_assets(self.folder)

    def test_a_broken_index_is_refused(self):
        changes = [lambda i: i.update(version=2), lambda i: i.update(kind="city-tiles"),
                   lambda i: i["items"][1].update(sha256="ABC"), lambda i: i["items"][1].update(bytes=-1),
                   lambda i: i["totals"].update(bytes=1), lambda i: i["kinds"]["trees"].update(manifest="trees/x.json")]
        for change in changes:
            render_pack(self.folder, self.FILES)
            self.rewrite(change)
            with self.assertRaises(ValueError):
                scene_assets.check_render_assets(self.folder)

    def test_fetch_checks_the_closure_of_an_unpacked_render_assets_archive(self):
        root = Path(self.temp.name)
        store, lock = root / "store", root / "scene.lock.json"
        store.mkdir()
        lock.write_text(json.dumps({"version": 1, "release": None, "source": None, "assets": []}))
        files = {k: (self.folder / k).read_bytes() for k in [*self.FILES, "index.json"]}
        scene_assets.lock_archive(make_zip(store / "render-assets.zip", files), "generated/render-assets", None, lock)
        scene_assets.fetch(str(store), root / "dist", None, lock)
        self.assertEqual((root / "dist/generated/render-assets/trees/pine.lod0.bin").read_bytes(), b"mesh")
        # An archive whose own hash is locked but whose item is damaged still stops the deploy.
        files["skyvis/skyvis-0-0-aaaa.bin"] = b"PAGE"
        scene_assets.lock_archive(make_zip(store / "render-assets.zip", files), "generated/render-assets", None, lock)
        with self.assertRaisesRegex(ValueError, "skyvis/skyvis-0-0-aaaa.bin"):
            scene_assets.fetch(str(store), root / "dist2", None, lock)


if __name__ == "__main__":
    unittest.main()
