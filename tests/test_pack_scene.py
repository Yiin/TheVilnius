import hashlib
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "deploy"))
from pack_scene import LIMIT, pack_render_assets, pack_scene  # noqa: E402
from harness import render_assets  # noqa: E402


class PackSceneTest(unittest.TestCase):
    def test_crossing_rules_are_bound_to_the_scene_without_changing_the_timetable(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            content = b"{}"
            sha = hashlib.sha256(content).hexdigest()
            name = f"transit-{sha[:16]}.json"
            (root / name).write_bytes(content)
            source = {"version": 3, "kind": "city-tiles", "tiles": [{"file": name, "props": name}],
                      "liveTransit": {"sha256": sha, "file": name}, "trafficNetwork": {"sha256": sha, "file": name}}
            (root / "scene.json").write_text(json.dumps(source))
            rules = {"version": 1, "inputs": {"liveTransit": sha, "trafficNetwork": sha}, "crossingYields": []}
            path = root / "rules.json"
            path.write_text(json.dumps(rules))
            archive = root / "packed.zip"
            pack_scene(root, archive, transit_crossings=path)
            with ZipFile(archive) as result:
                self.assertEqual(json.loads(result.read("scene.json"))["liveTransit"]["crossings"], rules)
                self.assertEqual(result.read(name), content)
            for key, option in (("terminalBays", "transit_bays"), ("joins", "transit_joins")):
                extra = root / (key + ".json")
                extra.write_text(json.dumps({"transitSha256": sha, key: {}}))
                pack_scene(root, archive, transit_crossings=path, **{option: extra})
                with ZipFile(archive) as result:
                    self.assertEqual(json.loads(result.read("scene.json"))["liveTransit"]["crossings"][key], {})
                extra.write_text(json.dumps({"transitSha256": "0" * 64, key: {}}))
                with self.assertRaisesRegex(ValueError, "Stale"):
                    pack_scene(root, archive, transit_crossings=path, **{option: extra})
            queue = {"terminalBays": {}, "transitSha256": sha, "terminalSpaces": {"approaches": {}}}
            extra.write_text(json.dumps(queue))
            with self.assertRaisesRegex(ValueError, "Stale"):
                pack_scene(root, archive, transit_crossings=path, transit_bays=extra)
            queue["sceneSha256"] = hashlib.sha256((root/"scene.json").read_bytes()).hexdigest()
            extra.write_text(json.dumps(queue))
            pack_scene(root, archive, transit_crossings=path, transit_bays=extra)
            with ZipFile(archive) as result:
                movement = json.loads(result.read("scene.json"))["liveTransit"]["crossings"]
                self.assertEqual(movement["terminalSpaces"], queue["terminalSpaces"])
            rules["inputs"]["trafficNetwork"] = "0" * 64
            path.write_text(json.dumps(rules))
            with self.assertRaisesRegex(ValueError, "Stale"):
                pack_scene(root, archive, transit_crossings=path)

    def test_far_traffic_files_must_match_the_manifest(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            tile = b"{}"
            name = f"tile-0-0-{hashlib.sha256(tile).hexdigest()[:16]}.json"
            (folder / name).write_bytes(tile)
            layer = {"version": 1}
            scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": name, "props": name}], "farTraffic": layer}
            for key, prefix in (("table", "far-traffic"), ("lines", "far-traffic-lines")):
                content = key.encode()
                checksum = hashlib.sha256(content).hexdigest()
                file = f"{prefix}-{checksum[:16]}.bin"
                layer[key] = {"file": file, "sha256": checksum, "bytes": len(content)}
                (folder / file).write_bytes(content)
            manifest = folder / "scene.json"
            manifest.write_text(json.dumps(scene))
            target = folder / "packed.zip"
            pack_scene(folder, target)
            with ZipFile(target) as packed:
                for key in ("table", "lines"):
                    self.assertEqual(packed.read(layer[key]["file"]), key.encode())
            (folder / layer["lines"]["file"]).write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                pack_scene(folder, target)
            layer["table"]["file"] = "../bad.bin"
            manifest.write_text(json.dumps(scene))
            with self.assertRaisesRegex(ValueError, "reference"):
                pack_scene(folder, target)


    def test_baked_parents_are_packed_and_oversized_ones_left_out(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "bundle"
            source.mkdir()
            names = {}
            for prefix, body in (("tile-0-0", b'{"a":1}\n'), ("props-0-0", b'{"b":2}\n')):
                name = f"{prefix}-{hashlib.sha256(body).hexdigest()[:16]}.json"
                (source / name).write_bytes(body)
                names[prefix] = name
            baked = b"\x1f\x8b baked parent"
            (source / "hlod-l3-0-0-0123456789abcdef.bin").write_bytes(baked)
            parents = {
                "L3:0,0": {"file": "hlod-l3-0-0-0123456789abcdef.bin", "bytes": len(baked),
                           "sha256": hashlib.sha256(baked).hexdigest()},
                "L4:0,0": {"file": "hlod-l4-0-0-fedcba9876543210.bin", "bytes": LIMIT + 1, "sha256": "0" * 64},
            }
            scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": names["tile-0-0"], "props": names["props-0-0"]}],
                     "hlod": {"format": 1, "generator": "g", "encoding": "gzip", "parents": parents}}
            (source / "scene.json").write_text(json.dumps(scene))
            target = Path(temp) / "out.zip"
            pack_scene(source, target)
            with ZipFile(target) as archive:
                self.assertIn("hlod-l3-0-0-0123456789abcdef.bin", archive.namelist())
                self.assertNotIn("hlod-l4-0-0-fedcba9876543210.bin", archive.namelist())
                packed = json.loads(archive.read("scene.json"))
            self.assertEqual(list(packed["hlod"]["parents"]), ["L3:0,0"])
            # A baked file whose bytes differ from the manifest is refused.
            (source / "hlod-l3-0-0-0123456789abcdef.bin").write_bytes(baked + b"!")
            with self.assertRaises(ValueError):
                pack_scene(source, target)

    def test_unbaked_bundle_packs_no_baked_files(self):
        # The default build does not bake (`--bake` is opt-in): the manifest has no `hlod` and a stray file is
        # not packed.
        with TemporaryDirectory() as temp:
            source = Path(temp) / "bundle"
            source.mkdir()
            body = b'{"a":1}\n'
            name = f"tile-0-0-{hashlib.sha256(body).hexdigest()[:16]}.json"
            (source / name).write_bytes(body)
            (source / "hlod-l3-0-0-0123456789abcdef.bin").write_bytes(b"stray")
            scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": name, "props": name}]}
            (source / "scene.json").write_text(json.dumps(scene))
            target = Path(temp) / "out.zip"
            pack_scene(source, target)
            with ZipFile(target) as archive:
                self.assertEqual(sorted(archive.namelist()), sorted(["scene.json", name]))
                self.assertNotIn("hlod", json.loads(archive.read("scene.json")))

    def test_transit_setbacks_are_packed(self):
        # The scene build stores the setbacks next to the manifest (harness/transit_setbacks.py); a packaged scene
        # without them makes the phone compute them in the traffic worker's first sample.
        with TemporaryDirectory() as temp:
            source = Path(temp) / "bundle"
            source.mkdir()
            files = {}
            for prefix, body in (("tile-0-0", b'{"a":1}\n'), ("transit-setbacks", b'{"lanes":[]}\n'),
                                 ("transit-lanes", b'{"version":2}\n')):
                files[prefix] = f"{prefix}-{hashlib.sha256(body).hexdigest()[:16]}.json"
                (source / files[prefix]).write_bytes(body)
            scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": files["tile-0-0"], "props": files["tile-0-0"]}],
                     "transitSetbacks": {"file": files["transit-setbacks"], "version": 1},
                     "transitJunctions": {"file": files["transit-lanes"], "version": 2}}
            (source / "scene.json").write_text(json.dumps(scene))
            target = Path(temp) / "out.zip"
            pack_scene(source, target)
            with ZipFile(target) as archive:
                self.assertIn(files["transit-setbacks"], archive.namelist())
                self.assertIn(files["transit-lanes"], archive.namelist())

    def test_ground_images_are_packaged_and_checked(self):
        with TemporaryDirectory() as temp:
            source = Path(temp)
            tile = b'{}'
            name = f"tile-0-0-{hashlib.sha256(tile).hexdigest()[:16]}.json"
            (source / name).write_bytes(tile)
            body = b'test image'
            digest = hashlib.sha256(body).hexdigest()
            image = {"file": f"ground-{digest[:16]}.webp", "sha256": digest}
            (source / image["file"]).write_bytes(body)
            scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": name, "props": name}],
                     "base": {"file": name, "ground_imagery": {"overview": image, "tiles": [image]}}}
            (source / "scene.json").write_text(json.dumps(scene))
            target = source / "packed.zip"
            pack_scene(source, target)
            with ZipFile(target) as archive:
                self.assertEqual(archive.read(image["file"]), body)
            (source / image["file"]).write_bytes(b'truncated')
            with self.assertRaisesRegex(ValueError, "Content hash mismatch"):
                pack_scene(source, target)


    def test_facts_travel_inside_the_zip_with_a_rewritten_pointer(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "vilnius-tiles"
            source.mkdir()
            body = b'{"a":1}\n'
            tile = f"tile-0-0-{hashlib.sha256(body).hexdigest()[:16]}.json"
            (source / tile).write_bytes(body)
            facts = root / "vilnius-facts"
            facts.mkdir()
            files = {}
            for name, data in (("facts--1-0-0123456789abcdef.json", b'{"t":1}\n'), ("city-0123456789abcdef.json", b'{"c":1}\n'),
                               ("routes-0123456789abcdef.json", b'{"r":1}\n'), ("sources.json", b'{"s":1}\n')):
                (facts / name).write_bytes(data)
                files[name] = dict(file=name, sha256=hashlib.sha256(data).hexdigest())
            listed = dict(tiles={"-1,0": files["facts--1-0-0123456789abcdef.json"]}, city=files["city-0123456789abcdef.json"],
                          routes=files["routes-0123456789abcdef.json"], sources=files["sources.json"])
            manifest = json.dumps(listed).encode()
            (facts / "manifest.json").write_bytes(manifest)
            scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": tile, "props": tile}],
                     "facts": {"file": "../vilnius-facts/manifest.json", "sha256": hashlib.sha256(manifest).hexdigest(),
                               "built": "2026-12-04"}}
            (source / "scene.json").write_text(json.dumps(scene))
            target = root / "out.zip"
            pack_scene(source, target)
            with ZipFile(target) as archive:
                names = set(archive.namelist())
                packed = json.loads(archive.read("scene.json"))
            self.assertLessEqual({"facts/manifest.json", "facts/sources.json", "facts/facts--1-0-0123456789abcdef.json",
                                  "facts/city-0123456789abcdef.json"}, names)
            self.assertEqual(packed["facts"]["file"], "facts/manifest.json")
            (facts / "city-0123456789abcdef.json").write_bytes(b'{"c":2}\n')
            with self.assertRaises(ValueError):
                pack_scene(source, target)
            (facts / "manifest.json").write_bytes(manifest + b" ")
            with self.assertRaises(ValueError):
                pack_scene(source, target)



class NearGroundPackTest(unittest.TestCase):
    def _bundle(self, root, base="base-0123456789abcdef.json"):
        source = root / "vilnius-tiles"
        (source / "near-ground").mkdir(parents=True)
        body = b'{"a":1}\n'
        tile = f"tile-0-0-{hashlib.sha256(body).hexdigest()[:16]}.json"
        (source / tile).write_bytes(body)
        base_body = b'{"b":1}\n'
        base_file = f"base-{hashlib.sha256(base_body).hexdigest()[:16]}.json"
        (source / base_file).write_bytes(base_body)
        data = b"NGC1 class map"
        checksum = hashlib.sha256(data).hexdigest()
        name = f"ng-0_0-{checksum[:16]}.bin"
        (source / "near-ground" / name).write_bytes(data)
        index = {"version": 1, "command": "./city near-ground", "built_from": {"manifest_base": base or base_file},
                 "tiles": {"0,0": {"file": name, "sha256": checksum, "bytes": len(data), "tile": tile, "fill": {"big": 1}}}}
        (source / "near-ground" / "index.json").write_text(json.dumps(index))
        scene = {"version": 3, "kind": "city-tiles", "tiles": [{"file": tile, "props": tile}], "base": {"file": base_file}}
        (source / "scene.json").write_text(json.dumps(scene))
        return source, name, index

    def test_near_ground_maps_travel_with_a_slim_index(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            source, name, _ = self._bundle(root, base=None)
            target = root / "out.zip"
            pack_scene(source, target)
            with ZipFile(target) as archive:
                names = set(archive.namelist())
                packed = json.loads(archive.read("near-ground/index.json"))
            self.assertLessEqual({"near-ground/index.json", f"near-ground/{name}"}, names)
            self.assertEqual(set(packed["tiles"]["0,0"]), {"file", "sha256", "bytes", "tile"})
            self.assertNotIn("command", packed)
            (source / "near-ground" / name).write_bytes(b"changed")
            with self.assertRaises(ValueError):
                pack_scene(source, target)

    def test_near_ground_from_another_base_is_refused(self):
        with TemporaryDirectory() as temp:
            source, _, _ = self._bundle(Path(temp), base="base-ffffffffffffffff.json")
            with self.assertRaises(ValueError):
                pack_scene(source, Path(temp) / "out.zip")


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PackRenderAssetsTest(unittest.TestCase):
    """harness/render_assets.write_index builds the closure from the kind manifests; pack_render_assets packs it."""

    def setUp(self):
        self.temp = TemporaryDirectory()
        self.out = Path(self.temp.name) / "render-assets"
        blobs = {"materials/surface_albedo.ktx2": b"ktx2", "crowns/chunks/c-0-0.bin": b"VCRN",
                 "trees/pine.v0.lod0.bin": b"lod0", "trees/pine.atlas.png": b"png",
                 "roofs/roofs/leaf-0001-abcd.bin": b"VRFS", "skyvis/skyvis-0-0-abcd.bin": b"\x00" * 16}
        for key, data in blobs.items():
            (self.out / key).parent.mkdir(parents=True, exist_ok=True)
            (self.out / key).write_bytes(data)
        entry = lambda key: {"bytes": len(blobs[key]), "sha256": sha(blobs[key])}
        manifests = {
            "materials/pack.json": {"version": 1, "ktx": "4.4.2", "arrays": {"surface_albedo": entry("materials/surface_albedo.ktx2")}},
            "crowns/manifest.json": {"district": None, "crowns": 1, "chunks": [dict(entry("crowns/chunks/c-0-0.bin"), file="chunks/c-0-0.bin")]},
            "trees/manifest.json": {"archetypes": {"0": {"atlas": dict(entry("trees/pine.atlas.png"), path="pine.atlas.png"),
                                                         "variants": [{"lod": {"lod0": dict(entry("trees/pine.v0.lod0.bin"), path="pine.v0.lod0.bin")}}]}}},
            "roofs/roofs-index.json": {"leaves": 1, "match_rate": 0.9, "items": [dict(entry("roofs/roofs/leaf-0001-abcd.bin"), key="roofs/leaf-0001-abcd.bin")]},
            "skyvis/index.json": {"width": 2, "items": [dict(entry("skyvis/skyvis-0-0-abcd.bin"), key="0,0", file="skyvis-0-0-abcd.bin")]},
        }
        for key, value in manifests.items():
            (self.out / key).write_text(json.dumps(value))
        (self.out / "skyvis" / "skyvis-9-9-stale.bin").write_bytes(b"stale")  # left by an older run, named by nothing

    def tearDown(self):
        self.temp.cleanup()

    def test_index_lists_every_manifest_file_once_and_the_pack_holds_exactly_that_closure(self):
        index = render_assets.write_index(self.out)
        self.assertEqual(list(index["kinds"]), ["materials", "crowns", "trees", "roofs", "skyvis"])
        self.assertEqual(index["kinds"]["roofs"]["match_rate"], 0.9)
        self.assertEqual(index["totals"]["files"], 11)
        target = self.out.parent / "pack.zip"
        pack_render_assets(self.out, target)
        with ZipFile(target) as archive:
            names = archive.namelist()
            self.assertEqual(names, ["index.json", *sorted(i["key"] for i in index["items"])])
            for item in index["items"]:
                self.assertEqual(sha(archive.read(item["key"])), item["sha256"])
            self.assertEqual(archive.getinfo("trees/pine.v0.lod0.bin").compress_type, 0)  # binaries stay stored
        self.assertNotIn("skyvis/skyvis-9-9-stale.bin", names)
        first = target.read_bytes()
        render_assets.write_index(self.out)
        pack_render_assets(self.out, target)
        self.assertEqual(target.read_bytes(), first)  # deterministic

    def test_write_index_refuses_a_file_that_differs_from_its_manifest(self):
        (self.out / "crowns/chunks/c-0-0.bin").write_bytes(b"VCRX")
        with self.assertRaisesRegex(render_assets.RenderAssetsError, "crowns/chunks/c-0-0.bin"):
            render_assets.write_index(self.out)
        (self.out / "crowns/chunks/c-0-0.bin").unlink()
        with self.assertRaisesRegex(render_assets.RenderAssetsError, "missing"):
            render_assets.write_index(self.out)

    def test_a_damaged_missing_or_oversize_item_stops_the_pack_and_keeps_the_old_archive(self):
        render_assets.write_index(self.out)
        target = self.out.parent / "pack.zip"
        target.write_bytes(b"old archive")
        (self.out / "skyvis/skyvis-0-0-abcd.bin").write_bytes(b"\x01" * 16)
        with self.assertRaisesRegex(ValueError, "mismatch: skyvis/skyvis-0-0-abcd.bin"):
            pack_render_assets(self.out, target)
        (self.out / "skyvis/skyvis-0-0-abcd.bin").unlink()
        with self.assertRaisesRegex(ValueError, "missing"):
            pack_render_assets(self.out, target)
        self.assertEqual(target.read_bytes(), b"old archive")
        big = b"x" * (LIMIT + 1)
        (self.out / "skyvis/skyvis-0-0-abcd.bin").write_bytes(big)
        index = json.loads((self.out / "index.json").read_text())
        for item in index["items"]:
            if item["key"] == "skyvis/skyvis-0-0-abcd.bin":
                item.update(bytes=len(big), sha256=sha(big))
        index["totals"]["bytes"] = sum(i["bytes"] for i in index["items"])
        (self.out / "index.json").write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "25 MiB"):
            pack_render_assets(self.out, target)
        pack_render_assets(self.out, target, limit=None)  # a host without the Cloudflare limit
        with ZipFile(target) as archive:
            self.assertEqual(len(archive.read("skyvis/skyvis-0-0-abcd.bin")), LIMIT + 1)

    def test_a_missing_or_foreign_index_is_refused(self):
        with self.assertRaises(FileNotFoundError):
            pack_render_assets(self.out, self.out.parent / "pack.zip")
        (self.out / "index.json").write_text(json.dumps({"version": 3, "kind": "city-tiles", "tiles": []}))
        with self.assertRaisesRegex(ValueError, "render-assets index"):
            pack_render_assets(self.out, self.out.parent / "pack.zip")


if __name__ == "__main__":
    unittest.main()
