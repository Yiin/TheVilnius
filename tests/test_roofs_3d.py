import hashlib
import json
import re
import struct
import tempfile
import threading
import unittest
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np

from harness import roofs_3d as rf
from harness.context import ROOT

CONFIG = rf.load_config()
CONTRACT = (ROOT / "game" / "src" / "webgpu" / "engine" / "contract.js").read_text(encoding="utf-8")
ORIGIN, DATUM = [25.255, 54.7], 106.5
FRAME = rf.Frame(ORIGIN, 2000)
GROUND_GAP = 2.0  # the fixture's I3S ground sits 2 m above the massing base, like the live data

# ------------------------------------------------------------------------------------------------ fixture builders


def attr_object_ids(values):
    return struct.pack(f"<I{len(values)}I", len(values), *values)


def attr_strings(values):
    raw = [v.encode() + b"\0" for v in values]
    return struct.pack("<II", len(values), sum(map(len, raw))) + struct.pack(f"<{len(raw)}I", *map(len, raw)) + b"".join(raw)


def attr_float64(values):
    return struct.pack("<I4x", len(values)) + struct.pack(f"<{len(values)}d", *values)


def lonlat(e, n):
    """City-frame east/north metres from the frame origin -> lon, lat."""
    return FRAME.unproject(e, -n)


def quad(a, b, c, d):
    return [(a, b, c), (a, c, d)]


def building_triangles(rect, ground, eave, ridge):
    """(east0, north0, east1, north1) rectangle with a flat or gable roof (ridge along east) as lon/lat/z triangles."""
    e0, n0, e1, n1 = rect
    nm = (n0 + n1) / 2

    def p(e, n, z):
        return (*lonlat(e, n), z)
    tris = quad(p(e0, n0, ground), p(e0, n1, ground), p(e1, n1, ground), p(e1, n0, ground))  # floor, faces down
    for (ae, an), (be, bn) in [((e0, n0), (e1, n0)), ((e1, n0), (e1, n1)), ((e1, n1), (e0, n1)), ((e0, n1), (e0, n0))]:
        tris += quad(p(ae, an, ground), p(be, bn, ground), p(be, bn, eave), p(ae, an, eave))
    if ridge is None:
        tris += quad(p(e0, n0, eave), p(e1, n0, eave), p(e1, n1, eave), p(e0, n1, eave))
    else:
        tris += quad(p(e0, n0, eave), p(e1, n0, eave), p(e1, nm, ridge), p(e0, nm, ridge))
        tris += quad(p(e1, n1, eave), p(e0, n1, eave), p(e0, nm, ridge), p(e1, nm, ridge))
    return tris


# gable A (matched), flat B (matched, wrong ridge column), shed C (no massing outline)
BUILDINGS = [
    dict(rect=(-10, -5, 10, 5), eave=6.0, ridge=9.0, wall="Plytos", cover="Keramika", structure="Šlaitinis",
         gml="gml-a", gid="{A}", rise_attr=3.0, id="building-osm-way-1001"),
    dict(rect=(30, -6, 42, 6), eave=9.0, ridge=None, wall="Gelžbetonio plokštės", cover="Ruberoidas",
         structure="Plokščiasis", gml="gml-b", gid="{B}", rise_attr=3.0, id="building-osm-way-1002"),
    dict(rect=(100, 100, 108, 108), eave=3.0, ridge=None, wall="Rąstai", cover="Nėra", structure="", gml="gml-c",
         gid="{C}", rise_attr=0.0, id=None),
]
CENTRE = (*lonlat(40, 0), 200.0)
GROUND_Z = DATUM + 100.0 + GROUND_GAP  # absolute source ground; massing base is 100 m above the datum


def geometry_bytes():
    tris, ids, ranges = [], [], []
    for i, b in enumerate(BUILDINGS):
        first = len(tris)
        tris += building_triangles(b["rect"], GROUND_Z, GROUND_Z + b["eave"], None if b["ridge"] is None else GROUND_Z + b["ridge"])
        ids.append(100 + i)
        ranges.append((first, len(tris) - 1))
    offsets = np.array([[v[0] - CENTRE[0], v[1] - CENTRE[1], v[2] - CENTRE[2]] for t in tris for v in t], "<f4")
    count = len(offsets)
    return (struct.pack("<II", count, len(ids)) + offsets.tobytes() + np.zeros((count, 3), "<f4").tobytes()
            + np.zeros((count, 2), "<f4").tobytes() + b"\xff" * (4 * count) + np.array(ids, "<u8").tobytes()
            + np.array(ranges, "<u4").tobytes())


def layer_json(base):
    def info(name, key, kind):
        if kind == "oid":
            return dict(name=name, key=key, objectIds=dict(valueType="UInt32"), ordering=["ObjectIds"])
        return dict(name=name, key=key, attributeValues=dict(valueType=kind), ordering=["attributeValues"])
    store = dict(version="1.10", vertexCRS="http://www.opengis.net/def/crs/EPSG/0/4326", defaultGeometrySchema=dict(
        ordering=["position", "normal", "uv0", "color"], geometryType="triangles", topology="PerAttributeArray",
        featureAttributeOrder=["id", "faceRange"]))
    columns = [info("OBJECTID", "f_0", "oid"), info("gml_id", "f_1", "String"), info("geom_roof_min_z", "f_3", "Float64"),
               info("geom_roof_max_z", "f_4", "Float64"), info("geom_height", "f_8", "Float64"),
               info("GlobalID", "f_19", "String"), info("sienos", "f_57", "String"),
               info("stogo_danga", "f_58", "String"), info("stogo_konstrukcija", "f_59", "String")]
    return dict(layerType="3DObject", store=store, attributeStorageInfo=columns, nodePages=dict(nodesPerPage=64),
                fullExtent=dict(xmin=25.0, ymin=54.5, xmax=25.5, ymax=54.9))


def attribute_files():
    rise = lambda b: GROUND_Z + b["eave"] + b["rise_attr"]  # noqa: E731
    return {
        "f_0": attr_object_ids([500 + i for i in range(len(BUILDINGS))]),
        "f_1": attr_strings([b["gml"] for b in BUILDINGS]),
        "f_3": attr_float64([GROUND_Z + b["eave"] for b in BUILDINGS]),
        "f_4": attr_float64([rise(b) for b in BUILDINGS]),
        "f_8": attr_float64([b["eave"] for b in BUILDINGS]),
        "f_19": attr_strings([b["gid"] for b in BUILDINGS]),
        "f_57": attr_strings([b["wall"] for b in BUILDINGS]),
        "f_58": attr_strings([b["cover"] for b in BUILDINGS]),
        "f_59": attr_strings([b["structure"] for b in BUILDINGS]),
    }


def massing_chunk(boxes):
    """m1 chunk bytes for (x0, z0, x1, z1, base_m, eave_m) outlines in city metres (x east, z south), chunk (0, 0)."""
    record = struct.Struct("<HHBBBBh3B3BHhhBBI")
    records, verts = b"", []
    for x0, z0, x1, z1, base, eave in boxes:
        ring = [(x0, z0), (x1, z0), (x1, z1), (x0, z1)]
        verts += [(round((x - 1000) * 10), round((z - 1000) * 10), 0) for x, z in ring]  # decimetres from chunk centre
        records += record.pack(4, 0, 1, 1, 0, 0, round(base * 10), 128, 128, 128, 200, 200, 200, round(eave * 10),
                               -32768, -32768, 0, 0, 0)
    body = records + struct.pack(f"<{len(boxes)}H", *[4] * len(boxes))
    body += b"\0" * (-len(body) % 4)
    body += struct.pack(f"<{3 * len(verts)}h", *[c for v in verts for c in v])
    return struct.pack("<4sHBBiiIIII", b"VTMS", 1, 1, 0, 0, 0, len(boxes), len(verts), 0, len(boxes)) + body


def massing_boxes():
    """Outlines for A and B in city metres (x east, z south) from the frame origin."""
    out = []
    for b in BUILDINGS[:2]:
        e0, n0, e1, n1 = b["rect"]
        out.append((e0, -n1, e1, -n0, 100.0, b["eave"]))
    return out


class Server:
    def __init__(self, files):
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                path = urlsplit(self.path).path
                body = files.get(path)
                if body is None:
                    self.send_error(404)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "application/json" if path.endswith(".json") or "nodepages" in path
                                 or path == "/layer" else "application/octet-stream")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass
        self.http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_address[1]}"
        threading.Thread(target=self.http.serve_forever, daemon=True).start()

    def close(self):
        self.http.shutdown()
        self.http.server_close()


def serve_fixture(url_holder):
    leaf_node = dict(index=1, parentIndex=0, obb=dict(center=list(CENTRE), halfSize=[100, 100, 20], quaternion=[0, 0, 0, 1]),
                     mesh=dict(geometry=dict(definition=0, resource=7, vertexCount=0, featureCount=3),
                               attribute=dict(resource=7)))
    pages = {"nodes": [dict(index=0, children=[1]), leaf_node]}
    files = {"/layer": json.dumps(layer_json(None)).encode(), "/layer/nodepages/0": json.dumps(pages).encode(),
             "/layer/nodes/7/geometries/0": geometry_bytes()}
    for key, blob in attribute_files().items():
        files[f"/layer/nodes/7/attributes/{key}/0"] = blob
    files["/massing/index.json"] = json.dumps(dict(
        origin=ORIGIN, chunk_size_m=2000, datum_m=DATUM, chunks=[dict(
            key="0,0", column=0, row=0, bbox=[0, 0, 2000, 2000], m1=dict(file="massing-m1-0-0.bin"),
            props=dict(file="massing-props-0-0.json"))])).encode()
    files["/massing/massing-m1-0-0.bin"] = massing_chunk(massing_boxes())
    files["/massing/massing-props-0-0.json"] = json.dumps(dict(ids=[b["id"] for b in BUILDINGS[:2]])).encode()
    return Server(files)


def fixture_config(server, **elevation):
    config = deepcopy(CONFIG)
    config["source"]["layer_url"] = server.url + "/layer"
    config["footprints"]["index_url"] = server.url + "/massing/index.json"
    config["elevation"].update(min_samples=1, **elevation)
    return config


def fixture_bbox():
    west, north = lonlat(-300, 300)
    east, south = lonlat(500, -300)
    return [west, south, east, north]


# ------------------------------------------------------------------------------------------------ tests

class DecodeTest(unittest.TestCase):
    def test_attribute_columns(self):
        self.assertEqual(rf.decode_attribute(attr_object_ids([5, 9]), {"objectIds": {}}), [5, 9])
        self.assertEqual(rf.decode_attribute(attr_strings(["Plytų mūras", "", "Šlaitinis"]),
                                             {"attributeValues": {"valueType": "String"}}), ["Plytų mūras", "", "Šlaitinis"])
        self.assertEqual(rf.decode_attribute(attr_float64([209.5, 2.71]), {"attributeValues": {"valueType": "Float64"}}),
                         [209.5, 2.71])
        int32 = struct.pack("<I3i", 3, 1, -2, 7)
        self.assertEqual(rf.decode_attribute(int32, {"attributeValues": {"valueType": "Int32"}}), [1, -2, 7])
        with self.assertRaises(ValueError):
            rf.decode_attribute(attr_strings(["abc"])[:-2], {"attributeValues": {"valueType": "String"}})

    def test_geometry_buffer_gives_positions_ids_and_face_ranges(self):
        position, ids, ranges = rf.decode_geometry(geometry_bytes())
        self.assertEqual(ids.tolist(), [100, 101, 102])
        self.assertEqual(len(position), 3 * (len(BUILDINGS[0]["rect"]) and (position.shape[0] // 3)))
        self.assertEqual(ranges[0].tolist(), [0, ranges[0][1]])
        self.assertEqual(ranges[1][0], ranges[0][1] + 1)
        self.assertEqual(int(ranges[-1][1]) + 1, len(position) // 3)

    def test_damaged_geometry_is_rejected(self):
        with self.assertRaises(ValueError):
            rf.decode_geometry(geometry_bytes()[:-4])

    def test_layer_check_names_the_lost_column(self):
        layer = layer_json(None)
        columns = rf.check_layer(layer, CONFIG)
        self.assertEqual(columns["wall"]["key"], "f_57")
        layer["attributeStorageInfo"] = [a for a in layer["attributeStorageInfo"] if a["name"] != "sienos"]
        with self.assertRaisesRegex(ValueError, "sienos"):
            rf.check_layer(layer, CONFIG)


class FinishTest(unittest.TestCase):
    def setUp(self):
        self.wall, self.cover = rf.slot_table(CONFIG, "wall"), rf.slot_table(CONFIG, "roof_cover")

    def test_lithuanian_finishes_map_to_contract_slots(self):
        for text, slot in [("Plytos", 5), ("Plytų mūras", 5), ("Gelžbetonio plokštės", 6), ("Rąstai", 10),
                           ("Stiklas su karkasu", 8), ("Metalas su karkasu", 11), ("Blokeliai", 9)]:
            self.assertEqual(rf.finish_slot(text, self.wall), slot, text)
        for text, slot in [("Keramika", 16), ("Molinės čerpės", 16), ("Skarda varinė, aliumininė", 17),
                           ("Metalas", 18), ("Skarda cinkuota", 18), ("Ruberoidas", 19), ("Bitumas", 19),
                           ("Asbestcementis", 20)]:
            self.assertEqual(rf.finish_slot(text, self.cover), slot, text)

    def test_matching_ignores_case_and_diacritics(self):
        self.assertEqual(rf.finish_slot("PLYTU MURAS", self.wall), 5)
        self.assertEqual(rf.finish_slot("skarda cinkuota", self.cover), 18)

    def test_unknown_blank_and_none_finishes_have_no_slot(self):
        for text in ["", None, "Nėra", "Kita danga", "Something new"]:
            self.assertIsNone(rf.finish_slot(text, self.cover))
            self.assertIsNone(rf.finish_slot(text, self.wall))

    def test_every_mapped_slot_exists_in_contract(self):
        defined = {int(n) for n in re.findall(r"^\s+(\d+): slot\(", CONTRACT, re.M)}
        mapped = {int(s) for which in CONFIG["slots"].values() for s in which}
        mapped |= set(CONFIG["class_default_slot"].values())
        self.assertTrue(mapped <= defined, mapped - defined)
        self.assertTrue(all(1 <= int(s) <= 11 for s in CONFIG["slots"]["wall"]))
        self.assertTrue(all(16 <= int(s) <= 20 for s in CONFIG["slots"]["roof_cover"]))

    def test_a_finish_listed_twice_is_a_config_error(self):
        bad = deepcopy(CONFIG)
        bad["slots"]["roof_cover"]["19"].append("Keramika")
        with self.assertRaises(ValueError):
            rf.slot_table(bad, "roof_cover")


class Vt36Test(unittest.TestCase):
    def test_vertex_layout_matches_contract_js(self):
        block = re.search(r"VT36_LAYOUT = .*?\]\),\n\}\);", CONTRACT, re.S).group(0)
        self.assertEqual(int(re.search(r"arrayStride: (\d+)", block).group(1)), rf.VT36.itemsize)
        sizes = {"float32x3": 12, "snorm16x2": 4, "float32x2": 8, "uint16x2": 4, "unorm8x4": 4, "uint32": 4}
        attrs = [(int(o), f) for o, f in re.findall(r"offset: (\d+), format: '(\w+)'", block)]
        self.assertEqual([o for o, _ in attrs], [0, 12, 16, 24, 28, 32])
        self.assertEqual([rf.VT36.fields[n][1] for n in ("pos", "nrm", "uv", "slot", "tint", "key")], [o for o, _ in attrs])
        self.assertEqual([sizes[f] for _, f in attrs], [12, 4, 8, 4, 4, 4])
        self.assertEqual(rf.VT36.fields["slot"][1] + 4, rf.VT36.fields["tint"][1])  # slot and flags are one uint16x2

    def test_roof_class_bits_match_contract_js(self):
        self.assertIn("VT_ROOF_CLASS_SHIFT: 2,", CONTRACT)
        self.assertIn("VT_ROOF_CLASS_MASK: 0x7,", CONTRACT)
        self.assertIn("VT_FLAG_ASSUMED: 0x20,", CONTRACT)
        self.assertIn("SLOT_OVERRIDE_NONE: 0xffff,", CONTRACT)
        self.assertEqual(rf.NO_OVERRIDE, 0xFFFF)
        self.assertTrue(all(0 <= v <= 7 for v in CONFIG["roof_class"].values()))

    def test_octahedral_normals_decode_back(self):
        n = np.array([[0, 1, 0], [0, -1, 0], [0.6, 0.8, 0], [0.3, -0.5, 0.81]], float)
        n /= np.linalg.norm(n, axis=1, keepdims=True)
        enc = rf.oct_encode(n).astype(float) / 32767
        z = 1 - np.abs(enc).sum(axis=1)
        xy = enc.copy()
        low = z < 0
        xy[low] = (1 - np.abs(xy[low][:, ::-1])) * np.where(xy[low] >= 0, 1, -1)
        back = np.concatenate([xy, z[:, None]], axis=1)
        back /= np.linalg.norm(back, axis=1, keepdims=True)
        self.assertLess(np.abs(back - n).max(), 1e-3)

    def test_roof_class_from_slopes(self):
        flat = np.array([1.0, 1.0])
        area = np.array([10.0, 10.0])
        slope = np.cos(np.radians(30))
        pitched = np.array([slope, slope])
        self.assertEqual(rf.classify_roof(flat, np.array([0.0, 0.0]), area, CONFIG), CONFIG["roof_class"]["flat"])
        self.assertEqual(rf.classify_roof(pitched, np.array([10.0, 12.0]), area, CONFIG), CONFIG["roof_class"]["shed"])
        self.assertEqual(rf.classify_roof(pitched, np.array([0.0, 180.0]), area, CONFIG), CONFIG["roof_class"]["gable"])
        four = np.array([slope] * 4)
        self.assertEqual(rf.classify_roof(four, np.array([0.0, 90.0, 180.0, 270.0]), np.full(4, 5.0), CONFIG),
                         CONFIG["roof_class"]["hip"])
        mixed = np.array([1.0, slope])
        self.assertEqual(rf.classify_roof(mixed, np.array([0.0, 0.0]), np.array([20.0, 5.0]), CONFIG),
                         CONFIG["roof_class"]["mixed"])


class MassingTest(unittest.TestCase):
    def test_outline_decodes_to_city_metres(self):
        objects = rf.decode_massing(massing_chunk(massing_boxes()), [0, 0, 2000, 2000])
        self.assertEqual(len(objects), 2)
        xs = [p[0] for p in objects[0]["ring"]]
        self.assertAlmostEqual(min(xs), -10, delta=0.2)
        self.assertAlmostEqual(objects[0]["base_m"], 100.0)
        self.assertAlmostEqual(objects[0]["eave_m"], 6.0)


class BuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = serve_fixture(None)
        cls.tmp = tempfile.TemporaryDirectory()
        cls.config = fixture_config(cls.server)
        cls.cache, cls.out = Path(cls.tmp.name) / "cache", Path(cls.tmp.name) / "out"
        cls.summary = rf.build_roofs(cls.cache, cls.out, config=cls.config, bbox=fixture_bbox(), roots=[])
        cls.index = json.loads((cls.out / "roofs-index.json").read_text(encoding="utf-8"))
        cls.meta = {m["id"]: m for item in cls.index["items"] if item["kind"] == "roof-meta"
                    for m in json.loads((cls.out / item["key"]).read_text(encoding="utf-8"))["buildings"]}

    @classmethod
    def tearDownClass(cls):
        cls.server.close()
        cls.tmp.cleanup()

    def test_match_rate_and_ids_are_kept(self):
        s = self.summary
        self.assertEqual((s["leaves"], s["buildings"], s["matched"]), (1, 3, 2))
        self.assertAlmostEqual(s["match_rate"], 0.6667, places=3)
        self.assertEqual(s["dropped"], {"unmatched": 1})
        self.assertEqual(sorted(self.meta), ["building-osm-way-1001", "building-osm-way-1002"])
        self.assertEqual(self.meta["building-osm-way-1001"]["globalId"], "{A}")
        self.assertEqual(self.meta["building-osm-way-1001"]["massing"], dict(column=0, row=0, index=0))
        self.assertEqual(self.meta["building-osm-way-1002"]["massing"]["index"], 1)

    def test_footprints_are_compared_in_epsg_3346(self):
        from pyproj import Transformer
        to = Transformer.from_crs("EPSG:4326", "EPSG:3346", always_xy=True).transform
        position, _, ranges = rf.decode_geometry(geometry_bytes())
        buildings, _, _ = rf.analyse_leaf(position, ranges, {k: [None] * 3 for k in CONFIG["source"]["fields"]},
                                          dict(centre=CENTRE), CONFIG, to)
        self.assertAlmostEqual(buildings[0]["polygon"].area, 20 * 10, delta=3)  # metres, not degrees
        self.assertAlmostEqual(buildings[1]["polygon"].area, 12 * 12, delta=3)
        self.assertGreater(buildings[0]["polygon"].centroid.x, 400000)  # an EPSG:3346 easting

    def test_finishes_become_slot_overrides(self):
        a, b = self.meta["building-osm-way-1001"], self.meta["building-osm-way-1002"]
        self.assertEqual((a["wallSlot"], a["roofSlot"]), (5, 16))
        self.assertEqual((b["wallSlot"], b["roofSlot"]), (6, 19))
        self.assertEqual(a["roofClass"], CONFIG["roof_class"]["gable"])
        self.assertEqual(b["roofClass"], CONFIG["roof_class"]["flat"])
        self.assertEqual(a["wall"], "Plytos")
        self.assertEqual(a["flags"], 0)

    def test_eave_to_ridge_check_flags_a_wrong_column(self):
        self.assertEqual(self.meta["building-osm-way-1001"]["flags"] & rf.RISE_MISMATCH, 0)
        self.assertEqual(self.meta["building-osm-way-1002"]["flags"] & rf.RISE_MISMATCH, rf.RISE_MISMATCH)

    def test_vertical_reference_removes_the_ground_gap(self):
        self.assertEqual(self.summary["y_mode"], "absolute")
        self.assertAlmostEqual(self.summary["elevation"]["median_m"], GROUND_GAP, places=1)
        item = next(i for i in self.index["items"] if i["kind"] == "roof-mesh")
        header, rows, vertices, indices = rf.unpack_leaf((self.out / item["key"]).read_bytes())
        top = vertices["pos"][:, 1].astype(float) + header["origin"][1]
        self.assertAlmostEqual(top.min(), 100.0 + 6.0, delta=0.05)  # gable eave: massing base + eave height
        self.assertAlmostEqual(top.max(), 100.0 + 9.0, delta=0.05)  # flat roof B eave is 9 m, ridge A is 9 m

    def test_packed_leaf_follows_vt36(self):
        item = next(i for i in self.index["items"] if i["kind"] == "roof-mesh")
        header, rows, vertices, indices = rf.unpack_leaf((self.out / item["key"]).read_bytes())
        self.assertEqual(header["node"], 1)
        self.assertEqual(vertices.dtype.itemsize, 36)
        self.assertEqual(len(indices) % 3, 0)
        self.assertLess(int(indices.max()), len(vertices))
        self.assertEqual(sum(r[2] for r in rows), len(indices))
        self.assertEqual(item["triangles"], 4 + 2)  # gable has two slopes (4 triangles), flat roof two
        by_key = {r[0]: r for r in rows}
        key_a = self.meta["building-osm-way-1001"]["featureKey"]
        self.assertEqual(by_key[key_a][3:6], (5, 16, CONFIG["roof_class"]["gable"]))
        first, count = by_key[key_a][1:3]
        used = vertices[indices[first:first + count]]
        self.assertTrue((used["key"] == key_a).all())
        self.assertTrue((used["slot"] == 16).all())
        self.assertTrue(((used["flags"] >> 2) & 7 == CONFIG["roof_class"]["gable"]).all())
        self.assertTrue((used["tint"] == 255).all())
        n = used["nrm"].astype(float) / 32767
        self.assertTrue((np.abs(n) <= 1.0).all())

    def test_mesh_items_carry_the_header_origin_and_a_bounding_radius(self):
        for item in (i for i in self.index["items"] if i["kind"] == "roof-mesh"):
            header, _, vertices, _ = rf.unpack_leaf((self.out / item["key"]).read_bytes())
            self.assertEqual(item["origin"], list(header["origin"]))
            self.assertEqual(len(item["origin"]), 3)
            farthest = float(np.sqrt((vertices["pos"].astype(float) ** 2).sum(axis=1).max()))
            self.assertAlmostEqual(item["radius"], farthest, delta=0.001)
            self.assertGreater(item["radius"], 0)
        for item in (i for i in self.index["items"] if i["kind"] == "roof-meta"):
            self.assertNotIn("origin", item)

    def test_index_entries_have_key_bytes_and_sha256(self):
        kinds = sorted(i["kind"] for i in self.index["items"])
        self.assertEqual(kinds, ["roof-mesh", "roof-meta"])
        for item in self.index["items"]:
            blob = (self.out / item["key"]).read_bytes()
            self.assertEqual(item["bytes"], len(blob))
            self.assertEqual(item["sha256"], hashlib.sha256(blob).hexdigest())
            if item["kind"] == "roof-mesh":
                self.assertIn(item["sha256"][:16], item["key"])
            self.assertTrue(item["key"].startswith("roofs/leaf-0001-"))

    def test_offline_replay_matches_and_needs_no_network(self):
        self.server.close()
        try:
            replay = rf.build_roofs(self.cache, Path(self.tmp.name) / "again", config=self.config,
                                    bbox=fixture_bbox(), offline=True, roots=[])
        finally:
            type(self).server = serve_fixture(None)  # keep tearDownClass happy
        online = json.loads((self.out / "roofs-index.json").read_text(encoding="utf-8"))
        again = json.loads((Path(self.tmp.name) / "again" / "roofs-index.json").read_text(encoding="utf-8"))
        self.assertEqual(online["items"], again["items"])
        self.assertEqual(replay["receipts_sha256"], self.summary["receipts_sha256"])
        self.assertGreater(self.summary["receipts"], 10)
        receipts = list((self.cache / ".receipts" / "roofs-3d").rglob("*.json"))
        self.assertTrue(receipts)

    def test_offline_without_cache_fails(self):
        with tempfile.TemporaryDirectory() as empty:
            with self.assertRaises(FileNotFoundError):
                rf.build_roofs(Path(empty) / "cache", Path(empty) / "out", config=self.config, bbox=fixture_bbox(),
                               offline=True, roots=[])


class LocalHeightTest(unittest.TestCase):
    def test_failed_reference_anchors_the_eave_to_the_massing(self):
        server = serve_fixture(None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                config = fixture_config(server, absolute_tolerance_m=0.5)  # the 2 m gap now counts as a failure
                summary = rf.build_roofs(Path(tmp) / "c", Path(tmp) / "o", config=config, bbox=fixture_bbox(), roots=[])
                index = json.loads((Path(tmp) / "o" / "roofs-index.json").read_text(encoding="utf-8"))
                item = next(i for i in index["items"] if i["kind"] == "roof-mesh")
                header, rows, vertices, _ = rf.unpack_leaf((Path(tmp) / "o" / item["key"]).read_bytes())
                top = vertices["pos"][:, 1].astype(float) + header["origin"][1]
                self.assertEqual(summary["y_mode"], "local")
                self.assertTrue(all(r[6] & rf.LOCAL_HEIGHT for r in rows))
                self.assertAlmostEqual(top.min(), 106.0, delta=0.05)
        finally:
            server.close()


class MainTest(unittest.TestCase):
    def test_render_assets_can_dispatch_to_main(self):
        from harness import render_assets
        self.assertEqual(render_assets.EXTERNAL["roofs"][1], "harness/roofs_3d.py")
        self.assertTrue(callable(rf.main) and callable(rf.build_roofs))

    def test_bad_bbox_is_rejected(self):
        with self.assertRaises(SystemExit):
            rf.main(["--bbox", "1,2,3"])


if __name__ == "__main__":
    unittest.main()
