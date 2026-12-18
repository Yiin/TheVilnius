import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from harness import context as context_module
from harness.context import BuildContext
from harness.districts import DISTRICT_NR, normalize_name, read_districts_geojson, reject_non_json

LIVE = ["Naujininkai", "Paneriai", "Lazdynai", "Grigiškės", "Vilkpėdė", "Senamiestis", "Naujamiestis", "Rasos",
        "Karoliniškės", "Žvėrynas", "Šnipiškės", "Viršuliškės", "Naujoji Vilnia", "Šeškinė", "Justiniškės", "Pilaitė",
        "Žirmūnai", "Fabijoniškės", "Pašilaičiai", "Antakalnis", "Verkiai"]
OLD_URL = context_module.FROZEN_SOURCES["inventory-vilnius/districts-seniunijos.geojson"][1]
NEW_KEY = "inventory-vilnius/districts-seniunijos.geojson"
NEW_URL = "https://opencity.idvilnius.lt/gis/rest/services/Miesto_valdymas/Seniunijos_public/MapServer/1/query"


def collection(names, **extra):
    return {"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"SENIUNIJA": n, **extra}, "geometry": None} for n in names]}


class DistrictTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(self.directory, ignore_errors=True))

    def write(self, name, value):
        path = self.directory / name
        path.write_text(value if isinstance(value, str) else json.dumps(value), encoding="utf-8")
        return path

    def test_all_21_live_names_get_distinct_official_numbers(self):
        data = read_districts_geojson(self.write("live.geojson", collection(LIVE)))
        numbers = {f["properties"]["SENIUNIJA"]: f["properties"]["NR"] for f in data["features"]}
        self.assertEqual(sorted(numbers.values()), list(range(1, 22)))
        self.assertEqual((numbers["Justiniškės"], numbers["Fabijoniškės"], numbers["Senamiestis"]), (8, 4, 16))

    def test_names_match_without_diacritics_or_case(self):
        self.assertEqual(normalize_name("  ŽVĖRYNAS "), "zverynas")
        self.assertEqual(normalize_name("Naujoji   Vilnia"), "naujoji vilnia")
        self.assertEqual(len(DISTRICT_NR), 21)
        shouting = [n.upper() for n in LIVE]
        data = read_districts_geojson(self.write("up.geojson", collection(shouting)))
        self.assertEqual(len(data["features"]), 21)

    def test_missing_unknown_and_duplicate_districts_fail(self):
        with self.assertRaisesRegex(ValueError, "lacks 1 districts"):
            read_districts_geojson(self.write("a.geojson", collection(LIVE[:-1])))
        with self.assertRaisesRegex(ValueError, "Unknown district"):
            read_districts_geojson(self.write("b.geojson", collection([*LIVE[:-1], "Atlantis"])))
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_districts_geojson(self.write("c.geojson", collection([*LIVE, "Verkiai"])))

    def test_frozen_file_keeps_its_own_numbers(self):
        frozen = collection(LIVE, NR=99)
        data = read_districts_geojson(self.write("frozen.geojson", frozen))
        self.assertEqual({f["properties"]["NR"] for f in data["features"]}, {99})

    def test_html_and_arcgis_error_payloads_are_rejected(self):
        html = self.write("page.geojson", "<html><body>503</body></html>")
        with self.assertRaisesRegex(ValueError, "Expected JSON"):
            reject_non_json(html, "text/html", "https://example.test/q")
        error = self.write("error.geojson", {"error": {"code": 500, "message": "Service not started"}})
        with self.assertRaisesRegex(ValueError, "ArcGIS error 500"):
            reject_non_json(error, "application/json;charset=UTF-8", "https://example.test/q")
        with self.assertRaisesRegex(ValueError, "ArcGIS error"):
            read_districts_geojson(error)
        html_as_json = self.write("html200.geojson", "<html>hello</html>")
        with self.assertRaisesRegex(ValueError, "Expected JSON"):
            reject_non_json(html_as_json, "application/json", "https://example.test/q")
        good = self.write("good.geojson", collection(LIVE))
        reject_non_json(good, "application/geo+json;charset=UTF-8", "https://example.test/q")

    def test_download_rejects_html_with_http_200(self):
        context = BuildContext({"_directory": str(self.directory)}, self.directory / "cache", False)

        def fake_curl(args, **_):
            Path(args[args.index("--output") + 1]).write_text("<html>maintenance</html>")
            return subprocess.CompletedProcess(args, 0, stdout="text/html")

        with mock.patch.object(context_module.subprocess, "run", fake_curl):
            with self.assertRaisesRegex(ValueError, "Expected JSON"):
                context.fetch(NEW_KEY, NEW_URL)
        self.assertFalse((self.directory / "cache" / NEW_KEY).exists())

    def test_frozen_cache_serves_offline_builds_after_the_url_change(self):
        cache = self.directory / "cache"
        old_key = "inventory-vilnius/districts.geojson"
        context = BuildContext({"_directory": str(self.directory)}, cache, False)

        def fake_curl(args, **_):
            Path(args[args.index("--output") + 1]).write_text(json.dumps(collection(LIVE, NR=5)))
            return subprocess.CompletedProcess(args, 0, stdout="application/geo+json")

        with mock.patch.object(context_module.subprocess, "run", fake_curl):
            context.fetch(old_key, OLD_URL)
        offline = BuildContext({"_directory": str(self.directory)}, cache, True)
        path = offline.fetch(NEW_KEY, NEW_URL)
        self.assertEqual(path, (cache / old_key).resolve())
        self.assertEqual(read_districts_geojson(path)["features"][0]["properties"]["NR"], 5)


if __name__ == "__main__":
    unittest.main()
