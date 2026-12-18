"""Vilnius's 21 municipal districts (seniūnijos): payload checks and stable IDs by name.

The live layer (opencity.idvilnius.lt, Miesto_valdymas/Seniunijos_public/MapServer/1) has no NR field.
NR is the official district number, the first digits of the layer-2 `sen_id_uni` codes.
Frozen files from the retired Open_Data service already carry NR and pass through unchanged.
"""

import json
from pathlib import Path
import unicodedata

DISTRICT_NR = {
    "verkiai": 1, "zirmunai": 2, "snipiskes": 3, "fabijoniskes": 4, "seskine": 5, "zverynas": 6,
    "pasilaiciai": 7, "justiniskes": 8, "virsuliskes": 9, "karoliniskes": 10, "lazdynai": 11,
    "pilaite": 12, "antakalnis": 13, "naujoji vilnia": 14, "rasos": 15, "senamiestis": 16,
    "naujamiestis": 17, "vilkpede": 18, "naujininkai": 19, "paneriai": 20, "grigiskes": 21,
}


def normalize_name(name):
    """Lower-case a Lithuanian name without diacritics, so `Žvėrynas` matches `ZVERYNAS`."""
    plain = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return " ".join(plain.casefold().split())


def reject_non_json(path, content_type, url):
    """Raise a clear error when a .json/.geojson download is HTML or an ArcGIS error envelope."""
    head = Path(path).read_bytes()[:512].lstrip().decode("utf-8", "replace")
    if "html" in (content_type or "").lower() or head[:1] not in "{[":
        raise ValueError(f"Expected JSON from {url} but got content type {content_type!r}"
                         f" starting {head[:60]!r}. The service may be down.")
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except ValueError as error:
        raise ValueError(f"Unparseable JSON from {url}: {error}") from error
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        error = data["error"]
        raise ValueError(f"ArcGIS error {error.get('code')} from {url}: {error.get('message')}")


def read_districts_geojson(path):
    """The district FeatureCollection with SENIUNIJA and NR on every feature; fail unless all 21 districts match."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        raise ValueError(f"District file {path} holds an ArcGIS error: {data['error'].get('message')}")
    features = data.get("features") if isinstance(data, dict) else None
    if not features:
        raise ValueError(f"District file {path} has no features.")
    seen = {}
    for feature in features:
        props = feature["properties"]
        key = normalize_name(props.get("SENIUNIJA", ""))
        if key not in DISTRICT_NR:
            raise ValueError(f"Unknown district name {props.get('SENIUNIJA')!r} in {path}.")
        if key in seen:
            raise ValueError(f"Duplicate district {props['SENIUNIJA']!r} in {path}.")
        seen[key] = True
        props.setdefault("NR", DISTRICT_NR[key])
    if len(seen) != len(DISTRICT_NR):
        missing = sorted(set(DISTRICT_NR) - set(seen))
        raise ValueError(f"District file {path} lacks {len(missing)} districts: {', '.join(missing)}.")
    return data
