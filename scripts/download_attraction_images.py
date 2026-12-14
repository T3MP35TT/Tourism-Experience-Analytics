from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import time
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CATALOGUE = ROOT / "artifacts" / "attraction_catalogue.csv"
IMAGE_DIR = ROOT / "images"
MANIFEST = IMAGE_DIR / "manifest.csv"
COMMONS_API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = (
    "TourismExperienceAnalytics/1.0 "
    "(educational attraction-image downloader; local project use)"
)

# Search aliases help the Commons search engine find common local names.
# The downloader still checks candidate titles/descriptions before accepting a file.
ALIASES: dict[str, list[str]] = {
    "369": ["Kuta Beach Bali", "Pantai Kuta Bali"],
    "481": ["Nusa Dua Beach Bali", "Pantai Nusa Dua"],
    "640": ["Sacred Monkey Forest Sanctuary Ubud", "Ubud Monkey Forest"],
    "650": ["Sanur Beach Bali", "Pantai Sanur"],
    "673": ["Seminyak Beach Bali", "Pantai Seminyak"],
    "737": ["Tanah Lot Temple Bali", "Pura Tanah Lot"],
    "748": ["Tegallalang Rice Terrace Bali", "Tegalalang Rice Terraces"],
    "749": ["Tegenungan Waterfall Bali", "Air Terjun Tegenungan"],
    "824": ["Uluwatu Temple Bali", "Pura Luhur Uluwatu"],
    "841": ["Waterbom Bali Kuta"],
    "877": ["Balekambang Beach Malang", "Pantai Balekambang"],
    "888": ["Bromo Tengger Semeru National Park", "Mount Bromo National Park"],
    "897": ["Coban Rondo Waterfall Malang", "Air Terjun Coban Rondo"],
    "913": ["Goa Cina Beach Malang", "Pantai Goa Cina"],
    "920": ["Jodipan Colorful Village Malang", "Kampung Warna Warni Jodipan"],
    "928": ["Khayangan Reflexology Malang"],
    "937": ["Malang City Square Alun Alun Malang"],
    "947": ["Mount Semeru Volcano Indonesia", "Gunung Semeru"],
    "949": ["Museum Malang Tempo Doeloe", "Museum Malang Tempo Dulu"],
    "975": ["Sempu Island Malang", "Pulau Sempu"],
    "1133": ["Jomblang Cave Yogyakarta", "Goa Jomblang"],
    "1137": ["Kalibiru National Park Yogyakarta", "Wisata Alam Kalibiru"],
    "1166": ["Malioboro Road Yogyakarta", "Jalan Malioboro"],
    "1171": ["Merapi Volcano Yogyakarta", "Mount Merapi"],
    "1220": ["Ramayana Ballet Prambanan Indonesia", "Sendratari Ramayana Prambanan"],
    "1225": ["Ratu Boko Temple Yogyakarta", "Candi Ratu Boko"],
    "1238": ["Sewu Temple Prambanan", "Candi Sewu"],
    "1278": ["Ullen Sentalu Museum Yogyakarta"],
    "1280": ["Water Castle Tamansari Yogyakarta", "Taman Sari Yogyakarta"],
    "1297": ["Yogyakarta Palace Kraton Yogyakarta", "Keraton Yogyakarta"],
}

STOPWORDS = {
    "the", "of", "and", "at", "in", "on", "bali", "indonesia", "yogyakarta",
    "malang", "city", "beach", "temple", "museum", "national", "park", "island",
    "waterfall", "volcano", "road", "sanctuary", "village", "cave", "palace",
}


def clean_html(value: Any) -> str:
    if value is None:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    return re.sub(r"\s+", " ", html.unescape(text)).strip()


def tokens(value: str) -> set[str]:
    words = set(re.findall(r"[a-z0-9]+", str(value).casefold()))
    return {word for word in words if len(word) > 1 and word not in STOPWORDS}


def candidate_score(target: str, aliases: list[str], title: str, description: str) -> float:
    candidate = f"{title} {description}"
    candidate_tokens = tokens(candidate)
    if not candidate_tokens:
        return 0.0
    scores = []
    for alias in aliases:
        target_tokens = tokens(alias)
        if not target_tokens:
            continue
        overlap = len(target_tokens & candidate_tokens) / len(target_tokens)
        title_ratio = SequenceMatcher(None, alias.casefold(), title.casefold()).ratio()
        # Exact distinctive tokens matter most; fuzzy similarity is a secondary signal.
        scores.append(0.78 * overlap + 0.22 * title_ratio)
    return max(scores, default=0.0)


def is_real_catalogue_record(row: pd.Series) -> bool:
    address = str(row.get("AttractionAddress", "")).strip().casefold()
    name = str(row.get("Attraction", "")).strip()
    # The expanded catalogue contains templated records with Main Street addresses.
    # They are synthetic catalogue placeholders, not individually identifiable sites.
    return bool(name and not address.startswith("main street"))


def fetch_candidates(session: requests.Session, query: str) -> list[dict[str, Any]]:
    params = {
        "action": "query",
        "format": "json",
        "generator": "search",
        "gsrsearch": f'filetype:bitmap "{query}"',
        "gsrnamespace": 6,
        "gsrlimit": 10,
        "prop": "imageinfo",
        "iiprop": "url|extmetadata|mime",
        "iiurlwidth": 1200,
    }
    response = session.get(COMMONS_API, params=params, timeout=40)
    response.raise_for_status()
    payload = response.json()
    pages = payload.get("query", {}).get("pages", {})
    candidates = []
    for page in pages.values():
        infos = page.get("imageinfo", [])
        if not infos:
            continue
        info = infos[0]
        mime = str(info.get("thumbmime") or info.get("mime") or "")
        if not mime.startswith("image/") or mime in {"image/svg+xml", "image/gif"}:
            continue
        extmeta = info.get("extmetadata", {})
        title = str(page.get("title", "")).removeprefix("File:")
        description = " ".join(
            clean_html(extmeta.get(key, {}).get("value", ""))
            for key in ("ImageDescription", "ObjectName", "Categories")
        )
        candidates.append({
            "title": title,
            "description": description,
            "url": info.get("thumburl") or info.get("url"),
            "mime": mime,
            "file_page": "https://commons.wikimedia.org/wiki/" + str(page.get("title", "")).replace(" ", "_"),
            "artist": clean_html(extmeta.get("Artist", {}).get("value", "")),
            "credit": clean_html(extmeta.get("Credit", {}).get("value", "")),
            "license": clean_html(extmeta.get("LicenseShortName", {}).get("value", "")),
            "license_url": clean_html(extmeta.get("LicenseUrl", {}).get("value", "")),
            "attribution": clean_html(extmeta.get("Attribution", {}).get("value", "")),
        })
    return candidates


def choose_candidate(row: pd.Series, candidates: list[dict[str, Any]], aliases: list[str], min_score: float) -> tuple[dict[str, Any] | None, float]:
    scored = []
    target = str(row["Attraction"])
    for item in candidates:
        score = candidate_score(target, aliases, item["title"], item["description"])
        scored.append((score, item))
    if not scored:
        return None, 0.0
    scored.sort(key=lambda pair: pair[0], reverse=True)
    score, best = scored[0]
    # Conservative gate: do not attach a generic or weakly related image.
    if score < min_score:
        return None, score
    return best, score


def extension_for(mime: str, url: str) -> str:
    mime_map = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}
    if mime in mime_map:
        return mime_map[mime]
    suffix = Path(url.split("?", 1)[0]).suffix.casefold()
    return suffix if suffix in {".jpg", ".jpeg", ".png", ".webp"} else ".jpg"


def download_file(session: requests.Session, url: str, destination: Path) -> None:
    response = session.get(url, stream=True, timeout=60)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if not content_type.startswith("image/"):
        raise ValueError(f"Expected image response, received {content_type!r}")
    temp_path = destination.with_suffix(destination.suffix + ".part")
    size = 0
    with temp_path.open("wb") as handle:
        for chunk in response.iter_content(chunk_size=64 * 1024):
            if chunk:
                size += len(chunk)
                if size > 15 * 1024 * 1024:
                    raise ValueError("Image exceeds the 15 MB safety limit")
                handle.write(chunk)
    if size < 5_000:
        temp_path.unlink(missing_ok=True)
        raise ValueError("Image file was unexpectedly small")
    temp_path.replace(destination)


def write_manifest(rows: list[dict[str, Any]]) -> None:
    fields = [
        "AttractionId", "Attraction", "AttractionAddress", "RecordType", "Status",
        "ImageFile", "MatchedFileTitle", "SourceFilePage", "Artist", "Credit",
        "License", "LicenseURL", "Attribution", "MatchScore", "SearchQuery", "Notes",
    ]
    with MANIFEST.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch verified attraction photos from Wikimedia Commons.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing attraction images.")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between Commons queries (default: 1).")
    parser.add_argument("--min-score", type=float, default=0.38, help="Minimum title/description match score (default: 0.38).")
    args = parser.parse_args()

    if not CATALOGUE.exists():
        print(f"ERROR: catalogue not found: {CATALOGUE}")
        return 2

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    catalogue = pd.read_csv(CATALOGUE, dtype={"AttractionId": str})
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})

    rows: list[dict[str, Any]] = []
    previous_manifest: dict[str, dict[str, Any]] = {}
    if MANIFEST.exists():
        try:
            previous_df = pd.read_csv(MANIFEST, dtype={"AttractionId": str}).fillna("")
            previous_manifest = {str(row["AttractionId"]): row.to_dict() for _, row in previous_df.iterrows()}
        except Exception:
            previous_manifest = {}
    real_records = catalogue[catalogue.apply(is_real_catalogue_record, axis=1)].copy()
    synthetic_records = catalogue[~catalogue.apply(is_real_catalogue_record, axis=1)].copy()
    print(f"Catalogue: {len(catalogue):,} records")
    print(f"Identifiable attraction sites: {len(real_records):,}")
    print(f"Synthetic placeholder records: {len(synthetic_records):,} (no unique site photo will be assigned)\n")

    for _, row in synthetic_records.iterrows():
        rows.append({
            "AttractionId": row["AttractionId"], "Attraction": row["Attraction"],
            "AttractionAddress": row["AttractionAddress"], "RecordType": "synthetic_placeholder",
            "Status": "no_unique_real_site", "ImageFile": "", "MatchedFileTitle": "",
            "SourceFilePage": "", "Artist": "", "Credit": "", "License": "",
            "LicenseURL": "", "Attribution": "", "MatchScore": "", "SearchQuery": "",
            "Notes": "Generated catalogue placeholder; no verified real-world attraction photo assigned.",
        })

    for index, (_, row) in enumerate(real_records.iterrows(), start=1):
        attraction_id = str(row["AttractionId"])
        name = str(row["Attraction"])
        aliases = ALIASES.get(attraction_id, [name])
        existing = list(IMAGE_DIR.glob(f"{attraction_id}.*"))
        if existing and not args.overwrite:
            prior = previous_manifest.get(attraction_id, {})
            kept = {key: prior.get(key, "") for key in [
                "AttractionId", "Attraction", "AttractionAddress", "RecordType", "Status",
                "ImageFile", "MatchedFileTitle", "SourceFilePage", "Artist", "Credit",
                "License", "LicenseURL", "Attribution", "MatchScore", "SearchQuery", "Notes",
            ]}
            kept.update({
                "AttractionId": attraction_id, "Attraction": name,
                "AttractionAddress": row["AttractionAddress"], "RecordType": "real_site",
                "Status": "already_downloaded",
                "ImageFile": str(existing[0].relative_to(ROOT)).replace("\\", "/"),
            })
            rows.append(kept)
            print(f"[{index:02d}/{len(real_records):02d}] {name}: existing image kept")
            continue

        picked = None
        picked_score = 0.0
        selected_query = ""
        errors = []
        query_terms = list(dict.fromkeys(aliases + [f"{name} {row.get('AttractionAddress', '')}".strip()]))
        for query in query_terms:
            try:
                candidates = fetch_candidates(session, query)
                candidate, score = choose_candidate(row, candidates, aliases, args.min_score)
                if candidate and score > picked_score:
                    picked, picked_score, selected_query = candidate, score, query
                if picked and picked_score >= 0.72:
                    break
            except Exception as exc:  # keep going when Commons throttles or a query fails
                errors.append(f"{type(exc).__name__}: {exc}")
            time.sleep(max(args.delay, 0.5))

        record = {
            "AttractionId": attraction_id, "Attraction": name,
            "AttractionAddress": row["AttractionAddress"], "RecordType": "real_site",
            "Status": "not_found", "ImageFile": "", "MatchedFileTitle": "",
            "SourceFilePage": "", "Artist": "", "Credit": "", "License": "",
            "LicenseURL": "", "Attribution": "", "MatchScore": round(picked_score, 3),
            "SearchQuery": selected_query, "Notes": "; ".join(errors[:2]),
        }
        if picked:
            ext = extension_for(picked["mime"], picked["url"])
            destination = IMAGE_DIR / f"{attraction_id}{ext}"
            try:
                download_file(session, picked["url"], destination)
                record.update({
                    "Status": "downloaded",
                    "ImageFile": str(destination.relative_to(ROOT)).replace("\\", "/"),
                    "MatchedFileTitle": picked["title"],
                    "SourceFilePage": picked["file_page"],
                    "Artist": picked["artist"], "Credit": picked["credit"],
                    "License": picked["license"], "LicenseURL": picked["license_url"],
                    "Attribution": picked["attribution"],
                    "Notes": "Photo downloaded from Wikimedia Commons. Check the file page and licence before public redistribution.",
                })
                print(f"[{index:02d}/{len(real_records):02d}] {name}: DOWNLOADED ({picked_score:.2f})")
            except Exception as exc:
                destination.unlink(missing_ok=True)
                record["Status"] = "download_failed"
                record["Notes"] = f"{type(exc).__name__}: {exc}"
                print(f"[{index:02d}/{len(real_records):02d}] {name}: download failed — {exc}")
        else:
            print(f"[{index:02d}/{len(real_records):02d}] {name}: no reliable match found")
        rows.append(record)

    rows.sort(key=lambda item: (int(item["AttractionId"]) if str(item["AttractionId"]).isdigit() else 10**12))
    write_manifest(rows)
    downloaded = sum(item["Status"] in {"downloaded", "already_downloaded"} for item in rows)
    missing_real = sum(item["RecordType"] == "real_site" and item["Status"] not in {"downloaded", "already_downloaded"} for item in rows)
    synthetic = sum(item["RecordType"] == "synthetic_placeholder" for item in rows)
    print("\nIMAGE DOWNLOAD SUMMARY")
    print(f"  Downloaded / already present : {downloaded}")
    print(f"  Real sites without a photo   : {missing_real}")
    print(f"  Synthetic placeholders       : {synthetic}")
    print(f"  Manifest                     : {MANIFEST}")
    print("\nOpen images/manifest.csv for source, author and licence details.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
