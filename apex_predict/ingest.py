"""Fetch complete, paginated Jolpica results, with timeouts and atomic output."""
from __future__ import annotations

import csv
import io
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .demo import FIELDS

BASE_URL = "https://api.jolpi.ca/ergast/f1"


def _get_json(url: str) -> dict:
    request = Request(url, headers={"User-Agent": "ApexPredict/1.0 (educational F1 analysis)"})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code != 429 or attempt == 2:
                raise RuntimeError(f"Jolpica request failed (HTTP {exc.code}). Dataset was not changed.") from exc
            try:
                retry_after = float(exc.headers.get("Retry-After", "2"))
            except ValueError:
                retry_after = 2
            if retry_after > 60:
                raise RuntimeError("Jolpica requests a long retry delay. Try the import again later.") from exc
            time.sleep(max(.5, retry_after))
        except (URLError, OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot download Jolpica results: {exc}. Dataset was not changed.") from exc
    raise RuntimeError("Jolpica request failed.")


def fetch_season(season: int) -> list[dict]:
    """Pagination counts driver results, not races; partial race pages are merged."""
    rows: list[dict] = []
    offset = 0
    while True:
        payload = _get_json(f"{BASE_URL}/{season}/results.json?limit=100&offset={offset}")
        try:
            data = payload["MRData"]
            total = int(data["total"])
            page_rows = []
            for race in data["RaceTable"]["Races"]:
                for result in race["Results"]:
                    driver, constructor = result["Driver"], result["Constructor"]
                    page_rows.append(dict(zip(FIELDS, [int(race["season"]), int(race["round"]),
                        race["raceName"], race["date"], race["Circuit"]["circuitId"],
                        driver["driverId"], f"{driver['givenName']} {driver['familyName']}",
                        constructor["constructorId"], constructor["name"], int(result["grid"]),
                        int(result["position"]), float(result["points"]), result["status"]])))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Unexpected Jolpica response format. Dataset was not changed.") from exc
        if not page_rows:
            if offset < total:
                raise RuntimeError("Jolpica returned an incomplete season. Dataset was not changed.")
            break
        rows.extend(page_rows)
        offset += len(page_rows)
        if offset >= total:
            break
        time.sleep(.3)
    if not rows:
        raise RuntimeError(f"No completed race results found for {season}.")
    return rows


def fetch_results(start: int, end: int, output: Path) -> dict:
    if not 1950 <= start <= end <= datetime.now().year:
        raise ValueError("Use seasons between 1950 and the current year, in ascending order.")
    rows = []
    for season in range(start, end + 1):
        print(f"Fetching {season} race results…", flush=True)
        rows.extend(fetch_season(season))
        time.sleep(.3)
    # Use the same validation as the runtime before replacing an existing file.
    from .portable import validate_csv
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    encoded = buffer.getvalue().encode("utf-8")
    validate_csv(encoded)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as stream:
        temp_path = Path(stream.name)
        stream.write(encoded)
    try:
        os.replace(temp_path, output)
    finally:
        temp_path.unlink(missing_ok=True)
    metadata = {"kind": "historical", "source": "Jolpica F1 / Ergast-compatible API",
                "url": BASE_URL, "seasons": list(range(start, end + 1)),
                "last_updated": datetime.now(timezone.utc).isoformat(),
                "description": "Grand Prix classified race results; excludes sprint sessions and raw car telemetry."}
    output.with_name("metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return {"rows": len(rows), "races": len({(r['season'], r['round']) for r in rows}), "path": str(output)}
