"""Téléchargement des CSV bruts de football-data.co.uk vers data/raw/."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import time
from datetime import date, datetime, timezone
from pathlib import Path

import requests

from src.config import data_dir, load_config

log = logging.getLogger(__name__)


def season_code(start_year: int) -> str:
    """2023 -> '2324'."""
    return f"{start_year % 100:02d}{(start_year + 1) % 100:02d}"


def current_season_start(today: date | None = None) -> int:
    today = today or date.today()
    return today.year if today.month >= 7 else today.year - 1


def download_season(league: str, start_year: int, base_url: str, raw_dir: Path,
                    force: bool = False, timeout: int = 30, retries: int = 3) -> Path | None:
    code = season_code(start_year)
    dest = raw_dir / league / f"{league}_{code}.csv"
    if dest.exists() and not force:
        log.info("déjà présent : %s", dest.name)
        return dest

    url = f"{base_url}/{code}/{league}.csv"
    resp = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, timeout=timeout,
                                headers={"User-Agent": "football9amer/0.1"})
            break
        except requests.RequestException as exc:
            log.warning("tentative %d/%d échouée (%s) : %s", attempt, retries, url, exc)
            time.sleep(2 ** attempt)
    if resp is None:
        log.error("échec réseau : %s", url)
        return None
    if resp.status_code == 404:
        log.warning("introuvable (404) : %s", url)
        return None
    resp.raise_for_status()

    content = resp.content
    if b"HomeTeam" not in content[:2000]:
        log.warning("contenu inattendu (pas un CSV de matchs) : %s", url)
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(content)
    entry = {
        "league": league, "season": code, "url": url, "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    with open(raw_dir / "manifest.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    log.info("téléchargé : %s (%d octets)", dest.name, len(content))
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge les CSV bruts.")
    parser.add_argument("--force", action="store_true", help="re-télécharge tout")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    cfg = load_config("data")
    raw_dir = data_dir() / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    current = current_season_start()

    ok, missing = 0, []
    for league in cfg["leagues"]:
        for start in range(cfg["seasons"]["start"], cfg["seasons"]["end"] + 1):
            path = download_season(
                league, start, cfg["source"]["base_url"], raw_dir,
                force=args.force or start == current,   # la saison en cours est rafraîchie
                timeout=cfg["source"]["timeout"], retries=cfg["source"]["retries"],
            )
            if path:
                ok += 1
            else:
                missing.append(f"{league}_{season_code(start)}")
    print(f"\nOK : {ok} fichiers | manquants : {missing or 'aucun'}")


if __name__ == "__main__":
    main()
