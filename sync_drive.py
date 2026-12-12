#!/usr/bin/env python3
"""
Idempotent Google Drive backup sync for Wordleball (`ag/wordleball/`).

- Removes any stale `wordle-moneyball` folder inside Drive `ag/` if present.
- Mirrors `wordleball/` code, datasets, rules registry, GitHub Actions workflow,
  and GitHub Pages `docs/` into Drive `ag/wordleball/`, updating existing files in-place.
- Excludes compiled binaries (`_wordle_core.so`), caches (`__pycache__`, `main_baseline_cache.json`),
  and local logs (`run.log`).
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "run.log"
AG_FOLDER_ID = "1KClefjm1idq6ONI6zoii06Jf03HQDV5s"

FILES_TO_SYNC: List[str] = [
    ".gitignore",
    "README.md",
    "_wordle_core.c",
    "priors.py",
    "rules_engine.py",
    "build_priors.py",
    "solver.py",
    "benchmark.py",
    "flight_runner.py",
    "publish_dashboard.py",
    "run_pipeline.py",
    "sync_drive.py",
    "rules_registry.json",
    "archive.json",
    "word_pool.json",
    "opener_cache.json",
    "blind_opener_cache.json",
    "alltime_history_cache.json",
    "benchmark_results.json",
    "docs/index.html",
    "docs/dashboard_data.js",
    "docs/sweep.html",
    ".github/workflows/daily_wordle.yml",
    ".github/workflows/flight_audit.yml",
    ".git/config",
    "raw_data/valid_all.txt",
    "raw_data/original_curated.txt",
    "raw_data/wordlebot_3158.txt",
]


def setup_logger() -> logging.Logger:
    logger = logging.getLogger("wordleball.sync_drive")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = logging.FileHandler(LOG_PATH, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
        logger.addHandler(fh)
    return logger


def _run_gdrive_read(args: List[str]) -> object:
    proc = subprocess.run(["gdrive", *args, "--json"], check=True, capture_output=True, text=True)
    out = proc.stdout.strip()
    return json.loads(out) if out else []


def _run_gdrive_mutate(args: List[str]) -> str:
    proc = subprocess.run(["gdrive", *args], check=True, capture_output=True, text=True)
    return proc.stdout.strip()


def _list_folder(folder_id: str) -> List[Dict[str, object]]:
    res = _run_gdrive_read(["readonly", "ls", folder_id])
    return res if isinstance(res, list) else []


def _ensure_folder(parent_id: str, name: str, existing: List[Dict[str, object]], logger: logging.Logger) -> str:
    for item in existing:
        if item.get("name") == name and item.get("mimeType") == "application/vnd.google-apps.folder":
            return str(item["id"])
    _run_gdrive_mutate(["mutate", "mkdir", name, "--parent", parent_id])
    refreshed = _list_folder(parent_id)
    for item in refreshed:
        if item.get("name") == name and item.get("mimeType") == "application/vnd.google-apps.folder":
            fid = str(item["id"])
            logger.info("Created Drive folder %s (%s) under %s", name, fid, parent_id)
            return fid
    raise RuntimeError(f"Created Drive folder '{name}' under {parent_id} but could not resolve its ID")


def sync_to_drive(ag_folder_id: str = AG_FOLDER_ID) -> Dict[str, object]:
    logger = setup_logger()
    logger.info("=== Wordleball: Starting Google Drive backup sync ===")

    ag_items = _list_folder(ag_folder_id)
    removed_stale: List[str] = []
    for item in ag_items:
        if item.get("name") == "wordle-moneyball":
            _run_gdrive_mutate(["mutate", "trash", str(item["id"])])
            removed_stale.append(str(item["id"]))
            logger.info("Trashed stale Drive folder wordle-moneyball (%s)", item["id"])

    root_id = _ensure_folder(ag_folder_id, "wordleball", ag_items, logger)

    folder_ids: Dict[str, str] = {"": root_id}
    folder_contents: Dict[str, Dict[str, str]] = {}

    def get_dir_id(rel_dir: str) -> str:
        if rel_dir in folder_ids:
            return folder_ids[rel_dir]
        parts = rel_dir.split("/")
        cur_rel = ""
        cur_id = root_id
        for part in parts:
            next_rel = f"{cur_rel}/{part}" if cur_rel else part
            if next_rel not in folder_ids:
                items = _list_folder(cur_id)
                cur_id = _ensure_folder(cur_id, part, items, logger)
                folder_ids[next_rel] = cur_id
            else:
                cur_id = folder_ids[next_rel]
            cur_rel = next_rel
        return cur_id

    def get_existing_files(rel_dir: str) -> Dict[str, str]:
        if rel_dir not in folder_contents:
            did = get_dir_id(rel_dir)
            items = _list_folder(did)
            folder_contents[rel_dir] = {
                str(it["name"]): str(it["id"])
                for it in items
                if it.get("mimeType") != "application/vnd.google-apps.folder"
            }
        return folder_contents[rel_dir]

    uploaded = 0
    updated = 0
    skipped = 0

    for rel_path in FILES_TO_SYNC:
        local_path = BASE_DIR / rel_path
        if not local_path.exists():
            skipped += 1
            logger.warning("Skipping missing file: %s", rel_path)
            continue

        rel_dir = str(Path(rel_path).parent)
        if rel_dir == ".":
            rel_dir = ""
        fname = local_path.name
        parent_id = get_dir_id(rel_dir)
        existing_map = get_existing_files(rel_dir)

        if fname in existing_map:
            fid = existing_map[fname]
            _run_gdrive_mutate(["mutate", "update", fid, str(local_path)])
            updated += 1
            logger.info("Updated %s (%s)", rel_path, fid)
        else:
            out = _run_gdrive_mutate(["mutate", "upload", str(local_path), "--parent", parent_id])
            uploaded += 1
            logger.info("Uploaded %s -> %s", rel_path, out)

    return {
        "brand": "Wordleball",
        "status": "ok",
        "drive_folder_id": root_id,
        "drive_folder_url": f"https://drive.google.com/drive/folders/{root_id}",
        "stale_wordle_moneyball_removed": removed_stale,
        "files_uploaded": uploaded,
        "files_updated": updated,
        "files_skipped": skipped,
        "total_synced": uploaded + updated,
    }


if __name__ == "__main__":
    summary = sync_to_drive()
    print(json.dumps(summary, indent=2))
