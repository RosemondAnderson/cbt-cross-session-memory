# -*- coding: utf-8 -*-
"""Shared settings for the pipeline scripts.

Paths
    ROOT                repository root (the parent of this `scripts/` folder)
    PSYCHEVAL_CBT_DIR   folder with the PsychEval CBT cases; default <repo>/PsychEval/data/cbt
    CSM_WORK_DIR        folder for intermediate files that contain benchmark text or model
                        output; default <repo>/work (git-ignored)

API
    CHAT_API_KEY, CHAT_API_BASE, CHAT_MODEL_NAME are read from the environment. A variable that
    is not set there is taken from <repo>/.env (one KEY=VALUE per line; see .env.example).
"""
import csv
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
CONDITIONS = ("none", "summary", "structured")
GROUPS = CONDITIONS + ("oracle",)


def load_env(path=None):
    path = Path(path) if path else ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def data_dir():
    path = Path(os.environ.get("PSYCHEVAL_CBT_DIR") or ROOT / "PsychEval" / "data" / "cbt")
    if not path.is_dir():
        sys.exit(f"PsychEval CBT cases not found: {path}\n"
                 "Clone https://github.com/ECNU-ICALK/PsychEval into the repository folder, "
                 "or set PSYCHEVAL_CBT_DIR to its data/cbt folder.")
    return path


def work_dir(create=False):
    """The work folder; it is created only when a script is about to write into it."""
    path = Path(os.environ.get("CSM_WORK_DIR") or ROOT / "work")
    if create:
        path.mkdir(parents=True, exist_ok=True)
    return path


def api_config():
    """Return (api_key, base_url, model_name); stop with a message if one of them is missing."""
    load_env()
    values = {name: os.getenv(name) for name in ("CHAT_API_KEY", "CHAT_API_BASE", "CHAT_MODEL_NAME")}
    missing = [name for name, value in values.items() if not value]
    if missing:
        sys.exit(f"Missing API configuration: {missing}. Set them as environment variables "
                 f"or in {ROOT / '.env'} (see .env.example).")
    return values["CHAT_API_KEY"], values["CHAT_API_BASE"], values["CHAT_MODEL_NAME"]


SCORE_TEXT_COLUMNS = ("probe_id", "case", "phase", "condition", "exclude_reason")


def read_scores(path=None, included_only=True):
    """Read results/per_response_scores.csv into a list of dicts.

    Numeric cells become integers; an empty cell becomes None. Rows marked as excluded
    (included = 0) are dropped unless included_only is False.
    """
    path = Path(path) if path else RESULTS_DIR / "per_response_scores.csv"
    with open(path, encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if not included_only or r["included"] == "1"]
    for r in rows:
        for key, value in r.items():
            if key not in SCORE_TEXT_COLUMNS:
                r[key] = int(value) if value != "" else None
    return rows
