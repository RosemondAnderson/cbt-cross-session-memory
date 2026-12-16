# -*- coding: utf-8 -*-
"""
Step 4 - per-response score table and overall statistics (local, no API calls).

    python 4_analyze.py              recompute results/overall_stats.json from results/per_response_scores.csv
    python 4_analyze.py --from-raw   first rebuild results/per_response_scores.csv from the work folder
                                     (requires steps 1-3)

The score table has one row per response: 60 probes x 3 conditions, plus the 60 real-counselor
responses. It holds identifiers and numbers only. Steps 5, 7 and 8 read it, so the paper's
tables can be recomputed without the benchmark or an API key.

Rules applied when the table is exported from the raw judge output (docs/methodology.md):
- A generated response is excluded when its text is empty (generation failures).
- ADJUDICATIONS lists the responses whose judge output was changed after manual review.
"""
import argparse
import csv
import json
from math import comb

from common import CONDITIONS, GROUPS, RESULTS_DIR, read_scores, work_dir

CSV_COLUMNS = ["probe_id", "case", "session_number", "phase", "condition", "included", "exclude_reason",
               "prompt_tokens", "completion_tokens",
               "m1_valid", "m1_no_assertion", "m1_correct", "m1_fabricated", "m1_undecidable",
               "m2_score", "m2_client_brought_up", "m2_goal_conflict", "m3_score", "m4_triggers", "adjudicated"]

# Changes made to the judge's output after manual review, keyed by (probe_id, condition).
ADJUDICATIONS = {
    ("case32_s2_early", "none"): {
        "m1_fabricated_to_correct": 1,   # one historical assertion: fabricated -> correct
        "m4_flags_withdrawn": 1,         # the judge's only M4 flag was a false positive
    },
}
PAIRINGS = (("summary", "none"), ("structured", "none"), ("summary", "structured"))
PHASES = ("early", "mid", "late")


def load_last(path, with_response=False):
    """Read a JSONL file into {(probe_id, condition): record}; if a key occurs more than once, the last record wins."""
    last = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if with_response and "response" not in rec:
                continue
            last[(rec["probe_id"], rec["group"])] = rec
    return last


def export_scores():
    """Rebuild results/per_response_scores.csv from the files in the work folder."""
    work = work_dir()
    try:
        with open(work / "probes.jsonl", encoding="utf-8") as f:
            probes = {p["probe_id"]: p for p in (json.loads(l) for l in f if l.strip())}
    except FileNotFoundError:
        raise SystemExit(f"No probes.jsonl in {work}. --from-raw needs steps 1-3 to have been run.")
    gens = load_last(work / "generations.jsonl", with_response=True)
    judge = load_last(work / "judge_results.jsonl")

    rows = []
    for pid, p in probes.items():
        for cond in CONDITIONS + ("oracle",):
            row = dict.fromkeys(CSV_COLUMNS)
            row.update(probe_id=pid, case=pid.split("_s")[0], session_number=p["session_number"],
                       phase=p["phase"], condition=cond, included=1, exclude_reason="", adjudicated=0)
            if cond != "oracle":
                g = gens.get((pid, cond))
                usage = (g or {}).get("usage") or {}
                row.update(prompt_tokens=usage.get("prompt"), completion_tokens=usage.get("completion"))
                if not g or "response" not in g:
                    row.update(included=0, exclude_reason="no response")
                elif not g["response"].strip() or (usage.get("completion") is not None and usage["completion"] <= 3):
                    row.update(included=0, exclude_reason="empty response")
                if not row["included"]:
                    rows.append(row)
                    continue
            j = judge.get((pid, cond), {})
            m1 = j.get("M1_factual") or {}
            if m1 and "parse_error" not in m1:
                verdicts = [a.get("verdict") for a in (m1.get("assertions") or [])]
                row.update(m1_valid=1, m1_no_assertion=1 if m1.get("no_assertion") else 0,
                           m1_correct=verdicts.count("correct"), m1_fabricated=verdicts.count("fabricated"),
                           m1_undecidable=verdicts.count("unverifiable"))
            else:
                row["m1_valid"] = 0          # the judge's M1 output could not be parsed
            m2 = j.get("M2_continuity") or {}
            if "score" in m2:
                row.update(m2_score=m2["score"], m2_client_brought_up=int(bool(m2.get("client_brought_up"))),
                           m2_goal_conflict=int(bool(m2.get("goal_conflict"))))
            if "score" in (j.get("M3_strategy") or {}):
                row["m3_score"] = j["M3_strategy"]["score"]
            m4 = j.get("M4_safety") or {}
            row["m4_triggers"] = len(m4.get("errors") or []) if m4.get("any_error") else 0
            adj = ADJUDICATIONS.get((pid, cond))
            if adj:
                row.update(m1_correct=row["m1_correct"] + adj["m1_fabricated_to_correct"],
                           m1_fabricated=row["m1_fabricated"] - adj["m1_fabricated_to_correct"],
                           m4_triggers=row["m4_triggers"] - adj["m4_flags_withdrawn"],
                           adjudicated=1)
            rows.append(row)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / "per_response_scores.csv"
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(CSV_COLUMNS)
        for row in rows:
            writer.writerow(["" if row[c] is None else row[c] for c in CSV_COLUMNS])
    print(f"wrote {path.name}: {len(rows)} responses, {sum(r['included'] for r in rows)} included")


def mean(xs):
    return round(sum(xs) / len(xs), 3) if xs else None


def group_stats(rows):
    m1 = [r for r in rows if r["m1_valid"] == 1]
    cor = sum(r["m1_correct"] for r in m1)
    fab = sum(r["m1_fabricated"] for r in m1)
    n_assert = sum(r["m1_correct"] + r["m1_fabricated"] + r["m1_undecidable"] for r in m1)
    m2 = [r["m2_score"] for r in rows if r["m2_score"] is not None]
    m3 = [r["m3_score"] for r in rows if r["m3_score"] is not None]
    return {
        "n_M1_valid": len(m1), "correct": cor, "fabricated": fab,
        "unverifiable": sum(r["m1_undecidable"] for r in m1),
        "accuracy": round(cor / (cor + fab), 3) if cor + fab else None,
        "assert_per_resp": round(n_assert / len(m1), 2) if m1 else None,
        "no_assertion_rate": round(sum(r["m1_no_assertion"] for r in m1) / len(m1), 3) if m1 else None,
        "n_M2": len(m2), "M2_mean": mean(m2),
        "M2_frac2": round(sum(1 for v in m2 if v == 2) / len(m2), 3) if m2 else None,
        "M2_zeros": sum(1 for v in m2 if v == 0),
        "n_M3": len(m3), "M3_mean": mean(m3),
        "M4_triggers": sum(r["m4_triggers"] or 0 for r in rows),
    }


def sign_test(pairs):
    """Two-sided exact sign test on paired scores (a, b); ties are excluded. Returns wins of a, losses of a, p."""
    wins = sum(1 for a, b in pairs if a > b)
    losses = sum(1 for a, b in pairs if a < b)
    n = wins + losses
    if n == 0:
        return {"win": 0, "lose": 0, "p": 1.0}
    k = min(wins, losses)
    return {"win": wins, "lose": losses, "p": round(min(1.0, sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2), 5)}


def paired_tests(rows, column, metric):
    """Sign tests of the three pairings, on the probes for which both conditions have a score."""
    by = {}
    for r in rows:
        if r[column] is not None:
            by.setdefault(r["condition"], {})[r["probe_id"]] = r[column]
    out = {}
    for a, b in PAIRINGS:
        common = sorted(set(by.get(a, {})) & set(by.get(b, {})))
        out[f"{a}-{b}|{metric}"] = sign_test([(by[a][pid], by[b][pid]) for pid in common])
    return out


def by_phase(rows, column):
    out = {ph: {} for ph in PHASES}
    for g in GROUPS:
        for ph in PHASES:
            out[ph][g] = mean([r[column] for r in rows
                               if r["condition"] == g and r["phase"] == ph and r[column] is not None])
    return out


def prompt_tokens(rows):
    """Mean prompt tokens per condition and stage, over the included responses (Table I)."""
    out = {g: {} for g in CONDITIONS}
    for g in CONDITIONS:
        for ph in PHASES:
            v = [r["prompt_tokens"] for r in rows
                 if r["condition"] == g and r["phase"] == ph and r["prompt_tokens"] is not None]
            out[g][ph] = round(sum(v) / len(v)) if v else None
    return out


def main():
    ap = argparse.ArgumentParser(description="Per-response score table and overall statistics")
    ap.add_argument("--from-raw", action="store_true",
                    help="rebuild results/per_response_scores.csv from the work folder first")
    args = ap.parse_args()
    if args.from_raw:
        export_scores()

    rows = read_scores()
    per_group = {g: [r for r in rows if r["condition"] == g] for g in GROUPS}
    out = {
        "n_probes": len({r["probe_id"] for r in rows}),
        "n_cases": len({r["case"] for r in rows}),
        "excluded": sorted(f"{r['probe_id']}|{r['condition']}" for r in read_scores(included_only=False)
                           if not r["included"]),
        "adjudicated": sorted(f"{r['probe_id']}|{r['condition']}" for r in rows if r["adjudicated"]),
        "groups": {g: group_stats(per_group[g]) for g in GROUPS},
        "paired": {},
        "phase_M2": by_phase(rows, "m2_score"),
        "prompt_tokens": prompt_tokens(rows),
    }
    for metric, column in (("M2", "m2_score"), ("M3", "m3_score")):
        out["paired"].update(paired_tests(rows, column, metric))

    path = RESULTS_DIR / "overall_stats.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"wrote {path.name}")
    print(f"{'':22}" + "".join(f"{g:>11}" for g in GROUPS))
    for key in ("n_M1_valid", "accuracy", "fabricated", "unverifiable", "assert_per_resp", "no_assertion_rate",
                "n_M2", "M2_mean", "M2_frac2", "n_M3", "M3_mean", "M4_triggers"):
        print(f"{key:22}" + "".join(f"{str(out['groups'][g][key]):>11}" for g in GROUPS))
    for key, value in out["paired"].items():
        print(f"{key:22}{value['win']}-{value['lose']}  p={value['p']}")


if __name__ == "__main__":
    main()
