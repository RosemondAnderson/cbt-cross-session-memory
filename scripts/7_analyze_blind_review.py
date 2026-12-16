# -*- coding: utf-8 -*-
"""
Step 7 - compare the blind human ratings with the LLM judge (local, no API calls).

    python 7_analyze_blind_review.py                                  use results/blind_review_ratings.csv
    python 7_analyze_blind_review.py --from-sheets [--ratings PATH]   read the filled sheets in the work folder
                                                                      and write the ratings file first

Ratings file (CSV), one row per rated response, with the columns
    sample, probe_no, probe_id, phase, label, condition, human_m2, human_m3
where `label` is the label shown on the sheet (甲/乙/丙) and `condition` is what the key file
says about that label. With --from-sheets the file is written to work/blind_review_ratings.csv
unless --ratings gives another path; only responses with both scores are written.

The judge's scores of the same responses come from results/per_response_scores.csv (step 4).

Reads  results/per_response_scores.csv; with --from-sheets also work/blind_review_key.json and
       work/blind_review/sheet_XX.md (step 6)
Writes results/blind_review.json
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from common import CONDITIONS, RESULTS_DIR, read_scores, work_dir

GROUPS = CONDITIONS                 # the real counselor's responses were not rated by the human
PAIRS = (('summary', 'none'), ('structured', 'none'), ('summary', 'structured'))
METRICS = (('m2', 'M2'), ('m3', 'M3'))
FIELDS = ('sample', 'probe_no', 'probe_id', 'phase', 'label', 'condition', 'human_m2', 'human_m3')

RE_M2 = re.compile(r'^- 连续性（0–2）：\s*(\d)')
RE_M3 = re.compile(r'^- 策略适应性（1–5）：\s*(\d)')
RE_PROBE = re.compile(r'^### 探针 (\d\d-\d)')
RE_LABEL = re.compile(r'^\*\*回应(.)\*\*')


def ratings_from_sheets():
    """Read the filled sheets together with the key file; one row per sampled response."""
    work = work_dir()
    with open(work / "blind_review_key.json", encoding="utf-8") as f:
        key = json.load(f)
    rows = []
    for s in key["samples"]:
        no = s["sample_no"]
        human = {}       # (probe_no, label) -> {'human_m2': .., 'human_m3': ..}
        path = work / "blind_review" / ("sheet_%s.md" % no)
        if path.exists():
            probe_no = label = None
            for line in path.read_text(encoding="utf-8").splitlines():
                m = RE_PROBE.match(line)
                if m:
                    probe_no = m.group(1)
                    continue
                m = RE_LABEL.match(line)
                if m:
                    label = m.group(1)
                    human[(probe_no, label)] = {}
                    continue
                m = RE_M2.match(line)
                if m and label:
                    human[(probe_no, label)]["human_m2"] = int(m.group(1))
                    continue
                m = RE_M3.match(line)
                if m and label:
                    human[(probe_no, label)]["human_m3"] = int(m.group(1))
        for po in s["probes"]:
            for lab, grp in po["responses"].items():
                rows.append({"sample": no, "probe_no": po["probe_no"], "probe_id": po["probe_id"],
                             "phase": po["phase"], "label": lab, "condition": grp,
                             **human.get((po["probe_no"], lab), {})})
    return rows


def read_ratings(path):
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["human_m2"], r["human_m3"] = int(r["human_m2"]), int(r["human_m3"])
    return rows


def write_ratings(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    done = [r for r in rows if r.get("human_m2") is not None and r.get("human_m3") is not None]
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(done)
    print("wrote %s (%d rated responses; %d sampled responses without both scores are not written)"
          % (path, len(done), len(rows) - len(done)))
    return path


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def summarize(done):
    by_group = {g: [r for r in done if r["condition"] == g] for g in GROUPS}
    summary = {"n_per_group": {g: len(by_group[g]) for g in GROUPS},
               "human_mean": {}, "judge_mean": {}, "human_distribution": {}}
    for met, M in METRICS:
        summary["human_mean"][M] = {g: mean([r["human_" + met] for r in by_group[g]]) for g in GROUPS}
        summary["judge_mean"][M] = {g: mean([r["judge_" + met] for r in by_group[g]]) for g in GROUPS}
        summary["human_distribution"][M] = {
            g: dict(sorted(Counter(r["human_" + met] for r in by_group[g]).items())) for g in GROUPS}

    # agreement between the human and the judge on the same responses
    summary["agreement"] = {}
    for met, M in METRICS:
        both = [r for r in done if r["judge_" + met] is not None]
        diffs = [r["human_" + met] - r["judge_" + met] for r in both]
        summary["agreement"][M] = {
            "n": len(both),
            "exact": sum(d == 0 for d in diffs),
            "within1": sum(abs(d) <= 1 for d in diffs),
            "human_higher": sum(d > 0 for d in diffs),
            "human_lower": sum(d < 0 for d in diffs),
            "mean_diff_human_minus_judge": mean(diffs)}

    # pairwise comparison by probe (human scores)
    probe_rows = defaultdict(dict)
    for r in done:
        probe_rows[r["probe_id"]][r["condition"]] = r
    summary["paired_by_probe"] = {}
    for met, M in METRICS:
        summary["paired_by_probe"][M] = {}
        for a, b in PAIRS:
            w = l = t = 0
            for pid, d in probe_rows.items():
                if a in d and b in d:
                    x, y = d[a]["human_" + met], d[b]["human_" + met]
                    if x > y:
                        w += 1
                    elif x < y:
                        l += 1
                    else:
                        t += 1
            summary["paired_by_probe"][M]["%s-%s" % (a, b)] = {"win": w, "lose": l, "tie": t}
    summary["probes_all_three_same_score"] = {
        M: sum(1 for d in probe_rows.values() if len({d[g]["human_" + met] for g in GROUPS if g in d}) == 1)
        for met, M in METRICS}

    # by stage
    phase = defaultdict(lambda: defaultdict(list))
    for r in done:
        phase[r["phase"]][r["condition"]].append(r)
    summary["by_phase"] = {}
    for ph in ("early", "mid", "late"):
        summary["by_phase"][ph] = {M: {g: mean([r["human_" + met] for r in phase[ph][g]]) for g in GROUPS}
                                   for met, M in METRICS}
    return summary


def main():
    ap = argparse.ArgumentParser(description="Blind human ratings against the LLM judge")
    ap.add_argument("--from-sheets", action="store_true", help="read the filled sheets in the work folder")
    ap.add_argument("--ratings", help="ratings CSV to read (default: results/blind_review_ratings.csv); "
                                      "with --from-sheets, where the ratings are written")
    args = ap.parse_args()
    default = RESULTS_DIR / "blind_review_ratings.csv"
    if args.from_sheets:
        ratings = write_ratings(ratings_from_sheets(), Path(args.ratings) if args.ratings
                                else work_dir() / "blind_review_ratings.csv")
    else:
        ratings = Path(args.ratings) if args.ratings else default

    judge = {(r["probe_id"], r["condition"]): r for r in read_scores()}
    rows = read_ratings(ratings)
    for r in rows:
        j = judge.get((r["probe_id"], r["condition"]))
        r["judge_m2"] = j["m2_score"] if j else None
        r["judge_m3"] = j["m3_score"] if j else None
    done = [r for r in rows if r["human_m2"] is not None and r["human_m3"] is not None]
    out_of_range = [r for r in done if not (0 <= r["human_m2"] <= 2 and 1 <= r["human_m3"] <= 5)]
    print("rated responses: %d from %s" % (len(done), ratings))
    print("samples: %s" % ", ".join("%s(%d)" % kv for kv in sorted(Counter(r["sample"] for r in done).items())))
    print("scores outside the scale: %d" % len(out_of_range))
    if not done:
        sys.exit("No complete ratings found.")

    summary = summarize(done)
    out = {"n_responses": len(done), "samples": dict(sorted(Counter(r["sample"] for r in done).items())),
           "summary": summary, "rows": done}
    path = RESULTS_DIR / "blind_review.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote %s" % path.name)

    for met, M in METRICS:
        print("%s human mean: %s" % (M, summary["human_mean"][M]))
        print("%s judge mean: %s" % (M, summary["judge_mean"][M]))
        a = summary["agreement"][M]
        print("%s agreement: exact %d/%d, within one level %d/%d, human higher %d, judge higher %d"
              % (M, a["exact"], a["n"], a["within1"], a["n"], a["human_higher"], a["human_lower"]))


if __name__ == "__main__":
    main()
