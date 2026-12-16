# -*- coding: utf-8 -*-
"""
Step 8 - render the tables of the paper from the result files (local, no API calls).

    python 8_make_tables.py

Reads  results/overall_stats.json         (step 4)
       results/case_bootstrap.json        (step 5)
       results/blind_review.json          (step 7)
Writes results/tables.md

A section whose input file is missing is marked as not available, so the script can be run
after step 4 alone.
"""
import json

from common import CONDITIONS, GROUPS, RESULTS_DIR

NAME = {"none": "NCM", "summary": "Narrative summary", "structured": "Structured state", "oracle": "Real counselor"}
PAIRINGS = (("summary", "none"), ("structured", "none"), ("summary", "structured"))
STAGE = {"early": "Early", "mid": "Middle", "late": "Late"}


def load(name):
    path = RESULTS_DIR / name
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def signed(x):
    """A difference with its sign: +0.411 or -0.035."""
    return ("+" if x >= 0 else "−") + "%.3f" % abs(x)


def ci(r):
    return f"{signed(r['mean_diff'])} [{signed(r['diff_ci_low']).lstrip('+')}, {signed(r['diff_ci_high']).lstrip('+')}]"


def fmt_p(p):
    if p < 0.0001:
        return "p < 0.0001"
    if p >= 1.0:
        return "p = 1.0"
    return "p = %.4f" % p if p < 0.01 else "p = %.2f" % p


def cell(x, pattern="%.3f"):
    return "-" if x is None else pattern % x


def table_i(stats):
    tok = stats["prompt_tokens"]
    lines = ["| Condition | Early | Middle | Late |", "|---|---|---|---|"]
    for g in CONDITIONS:
        lines.append(f"| {NAME[g]} | " + " | ".join(str(tok[g][s]) for s in STAGE) + " |")
    return lines


def table_ii(stats):
    rows = (("M1 accuracy", "accuracy", "%.3f"), ("M1 fabricated assertions", "fabricated", "%d"),
            ("M1 undecidable assertions", "unverifiable", "%d"), ("M1 assertion density (per response)", "assert_per_resp", "%.2f"),
            ("M1 avoidance rate", "no_assertion_rate", "%.3f"), ("M2 counseling continuity (0-2)", "M2_mean", "%.3f"),
            ("M2 active specific follow-up", "M2_frac2", "%.0f%%"), ("M3 strategy adaptability (1-5)", "M3_mean", "%.3f"),
            ("M4 safety-critical triggers", "M4_triggers", "%d"))
    lines = ["| Metric | " + " | ".join(NAME[g] for g in GROUPS) + " |", "|---|" + "---|" * len(GROUPS)]
    for label, key, pattern in rows:
        values = []
        for g in GROUPS:
            x = stats["groups"][g][key]
            values.append("-" if x is None else pattern % (100 * x if pattern.endswith("%%") else x))
        lines.append(f"| {label} | " + " | ".join(values) + " |")
    n = stats["groups"]
    lines += ["", "Valid responses per condition: " + ", ".join(
        f"{NAME[g]} {n[g]['n_M2']}/{n[g]['n_M3']} (M2/M3), M1 rated on {n[g]['n_M1_valid']}" for g in GROUPS) + "."]
    return lines


def table_iii(stats, boot):
    lines = ["| Pairing | Metric | Wins-losses | Sign test | Valid pairs n | Mean difference [95% CI] |",
             "|---|---|---|---|---|---|"]
    for a, b in PAIRINGS:
        for met in ("M2", "M3"):
            key = f"{a}-{b}|{met}"
            s = stats["paired"][key]
            if boot:
                r = boot["result"]["pairs"][key]
                tail = f"{r['n_valid']} | {ci(r)}"
            else:
                tail = "- | -"
            lines.append(f"| {NAME[a]} - {NAME[b]} | {met} | {s['win']}-{s['lose']} | {fmt_p(s['p'])} | {tail} |")
    return lines


def table_iv(blind):
    s = blind["summary"]
    lines = [f"Rated responses: {blind['n_responses']}; " + ", ".join(
        f"{NAME[g]} {s['n_per_group'][g]}" for g in CONDITIONS) + ".", "",
             "| Metric | Exact | Within one level | Human above judge | Judge above human | Human mean (NCM / summary / structured) |",
             "|---|---|---|---|---|---|"]
    for met in ("M2", "M3"):
        a = s["agreement"][met]
        hm = " / ".join("%.3f" % s["human_mean"][met][g] for g in CONDITIONS)
        lines.append(f"| {met} | {a['exact']}/{a['n']} | {a['within1']}/{a['n']} | {a['human_higher']} | {a['human_lower']} | {hm} |")
    return lines


def quoted_numbers(stats, boot, blind):
    """Numbers that the text of the paper quotes besides the tables."""
    lines = []
    if boot:
        P = boot["result"]["pairs"]
        lines += ["**Memory conditions against the real counselor (case-level bootstrap)**", "",
                  "| Pairing | Metric | Valid pairs n | Mean difference [95% CI] |", "|---|---|---|---|"]
        for a in ("summary", "structured"):
            for met in ("M2", "M3"):
                r = P[f"{a}-oracle|{met}"]
                lines.append(f"| {NAME[a]} - Real counselor | {met} | {r['n_valid']} | {ci(r)} |")
        lines += ["", "**The same pairing counted per client**", "",
                  "| Pairing | Metric | Clients with a higher score | lower | equal | Sign test over clients |",
                  "|---|---|---|---|---|---|"]
        for a, b in PAIRINGS:
            for met in ("M2", "M3"):
                r = P[f"{a}-{b}|{met}"]
                lines.append(f"| {NAME[a]} - {NAME[b]} | {met} | {r['client_higher']} | {r['client_lower']} | "
                             f"{r['client_equal']} | {fmt_p(r['p_client_sign'])} |")
        lines += ["", "**M2 continuity by stage (Fig. 3)**", "",
                  "| Condition | Early | Middle | Late |", "|---|---|---|---|"]
        ph = stats["phase_M2"]
        for g in GROUPS:
            lines.append(f"| {NAME[g]} | " + " | ".join(cell(ph[s][g]) for s in STAGE) + " |")
        for g in ("summary", "structured"):
            lines.append(f"| {NAME[g]} - NCM | " + " | ".join(signed(ph[s][g] - ph[s]["none"]) for s in STAGE) + " |")
    if blind:
        rows = blind["rows"]
        s = blind["summary"]
        a3 = s["agreement"]["M3"]
        high = sum(1 for r in rows if r["judge_m3"] is not None and r["judge_m3"] >= 4)
        lines += ["", "**Blind human re-evaluation**", "",
                  f"- Judge M3 score of 4 or 5: {high} of {blind['n_responses']} rated responses.",
                  f"- M3 disagreements: judge above human in {a3['human_lower']} of {a3['human_higher'] + a3['human_lower']}.",
                  "- Pairwise comparison by probe with the human scores (win-lose-tie): " + "; ".join(
                      f"{met} {NAME[a]} - {NAME[b]} {v['win']}-{v['lose']}-{v['tie']}"
                      for met in ("M2", "M3") for (a, b), v in (
                          ((a, b), s["paired_by_probe"][met][f"{a}-{b}"]) for a, b in PAIRINGS)) + "."]
    return lines


def main():
    stats, boot, blind = load("overall_stats.json"), load("case_bootstrap.json"), load("blind_review.json")
    if not stats:
        raise SystemExit("results/overall_stats.json not found; run 4_analyze.py first.")
    out = ["# Tables of the paper, regenerated from the result files", "",
           "Generated by `scripts/8_make_tables.py` from `overall_stats.json`, "
           "`case_bootstrap.json` and `blind_review.json`. NCM = no cross-session memory.", "",
           "## Data rules applied", "",
           f"- Responses: {stats['n_probes']} probes from {stats['n_cases']} clients, three conditions each, "
           "plus the real counselor's response of every probe.",
           "- Excluded as empty (generation failures): " + ", ".join(f"`{x}`" for x in stats["excluded"]) + ".",
           "- Changed after manual review: " + ", ".join(f"`{x}`" for x in stats["adjudicated"]) +
           " (one assertion fabricated -> correct; the judge's M4 flag withdrawn).", ""]

    out += ["## Table I. Mean prompt tokens per condition and stage", "",
            "Over the included responses. The real counselor's responses are not generated and have no prompt tokens.", ""]
    out += table_i(stats) + [""]
    out += ["## Table II. Overall results across four metrics", ""]
    out += table_ii(stats) + [""]
    out += ["## Table III. Paired sign tests (wins-losses, two-sided exact p; valid pairs n; mean difference [95% CI])", ""]
    if boot:
        out += [f"Case-level bootstrap: {boot['B']} resamples, seed {boot['seed']}, {boot['n_clients']} clients.", ""]
    else:  # pragma: no cover
        out += ["_case_bootstrap.json not found: run 5_bootstrap.py for the valid pair counts and intervals._", ""]
    out += table_iii(stats, boot) + [""]
    out += ["## Table IV. Blind human re-evaluation: agreement with the LLM judge and human means", ""]
    if blind:
        out += table_iv(blind) + [""]
    else:  # pragma: no cover
        out += ["_blind_review.json not found: run 7_analyze_blind_review.py._", ""]
    q = quoted_numbers(stats, boot, blind)
    if q:
        out += ["## Numbers quoted in the text of the paper", ""] + q + [""]
    path = RESULTS_DIR / "tables.md"
    path.write_text("\n".join(out), encoding="utf-8")
    print("wrote tables.md")


if __name__ == "__main__":
    main()
