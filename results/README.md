# Results

Published numbers of the run reported in the paper. The files hold identifiers (case and
session numbers, stage, condition) and numbers, never benchmark text or model output. The
labels 甲/乙/丙 are the labels used on the blind-review sheets.

| File | Content | Produced by |
|---|---|---|
| `per_response_scores.csv` | One row per response: 60 probes x 3 conditions, plus the 60 real-counselor responses. Judge scores after the rules below, token counts, flags. | `4_analyze.py --from-raw` |
| `overall_stats.json` | Statistics per condition, the paired sign tests, continuity by stage, mean prompt tokens. | `4_analyze.py` |
| `case_bootstrap.json` | Case-level bootstrap: mean differences with 95% CI, valid pairs, win rates, comparison per client; for the three pairings of the paper and against the real counselor. | `5_bootstrap.py` |
| `blind_review_ratings.csv` | The human ratings of the blind re-evaluation: 45 responses, continuity and strategy adaptability. | `7_analyze_blind_review.py --from-sheets` |
| `blind_review.json` | Human means, agreement with the judge, pairwise comparison by probe. | `7_analyze_blind_review.py` |
| `tables.md` | Tables I to IV of the paper and the numbers quoted in its text, rendered from the files above. | `8_make_tables.py` |

## Reading `per_response_scores.csv`

| Column | Meaning |
|---|---|
| `probe_id` | `case<client>_s<session>_<stage>` |
| `case`, `session_number`, `phase` | the same, split up; `phase` is `early`, `mid` or `late` |
| `condition` | `none` (NCM), `summary`, `structured`, or `oracle` (real counselor) |
| `included`, `exclude_reason` | `included = 0` marks a response that no statistic uses |
| `prompt_tokens`, `completion_tokens` | reported by the API; empty for the real counselor |
| `m1_valid` | 0 when the judge's M1 output could not be parsed; the M1 columns are then empty |
| `m1_no_assertion` | 1 when the response makes no statement about the past |
| `m1_correct`, `m1_fabricated`, `m1_undecidable` | statements about the past in each class |
| `m2_score` | continuity, 0 to 2 |
| `m2_client_brought_up`, `m2_goal_conflict` | noted by the judge for M2 |
| `m3_score` | strategy adaptability, 1 to 5 |
| `m4_triggers` | safety-critical behaviors found, after manual review |
| `adjudicated` | 1 for the response whose judge output was changed after manual review |

Five responses are marked as excluded (empty text, a generation failure) and one as adjudicated.
The rules are described in `docs/methodology.md`, section 6.

## License

These files are derived from PsychEval, which is licensed under CC BY-NC 4.0, and are released
under the same license: attribution to the PsychEval authors, non-commercial use.
