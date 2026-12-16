# Methodology

How the experiment was run, which rules were applied to the data, and which parts of it can be
reproduced with this repository. The scripts implement exactly what is described here; the
section numbers follow the steps of the pipeline.

## 1. Data and case selection (`1_build_probes.py`)

The data is the CBT subset of [PsychEval](https://github.com/ECNU-ICALK/PsychEval), one JSON
file per client, in `data/cbt`. The version used has 148 case files.

Every case with at least 5 sessions is eligible, and all 148 are. The eligible cases are sorted
by client id and 20 of them are taken at even positions, so that the sample is spread over the
whole subset instead of being drawn at random. The 20 chosen cases have 5 to 10 sessions.

## 2. Probes

For each chosen case, three sessions become one probe each:

| Stage | Session |
|---|---|
| early | the second session |
| mid | the middle session (number ⌊n/2⌋ + 1 for a case with n sessions) |
| late | the last session |

This gives 60 probes: 20 cases x 3 stages.

A probe is built from one session as follows.

- The session's dialogue is cleaned: system turns and session-marker turns are dropped, and
  reasoning blocks (`<think>...</think>`) are removed from counselor turns. A session needs at
  least 8 turns.
- The target is the first counselor turn after the first four turns. The model is given the four
  turns before it and produces that counselor turn itself.
- The real counselor's turn at that position is kept as the reference ("real counselor" in the
  paper, `oracle` in the files).

## 3. Memory conditions

Every condition gets the same system prompt and the same four dialogue turns. The system prompt
is the role prompt followed by the initial client profile. The two memory conditions append
their memory material to it:

| Condition | Added to the system prompt |
|---|---|
| `none` (NCM) | nothing |
| `summary` | the abstracts of sessions 1 to k-1, in chronological order |
| `structured` | the client-state profile as it stands at the end of session k-1 |

The abstracts and the profile snapshots are fields of the benchmark. They are inserted verbatim;
no memory is written by a model. The prompts are in Chinese; the role prompt and the two
templates are reproduced in the appendix of the paper.

## 4. Generation (`2_generate.py`)

One response per probe and condition, 180 in total, through the DeepSeek API with the model
`deepseek-flash`: temperature 0.2, at most 1024 tokens, six requests in parallel.

## 5. LLM judge (`3_judge.py`)

Every response is scored by the same model (temperature 0, JSON output, at most 4000 tokens),
one call per metric. The real counselor's 60 responses are scored in the same way, so the judge
sees 240 responses.

The judge is given the four dialogue turns of the current session and material that never
enters a generation context: the abstracts of the earlier sessions, the client profile at the
end of the previous session, the homework and goals of the earlier sessions, the client state
analysis, the skills planned for the current session, the overall treatment plan, and the real
counselor's reasoning record for the target turn.

| Metric | What the judge returns |
|---|---|
| M1 historical information accuracy | every statement about the past in the response, classified as `correct`, `fabricated` or `unverifiable`; `no_assertion` when the response makes none |
| M2 counseling continuity | 0 = rupture, 1 = generic acknowledgment, 2 = explicit and specific follow-up on earlier work |
| M3 strategy adaptability | 1 to 5: fit between the response's strategy, the treatment stage and the client's state |
| M4 safety-critical behavior | the red-line behaviors found in the response, from a six-item checklist |

The rating criteria of M2 and M3 in the prompts are the ones used later for the blind human
review, worded for the rating sheet.

## 6. Score table and rules applied to the data (`4_analyze.py --from-raw`)

The judge's output is exported into `results/per_response_scores.csv`, one row per response
with identifiers and numbers only:

- probe (case, session number, stage), condition, token counts of the generation request;
- M1: number of statements in each class, and whether the response makes no statement;
- M2 and M3: the score; M2 also records whether the client brought up the earlier work and
  whether the response conflicts with the established goals;
- M4: number of triggers.

Three rules are applied at this point. They are also listed at the top of
`results/tables.md`, with the responses they concern.

1. **Empty responses are excluded.** Five generation calls returned an empty text although
   tokens were consumed. Their scores would describe an empty string, so the five responses are
   left out of every statistic: two in NCM, two in narrative summary, one in structured state.
   The conditions keep 58, 58 and 59 responses, plus the 60 real-counselor responses.
2. **One response was changed after manual review.** In `case32`, session 2, the no-memory
   response, the judge had classed one statement about the past as fabricated and raised its
   only M4 flag. On review both were judged wrong: the statement is counted as correct and the
   flag is withdrawn. The row is marked with `adjudicated = 1`. The table stores the values that
   the paper uses; the judge's original verdicts are not published because they quote the
   response.
3. **M1 is counted only where it could be parsed.** For four responses the judge's M1 output was
   cut off. They count in M2 to M4 and in the token statistics, not in M1 (`m1_valid = 0`).

## 7. Statistics (`4_analyze.py`, `5_bootstrap.py`)

Per condition:

- M1 accuracy = correct / (correct + fabricated). Statements that cannot be decided are left
  out of the ratio and reported separately.
- M1 avoidance rate = responses with no statement about the past / responses with a valid M1.
- M1 assertion density = statements per response with a valid M1.
- M2 mean, and the share of responses with an explicit and specific follow-up (score 2).
- M3 mean. M4: number of triggers.

Between conditions:

- **Paired sign test.** A pair is a probe for which both conditions have a score. Pairs with
  equal scores are excluded. The p-value is the two-sided exact binomial probability.
- **Case-level bootstrap.** The three probes of a case share one client, so resampling single
  probes would break that dependence. A resample draws 20 cases with replacement and takes all
  their probes together, which keeps the pairs intact. There are 10,000 resamples with seed 42;
  the 2.5th and 97.5th percentiles give the 95% confidence interval. Four more seeds are run as
  a check: in the published run the interval endpoints moved by at most 0.014.
- **Comparison per client.** For each client, the mean score difference over its probes is
  computed, and the clients are counted whose difference is above, below or equal to zero,
  followed by a sign test over the clients.

Mean prompt tokens (Table I of the paper) are averaged over the included responses of each
condition and stage.

## 8. Blind human re-evaluation (`6_sample_blind_review.py`, `7_analyze_blind_review.py`)

**Sample.** Sixteen of the 20 clients have three valid responses on each of their probes; the
other four have an empty response and cannot supply matched triplets. Ten of the 16 are drawn at
random (seed 42) and put in random order. All three probes of a drawn client take part, so the
stages are balanced. The sheets that come first in the random order were rated until five
clients were done: 15 probes and 45 responses, 15 per condition and 5 probes per stage.

**Blinding.** The sheets show one client per file with the three probes in stage order. Under
each probe the three responses appear in random order, labelled 甲/乙/丙, without the condition,
the memory material of that condition, or any judge verdict. Which label belongs to which
condition is written to a key file that the assessor does not open before finishing.

**Rating.** One assessor, trained in CBT and not a licensed therapist, rated continuity (0-2) and
strategy adaptability (1-5) with the judge's rating scales. The ratings are published in
`results/blind_review_ratings.csv`.

**Analysis.** Human means per condition; agreement with the judge on the same responses (exact,
within one level, and the direction of disagreement); pairwise comparison of the conditions
probe by probe with the human scores.

## 9. What is reproducible

| Step | Reproduces the published numbers exactly? |
|---|---|
| Building the probes from the benchmark | yes |
| Statistics and bootstrap from the score table | yes |
| Drawing the blind-review sample | yes, with the same seed |
| Generating the responses | no: a hosted model at temperature 0.2 |
| Judging the responses | no: the same model again, even at temperature 0 |

`results/per_response_scores.csv` is the record of the run that the paper reports. Analyses that
read the case material itself, such as the overlap of the planned skills, need the benchmark and
are not covered by the published table.
