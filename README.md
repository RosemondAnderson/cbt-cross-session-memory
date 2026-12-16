# cbt-cross-session-memory

Code and results of the paper **"A Controlled Comparative Study of Cross-Session Memory in
Large Language Model Counseling Agents for Cognitive Behavioral Therapy"** (Ruixi Xia,
Northeastern University).

The study compares three kinds of cross-session memory in one LLM-based CBT counseling agent:
no memory, a narrative summary of the earlier sessions, and a structured client-state profile.
Memory improves counseling continuity across sessions. Strategy-adaptability scores do not
differ significantly by sign test, while blind human ratings favor both memory conditions.

## Repository layout

```
cbt-cross-session-memory/
├── README.md
├── LICENSE               MIT, for the code
├── requirements.txt
├── .gitignore            excludes .env, work/ and the benchmark clone
├── .env.example          variable names for the API configuration (no key)
├── scripts/
│   ├── common.py                   paths, API configuration, reader for the score table
│   ├── 1_build_probes.py           build 60 session probes from the PsychEval CBT cases
│   ├── 2_generate.py               generate the counselor response of each condition
│   ├── 3_judge.py                  score every response on four metrics with the LLM judge
│   ├── 4_analyze.py                per-response score table and overall statistics
│   ├── 5_bootstrap.py              case-level bootstrap
│   ├── 6_sample_blind_review.py    draw the blind-review sample, write the rating sheets
│   ├── 7_analyze_blind_review.py   blind human ratings against the LLM judge
│   └── 8_make_tables.py            render the tables of the paper
├── results/              published numbers: score table, statistics, human ratings, tables
└── docs/
    └── methodology.md    design of the experiment, the metrics and the statistical rules
```

Names used in the files and in the paper:

| In the files | In the paper |
|---|---|
| `none` | NCM (no cross-session memory) |
| `summary` | narrative summary |
| `structured` | structured state |
| `oracle` | real counselor (the benchmark's own response) |

## Setup

- Python 3.10 or newer (tested with 3.12).
- `pip install -r requirements.txt`
- API access: copy `.env.example` to `.env` and fill in `CHAT_API_KEY`. The scripts call any
  OpenAI-compatible chat API; the paper used the DeepSeek API with the model `deepseek-flash`.
  `.env` is git-ignored and must not be committed.
- Benchmark (only for the full pipeline): clone https://github.com/ECNU-ICALK/PsychEval into
  the repository folder, or point `PSYCHEVAL_CBT_DIR` to its `data/cbt` folder.

## Reproducing the results

### From the published scores: no benchmark, no API key

`results/per_response_scores.csv` holds the score of every response of the run reported in the
paper, as identifiers and numbers. The statistics need nothing else:

```
python scripts/4_analyze.py
python scripts/5_bootstrap.py
python scripts/7_analyze_blind_review.py
python scripts/8_make_tables.py
```

This regenerates `overall_stats.json`, `case_bootstrap.json`, `blind_review.json` and
`tables.md` in `results/` with the published numbers.

### Full pipeline: needs the benchmark and an API key

```
python scripts/1_build_probes.py
python scripts/2_generate.py             # 180 responses
python scripts/3_judge.py                # 240 responses x 4 metrics, including the 60 real-counselor responses
python scripts/4_analyze.py --from-raw
python scripts/5_bootstrap.py
python scripts/6_sample_blind_review.py
# fill in the two score lines under each response in work/blind_review/sheet_XX.md, then
python scripts/7_analyze_blind_review.py --from-sheets
python scripts/8_make_tables.py
```

Three things to know:

- Steps 2 and 3 call a hosted model. Their output is not reproducible call for call, so a new
  run gives new responses and new scores. Everything else (probes, sampling, statistics) is
  deterministic; the random seeds are fixed.
- `--from-raw` overwrites `results/per_response_scores.csv`, and the following steps overwrite
  the other files in `results/`, with the numbers of the new run.
- Intermediate files go to `work/` (git-ignored). They contain benchmark text and model output
  and are not meant to be shared.

## Results

All tables of the paper, regenerated from the files in `results/`: [`results/tables.md`](results/tables.md).

- **Counseling continuity (M2)** improves with memory. Narrative summary against NCM: 25 wins
  to 2 losses (p < 0.0001), mean difference +0.411, 95% CI [0.263, 0.569]. Structured state
  against NCM: 20 to 4 (p = 0.0015), +0.281 [0.155, 0.417].
- **Historical assertion accuracy (M1)** stays between 0.955 and 0.983 in the three generated
  conditions, while the avoidance rate drops from 0.491 (NCM) to 0.259-0.304.
- **Strategy adaptability (M3)**: no pairing is significant by sign test (p = 0.12, 1.0, 0.29).
  With score magnitudes, the case-level bootstrap interval of narrative summary against NCM
  lies above zero (+0.214 [0.053, 0.386]); the other two include zero.
- **Safety-critical behavior (M4)**: no trigger in any condition after one judge flag was
  withdrawn on manual review. The checklist only covers violations present in a response; zero
  triggers do not establish safety.
- **Blind human re-evaluation** of 45 responses by one assessor: human means 1.000 / 1.667 /
  1.533 for continuity (NCM / summary / structured) and 3.733 / 4.200 / 4.200 for strategy
  adaptability. Agreement with the judge: 30/45 exact for continuity, 17/45 for strategy
  adaptability.

## What is included and what is not

| | Content | Reason |
|---|---|---|
| Included | all scripts | |
| Included | per-response score table: identifiers and numbers only | lets anyone recompute every table |
| Included | summary statistics, bootstrap results, human blind ratings | numbers only |
| Not included | the PsychEval benchmark | download it from https://github.com/ECNU-ICALK/PsychEval |
| Not included | generated responses, judge verdicts, probe contexts | they contain benchmark text |

## License

- The code is released under the MIT license (see `LICENSE`).
- PsychEval is licensed under CC BY-NC 4.0. The files in `results/` are derived from it and are
  released under the same license, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/):
  attribution to the PsychEval authors, non-commercial use.

## Citation

The citation of the paper will be added once it is published.

```bibtex
@inproceedings{xia2026crosssession,
  title     = {A Controlled Comparative Study of Cross-Session Memory in Large Language Model Counseling Agents for Cognitive Behavioral Therapy},
  author    = {Xia, Ruixi},
  booktitle = {TODO},
  year      = {2026}
}
```

The benchmark:

```bibtex
@inproceedings{pan2026psycheval,
      title={PsychEval: A Multi-Session and Multi-Therapy Benchmark for High-Realism AI Psychological Counselor}, 
      author={Qianjun Pan and Junyi Wang and Jie Zhou and Yutao Yang and Junsong Li and Kaiyin Xu and Yougen Zhou and Yihan Li and Jingyuan Zhao and Qin Chen and Ningning Zhou and Kai Chen and Liang He},
      year={2026},
      eprint={2601.01802},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2601.01802}, 
}
```
