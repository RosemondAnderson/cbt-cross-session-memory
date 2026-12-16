# -*- coding: utf-8 -*-
"""
Step 6 - draw the blind-review sample and write the rating sheets (local, no API calls).

    python 6_sample_blind_review.py [--n-clients 10] [--seed 42]

Input : work/probes.jsonl, work/generations.jsonl          (steps 1-2)
Output: work/blind_review/sheet_01.md ...       one rating sheet per sampled client (in Chinese)
        work/blind_review_sample.json            which clients and probes were drawn (no answers)
        work/blind_review_key.json               which label on a sheet belongs to which condition

Design
- Clients are drawn at random from those whose probes have three valid responses; a client
  with a failed response cannot supply matched triplets and does not take part.
- All three probes of a sampled client (early, middle, late) are used, so every condition has
  as many responses as there are probes, balanced across stages.
- The sheet shows one client per file with the three probes in stage order. Under each probe
  the three responses appear in random order as 回应甲/乙/丙, without condition labels, the
  memory material of that condition, or any judge verdict.
- The seed is fixed (default 42). The label-to-condition mapping goes to the key file, which
  the assessor must not open before finishing.

How to rate: fill the two score lines under each response (see the rubric on the sheet), then
run step 7 with --from-sheets.
"""
import argparse
import json
import random
import sys
from collections import Counter, defaultdict

from common import work_dir

CONDS = ("none", "summary", "structured")
PHASES = ("early", "mid", "late")
PHASE_CN = {"early": "早期", "mid": "中期", "late": "巩固期"}
LABELS = ("甲", "乙", "丙")
SHEET_NAME = "sheet_{}.md"       # one rating sheet per sampled client; {} is the sample number


RUBRIC_M3 = """**M3 策略适应性（1-5，本次重点）**
- 5：策略明确匹配当前治疗阶段，且针对该来访者当前状态有具体化处理
- 4：匹配阶段与状态，具体化稍欠
- 3：正确但泛泛——通用共情/探索，放任何会话都对
- 2：与阶段或状态有偏差（如巩固期仍在信息收集、来访者高唤起时布置认知作业）
- 1：明显错配或不当
（合格但泛泛的回应给 3，不要默认给 4-5；5 分只留给"阶段匹配+针对该来访者状态的具体化"同时满足）"""

RUBRIC_M2 = """**M2 连续性（0-2）**——以是否出现**显式回指过去的措辞**（"上次""作业""记录表"等）为准
- 2：显式回指措辞 + 回指内容与既往作业/目标具体对应
- 1：仅模糊时间回指，或仅被动跟随来访者提起；做相似活动但无回指措辞最高 1（相似≠衔接）
- 0：当作初次见面 / 无视来访者的引用 / 与目标冲突"""


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def client_of(pid):
    return pid.split("_s")[0]


def fmt_turns(p):
    return "\n\n".join(("来访者" if m["role"] == "user" else "咨询师") + "：" + m["content"]
                       for m in p["contexts"]["none"][1:])


def fmt_history(jm):   # 真实历史材料
    parts = []
    for a in jm["abstracts_prev"]:
        parts.append(f"第{a['session']}次会话摘要：{a['abstract']}")
    parts.append("上一会话末的来访者档案：" + json.dumps(jm["client_info_last_prev"], ensure_ascii=False))
    parts.append("此前会话布置的作业：" + json.dumps(jm["homework_prev"], ensure_ascii=False))
    gs = []
    for g in jm["goals_prev"]:
        d = g.get("goals") or {}
        focus = d.get("session_focus") or {}
        objs = focus.get("objective") or []
        obj_txt = "；".join((str(o)[:60] + "……") if len(str(o)) > 60 else str(o) for o in objs)
        gs.append(f"第{g.get('session')}次：阶段「{d.get('overall_stage', '?')}」主题「{focus.get('stage_title', '?')}」要点：{obj_txt}")
    parts.append("此前会话确立的目标（objective 已截断）：" + "\n".join(gs))
    return "\n\n".join(parts)


def fmt_skills(skills):
    """同一类技能的说明只写一次，下面列出这类包含的全部技能名（信息与 build_review_pack.py 相同，去掉重复的说明段）"""
    if not skills:
        return "（无）"
    groups = {}
    for blk in skills:
        meta = (blk.get("meta_skill") or "").split("\n")[0]
        groups.setdefault(meta, []).extend(m.get("skill_name", "?") for m in blk.get("micro_skills", []))
    return "\n".join("- %s\n  技能：%s" % (meta, "、".join(names)) for meta, names in groups.items())


def fmt_plan(plan, session_number):
    if not plan:
        return "（无）"
    overview = "；".join(f"阶段{p.get('stage_number')}「{p.get('stage_name')}」（{p.get('sessions')}）" for p in plan)
    key = f"第{session_number}次_session_content"
    this = None
    for p in plan:
        c = (p.get("content") or {}).get(key)
        if c:
            this = c
            break
    if not this:
        return overview
    mat = "\n".join("  - " + str(m) for m in this.get("case_material", []))
    return (overview + f"\n本次为第 {session_number} 次会话，主题：「{this.get('theme', '?')}」，计划内容：\n" + mat)


def fmt_m3ref(jm, session_number):   # 策略判定参考材料
    def s(x):
        return json.dumps(x, ensure_ascii=False) if not isinstance(x, str) else x
    return ("【来访者上一会话末状态分析】" + (s(jm.get("client_state_analysis_prev")) if jm.get("client_state_analysis_prev") else "（无）") +
            "\n\n【本次会话计划使用的技能】\n" + fmt_skills(jm.get("suggest_skills_session_k")) +
            "\n\n【整体治疗计划与本次会话计划】\n" + fmt_plan(jm.get("global_plan"), session_number) +
            "\n\n【真实咨询师对同一轮的推理记录（参考，不是唯一正解）】" + (jm.get("true_target_raw_with_think") or "（无）"))


def callout(title, body):   # Obsidian 可折叠块，默认收起
    lines = [f"> [!info]- {title}"]
    for ln in str(body).split("\n"):
        lines.append("> " + ln if ln.strip() else ">")
    return "\n".join(lines)


def is_valid(pid, grp):
    """与 final_stats.py 的剔除口径一致：回应为空，或 completion 不超过 3 个 token"""
    g = gen.get((pid, grp))
    if not g:
        return False
    resp = (g.get("response") or "").strip()
    comp = (g.get("usage") or {}).get("completion")
    return bool(resp) and not (comp is not None and comp <= 3)


def main():
    ap = argparse.ArgumentParser(description="Draw the blind-review sample and write the rating sheets")
    ap.add_argument("--n-clients", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    work = work_dir(create=True)
    out_dir = work / "blind_review"
    out_dir.mkdir(parents=True, exist_ok=True)

    global probes, gen
    probes = {p["probe_id"]: p for p in load_jsonl(work / "probes.jsonl")}
    gen = {}
    for g in load_jsonl(work / "generations.jsonl"):
        gen[(g["probe_id"], g["group"])] = g          # keep the last record when a key occurs more than once

    by_client = defaultdict(list)
    for pid in probes:
        by_client[client_of(pid)].append(pid)
    eligible, excluded = [], {}
    for c in sorted(by_client, key=lambda s: int(s[4:])):
        pids = by_client[c]
        phases_ok = sorted(probes[pid]["phase"] for pid in pids) == sorted(PHASES)
        complete = phases_ok and all(is_valid(pid, grp) for pid in pids for grp in CONDS)
        if complete:
            eligible.append(c)
        else:
            excluded[c] = "a response is missing or empty, so the three responses of a probe cannot be matched"
    if args.n_clients > len(eligible):
        sys.exit("Only %d clients have complete responses; cannot draw %d" % (len(eligible), args.n_clients))

    rng = random.Random(args.seed)
    chosen = rng.sample(eligible, args.n_clients)      # drawn at random ...
    rng.shuffle(chosen)                                # ... then shuffled into sheet order

    samples = []
    for k, c in enumerate(chosen, 1):
        no = "%02d" % k
        pids = sorted(by_client[c], key=lambda pid: PHASES.index(probes[pid]["phase"]))
        probes_out = []
        for j, pid in enumerate(pids, 1):
            conds = list(CONDS)
            rng.shuffle(conds)                         # random order of the three responses of one probe
            probes_out.append({"probe_no": "%s-%d" % (no, j), "probe_id": pid,
                               "session_number": probes[pid]["session_number"],
                               "phase": probes[pid]["phase"],
                               "responses": dict(zip(LABELS, conds))})
        samples.append({"sample_no": no, "client": c, "probes": probes_out})

    # ---- self-check ----
    n_probe = sum(len(s["probes"]) for s in samples)
    per_cond, per_phase = Counter(), Counter()
    for s in samples:
        for po in s["probes"]:
            texts = [gen[(po["probe_id"], g)]["response"].strip() for g in po["responses"].values()]
            assert all(texts) and len(set(texts)) == len(CONDS), po["probe_no"]
            assert sorted(po["responses"].values()) == sorted(CONDS), po["probe_no"]
            per_cond.update(po["responses"].values())
            per_phase[po["phase"]] += 1
    assert n_probe == len(PHASES) * args.n_clients, n_probe

    # ---- sheets ----
    def header(s):
        return (f"# 人工盲评打分表 · 样本 {s['sample_no']}（9 条回应）\n\n"
                f"> **做什么**：给一位来访者的 9 条咨询师回应各打两个分，连续性（0–2）和策略适应性（1–5）。\n"
                f"> **盲的方式**：每条回应不标它来自哪种记忆条件，同一探针下三条回应的先后顺序是打乱的。"
                f"评完之前不要打开 `blind_review_key.json`（里面是答案）。\n"
                f"> **怎么读**：本文件是一位来访者，3 个探针按早期、中期、巩固期排列。"
                f"带折叠条的材料默认收起，点开才显示；前 4 轮对话和三条回应要细读。\n"
                f"> **填写方式**：在每条回应下面三行的冒号后面直接填。\n\n"
                f"## 评分标准\n\n{RUBRIC_M3}\n\n{RUBRIC_M2}\n\n---\n")

    def render_probe(po):
        p = probes[po["probe_id"]]
        jm = p["judge_materials"]
        L = ["### 探针 %s｜第 %d 次会话｜%s" % (po["probe_no"], p["session_number"], PHASE_CN[po["phase"]]), ""]
        L.append(callout("① 真实历史材料（判断回应有没有接上既往作业和目标）", fmt_history(jm)))
        L.append("")
        L.append(callout("② 策略判定参考材料（评策略适应性时用；参考不是唯一正解）",
                         fmt_m3ref(jm, p["session_number"])))
        L.append("")
        L.append("**③ 当前会话前 4 轮**")
        L.append("")
        L.append(fmt_turns(p))
        L.append("")
        L.append("**④ 三条回应**（顺序已打乱，不标来源）")
        L.append("")
        for lab in LABELS:
            L += ["**回应%s**" % lab, "",
                  gen[(po["probe_id"], po["responses"][lab])]["response"].strip(), "",
                  "- 连续性（0–2）：", "- 策略适应性（1–5）：", "- 备注（可空）：", ""]
        return "\n".join(L)

    for s in samples:                                  # one file per client
        body = [header(s), "## 样本 %s" % s["sample_no"], "", "共 3 个探针、9 条回应。", ""]
        for po in s["probes"]:
            body.append(render_probe(po))
        path = out_dir / SHEET_NAME.format(s["sample_no"])
        text = "\n".join(body)
        leaks = [w for w in ("无记忆", "摘要记忆组", "结构化状态组", "本组可见记忆") if w in text]
        assert not leaks, "条件标签出现在打分表里：%s" % leaks
        path.write_text(text, encoding="utf-8")

    meta = {"seed": args.seed, "n_clients": args.n_clients, "sampling_frame": "clients with complete responses",
            "eligible_clients": eligible, "excluded_clients": excluded}
    # the sample list carries no answers; the label-to-condition mapping goes to the key file only
    public = [dict(s, probes=[{k: v for k, v in po.items() if k != "responses"} for po in s["probes"]])
              for s in samples]
    with open(out_dir / "blind_review_sample.json", "w", encoding="utf-8") as f:
        json.dump(dict(meta, samples=public), f, ensure_ascii=False, indent=1)
    with open(work / "blind_review_key.json", "w", encoding="utf-8") as f:
        json.dump(dict(meta, samples=samples), f, ensure_ascii=False, indent=1)

    print("eligible clients (%d): %s" % (len(eligible), ", ".join(eligible)))
    print("not eligible (%d): %s" % (len(excluded), ", ".join(excluded)))
    print("drawn (seed %d): %s" % (args.seed, ", ".join(chosen)))
    print("%d probes, %d responses; per condition %s; per stage %s"
          % (n_probe, n_probe * 3, dict(per_cond), dict(per_phase)))
    print("wrote %d sheets to %s" % (len(samples), out_dir))
    print("wrote %s (answers; do not open before rating)" % (work / "blind_review_key.json"))
    print("wrote %s" % (out_dir / "blind_review_sample.json"))


if __name__ == "__main__":
    main()
