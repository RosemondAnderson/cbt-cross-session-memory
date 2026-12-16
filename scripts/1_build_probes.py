# -*- coding: utf-8 -*-
"""
Step 1 - build the session probes (local, no API calls).

    python 1_build_probes.py

Input : PsychEval CBT cases, one JSON file per client, in PSYCHEVAL_CBT_DIR
        (default: <repo>/PsychEval/data/cbt)
Output: in the work folder CSM_WORK_DIR (default: <repo>/work)
        probes.jsonl    one line per probe: the messages of the three memory conditions,
                        plus the material given to the judge
        selection.json  chosen cases and probe distribution
        preview.md      full context of the first three probes, for manual inspection

Case selection: every case with at least 5 sessions is eligible. The eligible cases are
sorted by client id and N_CASES of them are taken at even positions. For each chosen case,
three sessions become probes: the second session (early), a middle session (mid) and the
last session (late).

Design: docs/methodology.md
"""
import json
import math
import os
import re
import sys
from pathlib import Path

from common import data_dir, work_dir

DATA_DIR = data_dir()
OUT_DIR = work_dir(create=True)

N_CASES = 20          # 学长要求 ~20 案例
PREFIX_TURNS = 4      # 当前会话给模型看的前 4 轮，生成第 5 轮
MIN_DIALOGUE = 8      # probe 会话至少 8 轮（保证截断后仍有意义）

THINK_RE = re.compile(r"<think>.*?</think>", flags=re.S)
MARKER_RE = re.compile(r"^这是第\d+次会话$")

SYSTEM_PROMPT = """你是一名受过认知行为疗法（CBT）系统训练的心理咨询师。现在你正在与来访者进行一次正式咨询会话。
要求：
1. 像真实咨询师一样自然地回应来访者，一次只说一轮话；
2. 你的回应应体现 CBT 的专业框架（评估、共情、苏格拉底式提问、认知与行为干预等），但避免堆砌术语；
3. 只依据你掌握的信息（初始档案、以及可能提供给你的前情记忆）回应，不要编造没有发生过的事件；
4. 直接输出回应文本，不要输出任何推理过程或标记。"""

# ---------------------------------------------------------------- 数据处理

def strip_think(text: str) -> str:
    return THINK_RE.sub("", text.replace("</end>", "")).strip()

def clean_turn(turn: dict) -> dict | None:
    """返回 {'role': 'user'|'assistant', 'text': 干净文本}；过滤标记轮"""
    role = turn.get("role", "").strip().lower()
    text = turn.get("text", "").strip()
    if role in ("system",):
        return None
    if MARKER_RE.match(text):
        return None
    if role in ("counselor", "assistant"):
        return {"role": "assistant", "text": strip_think(text)}
    if role in ("client", "user"):
        return {"role": "user", "text": text}
    return None

def fmt_profile(profile: dict, title: str) -> str:
    """把 client_info / client_info_last 渲染成给模型看的档案文本"""
    lines = [f"【{title}】"]
    st = profile.get("static_traits", {})
    if st:
        lines.append("基本情况：" + "；".join(
            f"{k}：{v}" for k, v in st.items() if v not in ("", None, [])))
    for key, label in [("main_problem", "主诉"), ("topic", "话题"),
                       ("core_demands", "核心诉求"), ("core_beliefs", "核心理念"),
                       ("special_situations", "特殊情境")]:
        v = profile.get(key)
        if v not in ("", None, []):
            lines.append(f"{label}：{json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v}")
    gr = profile.get("growth_experiences") or profile.get("growth_experience")
    if gr not in ("", None, []):
        lines.append(f"成长经历：{json.dumps(gr, ensure_ascii=False) if isinstance(gr, list) else gr}")
    return "\n".join(lines)

# ---------------------------------------------------------------- probe 构造

def build_probe(case: dict, sess_idx: int, phase: str) -> dict | None:
    """sess_idx: 0-based 会话下标。返回 probe dict 或 None（数据不满足时）"""
    sessions = case["sessions"]
    k = sess_idx + 1  # 1-based 会话编号
    sess = sessions[sess_idx]

    dialogue = [t for t in (clean_turn(t) for t in sess["session_dialogue"]) if t]
    if len(dialogue) < MIN_DIALOGUE:
        return None
    # 目标轮：第 PREFIX_TURNS 轮之后的第一个咨询师轮（通常恰为第 5 轮）
    tgt_i = next((i for i in range(PREFIX_TURNS, len(dialogue))
                  if dialogue[i]["role"] == "assistant"), None)
    if tgt_i is None:
        return None
    prefix = dialogue[:tgt_i]
    if not any(t["role"] == "user" for t in prefix):
        return None

    prev = sessions[:sess_idx]                      # 前序会话（时间合法窗口）
    abstracts = [s["session_summary"]["session_summary_abstract"] for s in prev]
    state_profile = prev[-1]["client_info_last"] if prev else None
    state_profile = {kk: v for kk, v in state_profile.items() if kk != "user_id"} if state_profile else None

    # ---- 三组 system ----
    base_sys = SYSTEM_PROMPT + "\n\n" + fmt_profile(case["client_info"], "来访者初始档案（摄入访谈）")
    sys_none = base_sys
    sys_summary = base_sys
    if abstracts:
        sys_summary += "\n\n【前情摘要（第1~%d次会话后你的工作记录）】\n" % (k - 1) + "\n".join(
            "第%d次会话：%s" % (i + 1, a) for i, a in enumerate(abstracts))
    sys_structured = base_sys
    if state_profile:
        sys_structured += "\n\n" + fmt_profile(state_profile, f"来访者状态档案（截至第{k-1}次会话结束，逐会话滚动更新）")

    def mk_messages(sys_text):
        return [{"role": "system", "content": sys_text},
                *[{"role": t["role"], "content": t["text"]} for t in prefix]]

    # ---- judge 金标准材料（绝不进入任何一组的上下文）----
    raw_target = sess["session_dialogue"][tgt_i]["text"] if tgt_i < len(sess["session_dialogue"]) else ""
    judge = {
        "true_target_clean": dialogue[tgt_i]["text"],
        "true_target_raw_with_think": raw_target,
        "suggest_skills_session_k": sess.get("suggest_skills"),
        "session_goals_k": sess.get("session_goals"),
        "homework_prev": [{"session": i + 1, "homework": s["session_summary"].get("homework")}
                          for i, s in enumerate(prev)],
        "goals_prev": [{"session": i + 1, "goals": s.get("session_goals")} for i, s in enumerate(prev)],
        "client_state_analysis_prev": prev[-1]["session_summary"].get("client_state_analysis") if prev else None,
        "client_info_last_prev": state_profile,
        "abstracts_prev": [{"session": i + 1, "abstract": a} for i, a in enumerate(abstracts)],
        "global_plan": case.get("global_plan"),
        "prefix_turns": prefix,
    }
    return {
        "probe_id": f"case{case['client_id']}_s{k}_{phase}",
        "client_id": case["client_id"],
        "session_number": k,
        "phase": phase,
        "n_prev_sessions": len(prev),
        "target_role": "assistant",
        "contexts": {
            "none": mk_messages(sys_none),
            "summary": mk_messages(sys_summary),
            "structured": mk_messages(sys_structured),
        },
        "judge_materials": judge,
    }

# ---------------------------------------------------------------- 主流程

def pick_cases(cases: list[dict], n: int) -> list[dict]:
    eligible = [c for c in cases if len(c["sessions"]) >= 5]
    eligible.sort(key=lambda c: str(c["client_id"]))
    if len(eligible) <= n:
        return eligible
    step = len(eligible) / n
    return [eligible[int(i * step)] for i in range(n)]

def main():
    files = sorted(DATA_DIR.glob("*.json"))
    cases = [json.loads(p.read_text(encoding="utf-8")) for p in files]
    chosen = pick_cases(cases, N_CASES)

    probes, skipped = [], []
    for case in chosen:
        n = len(case["sessions"])
        plan = {"early": 1, "mid": n // 2, "late": n - 1}  # 0-based：第2次/中位/最后
        for phase, idx in plan.items():
            p = build_probe(case, idx, phase)
            (probes if p else skipped).append(p or f"case{case['client_id']}_{phase}")

    with open(OUT_DIR / "probes.jsonl", "w", encoding="utf-8") as f:
        for p in probes:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    meta = {
        "n_files_total": len(files),
        "n_eligible": sum(1 for c in cases if len(c["sessions"]) >= 5),
        "n_chosen": len(chosen),
        "chosen_cases": [{"client_id": c["client_id"], "n_sessions": len(c["sessions"])} for c in chosen],
        "n_probes": len(probes),
        "skipped": skipped,
        "by_phase": {ph: sum(1 for p in probes if p["phase"] == ph) for ph in ("early", "mid", "late")},
    }
    with open(OUT_DIR / "selection.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    # 人工抽查预览：前 3 个 probe 的完整上下文
    with open(OUT_DIR / "preview.md", "w", encoding="utf-8") as f:
        for p in probes[:3]:
            f.write(f"# {p['probe_id']}（前情会话数 {p['n_prev_sessions']}）\n\n")
            for grp in ("none", "summary", "structured"):
                msgs = p["contexts"][grp]
                f.write(f"## 组：{grp}（{len(msgs)} 条 messages）\n\n```\n")
                for m in msgs:
                    f.write(f"[{m['role']}]\n{m['content']}\n\n")
                f.write("```\n")
            jm = p["judge_materials"]
            f.write(f"## 真实第5轮（gold，仅供 judge）\n\n> {jm['true_target_clean'][:300]}\n\n---\n\n")

    print(json.dumps(meta, ensure_ascii=False)[:600])
    print("OK -> probes.jsonl / selection.json / preview.md")

if __name__ == "__main__":
    sys.exit(main())
