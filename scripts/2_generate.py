# -*- coding: utf-8 -*-
"""
Step 2 - generate the counselor response of each memory condition (calls the chat API).

    python 2_generate.py [temperature]        default temperature: 0.2, the value used in the paper

Input : work/probes.jsonl       (step 1)
Output: work/generations.jsonl  one line per (probe, condition): {probe_id, group, response, usage}
        Re-running the script skips every (probe, condition) pair that already has a response.

API access: CHAT_API_KEY, CHAT_API_BASE, CHAT_MODEL_NAME (environment or .env; see .env.example).
"""
import asyncio
import json
import sys

from openai import AsyncOpenAI, APIConnectionError, APITimeoutError, RateLimitError, APIStatusError

from common import api_config, work_dir

OUT_DIR = work_dir(create=True)
GROUPS = ("none", "summary", "structured")
TEMP = float(sys.argv[1]) if len(sys.argv) > 1 else 0.2
MAX_TOKENS = 1024
CONCURRENCY = 6
RETRIES = 5


def retryable(e: Exception) -> bool:
    return isinstance(e, (RateLimitError, APIConnectionError, APITimeoutError)) or (
        isinstance(e, APIStatusError) and (e.status_code == 429 or 500 <= e.status_code < 600))

async def gen_one(client, model, probe, group, sem):
    messages = probe["contexts"][group]
    async with sem:
        for attempt in range(RETRIES):
            try:
                r = await client.chat.completions.create(
                    model=model, messages=messages,
                    temperature=TEMP, max_tokens=MAX_TOKENS)
                return {
                    "probe_id": probe["probe_id"], "group": group,
                    "response": r.choices[0].message.content,
                    "usage": {"prompt": r.usage.prompt_tokens, "completion": r.usage.completion_tokens},
                }
            except Exception as e:
                if attempt == RETRIES - 1 or not retryable(e):
                    return {"probe_id": probe["probe_id"], "group": group,
                            "error": f"{type(e).__name__}: {e}"}
                await asyncio.sleep(2 ** attempt + 1)


async def main():
    key, base, model = api_config()
    probes = [json.loads(l) for l in open(OUT_DIR / "probes.jsonl", encoding="utf-8")]
    out_path = OUT_DIR / "generations.jsonl"
    done = set()
    if out_path.exists():
        for l in open(out_path, encoding="utf-8"):
            rec = json.loads(l)
            if "response" in rec:
                done.add((rec["probe_id"], rec["group"]))
    todo = [(p, g) for p in probes for g in GROUPS if (p["probe_id"], g) not in done]
    print(f"probes={len(probes)} to generate={len(todo)} (done {len(done)}) | model={model} temp={TEMP}")

    client = AsyncOpenAI(api_key=key, base_url=base, timeout=300)
    sem = asyncio.Semaphore(CONCURRENCY)
    n_ok = n_err = 0
    with open(out_path, "a", encoding="utf-8") as f:
        for coro in asyncio.as_completed(
                [gen_one(client, model, p, g, sem) for p, g in todo]):
            rec = await coro
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_ok += ("response" in rec)
            n_err += ("error" in rec)
            if (n_ok + n_err) % 20 == 0:
                print(f"progress {n_ok + n_err}/{len(todo)} ok={n_ok} err={n_err}")
    print(f"done: ok={n_ok} err={n_err} -> {out_path.name}")


if __name__ == "__main__":
    asyncio.run(main())
