import os, json, asyncio, argparse, re
from pathlib import Path
from openai import AsyncOpenAI

JUDGE = "openai/gpt-oss-120b"
client = AsyncOpenAI(base_url="https://api.groq.com/openai/v1",
                     api_key=os.environ["GROQ_API_KEY"])
sem = asyncio.Semaphore(3)  # low concurrency for the free tier

SCORE_PROMPT = """You are a strict evaluator. Grade the answer to the question.
Question: {q}
Reference answer: {ref}
Answer to grade: {a}

Score from 1 to 5:
- accuracy: factual correctness vs the reference (5 = fully correct, 1 = wrong)
- clarity: easy to understand
- conciseness: no unnecessary content
Reply with ONLY a JSON object:
{{"accuracy": int, "clarity": int, "conciseness": int, "comment": "one short sentence"}}"""

PAIR_PROMPT = """You are a strict evaluator. Compare two answers to the question.
Question: {q}
Reference answer: {ref}

Answer 1: {a1}

Answer 2: {a2}

Rules:
- Correctness comes first. If one answer is correct and the other is wrong or incomplete, pick the correct one.
- If both are correct, answer "tie" unless one is clearly better. Do not pick a winner just because it is slightly shorter or wordier.
- Length differences under 30% do not count as more concise.
Reply with ONLY a JSON object:
{{"winner": "1" or "2" or "tie", "reason": "one short sentence"}}"""

def load(tag):
    p = Path("outputs") / f"{tag}.jsonl"
    rows = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    return {r["id"]: r for r in rows}

async def call_json(prompt, retries=5):
    async with sem:
        for i in range(retries):
            try:
                r = await client.chat.completions.create(
                    model=JUDGE,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_completion_tokens=1500,
                    reasoning_effort="low",
                )
                txt = r.choices[0].message.content or ""
                m = re.search(r"\{.*\}", txt, re.S)
                return json.loads(m.group(0))
            except Exception:
                await asyncio.sleep(2 ** i)
        return None

async def score_one(tag, r):
    j = await call_json(SCORE_PROMPT.format(q=r["question"], ref=r["reference"], a=r["answer"]))
    return {"tag": tag, "id": r["id"], "judge": j}

async def pair_one(ta, tb, ra, rb):
    base = dict(q=ra["question"], ref=ra["reference"])
    j1 = await call_json(PAIR_PROMPT.format(**base, a1=ra["answer"], a2=rb["answer"]))  # A first
    j2 = await call_json(PAIR_PROMPT.format(**base, a1=rb["answer"], a2=ra["answer"]))  # B first

    def to_model(j, first, second):
        if not j: return None
        w = str(j.get("winner"))
        return first if w == "1" else second if w == "2" else "tie"

    w1 = to_model(j1, ta, tb)
    w2 = to_model(j2, tb, ta)
    return {"id": ra["id"], "order_AB": w1, "order_BA": w2,
            "consistent": w1 == w2, "reason_AB": (j1 or {}).get("reason"),
            "reason_BA": (j2 or {}).get("reason")}

async def main(ta, tb):
    A, B = load(ta), load(tb)
    ids = sorted(set(A) & set(B))
    score_tasks = [score_one(ta, A[i]) for i in ids] + [score_one(tb, B[i]) for i in ids]
    pair_tasks = [pair_one(ta, tb, A[i], B[i]) for i in ids]
    scores, pairs = await asyncio.gather(asyncio.gather(*score_tasks), asyncio.gather(*pair_tasks))
    out = Path("outputs")
    with open(out / "judge_scores.jsonl", "w", encoding="utf-8") as f:
        for s in scores: f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(out / "judge_pairs.jsonl", "w", encoding="utf-8") as f:
        for p in pairs: f.write(json.dumps(p, ensure_ascii=False) + "\n")
    fails = sum(1 for s in scores if s["judge"] is None) + sum(1 for p in pairs if p["order_AB"] is None or p["order_BA"] is None)
    print(f"Done: {len(scores)} scores, {len(pairs)} pairs, {fails} failed calls")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="qwen15b")
    ap.add_argument("--b", default="qwen3b")
    args = ap.parse_args()
    asyncio.run(main(args.a, args.b))