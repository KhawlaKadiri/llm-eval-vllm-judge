import asyncio, json, time, argparse, yaml
from pathlib import Path
from openai import AsyncOpenAI
from tqdm.asyncio import tqdm_asyncio

async def run_one(client, cfg, sem, q):
    async with sem:
        t0 = time.perf_counter()
        try:
            r = await client.chat.completions.create(
                model=cfg["model"],
                messages=[
                    {"role": "system", "content": cfg["system_prompt"]},
                    {"role": "user", "content": q["question"]},
                ],
                max_tokens=cfg["max_tokens"],
                temperature=cfg["temperature"],
            )
            dt = time.perf_counter() - t0
            out_tok = r.usage.completion_tokens
            return {**q, "model": cfg["model"], "answer": r.choices[0].message.content,
                    "latency_s": round(dt, 3), "completion_tokens": out_tok,
                    "tokens_per_s": round(out_tok / dt, 2) if dt > 0 else None, "error": None}
        except Exception as e:
            return {**q, "model": cfg["model"], "answer": None, "latency_s": None,
                    "completion_tokens": None, "tokens_per_s": None, "error": str(e)}

async def main(cfg):
    client = AsyncOpenAI(base_url=cfg["endpoint"], api_key=cfg["api_key"])
    questions = [json.loads(l) for l in Path(cfg["questions"]).read_text(encoding="utf-8").splitlines() if l.strip()]
    sem = asyncio.Semaphore(cfg["concurrency"])
    t0 = time.perf_counter()
    results = await tqdm_asyncio.gather(*[run_one(client, cfg, sem, q) for q in questions])
    total = time.perf_counter() - t0
    out = Path(cfg["output_dir"]) / f"{cfg['tag']}.jsonl"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    toks = sum(r["completion_tokens"] or 0 for r in results)
    print(f"Saved {out} | {len(results)} questions | {total:.1f}s | {toks/total:.1f} tok/s global")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    asyncio.run(main(yaml.safe_load(open(args.config, encoding="utf-8"))))