import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TA, TB = "qwen15b", "qwen3b"
out = Path("outputs")

def jl(p):
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]

# Generation stats
gen = []
for tag in (TA, TB):
    df = pd.DataFrame(jl(out / f"{tag}.jsonl"))
    gen.append({"model": tag,
                "avg_latency_s": df["latency_s"].mean(),
                "avg_tokens": df["completion_tokens"].mean(),
                "errors": int(df["error"].notna().sum())})
gen = pd.DataFrame(gen).set_index("model")

# Judge scores
rows, skipped = [], 0
for s in jl(out / "judge_scores.jsonl"):
    j = s["judge"]
    if not j:
        skipped += 1
        continue
    rows.append({"model": s["tag"], "id": s["id"], "accuracy": j["accuracy"],
                 "clarity": j["clarity"], "conciseness": j["conciseness"]})
sc = pd.DataFrame(rows)
scores = sc.groupby("model")[["accuracy", "clarity", "conciseness"]].mean()

# Pairwise
pairs = jl(out / "judge_pairs.jsonl")
valid = [p for p in pairs if p["order_AB"] and p["order_BA"]]
skipped_pairs = len(pairs) - len(valid)
wins = {TA: 0, TB: 0, "tie": 0}
first_wins = 0
total_votes = 0
for p in valid:
    for order, first in (("order_AB", TA), ("order_BA", TB)):
        w = p[order]
        wins[w] = wins.get(w, 0) + 1
        total_votes += 1
        if w == first:
            first_wins += 1
inconsistent = sum(1 for p in valid if not p["consistent"])

summary = gen.join(scores)
summary["win_rate"] = [wins[TA] / total_votes, wins[TB] / total_votes]
summary.to_csv(out / "summary.csv")

print(summary.round(2).to_string())
print()
print(f"Pair votes: {total_votes} | ties: {wins['tie']}")
print(f"Inconsistent pairs (winner changed after swap): {inconsistent}/{len(valid)} = {inconsistent/len(valid):.0%}")
print(f"Position bias: first-listed answer won {first_wins}/{total_votes} = {first_wins/total_votes:.0%} (50% = no bias)")
print(f"Skipped: {skipped} score calls, {skipped_pairs} pairs")

# Chart
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
scores.T.plot.bar(ax=ax[0], rot=0)
ax[0].set_title("Judge scores (1-5)")
ax[0].set_ylim(0, 5)
pd.Series({TA: wins[TA], TB: wins[TB], "tie": wins["tie"]}).plot.bar(ax=ax[1], rot=0, color=["#4c72b0", "#dd8452", "#999999"])
ax[1].set_title("Pairwise wins (both orders)")
plt.tight_layout()
plt.savefig(out / "report.png", dpi=150)
print("Saved outputs/summary.csv and outputs/report.png")