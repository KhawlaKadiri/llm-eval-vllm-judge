# LLM Evaluation Bench: Qwen2.5-1.5B vs Qwen2.5-3B with vLLM and an LLM judge

A one-day mini-project that builds a small, reproducible evaluation pipeline for open-source LLMs:

- **vLLM** serves each model behind an OpenAI-compatible API (Docker, local GPU).
- A model-agnostic **harness** sends questions asynchronously and logs answers, latency and tokens.
- An **LLM-as-a-judge** (GPT OSS 120B on Groq) scores each answer and compares models pairwise, in both orders, to measure position bias.
- An **aggregation** step produces a summary table and a chart.

## Models and setup

| Component | Choice |
|---|---|
| Model A | `Qwen/Qwen2.5-1.5B-Instruct` (fp16) |
| Model B | `Qwen/Qwen2.5-3B-Instruct-AWQ` (4-bit) |
| Serving | vLLM (`vllm/vllm-openai`) in Docker Desktop |
| Hardware | Windows laptop, NVIDIA RTX 4050 with 6 GB VRAM |
| Judge | `openai/gpt-oss-120b` via Groq (a different family from the candidates, to limit self-preference bias) |
| Client | Python `openai` library (same client for vLLM and Groq) |

Only one model is served at a time because of the 6 GB VRAM limit.

## Project structure

```
llm-eval/
  questions.jsonl     # 55 questions: id, question, reference
  config.yaml         # endpoint, model, tag, system prompt, max_tokens, temperature
  harness.py          # async generation -> outputs/<tag>.jsonl
  judge.py            # per-answer scores + pairwise comparison in both orders
  aggregate.py        # summary.csv + report.png
  outputs/            # latest run (backups: outputs_run1, outputs_run2, ...)
```

## Dataset

55 questions in two groups:

- **Ids 1-40, easy:** general knowledge and basic tech (capitals, HTTP, SQL, Python, ML basics).
- **Ids 41-55, hard:** trap arithmetic (bat and ball, 5 machines), short code (palindrome, SQL), logic (Sally's sisters), letter counting, two unanswerable questions (hallucination test), and conceptual questions (heap construction, accuracy as a misleading metric).

Each question has a short reference answer used by the judge.

## How to run

1. Start a model with vLLM (6 GB VRAM settings):
   ```
   docker run --rm --gpus all -p 8000:8000 --ipc=host \
     -v ${HOME}\.cache\huggingface:/root/.cache/huggingface \
     vllm/vllm-openai:latest --model Qwen/Qwen2.5-1.5B-Instruct \
     --dtype half --max-model-len 1024 --max-num-seqs 8 \
     --gpu-memory-utilization 0.90 --enforce-eager
   ```
2. Set `model` and `tag` in `config.yaml`, then run `python harness.py`.
3. Repeat for the second model (stop the first container before).
4. Set `GROQ_API_KEY` as an environment variable (never commit it), then:
   ```
   python judge.py --a qwen15b --b qwen3b
   python aggregate.py
   ```

Install dependencies for the scripts with `pip install openai pyyaml pandas matplotlib tqdm`.

## Judge design

- **Scoring:** accuracy, clarity and conciseness from 1 to 5, strict JSON output, `temperature=0`, retries on failures.
- **Pairwise:** each pair is judged twice with the order swapped (A first, then B first). A pair is *inconsistent* when the winner changes after the swap, which indicates position bias or unstable judgment.
- Failed calls are counted and excluded, not silently dropped.

## Experiments and results

All runs use temperature 0 and the same questions, and the models are always served under identical vLLM settings.

### Run 0: easy questions only (40 questions, short system prompt)

| | Accuracy | Clarity | Conciseness |
|---|---|---|---|
| 1.5B | 4.90 | 4.95 | 4.88 |
| 3B | 4.90 | 5.00 | 4.82 |

Scores sit at the ceiling, so the benchmark cannot separate the models. Pairwise inconsistency was 26% (10/39).

### Run 1: 55 questions, short system prompt ("answer in 1 to 3 sentences")

| | Accuracy | Clarity | Conciseness | Avg latency (s) | Avg tokens |
|---|---|---|---|---|---|
| 1.5B | 4.65 | 4.89 | 4.87 | 0.65 | 27.1 |
| 3B | 4.50 | 4.91 | 4.85 | 0.78 | 23.3 |

The 3B scored lower. Reading its answers showed it obeyed the length constraint literally and *described* the palindrome code instead of writing it.

### Run 2: 55 questions, permissive system prompt (full code, short steps for math and logic)

| | Accuracy | Clarity | Conciseness | Avg latency (s) | Avg tokens |
|---|---|---|---|---|---|
| 1.5B | 4.61 | 4.85 | 4.50 | 1.21 | 55.6 |
| 3B | 4.69 | 4.91 | 4.80 | 1.13 | 36.4 |

Changing only the system prompt moved the 3B from 4.50 to 4.69 (+0.19) while the 1.5B stayed stable. Manual checks on the hard questions:

- **Id 42 (5 machines):** 3B correct (5 minutes), 1.5B wrong (1 minute).
- **Id 54 (+20% then -20%):** 3B correct (lower), 1.5B computed correctly but concluded "equal".
- **Id 45 (palindrome):** both wrote the function once the prompt allowed it.
- **Ids 49 (Sally) and 50 (strawberry):** both models failed, so the benchmark does not separate them there.

### Run 3: stricter pairwise judge prompt (models and answers unchanged)

The pair prompt now says: pick the correct answer first, answer "tie" unless one is clearly better, and do not count length differences under 30% as more concise.

| | Run 2 judge prompt | Run 3 judge prompt |
|---|---|---|
| Ties | 36 / 110 (33%) | 74 / 94 (79%) |
| Inconsistent pairs | 13 / 55 (24%) | 6 / 47 (13%) |
| Decisive votes | 74 | 20 |
| Failed pairs | 0 | 8 |

## Judge vs human check

I manually reviewed 13 judged questions (ids 2, 31, 41-43, 45, 49-55 and others). The judge matched my reading on every objective error and every correct answer. Only small calibration differences appeared (for example, slightly lenient on id 51 and id 55, slightly harsh on id 53). The check is limited to questions with objective answers and a small sample.

## Findings

1. **Easy questions do not discriminate.** Both models score about 4.9 out of 5, so the 1.5B and 3B are tied.
2. **The system prompt mattered more than model size.** The 3B appeared worse (4.50 vs 4.65) under a restrictive prompt and slightly better (4.69 vs 4.61) under a permissive one. A 0.08 gap is 1 or 2 answers out of 55, so the models are statistically equivalent here.
3. **Where reasoning matters (ids 42, 54), the 3B was more reliable**, even though it is quantized to 4 bits.
4. **The pairwise judge over-decides.** With the original prompt, 24 to 26% of pairs flipped after swapping the order, mostly tie-versus-winner cases, plus a smaller share of real position-bias flips (roughly 10% of pairs). Forcing "tie unless clearly better" cut inconsistency to 13%, but almost all pairs became ties: more reliable, less discriminating.
5. **The scoring judge is accurate on objective errors** but more variable on open explanations (partial credit for "missing details").

## Limitations

- Only 55 questions, about 15 of them hard. Differences of 0.1 to 0.2 in the mean are within noise.
- One judge model, one judge prompt per run, and one run per configuration.
- Temperature 0 gives a single sample per question. The judge itself can vary slightly between runs even at temperature 0.
- Run 3 had 8 failed pair calls out of 55, so its inconsistency rate is computed on a smaller sample (47 pairs) and is not strictly comparable to Run 2.
- The 3B is a 4-bit AWQ build, so the comparison mixes model size and quantization.
- Latency numbers depend on the shared GPU and parallel requests (8 concurrent) and are only indicative.
- Reference answers are short, which can bias the judge against correct but differently phrased answers.

## Possible next steps

- Add 50 or more harder questions and more models.
- Use several judges (or a majority vote) and report agreement.
- Fix the pair-prompt retry logic so failed calls are rerun automatically until the run is complete.
- Add a manual annotation set and report judge-human agreement as a proper statistic (for example Cohen's kappa).
- Try self-consistency or chain-of-thought prompting for the trap questions.
