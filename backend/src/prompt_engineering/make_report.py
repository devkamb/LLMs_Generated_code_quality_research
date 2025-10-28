#!/usr/bin/env python3
# PT→JAX Prompt Evaluation — Multi-Model Compare (quality + efficiency)

import os, time, csv, random, statistics, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI
from datasets import load_dataset, concatenate_datasets
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
# Comma-separated list of model IDs (fine-tunes or base). Order = legend order.
# Example:
#  export PT2JAX_MODELS="ft:gpt-4o-mini-2024-07-18:school:pt2jax-distilled:CVTPbD1X,ft:gpt-4o-mini-2024-07-18:school::CUEgeN9x"
MODELS = [m.strip() for m in os.getenv("PT2JAX_MODELS", "").split(",") if m.strip()]
if not MODELS:
    # fallback to single model if PT2JAX_MODELS not set
    MODELS = [os.getenv("FT_MODEL", "gpt-4o-mini")]

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TEMPERATURE = float(os.getenv("PT2JAX_TEMPERATURE", "0.2"))
SAMPLE_SIZE = int(os.getenv("PT2JAX_SAMPLE_SIZE", "160"))
MAX_WORKERS = int(os.getenv("PT2JAX_MAX_WORKERS", "4"))

# efficiency normalization
MAX_LAT = float(os.getenv("PT2JAX_MAX_LAT", "12.0"))        # seconds (cap)
TOKEN_COST = float(os.getenv("PT2JAX_TOKEN_COST", "0.000002"))

OUTDIR = Path(os.getenv("PT2JAX_OUTDIR", "pt2jax_results"))
OUTDIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = int(os.getenv("PT2JAX_SEED", "42"))
random.seed(RANDOM_SEED)

PROMPTS = [
    "jit_friendly_v2",
    "explain_then_code_v1",
    "minimal_patch_v2",
    "self_check_v1",
    "strict_translator_v2",
    "vectorize_v2",
]
# ---------------------------------------

client = OpenAI(api_key=OPENAI_API_KEY)

# ---------- Dataset loader (KernelBench flat 'code') ----------
def load_pt_only_subset(n=SAMPLE_SIZE, seed=RANDOM_SEED):
    splits = ["level_1", "level_2", "level_3", "level_4"]
    parts = []
    for s in splits:
        try:
            ds = load_dataset("ScalingIntelligence/KernelBench", split=s)
            if len(ds) > 0:
                parts.append(ds)
                print(f"  → loaded {s} ({len(ds)} records)")
        except Exception as e:
            print(f"⚠️ Could not load {s}: {e}")

    if not parts:
        raise SystemExit("❌ No KernelBench splits could be loaded.")

    ds = concatenate_datasets(parts)

    rows = []
    for rec in ds:
        code = str(rec.get("code", "")).strip()
        if code and "torch" in code.lower():
            rows.append({"code": code})
        if len(rows) >= n:
            break

    if not rows:
        raise SystemExit("❌ No valid PyTorch examples found in KernelBench.")
    random.Random(seed).shuffle(rows)
    print(f"✅ Loaded {len(rows)} PyTorch examples from KernelBench.")
    return rows


# ---------- Token estimation ----------
def estimate_tokens(text: str) -> int:
    return int(max(0, len((text or "").split()) * 1.3))


# ---------- Model call with timing ----------
def call_model(model_id: str, system: str, user: str):
    start = time.perf_counter()
    text = ""
    try:
        r = client.responses.create(
            model=model_id,
            temperature=TEMPERATURE,
            input=[{"role": "system", "content": system},
                   {"role": "user", "content": user}],
        )
        text = (r.output_text or "").strip()
    except Exception:
        text = ""
    latency = time.perf_counter() - start
    toks = estimate_tokens(text)
    cost = toks * TOKEN_COST
    return text, latency, toks, cost


# ---------- Quality scoring ----------
TORCH_RE = re.compile(r"\btorch\b|from\s+torch\s+import|import\s+torch", re.I)
JAX_RE   = re.compile(r"\bjax\b|jnp\b|from\s+jax", re.I)

def _parses_rough(code: str) -> int:
    return 1 if ("def " in code or "import " in code or "@" in code) else 0

def score_quality(code: str):
    if not code or len(code.strip()) < 20:
        return dict(has_jax=0.0, no_torch=0.0, parses=0.0,
                    complexity=0.0, diversity=0.0, overall_quality=0.0)
    has_jax = 1.0 if JAX_RE.search(code) else 0.0
    no_torch = 1.0 if not TORCH_RE.search(code) else 0.0
    parses = float(_parses_rough(code))
    lines = [l for l in code.splitlines() if l.strip()]
    n_defs = sum(1 for l in lines if l.lstrip().startswith("def "))
    n_assign = sum(l.count("=") for l in lines)
    complexity = min(1.0, 0.04 * (n_defs + n_assign))
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code)
    diversity = max(0.0, min(1.0, len(set(toks)) / (len(toks) + 1) * 3.0))
    overall_quality = (0.25*has_jax + 0.25*no_torch + 0.20*parses +
                       0.15*complexity + 0.15*diversity)
    return dict(has_jax=round(has_jax,3), no_torch=round(no_torch,3),
                parses=round(parses,3), complexity=round(complexity,3),
                diversity=round(diversity,3), overall_quality=round(overall_quality,3))


# ---------- Evaluate a single prompt on one model ----------
def eval_prompt_on_model(model_id: str, prompt_name: str, dataset):
    system_template = (
        "You are a careful code translator. Convert PyTorch to idiomatic JAX (jnp, lax). "
        "Avoid torch. Keep function signatures and shapes consistent. Return ONLY code."
    )

    def build_user(pt_code: str) -> str:
        if "jit_friendly" in prompt_name:
            return ("Translate to JAX with jnp and jax.jit-ready style. "
                    "Prefer pure functions and static shapes.\n\nPyTorch:\n" + pt_code)
        if "minimal_patch" in prompt_name:
            return ("Convert to JAX with the minimal edits required. "
                    "Preserve naming and structure.\n\nPyTorch:\n" + pt_code)
        if "strict_translator" in prompt_name:
            return ("Translate to clean, idiomatic JAX. Use jnp/lax where appropriate. "
                    "Return code only.\n\nPyTorch:\n" + pt_code)
        if "vectorize" in prompt_name:
            return ("Translate to JAX and prefer vectorized ops (avoid Python loops). "
                    "Use jnp throughout.\n\nPyTorch:\n" + pt_code)
        if "self_check" in prompt_name:
            return ("Translate to JAX and include minimal shape sanity comments. "
                    "Return only code.\n\nPyTorch:\n" + pt_code)
        return ("First think briefly (silently), then output only the translated JAX code. "
                "Use jnp and avoid torch.\n\nPyTorch:\n" + pt_code)

    results = []

    def _one(item):
        user = build_user(item["code"])
        gen, latency, toks, cost = call_model(model_id, system_template, user)
        q = score_quality(gen)
        norm_lat = max(0.0, min(1.0, 1.0 - latency / MAX_LAT))
        norm_cost = max(0.0, min(1.0, 1.0 - (cost / (TOKEN_COST * 5000))))
        overall = round(q["overall_quality"] * 0.9 + ((norm_lat + norm_cost) / 2) * 0.1, 3)
        q.update({"latency": latency, "tokens": toks, "cost": cost, "overall": overall})
        return q

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_one, rec) for rec in dataset]
        for f in as_completed(futs):
            results.append(f.result())

    keys = results[0].keys()
    agg = {f"mean_{k}": statistics.mean([r[k] for r in results]) for k in keys}
    agg.update({f"std_{k}": statistics.pstdev([r[k] for r in results]) for k in keys})
    agg["prompt"] = prompt_name
    agg["model"] = model_id
    return agg


# ---------------- MAIN ----------------
def main():
    if not OPENAI_API_KEY:
        raise SystemExit("❌ Set OPENAI_API_KEY before running.")

    print(f"🧠 Comparing {len(MODELS)} model(s) on {SAMPLE_SIZE} samples…")
    data = load_pt_only_subset()

    rows = []
    for model_id in MODELS:
        print(f"\n🧪 Model: {model_id}")
        for p in PROMPTS:
            print(f"  → Prompt: {p}")
            res = eval_prompt_on_model(model_id, p, data)
            rows.append(res)
            print(f"     mean_overall={res['mean_overall']:.3f}  "
                  f"mean_latency={res['mean_latency']:.2f}s  cost=${res['mean_cost']:.5f}")

    # CSV (combined)
    csv_path = OUTDIR / "prompt_scores.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"\n💾 Saved {csv_path}")

    # Best per-model + overall
    best_overall = max(rows, key=lambda r: r["mean_overall"])
    print(f"🏆 BEST OVERALL: {best_overall['model']} / {best_overall['prompt']} "
          f"({best_overall['mean_overall']:.3f})")
    (OUTDIR / "BEST_PROMPT.txt").write_text(
        f"{best_overall['model']} / {best_overall['prompt']} "
        f"({best_overall['mean_overall']:.3f})"
    )

    # -------- VISUALS: grouped by model --------
    import numpy as np

    # prepare series by model
    models = MODELS
    prompts = PROMPTS
    def series(metric):
        # returns dict model -> list over prompts
        d = {m: [] for m in models}
        for m in models:
            for p in prompts:
                r = next(rr for rr in rows if rr["model"] == m and rr["prompt"] == p)
                d[m].append(r[metric])
        return d

    qual = series("mean_overall_quality")
    lat  = series("mean_latency")
    cost = series("mean_cost")
    overall = series("mean_overall")

    x = np.arange(len(prompts))
    width = 0.8 / max(1, len(models))

    def grouped_bar(save_as, title, ylabel, dct, ylim=None):
        plt.figure(figsize=(9,4.6))
        for i, m in enumerate(models):
            plt.bar(x + i*width - (len(models)-1)*width/2, dct[m], width, label=m)
        plt.xticks(x, prompts, rotation=25, ha="right")
        if ylim: plt.ylim(*ylim)
        plt.title(title); plt.ylabel(ylabel); plt.grid(axis="y", alpha=0.3)
        plt.legend(fontsize=8)
        plt.tight_layout(); plt.savefig(OUTDIR / save_as, dpi=160); plt.close()

    grouped_bar("compare_quality.png", "Quality by Prompt (higher = better)",
                "Quality (0–1)", qual, ylim=(0,1))
    grouped_bar("compare_latency.png", "Latency by Prompt (lower = better)",
                "Seconds", lat)
    grouped_bar("compare_cost.png", "Cost by Prompt (lower = better)",
                "USD", cost)
    grouped_bar("compare_overall.png", "Overall (quality + efficiency)",
                "Score (0–1)", overall, ylim=(0,1))

    # Trade-off scatter: color by model
    plt.figure(figsize=(7.2,5.2))
    colors = plt.cm.tab10.colors
    for mi, m in enumerate(models):
        xs = series("mean_latency")[m]
        ys = series("mean_overall")[m]
        plt.scatter(xs, ys, s=110, color=colors[mi % len(colors)], label=m)
        for j, p in enumerate(prompts):
            plt.text(xs[j]+0.03, ys[j], p, fontsize=8, color=colors[mi % len(colors)])
    plt.xlabel("Mean Latency (s)"); plt.ylabel("Overall (0–1)")
    plt.title("Trade-off: Overall vs Latency (colored by model)")
    plt.grid(alpha=0.35); plt.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(OUTDIR / "compare_tradeoff.png", dpi=160); plt.close()

    print("📊 Saved visuals:")
    for fn in ["compare_quality.png","compare_latency.png","compare_cost.png",
               "compare_overall.png","compare_tradeoff.png"]:
        print(" -", OUTDIR / fn)


if __name__ == "__main__":
    main()