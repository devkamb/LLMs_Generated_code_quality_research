#!/usr/bin/env python3
"""
PT→JAX Prompt Evaluation (realistic, efficiency-aware)
- Loads KernelBench (flat 'code' column) from HuggingFace
- Measures quality, latency, token estimate, cost
- Produces CSV + visuals and selects best prompt by overall score
"""

import os, sys, time, csv, random, statistics, re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

# third-party
from openai import OpenAI
from datasets import load_dataset, concatenate_datasets
import matplotlib.pyplot as plt

# ---------------- CONFIG ----------------
MODEL_ID = os.getenv("FT_MODEL", "gpt-4o-mini")  # your FT id works: ft:gpt-4o-mini-2024-07-18:school::CUEgeN9x
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
TEMPERATURE = float(os.getenv("PT2JAX_TEMPERATURE", "0.2"))
SAMPLE_SIZE = int(os.getenv("PT2JAX_SAMPLE_SIZE", "160"))
MAX_WORKERS = int(os.getenv("PT2JAX_MAX_WORKERS", "4"))

# efficiency normalization
MAX_LAT = float(os.getenv("PT2JAX_MAX_LAT", "12.0"))       # seconds (cap for normalization)
TOKEN_COST = float(os.getenv("PT2JAX_TOKEN_COST", "0.000002"))  # rough $/token estimate

OUTDIR = Path(os.getenv("PT2JAX_OUTDIR", "pt2jax_results"))
OUTDIR.mkdir(parents=True, exist_ok=True)

RANDOM_SEED = int(os.getenv("PT2JAX_SEED", "42"))
random.seed(RANDOM_SEED)

# prompts to compare (names match your prompt files conceptually)
PROMPTS = [
    "jit_friendly_v2",
    "explain_then_code_v1",
    "minimal_patch_v2",
    "self_check_v1",
    "strict_translator_v2",
    "vectorize_v2",
]
# ---------------------------------------


# ---------- OpenAI client ----------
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
        # keep only PyTorch-like snippets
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
    # rough-and-ready: word count × 1.3
    return int(max(0, len((text or "").split()) * 1.3))


# ---------- Model call with timing ----------
def call_model(system: str, user: str):
    start = time.perf_counter()
    text = ""
    try:
        r = client.responses.create(
            model=MODEL_ID,
            temperature=TEMPERATURE,
            input=[{"role": "system", "content": system},
                   {"role": "user", "content": user}],
        )
        text = (r.output_text or "").strip()
    except Exception as e:
        text = ""
    latency = time.perf_counter() - start
    toks = estimate_tokens(text)
    cost = toks * TOKEN_COST
    return text, latency, toks, cost


# ---------- Quality scoring (graded, not binary) ----------
TORCH_RE = re.compile(r"\btorch\b|from\s+torch\s+import|import\s+torch", re.I)
JAX_RE   = re.compile(r"\bjax\b|jnp\b|from\s+jax", re.I)

def _parses_rough(code: str) -> int:
    # very light parser signal (no heavy AST to avoid false negatives on partial code)
    return 1 if ("def " in code or "import " in code or "@" in code) else 0

def score_quality(code: str):
    if not code or len(code.strip()) < 20:
        return {
            "has_jax": 0.0,
            "no_torch": 0.0,
            "parses": 0.0,
            "complexity": 0.0,
            "diversity": 0.0,
            "overall_quality": 0.0,
        }

    has_jax = 1.0 if JAX_RE.search(code) else 0.0
    no_torch = 1.0 if not TORCH_RE.search(code) else 0.0
    parses = float(_parses_rough(code))

    # structural richness
    lines = [l for l in code.splitlines() if l.strip()]
    n_defs = sum(1 for l in lines if l.lstrip().startswith("def "))
    n_assign = sum(l.count("=") for l in lines)
    complexity = min(1.0, 0.04 * (n_defs + n_assign))   # up to ~25 items → 1.0

    # token diversity (discourage boilerplate)
    toks = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", code)
    uniq = len(set(toks))
    diversity = max(0.0, min(1.0, uniq / (len(toks) + 1) * 3.0))

    # combine (quality only; efficiency added later)
    overall_quality = (
        0.25 * has_jax +
        0.25 * no_torch +
        0.20 * parses +
        0.15 * complexity +
        0.15 * diversity
    )
    return {
        "has_jax": round(has_jax, 3),
        "no_torch": round(no_torch, 3),
        "parses": round(parses, 3),
        "complexity": round(complexity, 3),
        "diversity": round(diversity, 3),
        "overall_quality": round(overall_quality, 3),
    }


# ---------- Evaluate a single prompt ----------
def eval_prompt(prompt_name: str, dataset):
    """Returns per-prompt aggregates including efficiency-aware 'overall'."""
    # Simple prompt scaffolding; your prompt modules can be plugged here
    system_template = (
        "You are a careful code translator. Convert PyTorch to idiomatic JAX (jnp, lax). "
        "Avoid torch. Keep function signatures and shapes consistent. Return ONLY code."
    )

    def build_user(pt_code: str) -> str:
        # light style differences by prompt_name (to keep this file self-contained)
        if "jit_friendly" in prompt_name:
            return (
                "Translate to JAX with jnp and jax.jit-ready style. "
                "Prefer pure functions and static shapes.\n\n"
                f"PyTorch:\n{pt_code}"
            )
        if "minimal_patch" in prompt_name:
            return (
                "Convert to JAX with the minimal edits required. "
                "Preserve naming and structure as much as possible.\n\n"
                f"PyTorch:\n{pt_code}"
            )
        if "strict_translator" in prompt_name:
            return (
                "Translate to clean, idiomatic JAX. Use jnp and lax ops where appropriate. "
                "Do not include any prose; return code only.\n\n"
                f"PyTorch:\n{pt_code}"
            )
        if "vectorize" in prompt_name:
            return (
                "Translate to JAX and prefer vectorized operations (no Python loops if possible). "
                "Use jnp operations throughout.\n\n"
                f"PyTorch:\n{pt_code}"
            )
        if "self_check" in prompt_name:
            return (
                "Translate to JAX and include simple sanity checks as comments for shapes. "
                "Return only code.\n\n"
                f"PyTorch:\n{pt_code}"
            )
        # explain_then_code or default
        return (
            "First think briefly (silently), then output only the translated JAX code. "
            "Use jnp and avoid torch.\n\n"
            f"PyTorch:\n{pt_code}"
        )

    results = []

    def _one(item):
        user = build_user(item["code"])
        gen, latency, toks, cost = call_model(system_template, user)
        q = score_quality(gen)
        # efficiency-aware overall (quality + speed + cost)
        norm_lat = max(0.0, min(1.0, 1.0 - latency / MAX_LAT))
        norm_cost = max(0.0, min(1.0, 1.0 - (cost / (TOKEN_COST * 5000))))  # vs ~5k tokens
        overall = round(q["overall_quality"] * 0.9 + ((norm_lat + norm_cost) / 2) * 0.1, 3)
        q.update({"latency": latency, "tokens": toks, "cost": cost, "overall": overall})
        return q

    # parallelize
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = [ex.submit(_one, rec) for rec in dataset]
        for f in as_completed(futs):
            results.append(f.result())

    # aggregate means and stds
    keys = results[0].keys()
    agg = {f"mean_{k}": statistics.mean([r[k] for r in results]) for k in keys}
    agg.update({f"std_{k}": statistics.pstdev([r[k] for r in results]) for k in keys})
    agg["prompt"] = prompt_name
    return agg


# ---------------- MAIN ----------------
def main():
    if not OPENAI_API_KEY:
        raise SystemExit("❌ Set OPENAI_API_KEY before running.")

    print(f"🧠 Evaluating {MODEL_ID} on {SAMPLE_SIZE} samples...")
    data = load_pt_only_subset()

    rows = []
    for p in PROMPTS:
        print(f"→ Evaluating prompt: {p}")
        res = eval_prompt(p, data)
        rows.append(res)
        print(f"   mean_overall={res['mean_overall']:.3f}  "
              f"mean_latency={res['mean_latency']:.2f}s  mean_cost=${res['mean_cost']:.5f}")

    # CSV
    csv_path = OUTDIR / "prompt_scores.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print(f"💾 Saved {csv_path}")

    # BEST
    best = max(rows, key=lambda r: r["mean_overall"])
    (OUTDIR / "BEST_PROMPT.txt").write_text(f"{best['prompt']} ({best['mean_overall']:.3f})")
    print(f"✅ BEST: {best['prompt']} ({best['mean_overall']:.3f})")

    # -------- VISUALS (all inside main so 'rows' is in scope) --------
    names   = [r["prompt"] for r in rows]
    quality = [r["mean_overall_quality"] for r in rows]
    overall = [r["mean_overall"] for r in rows]
    latency = [r["mean_latency"] for r in rows]
    cost    = [r["mean_cost"] for r in rows]

    # 1) Quality-only bars
    plt.figure(figsize=(7, 4))
    plt.bar(names, quality)
    plt.xticks(rotation=25, ha="right")
    plt.title("Quality Score per Prompt")
    plt.ylabel("Quality (0–1)")
    plt.ylim(0, 1)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "prompt_quality.png", dpi=160)
    plt.close()

    # 2) Latency bars
    plt.figure(figsize=(7, 4))
    plt.bar(names, latency)
    plt.xticks(rotation=25, ha="right")
    plt.title("Mean Latency per Prompt (s)")
    plt.ylabel("Seconds")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "prompt_latency.png", dpi=160)
    plt.close()

    # 3) Cost bars
    plt.figure(figsize=(7, 4))
    plt.bar(names, cost)
    plt.xticks(rotation=25, ha="right")
    plt.title("Mean Cost per Prompt ($)")
    plt.ylabel("USD")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTDIR / "prompt_cost.png", dpi=160)
    plt.close()

    # 4) Trade-off scatter: overall vs latency
    plt.figure(figsize=(6, 5))
    for i, name in enumerate(names):
        plt.scatter(latency[i], overall[i], s=110)
        plt.text(latency[i] + 0.05, overall[i], name, fontsize=9)
    plt.xlabel("Mean Latency (s)")
    plt.ylabel("Overall (quality + efficiency)")
    plt.title("Prompt Efficiency Trade-off")
    plt.grid(alpha=0.35)
    plt.tight_layout()
    plt.savefig(OUTDIR / "prompt_tradeoff.png", dpi=160)
    plt.close()

    print("📊 Saved visuals:")
    print(" - prompt_quality.png")
    print(" - prompt_latency.png")
    print(" - prompt_cost.png")
    print(" - prompt_tradeoff.png")


if __name__ == "__main__":
    main()