"""
Run ONE translation (model × prompt_style) on ONE source file and log metrics.

Expected existing repo layout:
- backend/src/prompt_utils.py (optional; we can run without it)
- reports/  (created if missing)
- out/      (created if missing)

Env:
  OPENROUTER_API_KEY=...  (uses OpenRouter via OpenAI SDK-compatible client)

Usage:
  python backend/src/peval/run_translate.py \
    --model openai/o4-mini \
    --prompt-style few-shot \
    --src examples/pytorch_snip.py \
    --src-fw PyTorch --dst-fw JAX
"""
import os, time, json, argparse, hashlib, importlib.util, sys
from pathlib import Path
from typing import List, Dict, Any, Optional

# --- OpenRouter via OpenAI-compatible SDK ---
try:
    from openai import OpenAI
except Exception as e:
    raise SystemExit("Please `pip install openai` (the official SDK).") from e

ROOT = Path(__file__).resolve().parents[2]  # points to repo root (…/backend/../)
REPORTS = ROOT / "reports"
OUTDIR = ROOT / "out"

def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def _maybe_import_prompt_utils():
    """Import backend/src/prompt_utils.py if present to reuse helper functions."""
    pu = ROOT / "backend" / "src" / "prompt_utils.py"
    if not pu.exists():
        return None
    spec = importlib.util.spec_from_file_location("prompt_utils", str(pu))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

def build_messages(src_code: str, src_fw: str, dst_fw: str, style: str) -> List[Dict[str, Any]]:
    # If your repo already has a builder in prompt_utils, reuse it.
    pu = _maybe_import_prompt_utils()
    if pu and hasattr(pu, "build_messages"):
        return pu.build_messages(src_code, src_fw, dst_fw, style)  # type: ignore

    # Fallback: self-contained message builder.
    system = (
        f"You are a senior ML engineer. Translate {src_fw} → {dst_fw}.\n"
        "- Preserve semantics, tensor shapes, dtypes, and RNG behavior.\n"
        f"- Use idiomatic {dst_fw} APIs only (no shims/wrappers).\n"
        "- Include all imports and a minimal runnable example.\n"
        "- Add a brief comment block listing API swaps & pitfalls.\n"
    )
    shots: List[Dict[str, str]] = []
    if style == "few-shot":
        shots = [
            {"role":"user","content":"# tiny PyTorch→JAX example\nimport torch\nx = torch.tensor([1.,2.]); y = x*2"},
            {"role":"assistant","content":"import jax.numpy as jnp\nx = jnp.array([1.,2.])\ny = x*2"},
        ]
    elif style == "detailed":
        shots = [{"role":"assistant","content":"Rules: (1) no torch.* in output; "
                                             "(2) expose forward_np(x_np) adapter; "
                                             "(3) ensure imports resolve; "
                                             "(4) keep shapes/dtypes identical."}]
    elif style == "rationale":
        shots = [{"role":"assistant","content":"Think step-by-step about module mapping before emitting final code."}]

    user = {"role":"user","content": f"Source {src_fw} code:\n\n{src_code}\n\nReturn ONLY the translated {dst_fw} code."}
    return [{"role":"system","content": system}] + shots + [user]

def translate_once(client, model: str, messages: List[Dict[str, Any]]):
    t0 = time.time()
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.1,
        top_p=0.9
    )
    dt = time.time() - t0
    content = resp.choices[0].message.content
    usage = getattr(resp, "usage", None)
    usage = usage.model_dump() if usage else {}
    return content, dt, usage

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-style", choices=["zero-shot","few-shot","detailed","rationale"], required=True)
    ap.add_argument("--src", required=True, help="Path to source PyTorch code file")
    ap.add_argument("--src-fw", default="PyTorch")
    ap.add_argument("--dst-fw", default="JAX")
    ap.add_argument("--log", default=str(REPORTS / "prompt_stats.csv"))
    args = ap.parse_args()

    # Dirs
    REPORTS.mkdir(parents=True, exist_ok=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # OpenRouter (OpenAI SDK)
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY", "")
    if not os.environ["OPENAI_API_KEY"]:
        raise SystemExit("OPENROUTER_API_KEY not set in env.")

    client = OpenAI(base_url="https://openrouter.ai/api/v1")

    src_path = Path(args.src)
    src_code = _read(src_path)
    messages = build_messages(src_code, args.src_fw, args.dst_fw, args.prompt_style)

    out, dt, usage = translate_once(client, args.model, messages)

    # Save translation with a deterministic filename
    sig = hashlib.sha1((args.model + "|" + args.prompt_style + "|" + str(src_path)).encode()).hexdigest()[:8]
    safe_model = args.model.replace("/", "-")
    out_name = f"{src_path.stem}__{args.prompt_style}__{safe_model}__{sig}.py"
    out_path = OUTDIR / out_name
    out_path.write_text(out, encoding="utf-8")

    # Quick 3-point quality heuristics
    run_success = 1 if out.strip() else 0
    clean_code = 0 if ("torch." in out or "import torch" in out) else 1
    # NOTE: output_match is updated later by parity_update.py (initially 0)
    output_match = 0

    total_tokens = None
    try:
        total_tokens = usage.get("total_tokens")
    except Exception:
        pass

    # Append CSV
    header = "direction,prompt_type,model,run_success,output_match,clean_code,time_s,tokens,notes\n"
    row = f"PyTorch→JAX,{args.prompt_style},{args.model},{run_success},{output_match},{clean_code},{round(dt,3)},{total_tokens or ''},\n"
    logp = Path(args.log)
    if not logp.exists():
        logp.write_text(header, encoding="utf-8")
    with logp.open("a", encoding="utf-8") as f:
        f.write(row)

    print(f"[OK] Wrote {out_path}\n[OK] Logged {logp}")

if __name__ == "__main__":
    main()