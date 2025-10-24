from __future__ import annotations

"""
Run ONE translation (model × prompt_style) on ONE source file
with Pass@K sampling + inline parity check + auto-repair.

Path: backend/src/peval/run_translate.py
"""

import argparse, hashlib, os, time, importlib.util, traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from openai import OpenAI  # OpenRouter-compatible

# ---------- repo paths ----------
ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"
OUTDIR = ROOT / "out"

# ---------- system prompt ----------
def make_system_prompt(src_fw: str, dst_fw: str) -> str:
    # For this project we target PyTorch → JAX
    return f"""You are translating PyTorch → JAX.

Hard requirements:
• Use only jax.numpy (jnp) and jax.nn (no torch.* anywhere).
• Add imports at top; code must run as a single file.
• Define BOTH:
    def forward(x): ...
    def forward_np(x_np):   # x_np is numpy.ndarray (float32); return numpy.ndarray
        import numpy as np, jax.numpy as jnp, jax
        key = jax.random.PRNGKey(0)
        x = jnp.asarray(x_np, dtype=jnp.float32)
        y = forward(x)      # deterministic
        return np.asarray(y, dtype=np.float32)

Mapping hints:
• torch.relu → jax.nn.relu
• torch.sigmoid → jax.nn.sigmoid
• torch.tanh → jax.nn.tanh
• torch.nn.Linear(in,out) → jnp.dot(x, W) + b  (or flax.linen.Dense if already used)
• torch.manual_seed(0) → key = jax.random.PRNGKey(0)
• .float(), .to(device) → handled by jnp.asarray(..., dtype=jnp.float32)

Pitfalls to avoid:
• No leftover `torch.` or `import torch`.
• Keep shapes & dtypes identical; cast to float32 where PyTorch defaulted to float32.
• Do not print or explain; output code only.
"""

# ---------- utils ----------
def _read(p: Path) -> str:
    return p.read_text(encoding="utf-8", errors="ignore")

def _import_module(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, str(path))
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(mod)
    return mod

def ensure_adapter(jax_code: str) -> str:
    """
    Append a flexible forward_np adapter if missing.
    Accepts x_np or [A_np, B_np] and returns float32 numpy.
    """
    if "def forward_np(" in jax_code:
        return jax_code
    adapter = r"""
def forward_np(x_np):
    import numpy as np, jax, jax.numpy as jnp
    key = jax.random.PRNGKey(0)
    def to_jnp(v): return jnp.asarray(v, dtype=jnp.float32)
    if isinstance(x_np, (list, tuple)):
        xs = [to_jnp(v) for v in x_np]
        y = forward(*xs)
    else:
        x = to_jnp(x_np)
        y = forward(x)
    return np.asarray(y, dtype=np.float32)
"""
    return jax_code + "\n" + adapter

def _maybe_import_prompt_utils():
    pu = ROOT / "backend" / "src" / "prompt_utils.py"
    if not pu.exists():
        return None
    spec = importlib.util.spec_from_file_location("prompt_utils", str(pu))
    m = importlib.util.module_from_spec(spec)
    assert spec.loader
    spec.loader.exec_module(m)
    return m

def build_messages(src_code: str, src_fw: str, dst_fw: str, style: str) -> List[Dict[str, str]]:
    # Prefer project-wide builder if present
    pu = _maybe_import_prompt_utils()
    if pu and hasattr(pu, "build_messages"):
        return pu.build_messages(src_code, src_fw, dst_fw, style)  # type: ignore

    system = make_system_prompt(src_fw, dst_fw)

    shots: List[Dict[str, str]] = []
    if style == "few-shot":
        shots = [
            {"role": "user", "content": "# PyTorch→JAX toy\nimport torch\nx=torch.tensor([1.,2.]); y=torch.relu(x*2)"},
            {"role": "assistant", "content": "import jax.numpy as jnp\nimport jax\nx=jnp.array([1.,2.])\ny=jax.nn.relu(x*2)"},
        ]
    elif style == "detailed":
        shots = [{"role":"assistant","content":
                  "Rules: (1) No torch.*; (2) expose forward_np(x_np); "
                  "(3) preserve shapes/dtypes; (4) include all imports; "
                  "(5) use jax.numpy and jax.nn idioms."}]
    elif style == "rationale":
        shots = [{"role":"assistant","content":"Think through module mapping first, then output final code only."}]
    user = {"role":"user","content": f"Source {src_fw} code:\n\n{src_code}\n\nReturn ONLY the translated {dst_fw} file."}
    return [{"role":"system","content":system}] + shots + [user]

def call_model(client: OpenAI, model: str, messages: List[Dict[str, str]], temp: float) -> Tuple[str,float,Dict[str,Any],Optional[str]]:
    t0 = time.time()
    try:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=temp, top_p=0.9)
        dt = time.time() - t0
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        usage = usage.model_dump() if usage else {}
        return content, dt, usage, None
    except Exception as e:
        return "", time.time()-t0, {}, f"{type(e).__name__}: {str(e)[:200]}"

# ---------- parity check (inline) ----------
def parity_check(torch_ref_path: Path, jax_code: str) -> Tuple[bool, str]:
    """Write candidate to tmp, import both modules, run forward_np parity.
       Supports forward_np(x_np) or forward_np([A_np, B_np])."""
    tmp = OUTDIR / "_tmp_candidate.py"
    tmp.write_text(jax_code, encoding="utf-8")

    try:
        ref = _import_module(torch_ref_path)
    except Exception as e:
        return False, f"REF_IMPORT_FAIL: {e}"

    try:
        cand = _import_module(tmp)
    except Exception:
        return False, f"CAND_IMPORT_FAIL:\n{traceback.format_exc()[-400:]}"

    # Both must expose forward_np
    if not hasattr(ref, "forward_np"):
        return False, "REF_MISSING_forward_np"
    if not hasattr(cand, "forward_np"):
        return False, "CAND_MISSING_forward_np"

    import numpy as np

    def _norm(y):
        y = np.asarray(y)
        if y.ndim > 1 and 1 in y.shape:
            y = np.squeeze(y)
        return y.astype(np.float32, copy=False)

    try:
        np.random.seed(0)

        # Try pair inputs (A,B) first; fall back to single input
        A = np.random.randn(64, 64).astype(np.float32)
        B = np.random.randn(64, 64).astype(np.float32)
        try:
            y_ref = ref.forward_np([A, B])
            y_cand = cand.forward_np([A, B])
        except TypeError:
            X = np.random.randn(2, 3).astype(np.float32)
            y_ref = ref.forward_np(X)
            y_cand = cand.forward_np(X)

        y_ref  = _norm(y_ref)
        y_cand = _norm(y_cand)

        ok_shape = (y_ref.shape == y_cand.shape)
        ok_np = np.allclose(y_ref, y_cand, atol=2e-4, rtol=1e-3)  # realistic PyTorch↔JAX drift
        if ok_shape and ok_np:
            return True, "OK"
        return False, f"PARITY_FAIL: shape={ok_shape} allclose={ok_np}"
    except Exception:
        return False, f"PARITY_RUNTIME:\n{traceback.format_exc()[-400:]}"

# ---------- logging ----------
def log_row(row: Dict[str, Any], path: Path) -> None:
    header = "direction,prompt_type,model,run_success,output_match,clean_code,time_s,tokens,notes\n"
    if not path.exists():
        path.write_text(header, encoding="utf-8")
    safe_notes = (row.get("notes", "") or "").replace("\n", " ").replace('"', "'")
    line = (
        f"{row['direction']},{row['prompt_type']},{row['model']},"
        f"{row['run_success']},{row['output_match']},{row['clean_code']},"
        f"{row['time_s']},{row.get('tokens','')},\"{safe_notes}\"\n"
    )
    with path.open("a", encoding="utf-8") as f:
        f.write(line)

# ---------- args ----------
def get_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt-style", choices=["zero-shot","few-shot","detailed","rationale"], required=True)
    p.add_argument("--src", required=True, help="PyTorch source file (also used as parity reference)")
    p.add_argument("--src-fw", default="PyTorch")
    p.add_argument("--dst-fw", default="JAX")
    p.add_argument("--log", default=str(REPORTS / "prompt_stats.csv"))
    # pass@K + repair
    p.add_argument("--k", type=int, default=5)
    p.add_argument("--temps", type=float, nargs="+", default=[0.1, 0.2, 0.4, 0.6, 0.0])
    p.add_argument("--repair", type=int, default=3)
    return p.parse_args()

# ---------- main ----------
def main():
    args = get_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)

    # Auth (OpenRouter via OpenAI SDK)
    os.environ["OPENAI_API_KEY"] = os.getenv("OPENROUTER_API_KEY", "")
    if not os.environ["OPENAI_API_KEY"]:
        raise SystemExit("OPENROUTER_API_KEY not set.")

    client = OpenAI(base_url="https://openrouter.ai/api/v1")

    # Build base messages
    src_path = Path(args.src)
    src_code = _read(src_path)
    base_messages = build_messages(src_code, args.src_fw, args.dst_fw, args.prompt_style)

    best_out, best_dt, usage, note = "", 0.0, {}, "NO_CANDIDATE"

    # --- pass@K loop with inline parity ---
    for t in args.temps[:args.k]:
        out, dt, usage_try, err = call_model(client, args.model, base_messages, t)
        if err:
            note = err
            continue

        # enforce adapter, then quick cleanliness screen
        out = ensure_adapter(out)
        if "torch." in out or "import torch" in out:
            note = "CLEAN_FAIL"
        else:
            ok, why = parity_check(src_path, out)
            if ok:
                best_out, best_dt, usage, note = out, dt, usage_try, ""
                break
            else:
                note = why

        # --- auto-repair based on failure reason ---
        rep_msgs = base_messages + [
            {"role":"assistant","content":out},
            {"role":"user","content": f"The code failed: {note}\nPlease fix and return JAX-only file. Keep API and define forward_np(x_np)."}
        ]
        for _ in range(args.repair):
            out2, dt2, usage2, err2 = call_model(client, args.model, rep_msgs, temp=0.2)
            if err2:
                note = err2
                continue
            out2 = ensure_adapter(out2)
            if "torch." in out2 or "import torch" in out2:
                note = "CLEAN_FAIL_REPAIR"
                continue
            ok2, why2 = parity_check(src_path, out2)
            if ok2:
                best_out, best_dt, usage, note = out2, dt + dt2, usage2, ""
                break
            else:
                note = f"REPAIR_PARITY_FAIL: {why2}"
        if best_out:
            break  # success -> leave temps loop

    # Keep last try for inspection if still failing
    if not best_out:
        if 'out' in locals() and out:
            best_out = out
            if best_dt == 0.0:
                best_dt = dt if 'dt' in locals() else 0.0
            if not usage and 'usage_try' in locals():
                usage = usage_try

    # Save output
    sig = hashlib.sha1((args.model + "|" + args.prompt_style + "|" + str(src_path)).encode()).hexdigest()[:8]
    safe_model = args.model.replace("/", "-")
    out_file = OUTDIR / f"{src_path.stem}__{args.prompt_style}__{safe_model}__{sig}.py"
    out_file.write_text(best_out, encoding="utf-8")
    print(f"[OK] Saved -> {out_file}")

    # Scoring
    run_success = 1 if best_out.strip() else 0
    clean_code  = 0 if ("torch." in best_out or "import torch" in best_out) else 1
    output_ok, _ = parity_check(src_path, best_out) if best_out.strip() else (False, "EMPTY")
    output_match = 1 if output_ok else 0

    row = {
        "direction": f"{args.src_fw}→{args.dst_fw}",
        "prompt_type": args.prompt_style,
        "model": args.model,
        "run_success": run_success,
        "output_match": output_match,
        "clean_code": clean_code,
        "time_s": round(best_dt, 3),
        "tokens": (usage.get("total_tokens") if isinstance(usage, dict) else ""),
        "notes": note,
    }
    log_row(row, Path(args.log))
    print(f"[OK] Logged -> {args.log}")

if __name__ == "__main__":
    main()