# run_batch_functions.py
import importlib, json, hashlib, traceback, sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Tuple

import numpy as np
import torch
import jax, jax.numpy as jnp

import policy_081_100 as policy  # <-- NEW

ATOL, RTOL = 1e-5, 1e-4
RESULTS_DIR = Path("bench/results"); RESULTS_DIR.mkdir(parents=True, exist_ok=True)
JSONL_PATH = RESULTS_DIR / "runs_081_100.jsonl"

def _allclose(a: np.ndarray, b: np.ndarray) -> Tuple[bool, float, float]:
    ok = np.allclose(a, b, atol=ATOL, rtol=RTOL, equal_nan=False)
    mae = float(np.max(np.abs(a - b)))
    mre = float(np.max(np.abs(a - b) / (np.abs(b) + 1e-12)))
    return ok, mae, mre

def _decide_status(idx: int, f_ok: bool, g_ok: bool, j_ok: bool):
    """Return (status, tags, status_detail)."""
    if f_ok and g_ok and j_ok:
        return "PASS", ["deterministic"], "all checks passed"

    exp = policy.EXPECTED.get(idx)
    if exp:
        allowed = exp.get("checks", set())
        # if all failing checks are in the allowed set -> EXPECTED_FAIL
        failing = {c for c, ok in [("forward", f_ok), ("grad", g_ok), ("jit", j_ok)] if not ok}
        if failing.issubset(allowed):
            return "EXPECTED_FAIL", ["expected_mismatch", exp.get("reason","")], f"expected: {sorted(failing)}"
    # else
    return "BUG", ["suspect_translation"], "unexpected mismatch"

def verify_row(idx: int, tag: str, batch: int, feats: int):
    rec = {
        "snippet_id": idx,
        "model_tag": tag,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00","Z"),
        "status": "BUG",
        "status_detail": "",
        "tags": [],
        "forward_ok": False, "grad_x_ok": False, "jit_ok": False,
        "max_abs_forward": None, "max_rel_forward": None,
        "max_abs_grad_x": None, "max_rel_grad_x": None,
        "jit_max_abs": None, "jit_max_rel": None,
        "y_shape": None, "error": "",
    }
    try:
        torch_batch = importlib.import_module("batch.torch_batch_081_100")
        jax_batch = importlib.import_module("batch.jax_batch_081_100")
        torch_fn = torch_batch.get_torch_fn(idx)
        jax_fn = jax_batch.get_jax_fn(idx, tag)
        make_params = jax_batch.get_params_fn(idx)

        shape = (batch, feats)
        rng = np.random.default_rng(0)
        x_np = rng.normal(size=shape).astype(np.float32)
        params = make_params(shape[-1])

        # Torch forward
        x_t = torch.tensor(x_np, requires_grad=True)
        y_t = torch_fn(x_t, params)
        y_t_np = y_t.detach().cpu().numpy()

        # JAX forward
        x_j = jnp.asarray(x_np)
        y_j = jax_fn(x_j, params)
        y_j_np = np.array(y_j)

        f_ok, f_abs, f_rel = _allclose(y_t_np, y_j_np)

        # Grad wrt input
        rng = np.random.default_rng(1)
        x_np2 = rng.normal(size=shape).astype(np.float32)
        x_t2 = torch.tensor(x_np2, requires_grad=True)
        torch_fn(x_t2, params).sum().backward()
        gx_t = x_t2.grad.detach().cpu().numpy()

        def loss_x(xx): return jax_fn(xx, params).sum()
        gx_j = np.array(jax.grad(loss_x)(jnp.asarray(x_np2)))
        g_ok, g_abs, g_rel = _allclose(gx_t, gx_j)

        # JIT equivalence
        y0 = jax_fn(x_j, params)
        y1 = jax.jit(jax_fn)(x_j, params)
        j_ok, j_abs, j_rel = _allclose(np.array(y0), np.array(y1))

        status, tags, detail = _decide_status(idx, f_ok, g_ok, j_ok)

        rec.update({
            "forward_ok": f_ok, "max_abs_forward": f_abs, "max_rel_forward": f_rel,
            "grad_x_ok": g_ok, "max_abs_grad_x": g_abs, "max_rel_grad_x": g_rel,
            "jit_ok": j_ok, "jit_max_abs": j_abs, "jit_max_rel": j_rel,
            "y_shape": list(y_t_np.shape),
            "status": status, "tags": tags, "status_detail": detail,
        })
    except Exception as e:
        rec["error"] = repr(e) + "\n" + traceback.format_exc()
        rec["status"] = "ERROR"
        rec["tags"] = ["runner_exception"]

    with JSONL_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

def main():
    args = sys.argv[1:]
    start = int(args[0]) if len(args) > 0 else 81
    end   = int(args[1]) if len(args) > 1 else 100
    batch = int(args[2]) if len(args) > 2 else 4
    feats = int(args[3]) if len(args) > 3 else 8

    for idx in range(start, end + 1):
        for tag in ("4omini", "o3"):
            r = verify_row(idx, tag, batch, feats)
            print(f"[{idx} {tag}] {r['status']:13}  f={r['forward_ok']} g={r['grad_x_ok']} j={r['jit_ok']}  {r['status_detail']}")
            if r["error"]:
                print("  err:", r["error"].splitlines()[-1])

if __name__ == "__main__":
    main()
