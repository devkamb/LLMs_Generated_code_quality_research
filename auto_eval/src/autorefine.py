# auto_eval/src/autorefine.py
import os, json, time, pathlib
from runcode import run_code

# ---- LLM client (OpenAI) ---------------------------------
# set OPENAI_API_KEY in your shell before running.
# choose a model you have access to (e.g., "gpt-4o-mini" or "gpt-4o")
MODEL_NAME = os.getenv("AUTOREFINE_MODEL", "gpt-4o-mini")

def ask_llm_fix(code:str, error:str, context:str="") -> str:
    """
    Returns ONLY corrected code (no prose). If it can't fix, it should
    still return code that compiles best-effort.
    """
    from openai import OpenAI
    client = OpenAI()
    system = (
        "You are a senior Python engineer. "
        "Given a code snippet and its runtime error/traceback, "
        "return a fully corrected Python file. "
        "Keep the original intent. Do NOT add explanations. "
        "Return ONLY code."
    )
    user = f"""# Problem context (optional)
{context}

# Error/Traceback
{error}

# Current code
```python
{code}
```"""

    resp = client.chat.completions.create(
        model=MODEL_NAME,
        temperature=0,
        messages=[{"role":"system","content":system},
                  {"role":"user","content":user}]
    )
    text = resp.choices[0].message.content

    # strip ``` fences if present
    if "```" in text:
        parts = text.split("```")
        # try to pick the last code block
        text = parts[-2] if len(parts) >= 2 else parts[-1]
        # remove language hint if present
        if text.strip().startswith("python"):
            text = "\n".join(text.splitlines()[1:])
    return text.strip()
# -----------------------------------------------------------

def load_run_results(path="../results/run_results.json"):
    with open(path) as f:
        return json.load(f)

def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def write_file(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def auto_refine_once(src_path:str, error:str, context:str, out_path:str):
    code = read_file(src_path)
    fixed = ask_llm_fix(code=code, error=error, context=context)
    write_file(out_path, fixed)
    result = run_code(out_path)
    return fixed, result

def auto_refine_all(
    jax_dir="../data/jax_outputs",
    results_in="../results/run_results.json",
    fixes_out_dir="../results/fixes",
    log_out="../results/auto_refine_log.jsonl",
    max_iter=3,
    context_hint="PyTorch→JAX translation; fix errors while preserving functionality."
):
    runs = load_run_results(results_in)
    pathlib.Path(fixes_out_dir).mkdir(parents=True, exist_ok=True)

    summary = []
    with open(log_out, "w", encoding="utf-8") as logf:
        for r in runs:
            if r["status"] == "success":
                continue  # nothing to fix

            fname = r["file"]
            src_path = os.path.join(jax_dir, fname)
            if not os.path.exists(src_path):
                # skip if file missing
                continue

            attempt = 0
            last_res = r
            fixed_path = None

            while attempt < max_iter and last_res["status"] != "success":
                attempt += 1
                fixed_path = os.path.join(
                    fixes_out_dir, f"{fname}.iter{attempt}.py"
                )
                try:
                    fixed_code, res = auto_refine_once(
                        src_path if attempt == 1 else fixed_path,  # refine latest
                        error=last_res.get("error",""),
                        context=context_hint,
                        out_path=fixed_path
                    )
                except Exception as e:
                    res = {
                        "file": os.path.basename(fixed_path),
                        "status": "crash",
                        "output": "",
                        "error": f"AutoRefine exception: {e}",
                        "runtime": 0.0
                    }

                record = {
                    "original_file": fname,
                    "iter": attempt,
                    "patched_file": os.path.basename(fixed_path),
                    "status": res["status"],
                    "runtime": res["runtime"],
                    "error": res.get("error","")
                }
                logf.write(json.dumps(record) + "\n")
                logf.flush()

                last_res = res

            summary.append({
                "file": fname,
                "fixed": last_res["status"] == "success",
                "iters_used": attempt if last_res["status"] == "success" else max_iter,
                "final_status": last_res["status"],
                "final_file": os.path.basename(fixed_path) if fixed_path else None,
                "final_runtime": last_res.get("runtime", None)
            })

    # save CSV-like JSON for downstream plotting
    out_json = os.path.join(os.path.dirname(log_out), "auto_refine_summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"✅ AutoRefine summary → {out_json}")
    return summary

if __name__ == "__main__":
    auto_refine_all()