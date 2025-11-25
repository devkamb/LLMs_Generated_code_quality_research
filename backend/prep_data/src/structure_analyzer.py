# #!/usr/bin/env python3
# # structure_analyzer.py
# # Scores each JAX file for static “JAX-correctness” and vectorization signals.

# import ast, re, json
# from pathlib import Path
# import argparse
# from collections import Counter

# GOOD_IMPORTS = (
#     ("import jax", re.compile(r"\bimport\s+jax\b")),
#     ("import jnp", re.compile(r"\bimport\s+jax\.numpy\s+as\s+jnp\b")),
# )
# PREF_TOKENS = (
#     ("uses_lax", re.compile(r"\bjax\.lax\b|\bfrom\s+jax\s+import\s+lax\b")),
#     ("uses_vmap", re.compile(r"\bjax\.vmap\b")),
#     ("uses_jit", re.compile(r"@jax\.jit\b|\bjax\.jit\b")),
# )
# BAD_TOKENS = (
#     ("torch_used", re.compile(r"\bimport\s+torch\b|\btorch\.")),
#     ("numpy_used", re.compile(r"\bimport\s+numpy\s+as\s+np\b|\bnp\.")),
#     ("python_loop", re.compile(r"\bfor\s+\w+\s+in\s+.*:|\bwhile\s*\(")),
#     ("random_np", re.compile(r"\bnp\.random\b|\brandom\.")),
#     ("print_io", re.compile(r"\bprint\(|open\(")),
# )

# def _ast_depth(node):
#     if not isinstance(node, ast.AST): return 0
#     childs = list(ast.iter_child_nodes(node))
#     if not childs: return 1
#     return 1 + max(_ast_depth(c) for c in childs)

# def score_file(p: Path):
#     try:
#         s = p.read_text(encoding="utf-8", errors="ignore")
#     except Exception:
#         return None

#     # simple token counters
#     feats = Counter()
#     for name, rx in GOOD_IMPORTS:  feats[name] = 1 if rx.search(s) else 0
#     for name, rx in PREF_TOKENS:   feats[name] = 1 if rx.search(s) else 0
#     for name, rx in BAD_TOKENS:    feats[name] = 1 if rx.search(s) else 0

#     # AST-based extras
#     try:
#         tree = ast.parse(s)
#     except Exception:
#         tree = None
#     depth = _ast_depth(tree) if tree else 0
#     num_funcs = sum(isinstance(n, ast.FunctionDef) for n in ast.walk(tree)) if tree else 0
#     has_doc = any(isinstance(n, ast.Expr) and isinstance(getattr(n, "value", None), ast.Str) for n in (tree.body if tree else []))

#     # structure score (0..1): + points for good usage, − for bad, + small credit for organization
#     good = feats["import jax"] + feats["import jnp"] + feats["uses_lax"] + feats["uses_vmap"] + feats["uses_jit"]
#     bad  = feats["torch_used"] + feats["numpy_used"] + feats["python_loop"] + feats["random_np"] + feats["print_io"]
#     org  = min(num_funcs, 5) * 0.05 + (0.05 if has_doc else 0.0)  # max +0.30 from org

#     raw = (good * 0.25) - (bad * 0.25) + org          # roughly −1.25..+1.55
#     # squash to 0..1
#     score = max(0.0, min(1.0, 0.5 + raw / 3.0))

#     return {
#         "file": p.name,
#         "score": round(score, 4),
#         "features": dict(feats),
#         "ast_depth": depth,
#         "num_funcs": num_funcs,
#         "has_module_doc": bool(has_doc),
#     }

# def analyze_folder(folder: Path):
#     out = []
#     for p in sorted(folder.glob("*.py")):
#         r = score_file(p)
#         if r: out.append(r)
#     return out

# if __name__ == "__main__":
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--folder", required=True, help="Folder with JAX .py files")
#     ap.add_argument("--out", required=True, help="Path to write structure_scores.json")
#     args = ap.parse_args()

#     scores = analyze_folder(Path(args.folder))
#     Path(args.out).parent.mkdir(parents=True, exist_ok=True)
#     Path(args.out).write_text(json.dumps(scores, indent=2))
#     print(f"✓ wrote {len(scores)} structure scores → {args.out}")

# src/structure_analyzer.py

import os
import json
import argparse
from pathlib import Path
from typing import Dict


def score_file(path: Path) -> float:
    """
    Heuristic "structure" score in [0, 1].
    Higher = more structured, with defs/classes/controls relative to total lines.
    """
    text = path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.rstrip() for ln in text.splitlines()]

    non_empty = [ln for ln in lines if ln.strip()]
    if not non_empty:
        return 0.0

    structural = 0
    for ln in non_empty:
        s = ln.lstrip()
        if (
            s.startswith(("def ", "class ", "@"))
            or s.startswith(("if ", "for ", "while ", "with ", "try:", "except", "else:", "elif "))
        ):
            structural += 1

    ratio = structural / max(1, len(non_empty))
    # keep scores in ~[0.4, 0.85] for typical code
    score = 0.4 + 0.6 * max(0.0, min(1.0, ratio))
    return round(score, 4)


def analyze_folder(folder: Path, out_json: Path) -> Dict[str, float]:
    folder = folder.resolve()
    scores: Dict[str, float] = {}

    for path in folder.glob("*.py"):
        scores[path.name] = score_file(path)

    out_json.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"💾 wrote structure scores for {len(scores)} files → {out_json}")
    return scores


def main() -> None:
    ap = argparse.ArgumentParser(description="Compute simple structure scores for JAX files")
    ap.add_argument("--folder", type=str, default="data/jax_outputs")
    ap.add_argument("--out", type=str, default="results/structure_scores.json")
    args = ap.parse_args()

    analyze_folder(Path(args.folder), Path(args.out))


if __name__ == "__main__":
    main()