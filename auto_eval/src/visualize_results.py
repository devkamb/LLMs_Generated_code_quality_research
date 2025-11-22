from pathlib import Path
import os, datetime
import matplotlib.pyplot as plt
import pandas as pd
import json, re
from typing import Tuple

BASE = Path(__file__).resolve().parent
RESULTS_ROOT = BASE.parent / "results"

# will be set at runtime in __main__
OUTDIR: Path = RESULTS_ROOT

def make_timestamped_outdir(tag: str = "run") -> Path:
    now = datetime.datetime.now().strftime("%Y-%m-%d-%Hh%M")
    outdir = RESULTS_ROOT / "runs" / f"{now}_{tag}"
    outdir.mkdir(parents=True, exist_ok=True)
    # refresh convenient pointer
    os.system(f"ln -sfn {outdir} {RESULTS_ROOT/'latest'}")
    return outdir
def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)

def _savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

def _ecdf(vals):
    import numpy as np
    x = np.sort(vals)
    y = np.arange(1, len(x) + 1) / len(x)
    return x, y

def _error_type(err: str) -> str:
    if not err:
        return "None"
    tail = err.splitlines()[-1] if "\n" in err else err
    m = re.search(r"([A-Za-z_]*Error)", tail)
    return m.group(1) if m else "Other"

def _file_size_map(jax_folder: Path) -> dict:
    sizes = {}
    if jax_folder.is_dir():
        for p in jax_folder.glob("*.py"):
            sizes[p.name] = p.stat().st_size
    return sizes

def _load_df(json_path: Path) -> pd.DataFrame:
    data = json.loads(json_path.read_text())
    df = pd.DataFrame(data)
    for col in ["file", "status", "runtime", "error", "output"]:
        if col not in df.columns:
            df[col] = None
    return df

def _annotate_bars(ax, values):
    total = sum(values)
    for p, v in zip(ax.patches, values):
        pct = (v / total * 100) if total else 0.0
        ax.annotate(f"{v} ({pct:.0f}%)",
                    (p.get_x() + p.get_width() / 2, v),
                    ha="center", va="bottom", fontsize=9)


# -------------- single run (baseline) --------------
def visualize_single(json_file: Path):
    df = _load_df(json_file)

    # Status counts
    counts = df["status"].value_counts().sort_index()
    plt.figure(figsize=(5, 3))
    ax = counts.plot(kind="bar")
    _annotate_bars(ax, counts.values.tolist())
    plt.title("Execution Outcomes")
    plt.ylabel("Count")
    plt.xlabel("Status")
    _savefig(OUTDIR / "status_counts.png")

    # Error types (failures)
    errs = df[df["status"] != "success"].copy()
    if not errs.empty:
        errs["etype"] = errs["error"].map(_error_type)
        top = errs["etype"].value_counts().head(10)
        plt.figure(figsize=(6, 3))
        top.plot(kind="bar")
        plt.title("Top Error Types (failures)")
        plt.ylabel("Count")
        plt.xlabel("Error")
        _savefig(OUTDIR / "error_types.png")

    # Runtime visuals (successes)
    ok = df[df["status"] == "success"]["runtime"].dropna()
    if not ok.empty:
        # ECDF
        x, y = _ecdf(ok.values)
        plt.figure(figsize=(5, 3))
        plt.plot(x, y)
        plt.title("Runtime ECDF (Successes)")
        plt.xlabel("Seconds")
        plt.ylabel("F(x)")
        _savefig(OUTDIR / "runtime_ecdf.png")

        # Histogram
        plt.figure(figsize=(5, 3))
        ok.plot(kind="hist", bins=12)
        plt.title("Runtime Distribution (Successes)")
        plt.xlabel("Seconds")
        plt.ylabel("Frequency")
        _savefig(OUTDIR / "runtime_hist.png")

        # Box
        plt.figure(figsize=(4, 3))
        ok.plot(kind="box")
        plt.title("Runtime (Successes)")
        plt.ylabel("Seconds")
        _savefig(OUTDIR / "runtime_box.png")

    # Success rate by filename group (prefix of up to 3 tokens)
    grp = df.copy()
    grp["group"] = grp["file"].astype(str).str.split("_").str[:3].str.join("_")
    rates = grp.groupby("group")["status"].apply(lambda s: (s == "success").mean()).sort_values(ascending=False)
    if not rates.empty:
        plt.figure(figsize=(6, 3))
        rates.plot(kind="bar")
        plt.title("Success Rate by Group")
        plt.ylabel("Rate")
        plt.ylim(0, 1)
        _savefig(OUTDIR / "success_by_group.png")

    # Runtime vs JAX file size
    jax_folder = BASE.parent / "data" / "jax_outputs"
    sizes = _file_size_map(jax_folder)
    if sizes:
        dd = df[df["status"] == "success"].copy()
        dd["size"] = dd["file"].map(sizes)
        dd = dd.dropna(subset=["size", "runtime"])
        if not dd.empty:
            plt.figure(figsize=(5, 3))
            plt.scatter(dd["size"], dd["runtime"], s=12)
            plt.title("Runtime vs. JAX File Size (Successes)")
            plt.xlabel("Bytes")
            plt.ylabel("Seconds")
            _savefig(OUTDIR / "runtime_vs_size.png")

    # Summary
    total = len(df)
    succ = int((df["status"] == "success").sum())
    rate = (succ / total * 100) if total else 0
    lines = [f"Total: {total}",
             f"Success: {succ} ({rate:.1f}%)"]
    if not ok.empty:
        lines += [f"Runtime (s) — mean: {ok.mean():.3f}, median: {ok.median():.3f}, "
                  f"min: {ok.min():.3f}, max: {ok.max():.3f}"]
    _write(OUTDIR / "summary.txt", "\n".join(lines))
    print(f"✅ Single-run charts + summary → {OUTDIR}")

    # If structure_scores.json exists alongside run_results.json, create extra visuals
scores_path = (OUTDIR.parent / "structure_scores.json") if OUTDIR.name else None
# Better: look next to the run_results.json provided by --file
try:
    rr = Path(args.file) if args.file else None
except NameError:
    rr = None

cand = []
if rr:
    # assume structure scores live in same folder as run_results.json
    cand.append(rr.parent / "structure_scores.json")
for c in cand:
    if c.exists():
        import json, numpy as np, matplotlib.pyplot as plt
        ss = json.loads(c.read_text())
        vals = [s.get("score", 0.0) for s in ss]
        if len(vals):
            plt.figure(figsize=(5,3))
            plt.hist(vals, bins=20)
            plt.title("Structure Score Distribution"); plt.xlabel("score"); plt.ylabel("count")
            _savefig(OUTDIR / "structure_score_hist.png")
        break


# -------------- compare before vs after --------------
def _align(before: pd.DataFrame, after: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    b = before.copy(); a = after.copy()
    b["file"] = b["file"].astype(str); a["file"] = a["file"].astype(str)
    b = b.drop_duplicates(subset=["file"], keep="last")
    a = a.drop_duplicates(subset=["file"], keep="last")
    common = sorted(set(b["file"]) & set(a["file"]))
    return b[b["file"].isin(common)].set_index("file"), a[a["file"].isin(common)].set_index("file")

def visualize_compare(before_path: Path, after_path: Path):
    before = _load_df(before_path)
    after = _load_df(after_path)
    b, a = _align(before, after)

    # Success counts
    b_succ = int((b["status"] == "success").sum()); b_tot = len(b)
    a_succ = int((a["status"] == "success").sum()); a_tot = len(a)
    plt.figure(figsize=(5, 3))
    ax = plt.gca()
    ax.bar(["Before", "After"], [b_succ, a_succ])
    _annotate_bars(ax, [b_succ, a_succ])
    plt.title("Success Count (Before vs After)")
    plt.ylabel("Count")
    _savefig(OUTDIR / "compare_success.png")

    # Percentages + delta
    rate_b = (b_succ / b_tot * 100) if b_tot else 0.0
    rate_a = (a_succ / a_tot * 100) if a_tot else 0.0
    delta = rate_a - rate_b
    _write(OUTDIR / "compare_success.txt",
           f"Before: {b_succ}/{b_tot} = {rate_b:.1f}%\n"
           f"After : {a_succ}/{a_tot} = {rate_a:.1f}%\n"
           f"Delta : {delta:+.1f} percentage points\n")

    # Error type comparison
    def err_counts(df):
        return df[df["status"] != "success"]["error"].map(_error_type).value_counts()

    e_b = err_counts(b); e_a = err_counts(a)
    top_keys = list((e_b.add(e_a, fill_value=0)).sort_values(ascending=False).head(8).index)
    if top_keys:
        eb = e_b.reindex(top_keys, fill_value=0)
        ea = e_a.reindex(top_keys, fill_value=0)
        plt.figure(figsize=(7, 3))
        width = 0.38
        xs = range(len(top_keys))
        plt.bar([x - width/2 for x in xs], eb.values, width=width, label="Before")
        plt.bar([x + width/2 for x in xs], ea.values, width=width, label="After")
        plt.xticks(list(xs), top_keys, rotation=45, ha="right")
        plt.title("Error Types (Before vs After)")
        plt.ylabel("Count")
        plt.legend()
        _savefig(OUTDIR / "compare_error_types.png")

    # Runtime boxplot on successes
    rb = b[b["status"] == "success"]["runtime"].dropna()
    ra = a[a["status"] == "success"]["runtime"].dropna()
    if not rb.empty and not ra.empty:
        plt.figure(figsize=(5, 3))
        plt.boxplot([rb.values, ra.values], labels=["Before", "After"], showfliers=True)
        plt.title("Runtime (Successes) — Before vs After")
        plt.ylabel("Seconds")
        _savefig(OUTDIR / "compare_runtime_box.png")

    # Per-file delta CSV
    cmp = pd.DataFrame({
        "status_before": b["status"],
        "status_after": a["status"],
        "runtime_before": b["runtime"],
        "runtime_after": a["runtime"],
        "error_before": b["error"],
        "error_after": a["error"],
    })
    cmp["status_delta"] = cmp.apply(
        lambda r: "improved" if (r.status_before != "success" and r.status_after == "success")
        else ("regressed" if (r.status_before == "success" and r.status_after != "success")
              else "same"),
        axis=1)
    cmp.to_csv(OUTDIR / "compare_deltas.csv")
    print(f"✅ Compare charts + CSV → {OUTDIR}")


# -------------- CLI --------------
if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Visualize AutoEval results.")
    ap.add_argument("--file", default=None,
                    help="Path to single run_results.json")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE_JSON", "AFTER_JSON"),
                    help="Compare two runs (e.g., baseline vs autorefine)")
    ap.add_argument("--tag", default=None,
                    help="Optional label for the run folder (e.g., l1_50, refine_v1)")
    args = ap.parse_args()

    # create a timestamped output directory and record it globally
    tag = args.tag or ("autorefine" if args.compare else "baseline")
    OUTDIR = make_timestamped_outdir(tag)
    globals()["OUTDIR"] = OUTDIR

    # fallback for single-run when --file isn't provided
    def _default_json() -> Path:
        candidates = [
            RESULTS_ROOT / "latest" / "run_results.json",
            RESULTS_ROOT / "run_results.json",
        ]
        for p in candidates:
            if p.exists():
                return p
        raise FileNotFoundError(
            "No run_results.json found. Pass --file or make sure "
            f"{RESULTS_ROOT/'latest'/'run_results.json'} exists."
        )

    if args.compare:
        b, a = map(Path, args.compare)
        visualize_compare(b, a)
    else:
        jf = Path(args.file) if args.file else _default_json()
        visualize_single(jf)