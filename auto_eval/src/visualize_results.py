import json, re, argparse
from pathlib import Path
from typing import Tuple
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
RESULTS_DIR = BASE.parent / "results"
def _write(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)

def _file_size_map(jax_folder: Path) -> dict:
    sizes = {}
    if jax_folder.is_dir():
        for p in jax_folder.glob("*.py"):
            sizes[p.name] = p.stat().st_size
    return sizes

def _ecdf(vals):
    import numpy as np
    x = np.sort(vals)
    y = np.arange(1, len(x)+1) / len(x)
    return x, y
def _error_type(err: str) -> str:
    if not err: return "None"
    # try to grab the final exception token like ZeroDivisionError
    tail = err.splitlines()[-1] if "\n" in err else err
    m = re.search(r"([A-Za-z_]*Error)", tail)
    return m.group(1) if m else "Other"

def _load_df(json_path: Path) -> pd.DataFrame:
    data = json.loads(json_path.read_text())
    df = pd.DataFrame(data)
    # normalize expected columns
    for col in ["file","status","runtime","error","output"]:
        if col not in df.columns: df[col] = None
    return df

def _annotate_bars(ax, values):
    total = sum(values)
    for p, v in zip(ax.patches, values):
        ax.annotate(f"{v} ({(v/total*100 if total else 0):.0f}%)",
                    (p.get_x()+p.get_width()/2, v),
                    ha="center", va="bottom", fontsize=9)

def _savefig(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path)
    plt.close()

# ---------- Single-run (baseline) ----------
def visualize_single(json_file: Path):
    df = _load_df(json_file)

    # 1) Status counts with percentages
    counts = df["status"].value_counts().sort_index()
    plt.figure(figsize=(5,3))
    ax = counts.plot(kind="bar")
    _annotate_bars(ax, counts.values.tolist())
    plt.title("Execution Outcomes")
    plt.ylabel("Count"); plt.xlabel("Status")
    _savefig(RESULTS_DIR / "status_counts.png")

    # 2) Error types (failures only)
    errs = df[df["status"]!="success"].copy()
    if not errs.empty:
        errs["etype"] = errs["error"].map(_error_type)
        top = errs["etype"].value_counts().head(10)
        plt.figure(figsize=(6,3))
        top.plot(kind="bar")
        plt.title("Top Error Types (failures)")
        plt.ylabel("Count"); plt.xlabel("Error")
        _savefig(RESULTS_DIR / "error_types.png")

        # 3) ECDF + hist + box (successes)
    ok = df[df["status"]=="success"]["runtime"].dropna()
    if not ok.empty:
        # ECDF
        from pathlib import Path as _Path
        import matplotlib.pyplot as _plt
        x, y = _ecdf(ok.values)
        _plt.figure(figsize=(5,3))
        _plt.plot(x, y)
        _plt.title("Runtime ECDF (Successes)")
        _plt.xlabel("Seconds"); _plt.ylabel("F(x)")
        _savefig(RESULTS_DIR / "runtime_ecdf.png")

        # hist (already) and box (already)
        _plt.figure(figsize=(5,3))
        ok.plot(kind="hist", bins=12)
        _plt.title("Runtime Distribution (Successes)")
        _plt.xlabel("Seconds"); _plt.ylabel("Frequency")
        _savefig(RESULTS_DIR / "runtime_hist.png")

        _plt.figure(figsize=(4,3))
        ok.plot(kind="box")
        _plt.title("Runtime (Successes)")
        _plt.ylabel("Seconds")
        _savefig(RESULTS_DIR / "runtime_box.png")

    # 3) Runtime distribution + box (success)
    ok = df[df["status"]=="success"]["runtime"].dropna()
    if not ok.empty:
        plt.figure(figsize=(5,3))
        ok.plot(kind="hist", bins=12)
        plt.title("Runtime Distribution (Successes)")
        plt.xlabel("Seconds"); plt.ylabel("Frequency")
        _savefig(RESULTS_DIR / "runtime_hist.png")

        plt.figure(figsize=(4,3))
        ok.plot(kind="box")
        plt.title("Runtime (Successes)")
        plt.ylabel("Seconds")
        _savefig(RESULTS_DIR / "runtime_box.png")

        # 4) Success rate by filename group (prefix before first '_')
    grp = df.copy()
    grp["group"] = grp["file"].astype(str).str.split("_").str[:3].str.join("_")
    rates = grp.groupby("group")["status"].apply(lambda s: (s=="success").mean()).sort_values(ascending=False)
    if not rates.empty:
        plt.figure(figsize=(6,3))
        rates.plot(kind="bar")
        plt.title("Success Rate by Group")
        plt.ylabel("Rate"); plt.ylim(0,1)
        plt.tight_layout(); _savefig(RESULTS_DIR / "success_by_group.png")

    # 5) Runtime vs file size (JAX outputs)
    jax_folder = (BASE.parent / "data" / "jax_outputs")
    sizes = _file_size_map(jax_folder)
    if sizes:
        dd = df[df["status"]=="success"].copy()
        dd["size"] = dd["file"].map(sizes)
        dd = dd.dropna(subset=["size","runtime"])
        if not dd.empty:
            plt.figure(figsize=(5,3))
            plt.scatter(dd["size"], dd["runtime"], s=12)
            plt.title("Runtime vs. JAX File Size (Successes)")
            plt.xlabel("Bytes"); plt.ylabel("Seconds")
            _savefig(RESULTS_DIR / "runtime_vs_size.png")

        # 6) summary.txt
    total = len(df); succ = int((df["status"]=="success").sum())
    rate = (succ/total*100) if total else 0
    msg = [f"Total: {total}",
           f"Success: {succ} ({rate:.1f}%)"]
    if not ok.empty:
        msg += [f"Runtime (s) — mean: {ok.mean():.3f}, median: {ok.median():.3f}, min: {ok.min():.3f}, max: {ok.max():.3f}"]
    _write(RESULTS_DIR / "summary.txt", "\n".join(msg))
    print(f"✅ Single-run charts + summary saved to {RESULTS_DIR}")


# ---------- Compare before vs after ----------
def _align(before: pd.DataFrame, after: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    # key by file name
    b = before.copy(); a = after.copy()
    b["file"] = b["file"].astype(str); a["file"] = a["file"].astype(str)
    # drop duplicates keeping last
    b = b.drop_duplicates(subset=["file"], keep="last")
    a = a.drop_duplicates(subset=["file"], keep="last")
    # inner join list of common files for fair comparison
    common = sorted(set(b["file"]) & set(a["file"]))
    return b[b["file"].isin(common)].set_index("file"), a[a["file"].isin(common)].set_index("file")

def visualize_compare(before_path: Path, after_path: Path):
    before = _load_df(before_path)
    after  = _load_df(after_path)
    b, a = _align(before, after)

    # 0) success rate comparison
    b_succ = int((b["status"]=="success").sum()); b_tot = len(b)
    a_succ = int((a["status"]=="success").sum()); a_tot = len(a)
    plt.figure(figsize=(5,3))
    ax = plt.gca()
    bars = ax.bar(["Before","After"], [b_succ, a_succ])
    _annotate_bars(ax, [b_succ, a_succ])
    plt.title("Success Count (Before vs After)")
    plt.ylabel("Count")
    _savefig(RESULTS_DIR / "compare_success.png")

    # 1) success rate as percentage + delta text
    rate_b = (b_succ/b_tot*100) if b_tot else 0.0
    rate_a = (a_succ/a_tot*100) if a_tot else 0.0
    delta  = rate_a - rate_b
    with open(RESULTS_DIR / "compare_success.txt","w") as f:
        f.write(f"Before: {b_succ}/{b_tot} = {rate_b:.1f}%\n")
        f.write(f"After : {a_succ}/{a_tot} = {rate_a:.1f}%\n")
        f.write(f"Delta : {delta:+.1f} percentage points\n")

    # 2) error type comparison (top 8 aggregated)
    def err_counts(df):
        x = df[df["status"]!="success"]["error"].map(_error_type).value_counts()
        return x

    e_b = err_counts(b); e_a = err_counts(a)
    top_keys = list((e_b.add(e_a, fill_value=0)).sort_values(ascending=False).head(8).index)
    eb = e_b.reindex(top_keys, fill_value=0)
    ea = e_a.reindex(top_keys, fill_value=0)

    if top_keys:
        plt.figure(figsize=(7,3))
        width = 0.38
        xs = range(len(top_keys))
        plt.bar([x - width/2 for x in xs], eb.values, width=width, label="Before")
        plt.bar([x + width/2 for x in xs], ea.values, width=width, label="After")
        plt.xticks(list(xs), top_keys, rotation=45, ha="right")
        plt.title("Error Types (Before vs After)")
        plt.ylabel("Count"); plt.legend()
        _savefig(RESULTS_DIR / "compare_error_types.png")

    # 3) runtime boxplot comparison on successes
    rb = b[b["status"]=="success"]["runtime"].dropna()
    ra = a[a["status"]=="success"]["runtime"].dropna()
    if not rb.empty and not ra.empty:
        plt.figure(figsize=(5,3))
        plt.boxplot([rb.values, ra.values], labels=["Before","After"], showfliers=True)
        plt.title("Runtime (Successes) — Before vs After")
        plt.ylabel("Seconds")
        _savefig(RESULTS_DIR / "compare_runtime_box.png")

    # 4) per-file delta table (CSV)
    cmp = pd.DataFrame({
        "status_before": b["status"],
        "status_after":  a["status"],
        "runtime_before": b["runtime"],
        "runtime_after":  a["runtime"],
        "error_before":   b["error"],
        "error_after":    a["error"],
    })
    cmp["status_delta"] = cmp.apply(lambda r:
        "improved" if (r.status_before!="success" and r.status_after=="success")
        else ("regressed" if (r.status_before=="success" and r.status_after!="success")
        else "same"), axis=1)
    cmp.to_csv(RESULTS_DIR / "compare_deltas.csv")
    print(f"✅ Compare charts + CSV saved to {RESULTS_DIR}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Visualize AutoEval results.")
    ap.add_argument("--file", default=None, help="Path to single run_results.json")
    ap.add_argument("--compare", nargs=2, metavar=("BEFORE_JSON","AFTER_JSON"),
                    help="Compare two runs (e.g., baseline vs autorefine)")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.compare:
        b, a = map(Path, args.compare)
        visualize_compare(b, a)
    else:
        jf = Path(args.file) if args.file else (RESULTS_DIR / "run_results.json")
        visualize_single(jf)