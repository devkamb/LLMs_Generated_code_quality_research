import os, json
from runcode import run_code

def evaluate_directory(folder, output_file="../results/run_results.json"):
    results = []
    for fname in os.listdir(folder):
        if fname.endswith(".py"):
            fpath = os.path.join(folder, fname)
            res = run_code(fpath)
            results.append(res)
            print(f"✅ {fname}: {res['status']} ({res['runtime']}s)")
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved {len(results)} results → {output_file}")

if __name__ == "__main__":
    evaluate_directory("../data/jax_outputs")