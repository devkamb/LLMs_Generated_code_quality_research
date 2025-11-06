import json, pandas as pd
import matplotlib.pyplot as plt

def visualize_results(json_file="../results/run_results.json"):
    with open(json_file) as f:
        data = json.load(f)
    df = pd.DataFrame(data)

    # 1️⃣ Status counts
    plt.figure(figsize=(5,3))
    df["status"].value_counts().plot(kind="bar", color=["green","red","orange","gray"])
    plt.title("Execution Outcomes")
    plt.ylabel("Count")
    plt.xlabel("Status")
    plt.tight_layout()
    plt.savefig("../results/status_counts.png")
    plt.close()

    # 2️⃣ Runtime distribution
    plt.figure(figsize=(5,3))
    df[df["status"]=="success"]["runtime"].plot(kind="hist", bins=10, color="skyblue")
    plt.title("Runtime Distribution (Successes)")
    plt.xlabel("Seconds")
    plt.tight_layout()
    plt.savefig("../results/runtime_hist.png")
    plt.close()

    print("✅ Charts saved in /results/")

if __name__ == "__main__":
    visualize_results()