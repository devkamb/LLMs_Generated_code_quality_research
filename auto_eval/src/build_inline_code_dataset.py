import json
from pathlib import Path

IN_PATH = Path("data/kernelbench_pytorch_jax_pairs.jsonl")
OUT_PATH = Path("data/kernelbench_pytorch_jax_pairs_inline.jsonl")

def main():
    assert IN_PATH.exists(), f"Input file not found: {IN_PATH}"

    out_f = OUT_PATH.open("w", encoding="utf-8")

    with IN_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)

            pytorch_path = Path(row["pytorch_path"])
            jax_path = Path(row["jax_path"])

            # Read code from disk
            pytorch_code = pytorch_path.read_text(encoding="utf-8")
            jax_code = jax_path.read_text(encoding="utf-8")

            # Build new record for training
            new_row = {
                "kb_id": row.get("kb_id"),
                "level": row.get("level"),
                "prompt_tag": row.get("prompt_tag"),
                "aqs": row.get("aqs"),
                "success": row.get("success"),
                # keep paths just in case
                "pytorch_path": row.get("pytorch_path"),
                "jax_path": row.get("jax_path"),

                # actual code payloads
                "pytorch_code": pytorch_code,
                "jax_code": jax_code,
            }

            out_f.write(json.dumps(new_row))
            out_f.write("\n")

    out_f.close()
    print(f"Wrote inline-code dataset → {OUT_PATH}")

if __name__ == "__main__":
    main()