import csv
import json

# === CONFIGURATION ===
input_csv = "fine-tuning/data/jax_samples_1-10.csv"     # your source CSV file
output_jsonl = "training_data_jax_first_10_samples.jsonl"  # output JSONL file

# === CONVERSION ===
with open(input_csv, newline='', encoding='utf-8') as csvfile, \
     open(output_jsonl, 'w', encoding='utf-8') as jsonlfile:
    
    reader = csv.DictReader(csvfile)
    for row in reader:
        # Ensure both fields exist
        if 'prompt' not in row or 'generated_code' not in row:
            print("⚠️ Missing required columns 'prompt' or 'generated_code'. Skipping row.")
            continue
        
        record = {
            "messages": [
                {"role": "user", "content": row['prompt'].strip()},
                {"role": "assistant", "content": row['generated_code'].strip()}
            ]
        }
        jsonlfile.write(json.dumps(record, ensure_ascii=False) + "\n")

print(f"✅ JSONL file successfully created: {output_jsonl}")
