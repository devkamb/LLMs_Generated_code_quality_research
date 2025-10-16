# ft_upgrade/sft/sample_infer.py
import os
FT_DRY = os.getenv("FT_DRY_RUN") == "1"
MODEL = os.getenv("FT_MODEL_ID","ft:PUT-YOUR-MODEL-ID-HERE")

def ask(prompt:str):
    if FT_DRY:
        print("[DRY-RUN] Would call model:", MODEL)
        return f"[DRY-RUN OUTPUT] Refactored/translated version of: {prompt[:60]}..."
    else:
        from openai import OpenAI
        from dotenv import load_dotenv
        load_dotenv()
        client = OpenAI()
        r = client.responses.create(
            model=MODEL,
            input=[{"role":"user","content":prompt}],
            instructions="You are a careful code translation assistant. Prefer JAX idioms."
        )
        return r.output_text

if __name__=="__main__":
    print(ask("Convert this small PyTorch snippet to JAX: torch.nn.Linear(128,64)"))