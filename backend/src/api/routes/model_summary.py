from fastapi import APIRouter
from datetime import datetime
import random

router = APIRouter()

@router.get("/model-summary")
def model_summary():
    # Mock data
    return {
        "model_id": "ft-dummy-model-id",
        "base_model": "gpt-4.1-mini",
        "epochs": 3,
        "train_accuracy": round(random.uniform(0.88, 0.94), 2),
        "val_accuracy": round(random.uniform(0.84, 0.90), 2),
        "bleu_score": round(random.uniform(0.75, 0.85), 2),
        "last_updated": datetime.utcnow().isoformat() + "Z"
    }