from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import Optional
import difflib, hashlib, random

router = APIRouter()

class EvalRequest(BaseModel):
    # evaluation mode
    reference: Optional[str] = None
    generated: Optional[str] = None
    # translate-preview mode
    code: Optional[str] = None
    framework: Optional[str] = None  # e.g., "PyTorch", "JAX", etc.

def pseudo_score(a: str, b: str) -> float:
    return difflib.SequenceMatcher(None, a.strip(), b.strip()).ratio()

def dummy_translate(code: str, framework: str) -> str:
    rnd = random.Random(hashlib.sha256((framework + code[:100]).encode()).hexdigest())
    # super simple “translation” mock for demo
    return code.replace("a, b", "x, y").replace("a+b", "x + y") + f"  # {framework} version"

@router.post("/evaluate-preview")
async def evaluate_preview(req: EvalRequest):
    # mode 1: evaluation (reference + generated)
    if req.reference is not None and req.generated is not None:
        em = int(req.reference.strip() == req.generated.strip())
        rm = round(pseudo_score(req.reference, req.generated) * 100, 2)
        return {"mode": "eval", "exact_match": em, "refactor_match": rm,
                "feedback": "Good match!" if rm >= 80 else "Needs improvement."}

    # mode 2: translate preview (code + framework)
    if req.code is not None and req.framework is not None:
        out = dummy_translate(req.code, req.framework)
        score = round(pseudo_score(req.code, out) * 100, 2)
        return {"mode": "translate", "translated_code": out, "quality_score": score}

    # neither matched
    raise HTTPException(
        status_code=422,
        detail="Provide either (reference & generated) or (code & framework)."
    )