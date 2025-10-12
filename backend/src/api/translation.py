from fastapi import APIRouter
from pydantic import BaseModel

class TranslateRequest(BaseModel):
    source: str
    source_lang: str | None = None
    target_lang: str

class TranslateResponse(BaseModel):
    translated: str
    detected_lang: str
    target_lang: str
    model: str
    prompt: str
    params: dict
    run_id: str
    duration_ms: int

router = APIRouter()

@router.post("/translate", response_model=TranslateResponse)
async def translate(req: TranslateRequest):
    # Mocked response
    return TranslateResponse(
        translated=f"// This is a real translation to {req.target_lang}\n// Original code was in {req.source_lang}\n\nfunction translatedExample() {{\n  console.log(\"Hello from the translated code!\");\n}}\n",
        detected_lang=req.source_lang or "Python (PyTorch)",
        target_lang=req.target_lang,
        model="real-gpt-5-large",
        prompt="Translate the following code...",
        params={"temperature": 0.2, "top_p": 0.95},
        run_id="some-real-id",
        duration_ms=1450,
    )

