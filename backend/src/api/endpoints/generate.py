from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import Optional
from openai import OpenAI
import os

from ...models import schemas
from ...models.database import get_db
from ..dependencies import get_current_user
from ... import models
from ...core.config import settings

router = APIRouter()

SYSTEM_MSG = (
    "You are an expert code translator across programming frameworks."
    "Given source code, emit ONLY the target framework code that is behaviorally equivalent."
    "Do not include explanations, comments, or markdown—output code only."
)

FRAMEWORK_CONFIG = {
    "jax": {"language": "python", "group": "ml", "model": "ft:gpt-4.1-2025-04-14:team-12-senior-design-fall-2025:jax-samples-1-10:CPgKnlGn", "temperature": 1.0},
    "tensorflow": {"language": "python", "group": "ml", "model": "gpt-4.1", "temperature": 1.0},
    "pytorch": {"language": "python", "group": "ml", "model": "gpt-4.1", "temperature": 1.0},
    "scikit-learn": {"language": "python", "group": "ml", "model": "gpt-4.1", "temperature": 1.0},
}

def get_framework_config(framework_name: str) -> dict:
    """Get framework configuration by name"""
    config = FRAMEWORK_CONFIG.get(framework_name.lower())
    if not config:
        supported = list(FRAMEWORK_CONFIG.keys())
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported framework: {framework_name}. Supported: {supported}"
        )
    return config

def generate_code_with_openai(
    framework_code: str,
    target_framework: str,
    source_framework: Optional[str]
) -> str:
    """Generate code using OpenAI API"""
    try:
        # Use settings for API key
        if not settings.openai_api_key or settings.openai_api_key == "your-openai-api-key-here":
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="OpenAI API key not configured on server"
            )
        
        # Get target framework configuration
        target_config = get_framework_config(target_framework)
        
        # Build the prompt
        src_fw = source_framework or "unknown"
        prompt = (
            f"Language: {target_config['language']}\n"
            f"Framework group: {target_config['group']}\n"
            f"Task: Translate the following {target_config['language']} code from {src_fw} to {target_framework}.\n"
            "Requirements:\n"
            "- Preserve behavior and public API surface when reasonable.\n"
            "- Do NOT include explanations, comments, or markdown—return ONLY the translated code.\n"
            "- If certain APIs do not exist in the target, provide the closest idiomatic equivalent.\n"
            "Source code is delimited by +++\n"
            f"+++{framework_code}+++"
        )
        
        # Make the OpenAI API call
        model = target_config["model"]
        temperature = target_config["temperature"]
        openai_client = OpenAI(api_key=settings.openai_api_key)
        response = openai_client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content
        
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {str(e)}"
        )

@router.post("/", response_model=schemas.GenerationResponse)
def generate_code(
    request: schemas.GenerationRequest,
    db: Session = Depends(get_db),
    current_user: models.database.User = Depends(get_current_user)
):
    """
    Generate code from one framework to another using OpenAI API
    """
    import time
    import uuid
    
    try:
        # Validate framework
        if not request.target_framework:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Target framework is required"
            )
        
        # Validate code
        if not request.code or not request.code.strip():
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Source code is required"
            )
        
        # Track timing
        start_time = time.time()
        
        # Perform generation
        generated_code = generate_code_with_openai(
            framework_code=request.code,
            target_framework=request.target_framework,
            source_framework=request.source_framework
        )
        
        # Calculate duration
        duration_ms = int((time.time() - start_time) * 1000)
        
        # Get model config
        target_config = get_framework_config(request.target_framework)
        
        # Save to database
        translation = models.database.Translation(
            user_id=current_user.id,
            source_code=request.code,
            source_lang=request.source_framework,
            target_lang=request.target_framework,
            translated_code=generated_code,
            model_used=target_config["model"],
            temperature=target_config["temperature"],
            run_id=str(uuid.uuid4()),
            duration_ms=duration_ms,
            status="completed"
        )
        db.add(translation)
        db.commit()
        db.refresh(translation)
        
        return schemas.GenerationResponse(
            generated_code=generated_code,
            target_framework=request.target_framework,
            source_framework=request.source_framework,
            model=target_config["model"],
            temperature=target_config["temperature"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {str(e)}"
        )
