from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import Optional
from openai import OpenAI
import os
from cryptography.fernet import Fernet

from ...models import schemas
from ...models.database import get_db
from ..dependencies import get_current_user
from ... import models

router = APIRouter()

SYSTEM_MSG = (
    "You are an expert code translator across programming frameworks."
    "Given source code, emit ONLY the target framework code that is behaviorally equivalent."
    "Do not include explanations, comments, or markdown—output code only."
)

# Framework configuration - this could be moved to a separate file later
FRAMEWORK_CONFIG = {
    "jax": {"language": "python", "group": "ml", "model": "o1", "reasoning_level": "high"},
    "tensorflow": {"language": "python", "group": "ml", "model": "o1", "reasoning_level": "high"},
    "pytorch": {"language": "python", "group": "ml", "model": "gpt-4", "reasoning_level": "low"},
    "scikit-learn": {"language": "python", "group": "ml", "model": "o1", "reasoning_level": "low"},
}

def decrypt_api_key(encrypted_key: str, encryption_key: str) -> str:
    """Decrypt the API key sent from the frontend"""
    try:
        key_bytes = encryption_key.encode()
        fernet = Fernet(key_bytes)
        decrypted = fernet.decrypt(encrypted_key.encode())
        return decrypted.decode()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to decrypt API key: {str(e)}"
        )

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
    source_framework: Optional[str],
    api_key: str
) -> str:
    """Generate code using OpenAI API"""
    try:
        # Set up OpenAI client with provided API key
        os.environ["OPENAI_API_KEY"] = api_key
        openai_client = OpenAI(api_key=api_key)
        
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
        
        response = openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_MSG},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,
            max_tokens=4000
        )
        
        return response.choices[0].message.content.strip()
        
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
    try:
        # Decrypt the API key
        decrypted_key = decrypt_api_key(request.encrypted_api_key, request.encryption_key)
        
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
        
        # Perform generation
        generated_code = generate_code_with_openai(
            framework_code=request.code,
            target_framework=request.target_framework,
            source_framework=request.source_framework,
            api_key=decrypted_key
        )
        
        return schemas.GenerationResponse(
            generated_code=generated_code,
            target_framework=request.target_framework,
            source_framework=request.source_framework
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {str(e)}"
        )
