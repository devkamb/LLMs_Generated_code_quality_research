from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import Optional
from openai import OpenAI
import os
import uuid
from datetime import datetime
import time

from ...models import schemas
from ...models.database import get_db, Translation
from ..dependencies import get_current_user
from ... import models
from ...core.rate_limit import check_and_update_rate_limit

router = APIRouter()

SYSTEM_MSG = (
    "You are an expert code translator across programming frameworks and languages."
    "Given source code, emit ONLY the target framework or language code that is behaviorally equivalent."
    "Do not include explanations, comments, or markdown—output code only."
)

TARGET_LANG_CONFIG = {
    "jax": {"language": "python", "model": "ft:gpt-4.1-2025-04-14:team-12-senior-design-fall-2025:jax-samples-1-10:CPgKnlGn", "temperature": 1.0},
    "python3": {"language": "python", "model": "gpt-4.1", "temperature": 1.0},
    "react": {"language": "javascript", "model": "gpt-4.1", "temperature": 1.0},
    "java17": {"language": "java", "model": "gpt-4.1", "temperature": 1.0},
    "dotnet6": {"language": "csharp", "model": "gpt-4.1", "temperature": 1.0},
    "typescript": {"language": "javascript", "model": "gpt-4.1", "temperature": 1.0},
}

def get_framework_config(framework_name: str) -> dict:
    """Get framework configuration by name"""
    config = TARGET_LANG_CONFIG.get(framework_name.lower())
    if not config:
        supported = list(TARGET_LANG_CONFIG.keys())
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
        # Use environment variable for API key
        if not os.environ.get("OPENAI_API_KEY"):
            raise Exception("OpenAI API key not configured on server")
        
        # Get target framework configuration
        target_config = get_framework_config(target_framework)
        
        # Build the prompt
        src_fw = source_framework or "unknown"
        prompt = (
            f"Language: {target_config['language']}\n"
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
        openai_client = OpenAI()
        response = openai_client.responses.create(
            model=model,
            temperature=temperature,
            input=prompt,
            instructions=SYSTEM_MSG,
        )
        return response.output_text
        
    except Exception as e:
        import traceback
        print("ERROR in generate_code_with_openai:")
        print(traceback.format_exc())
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
        # Check rate limit before processing (single file translation)
        check_and_update_rate_limit(current_user, db, resource_type="file")
        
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
            source_framework=request.source_framework
        )
        
        return schemas.GenerationResponse(
            generated_code=generated_code,
            target_framework=request.target_framework,
            source_framework=request.source_framework,
            model=get_framework_config(request.target_framework)["model"],
            temperature=get_framework_config(request.target_framework)["temperature"]
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Generation failed: {str(e)}"
        )

@router.post("/batch", response_model=schemas.BatchTranslationResponse)
def generate_batch(
    request: schemas.BatchTranslationRequest,
    db: Session = Depends(get_db),
    current_user: models.database.User = Depends(get_current_user)
):
    """
    Translate multiple files in batch using OpenAI API
    """
    try:
        # Check rate limit for batch/folder upload
        # This counts as 1 folder translation, not per file
        check_and_update_rate_limit(current_user, db, resource_type="folder")
        
        # Validate framework
        if not request.target_framework:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Target framework is required"
            )
        
        # Validate files
        if not request.files or len(request.files) == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one file is required"
            )
        
        results = []
        successful = 0
        failed = 0
        
        # Generate a single batch_id for all files in this batch
        batch_id = str(uuid.uuid4())
        
        # Process each file
        for file_item in request.files:
            start_time = time.time()
            try:
                # Validate file content
                if not file_item.content or not file_item.content.strip():
                    duration_ms = int((time.time() - start_time) * 1000)
                    
                    # Save failed translation to history
                    translation = Translation(
                        id=str(uuid.uuid4()),
                        user_id=current_user.id,
                        batch_id=batch_id,
                        source_code=file_item.content or "",
                        source_lang=request.source_framework,
                        target_lang=request.target_framework,
                        translated_code="",
                        model_used="",
                        temperature=0.0,
                        duration_ms=duration_ms,
                        status="error",
                        error_message="File content is empty",
                        params={"filename": file_item.filename, "path": file_item.path, "batch": True},
                        created_at=datetime.utcnow()
                    )
                    db.add(translation)
                    
                    results.append(schemas.FileTranslationResult(
                        filename=file_item.filename,
                        path=file_item.path,
                        original_content=file_item.content,
                        translated_content="",
                        success=False,
                        error_message="File content is empty",
                        model="",
                        temperature=0.0
                    ))
                    failed += 1
                    continue
                
                # Translate the file
                translated_code = generate_code_with_openai(
                    framework_code=file_item.content,
                    target_framework=request.target_framework,
                    source_framework=request.source_framework
                )
                
                target_config = get_framework_config(request.target_framework)
                duration_ms = int((time.time() - start_time) * 1000)
                # Save successful translation to history
                translation = Translation(
                    id=str(uuid.uuid4()),
                    user_id=current_user.id,
                    batch_id=batch_id,
                    source_code=file_item.content,
                    source_lang=request.source_framework,
                    target_lang=request.target_framework,
                    translated_code=translated_code,
                    model_used=target_config["model"],
                    temperature=target_config["temperature"],
                    duration_ms=duration_ms,
                    status="completed",
                    error_message=None,
                    params={"filename": file_item.filename, "path": file_item.path, "batch": True},
                    created_at=datetime.utcnow()
                )
                db.add(translation)
                
                results.append(schemas.FileTranslationResult(
                    filename=file_item.filename,
                    path=file_item.path,
                    original_content=file_item.content,
                    translated_content=translated_code,
                    success=True,
                    error_message=None,
                    model=target_config["model"],
                    temperature=target_config["temperature"]
                ))
                successful += 1
                
            except Exception as e:
                target_config = get_framework_config(request.target_framework)
                duration_ms = int((time.time() - start_time) * 1000)
                # Save failed translation to history
                translation = Translation(
                    id=str(uuid.uuid4()),
                    user_id=current_user.id,
                    batch_id=batch_id,
                    source_code=file_item.content,
                    source_lang=request.source_framework,
                    target_lang=request.target_framework,
                    translated_code="",
                    model_used=target_config["model"],
                    temperature=target_config["temperature"],
                    duration_ms=duration_ms,
                    status="error",
                    error_message=str(e),
                    params={"filename": file_item.filename, "path": file_item.path, "batch": True},
                    created_at=datetime.utcnow()
                )
                db.add(translation)
                
                results.append(schemas.FileTranslationResult(
                    filename=file_item.filename,
                    path=file_item.path,
                    original_content=file_item.content,
                    translated_content="",
                    success=False,
                    error_message=str(e),
                    model=target_config["model"],
                    temperature=target_config["temperature"]
                ))
                failed += 1
        
        # Commit all translations to database
        try:
            db.commit()
        except Exception as e:
            db.rollback()
            print(f"Error saving batch translations to database: {e}")
        
        return schemas.BatchTranslationResponse(
            results=results,
            total_files=len(request.files),
            successful=successful,
            failed=failed,
            target_framework=request.target_framework,
            source_framework=request.source_framework
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Batch generation failed: {str(e)}"
        )
