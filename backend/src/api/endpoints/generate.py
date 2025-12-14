from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from typing import Optional
from openai import OpenAI
import os
import uuid
from datetime import datetime
import time
import tempfile
import shutil
import subprocess
from pathlib import Path
from urllib.parse import urlparse

from ...models import schemas
from ...models.database import get_db, Translation
from ..dependencies import get_current_user
from ... import models
from ...core.rate_limit import check_and_update_rate_limit, check_and_update_rate_limit_for_project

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
        project_id = request.project_id
        
        if project_id:
            check_and_update_rate_limit_for_project(current_user, project_id, db, "file")
        else:
            check_and_update_rate_limit(current_user, db, "file")
        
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
        start_time = time.time()
        generated_code = generate_code_with_openai(
            framework_code=request.code,
            target_framework=request.target_framework,
            source_framework=request.source_framework
        )
        duration_ms = int((time.time() - start_time) * 1000)
        
        # Get target config for model info
        target_config = get_framework_config(request.target_framework)
        
        translation = Translation(
            id=str(uuid.uuid4()),
            user_id=current_user.id,
            project_id=request.project_id,  
            batch_id=None,
            source_code=request.code,
            source_lang=request.source_framework,
            target_lang=request.target_framework,
            translated_code=generated_code,
            model_used=target_config["model"],
            temperature=target_config["temperature"],
            duration_ms=duration_ms,
            status="completed",
            params={"single": True, "project_id": project_id} if project_id else {"single": True},
            created_at=datetime.utcnow()
        )
        db.add(translation)
        
        try:
            db.commit()
        except Exception as e:
            db.rollback()
            print(f"Error saving translation to database: {e}")
            # Continue anyway, don't fail the request
        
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
                        project_id=request.project_id,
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
                    project_id=request.project_id,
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
                    project_id=request.project_id,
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


# Map framework to file extensions
FRAMEWORK_EXTENSIONS = {
    "jax": [".py"],
    "pytorch": [".py"],
    "tensorflow": [".py"],
    "keras": [".py"],
    "scikit-learn": [".py"],
    "react": [".js", ".jsx", ".ts", ".tsx"],
    "vue": [".js", ".vue", ".ts"],
    "angular": [".js", ".ts"],
    "django": [".py"],
    "flask": [".py"],
    "fastapi": [".py"],
    "express": [".js", ".ts"],
    "spring": [".java"],
    "dotnet": [".cs"],
    "ruby": [".rb"],
    "go": [".go"],
    "rust": [".rs"],
}


def validate_repo_url(url: str) -> bool:
    """Validate that URL is a GitHub or GitLab repository"""
    try:
        parsed = urlparse(url)
        return parsed.netloc in ["github.com", "gitlab.com"] and len(parsed.path.split("/")) >= 3
    except:
        return False


def clone_repository(repo_url: str, target_dir: str) -> None:
    """Clone a git repository using subprocess"""
    try:
        result = subprocess.run(
            ["git", "clone", "--depth", "1", repo_url, target_dir],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode != 0:
            raise Exception(f"Git clone failed: {result.stderr}")
    except subprocess.TimeoutExpired:
        raise Exception("Repository clone timed out (60s limit)")
    except FileNotFoundError:
        raise Exception("Git command not found - ensure git is installed")


def find_code_files(directory: str, extensions: list) -> list:
    """Recursively find all code files matching extensions"""
    code_files = []
    path = Path(directory)
    
    # Skip common directories
    skip_dirs = {".git", "node_modules", "__pycache__", "venv", ".venv", "env", "dist", "build", ".next", "target"}
    
    for file_path in path.rglob("*"):
        if file_path.is_file() and file_path.suffix in extensions:
            # Check if any parent directory should be skipped
            if not any(skip_dir in file_path.parts for skip_dir in skip_dirs):
                try:
                    relative_path = file_path.relative_to(path)
                    code_files.append({
                        "filename": file_path.name,
                        "path": str(relative_path),
                        "absolute_path": str(file_path)
                    })
                except:
                    pass
    
    return code_files


@router.post("/repo", response_model=schemas.RepoTranslationResponse)
async def translate_repository(
    request: schemas.RepoUploadRequest,
    current_user: models.database.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Translate entire repository (Pro tier only - 3 repos/day)
    """
    project_id = request.project_id
    temp_dir = None
    
    try:
        # CHECK RATE LIMIT FIRST - before any expensive operations
        if project_id:
            check_and_update_rate_limit_for_project(current_user, project_id, db, "repo")
        else:
            check_and_update_rate_limit(current_user, db, "repo")
        
        # Validate repository URL
        if not validate_repo_url(request.repo_url):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid repository URL. Only GitHub and GitLab are supported."
            )
        
        # Get target framework config
        target_config = get_framework_config(request.target_framework)
        
        # Determine file extensions to look for
        extensions = FRAMEWORK_EXTENSIONS.get(
            request.source_framework.lower() if request.source_framework else request.target_framework.lower(),
            [".py", ".js", ".ts", ".java", ".go"]
        )
        
        # Create temporary directory for cloning
        temp_dir = tempfile.mkdtemp(prefix="repo_translation_")
        
        try:
            # Clone repository
            clone_repository(request.repo_url, temp_dir)
            
            # Find all code files
            code_files = find_code_files(temp_dir, extensions)
            
            if not code_files:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"No code files found with extensions {extensions}"
                )
            
            # Limit to reasonable number of files
            if len(code_files) > 100:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Repository has {len(code_files)} files - maximum is 100 per upload"
                )
            
            # Generate batch ID for grouping
            batch_id = str(uuid.uuid4())
            
            results = []
            successful = 0
            failed = 0
            
            # Translate each file
            for file_info in code_files:
                try:
                    # Read file content
                    with open(file_info["absolute_path"], "r", encoding="utf-8") as f:
                        content = f.read()
                    
                    # Skip empty files
                    if not content.strip():
                        continue
                    
                    # Translate code
                    start_time = time.time()
                    translated = generate_code_with_openai(
                        framework_code=content,
                        target_framework=request.target_framework,
                        source_framework=request.source_framework
                    )
                    duration_ms = int((time.time() - start_time) * 1000)
                    
                    # Save successful translation
                    translation = Translation(
                        id=str(uuid.uuid4()),
                        user_id=current_user.id,
                        batch_id=batch_id,
                        project_id=request.project_id,
                        source_code=content,
                        source_lang=request.source_framework,
                        target_lang=request.target_framework,
                        translated_code=translated,
                        model_used=target_config["model"],
                        temperature=target_config["temperature"],
                        duration_ms=duration_ms,
                        status="completed",
                        params={
                            "filename": file_info["filename"],
                            "path": file_info["path"],
                            "repo_url": request.repo_url,
                            "batch": True
                        },
                        created_at=datetime.utcnow()
                    )
                    db.add(translation)
                    
                    results.append(schemas.FileTranslationResult(
                        filename=file_info["filename"],
                        path=file_info["path"],
                        original_content=content,
                        translated_content=translated,
                        success=True,
                        model=target_config["model"],
                        temperature=target_config["temperature"]
                    ))
                    successful += 1
                    
                except Exception as e:
                    # Save failed translation
                    try:
                        with open(file_info["absolute_path"], "r", encoding="utf-8") as f:
                            content = f.read()
                    except:
                        content = ""
                    
                    translation = Translation(
                        id=str(uuid.uuid4()),
                        user_id=current_user.id,
                        batch_id=batch_id,
                        project_id=request.project_id,
                        source_code=content,
                        source_lang=request.source_framework,
                        target_lang=request.target_framework,
                        translated_code="",
                        model_used=target_config["model"],
                        temperature=target_config["temperature"],
                        duration_ms=0,
                        status="error",
                        error_message=str(e),
                        params={
                            "filename": file_info["filename"],
                            "path": file_info["path"],
                            "repo_url": request.repo_url,
                            "batch": True
                        },
                        created_at=datetime.utcnow()
                    )
                    db.add(translation)
                    
                    results.append(schemas.FileTranslationResult(
                        filename=file_info["filename"],
                        path=file_info["path"],
                        original_content=content,
                        translated_content="",
                        success=False,
                        error_message=str(e),
                        model=target_config["model"],
                        temperature=target_config["temperature"]
                    ))
                    failed += 1
            
            # Commit all translations
            try:
                db.commit()
            except Exception as e:
                db.rollback()
                print(f"Error saving repo translations to database: {e}")
            
            return schemas.RepoTranslationResponse(
                results=results,
                total_files=len(results),
                successful=successful,
                failed=failed,
                target_framework=request.target_framework,
                source_framework=request.source_framework,
                repo_url=request.repo_url
            )
            
        finally:
            # Clean up temporary directory - ALWAYS happens
            if temp_dir:
                try:
                    shutil.rmtree(temp_dir)
                except Exception as e:
                    print(f"Failed to cleanup temp directory: {e}")
    
    except HTTPException:
        # Clean up temp dir on HTTP exceptions too
        if temp_dir:
            try:
                shutil.rmtree(temp_dir)
            except:
                pass
        raise
    except Exception as e:
        # Clean up temp dir on any exception
        if temp_dir:
            try:
                shutil.rmtree(temp_dir)
            except:
                pass
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Repository translation failed: {str(e)}"
        )
