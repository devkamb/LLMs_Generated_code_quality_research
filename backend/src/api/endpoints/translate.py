from fastapi import APIRouter, HTTPException, Depends
from sqlalchemy.orm import Session
import httpx
import json
import time
import uuid
from pathlib import Path

from ...models.schemas import TranslateRequest, TranslateResponse
from ...api.dependencies import get_db, get_current_user
from ...models.database import User, Translation
from ...core.config import settings

router = APIRouter()

def get_llm_config():
    """Get LLM configuration based on provider"""
    if settings.llm_provider == "groq":
        return {
            "provider": "groq",
            "api_key": settings.groq_api_key,
            "base_url": "https://api.groq.com/openai/v1",
            "model": settings.groq_model_name,
            "timeout": 60,
            "temperature": 0,
            "max_tokens": 1200
        }
    elif settings.llm_provider == "openai":
        return {
            "provider": "openai",
            "api_key": settings.openai_api_key,
            "base_url": "https://api.openai.com/v1",
            "model": settings.openai_model_name,
            "timeout": 60,
            "temperature": 0,
            "max_tokens": 2000
        }
    else:  # openrouter
        config_path = Path(__file__).parent.parent.parent.parent.parent / "secrets" / "openrouter.json"
        if not config_path.exists():
            raise FileNotFoundError(f"OpenRouter config not found at {config_path}")
        with open(config_path, 'r') as f:
            config = json.load(f)
            config["provider"] = "openrouter"
            config["model"] = "meta-llama/llama-3.2-3b-instruct:free"
            return config

@router.post("/", response_model=TranslateResponse)
async def translate_code(
    request: TranslateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Translate code from one framework to another using LLM.
    Currently uses OpenRouter with Llama 3.2 3B (free model).
    """
    start_time = time.time()
    run_id = str(uuid.uuid4())
    
    try:
        # Load LLM config
        config = get_llm_config()
        
        print(f"Using LLM provider: {config.get('provider')}")
        print(f"Model: {config.get('model')}")
        print(f"API Key present: {bool(config.get('api_key'))}")
        
        model = config["model"]
        provider = config["provider"]
        
        # Detect source language if not provided
        detected_lang = request.source_lang or "Python"
        
        # Create translation prompt
        prompt = f"""You are a code translation expert. Translate the following {detected_lang} code to {request.target_lang}.

Provide ONLY the translated code without explanations or markdown formatting.

Source code:
{request.source}

Translate to {request.target_lang}:"""

        # Call LLM API
        headers = {
            "Authorization": f"Bearer {config['api_key']}",
            "Content-Type": "application/json"
        }
        
        # Add provider-specific headers
        if provider == "openrouter":
            headers["HTTP-Referer"] = config.get("http_referer", "")
            headers["X-Title"] = config.get("x_title", "Code Translator")
        
        print(f"Making request to: {config['base_url']}/chat/completions")
        
        async with httpx.AsyncClient(timeout=config.get("timeout", 60)) as client:
            response = await client.post(
                f"{config['base_url']}/chat/completions",
                headers=headers,
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "temperature": config.get("temperature", 0),
                    "max_tokens": config.get("max_tokens", 1200)
                }
            )
        
        if response.status_code != 200:
            error_text = response.text
            print(f"{provider.upper()} API error: {response.status_code} - {error_text}")
            raise HTTPException(
                status_code=response.status_code,
                detail=f"{provider.upper()} API error: {error_text}"
            )
        
        result = response.json()
        translated_code = result["choices"][0]["message"]["content"].strip()
        
        # Calculate duration
        duration_ms = int((time.time() - start_time) * 1000)
        
        # Save translation to database
        translation = Translation(
            user_id=current_user.id,
            source_code=request.source,
            source_lang=detected_lang,
            target_lang=request.target_lang,
            translated_code=translated_code,
            model_used=model,
            run_id=run_id,
            duration_ms=str(duration_ms),
            status="completed"
        )
        db.add(translation)
        db.commit()
        db.refresh(translation)
        
        # Return response
        return TranslateResponse(
            translated=translated_code,
            detected_lang=detected_lang,
            target_lang=request.target_lang,
            model=model,
            prompt="base",
            params={
                "temperature": config.get("temperature", 0),
                "max_tokens": config.get("max_tokens", 1200)
            },
            run_id=run_id,
            duration_ms=duration_ms
        )
        
    except HTTPException:
        # Re-raise HTTP exceptions as-is
        raise
    except FileNotFoundError as e:
        print(f"Config file error: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail=f"Configuration error: {str(e)}"
        )
    except httpx.TimeoutException:
        raise HTTPException(
            status_code=504,
            detail="Translation request timed out. Please try again."
        )
    except httpx.RequestError as e:
        raise HTTPException(
            status_code=503,
            detail=f"Failed to connect to translation service: {str(e)}"
        )
    except KeyError as e:
        raise HTTPException(
            status_code=500,
            detail=f"Invalid API response format: missing {str(e)}"
        )
    except Exception as e:
        # Log error and return generic message
        import traceback
        error_detail = traceback.format_exc()
        print(f"Translation error: {str(e)}")
        print(f"Full traceback:\n{error_detail}")
        raise HTTPException(
            status_code=500,
            detail=f"Translation failed: {str(e)}"
        )
