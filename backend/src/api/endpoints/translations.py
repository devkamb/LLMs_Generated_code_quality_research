from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func
from typing import List
import uuid
from datetime import datetime

from ...models.schemas import TranslationResponse, TranslationListResponse, TranslationCreate
from ..dependencies import get_db, get_current_user
from ...models.database import User, Translation

router = APIRouter()

@router.get("/", response_model=TranslationListResponse)
async def get_user_translations(
    page: int = 1,
    per_page: int = 10,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get translation history for the current user with pagination.
    Groups batch translations together as a single entry.
    """
    # Calculate offset
    skip = (page - 1) * per_page
    
    # Get all translations for current user ordered by most recent
    all_translations = db.query(Translation).filter(
        Translation.user_id == current_user.id
    ).order_by(Translation.created_at.desc()).all()
    
    # Group translations: separate batches from single translations
    seen_batch_ids = set()
    grouped_translations = []
    
    for translation in all_translations:
        if translation.batch_id:
            # If this batch_id hasn't been seen yet, add a representative entry
            if translation.batch_id not in seen_batch_ids:
                seen_batch_ids.add(translation.batch_id)
                grouped_translations.append(translation)
        else:
            # Single translation, add as-is
            grouped_translations.append(translation)
    
    # Calculate total after grouping
    total = len(grouped_translations)
    
    # Apply pagination to grouped results
    paginated_translations = grouped_translations[skip:skip + per_page]
    
    return TranslationListResponse(
        translations=paginated_translations,
        total=total,
        page=page,
        per_page=per_page
    )


@router.get("/batch/{batch_id}")
async def get_batch_translations(
    batch_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get all translations in a specific batch.
    """
    translations = db.query(Translation).filter(
        Translation.batch_id == batch_id,
        Translation.user_id == current_user.id
    ).order_by(Translation.created_at.asc()).all()
    
    if not translations:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Batch not found"
        )
    
    return {
        "batch_id": batch_id,
        "total_files": len(translations),
        "successful": sum(1 for t in translations if t.status == "completed"),
        "failed": sum(1 for t in translations if t.status == "error"),
        "translations": translations
    }


@router.delete("/{translation_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_translation(
    translation_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete a specific translation by ID. If it's part of a batch, deletes the entire batch.
    Only the owner can delete their translation.
    """
    # Find the translation
    translation = db.query(Translation).filter(
        Translation.id == translation_id,
        Translation.user_id == current_user.id
    ).first()
    
    if not translation:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Translation not found"
        )
    
    # If it's part of a batch, delete all translations in that batch
    if translation.batch_id:
        db.query(Translation).filter(
            Translation.batch_id == translation.batch_id,
            Translation.user_id == current_user.id
        ).delete()
    else:
        db.delete(translation)
    
    db.commit()
    return None


@router.delete("/", status_code=status.HTTP_204_NO_CONTENT)
async def delete_all_translations(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete all translations for the current user.
    """
    # Delete all translations for this user
    deleted_count = db.query(Translation).filter(
        Translation.user_id == current_user.id
    ).delete()
    
    db.commit()
    return None


@router.get("/stats")
async def get_translation_stats(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get translation statistics for the current user.
    """
    # Get all translations for user
    translations = db.query(Translation).filter(
        Translation.user_id == current_user.id
    ).all()
    
    total = len(translations)
    completed = sum(1 for t in translations if t.status == "completed")
    failed = sum(1 for t in translations if t.status == "error")
    
    # Calculate success rate
    success_rate = (completed / total * 100) if total > 0 else 0
    
    # Calculate duration stats
    durations = [t.duration_ms for t in translations if t.duration_ms is not None]
    total_duration = sum(durations) if durations else 0
    avg_duration = (total_duration / len(durations)) if durations else 0
    
    return {
        "total_translations": total,
        "completed": completed,
        "failed": failed,
        "success_rate": round(success_rate, 2),
        "total_duration_ms": total_duration,
        "avg_duration_ms": round(avg_duration, 2) if avg_duration else 0
    }

@router.post("/addTranslation", response_model=TranslationResponse, status_code=status.HTTP_201_CREATED)
async def create_translation(
    translation_data: TranslationCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new translation record.
    """
    # Create new translation
    translation = Translation(
        id=uuid.uuid4(),
        user_id=current_user.id,
        source_code=translation_data.source_code,
        source_lang=translation_data.source_lang,
        target_lang=translation_data.target_lang,
        translated_code=translation_data.translated_code,
        model_used=translation_data.model_used,
        temperature=translation_data.temperature,
        run_id=translation_data.run_id,
        duration_ms=translation_data.duration_ms,
        params=translation_data.params,
        status=translation_data.status,
        error_message=translation_data.error_message,
        loc_difference=translation_data.loc_difference,
        levenshtein_similarity=translation_data.levenshtein_similarity,
        cyclomatic_complexity=translation_data.cyclomatic_complexity,
        readability_score=translation_data.readability_score,
        created_at=datetime.utcnow()
    )
    
    db.add(translation)
    db.commit()
    db.refresh(translation)
    
    return translation
