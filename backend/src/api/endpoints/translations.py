from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from typing import List

from ...models.schemas import TranslationResponse, TranslationListResponse
from ...api.dependencies import get_db, get_current_user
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
    """
    # Calculate offset
    skip = (page - 1) * per_page
    
    # Query translations for current user
    query = db.query(Translation).filter(Translation.user_id == current_user.id)
    
    # Get total count
    total = query.count()
    
    # Get paginated results, ordered by most recent first
    translations = query.order_by(Translation.created_at.desc()).offset(skip).limit(per_page).all()
    
    return TranslationListResponse(
        translations=translations,
        total=total,
        page=page,
        per_page=per_page
    )
