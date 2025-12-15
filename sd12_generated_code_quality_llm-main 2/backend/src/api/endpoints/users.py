from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from ... import models
from ...models import schemas
from ...models.database import get_db, User
from ...core.security import get_password_hash
from ...core.rate_limit import get_rate_limit_info
from ..dependencies import get_current_user

router = APIRouter()

@router.post("/register", response_model=schemas.UserResponse)
def register_user(user: schemas.UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.email == user.email).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    hashed_password = get_password_hash(user.password)
    db_user = User(
        email=user.email,
        hashed_password=hashed_password,
        full_name=user.full_name,
        tier=user.tier if user.tier else "free"  # Allow tier selection for testing
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return db_user

@router.get("/me", response_model=schemas.UserResponse)
def read_users_me(current_user: models.database.User = Depends(get_current_user)):
    return current_user

@router.patch("/me", response_model=schemas.UserResponse)
def update_user_profile(
    user_update: schemas.UserUpdate,
    current_user: models.database.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update current user's profile information.
    """
    # Check if email is being changed and if it's already taken
    if user_update.email and user_update.email != current_user.email:
        existing_user = db.query(User).filter(User.email == user_update.email).first()
        if existing_user:
            raise HTTPException(status_code=400, detail="Email already registered")
        current_user.email = user_update.email
    
    # Update full name if provided
    if user_update.full_name is not None:
        current_user.full_name = user_update.full_name
    
    db.commit()
    db.refresh(current_user)
    return current_user

@router.get("/", response_model=list[schemas.UserResponse])
def get_all_users(db: Session = Depends(get_db)):
    users = db.query(User).all()
    return users

@router.get("/me/rate-limit")
def get_user_rate_limit(current_user: models.database.User = Depends(get_current_user)):
    """
    Get current user's rate limit information including tier, usage, and remaining translations.
    """
    return get_rate_limit_info(current_user)

@router.patch("/me/tier", response_model=schemas.UserResponse)
def update_user_tier(
    tier_update: schemas.TierUpdate,
    current_user: models.database.User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Update user tier (free/premium/pro).
    TODO: Add payment integration and validation before production.
    For now, allows free switching for testing purposes.
    """
    # Validate tier
    if tier_update.tier not in ["free", "premium", "pro"]:
        raise HTTPException(status_code=400, detail="Invalid tier. Must be free, premium, or pro")
    
    # Update tier
    current_user.tier = tier_update.tier
    db.commit()
    db.refresh(current_user)
    
    return current_user

@router.delete("/me", status_code=status.HTTP_204_NO_CONTENT)
async def delete_account(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete the current user's account and all associated data.
    This action is irreversible.
    """
    try:
        # All translations will be deleted via cascade
        db.delete(current_user)
        db.commit()
        print(f"✅ Successfully deleted user account: {current_user.id}")
        return None
    except Exception as e:
        db.rollback()
        print(f"❌ ERROR deleting user account: {e}")
        import traceback
        print(traceback.format_exc())
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete account: {str(e)}"
        )