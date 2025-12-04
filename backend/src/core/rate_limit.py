"""
Rate limiting utilities for user tiers
"""
from datetime import datetime, timedelta
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from ..models.database import User

# Rate limits per tier
RATE_LIMITS = {
    "free": 10,      # 10 translations per day
    "premium": None  # Unlimited
}

def check_and_update_rate_limit(user: User, db: Session) -> None:
    """
    Check if user has exceeded their daily translation limit and update count.
    
    Args:
        user: The user making the request
        db: Database session
        
    Raises:
        HTTPException: If user has exceeded their daily limit
    """
    # Premium users have unlimited access
    if user.tier == "premium":
        return
    
    # Reset counter if it's a new day
    now = datetime.utcnow()
    if user.last_reset_date.date() < now.date():
        user.translations_today = 0
        user.last_reset_date = now
        db.commit()
    
    # Check if user has exceeded their limit
    limit = RATE_LIMITS.get(user.tier, 0)
    if user.translations_today >= limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": "Daily translation limit reached",
                "message": f"You have reached your daily limit of {limit} translations. Upgrade to Premium for unlimited access.",
                "limit": limit,
                "used": user.translations_today,
                "reset_at": (user.last_reset_date + timedelta(days=1)).isoformat()
            }
        )
    
    # Increment counter
    user.translations_today += 1
    db.commit()


def get_rate_limit_info(user: User) -> dict:
    """
    Get current rate limit information for a user.
    
    Args:
        user: The user to check
        
    Returns:
        dict: Rate limit information
    """
    limit = RATE_LIMITS.get(user.tier)
    
    # Reset counter if it's a new day
    now = datetime.utcnow()
    if user.last_reset_date.date() < now.date():
        translations_today = 0
        reset_at = now
    else:
        translations_today = user.translations_today
        reset_at = user.last_reset_date + timedelta(days=1)
    
    return {
        "tier": user.tier,
        "limit": limit,
        "used": translations_today,
        "remaining": None if limit is None else max(0, limit - translations_today),
        "reset_at": reset_at.isoformat()
    }
