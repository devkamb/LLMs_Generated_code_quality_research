"""
Rate limiting utilities for user tiers
"""
from datetime import datetime, timedelta
from fastapi import HTTPException, status
from sqlalchemy.orm import Session
from ..models.database import User, Project, Organization
from typing import Literal

ResourceType = Literal["file", "folder", "repo"]

# Rate limits per tier: {tier: {resource_type: limit}}
# None means unlimited
RATE_LIMITS = {
    "free": {
        "file": 10,      # 10 single file translations per day
        "folder": 0,     # No folder uploads
        "repo": 0        # No repo uploads
    },
    "premium": {
        "file": None,    # Unlimited files
        "folder": 5,     # 5 folders per day
        "repo": 0        # No repo uploads
    },
    "pro": {
        "file": None,    # Unlimited files
        "folder": None,  # Unlimited folders
        "repo": 3        # 3 repos per day
    }
}

def check_and_update_rate_limit(user: User, db: Session, resource_type: ResourceType = "file") -> None:
    """
    Check if user has exceeded their daily limit for a specific resource type and update count.
    
    Args:
        user: The user making the request
        db: Database session
        resource_type: Type of resource being translated ("file", "folder", or "repo")
        
    Raises:
        HTTPException: If user has exceeded their daily limit or doesn't have access
    """
    tier_limits = RATE_LIMITS.get(user.tier, {})
    limit = tier_limits.get(resource_type, 0)
    
    # Check if user has access to this resource type (limit of 0 means no access)
    if limit == 0:
        upgrade_tier = "Premium" if user.tier == "free" else "Pro"
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "error": f"{resource_type.capitalize()} translations not available",
                "message": f"Your {user.tier} tier doesn't include {resource_type} translations. Upgrade to {upgrade_tier} to access this feature.",
                "tier": user.tier,
                "resource_type": resource_type
            }
        )
    
    # If limit is None, user has unlimited access
    if limit is None:
        return
    
    # Get the appropriate counter and reset date based on resource type
    now = datetime.utcnow()
    if resource_type == "file":
        counter = user.translations_today
        reset_date = user.last_reset_date
        counter_attr = "translations_today"
        reset_attr = "last_reset_date"
    elif resource_type == "folder":
        counter = user.folder_translations_today
        reset_date = user.last_folder_reset_date
        counter_attr = "folder_translations_today"
        reset_attr = "last_folder_reset_date"
    else:  # repo
        counter = user.repo_translations_today
        reset_date = user.last_repo_reset_date
        counter_attr = "repo_translations_today"
        reset_attr = "last_repo_reset_date"
    
    # Reset counter if it's a new day
    if reset_date.date() < now.date():
        setattr(user, counter_attr, 0)
        setattr(user, reset_attr, now)
        counter = 0
        db.commit()
    
    # Check if user has exceeded their limit
    if counter >= limit:
        upgrade_message = "Upgrade to Pro for unlimited access." if user.tier == "premium" else f"Upgrade to Premium or Pro for more {resource_type} translations."
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": f"Daily {resource_type} limit reached",
                "message": f"You have reached your daily limit of {limit} {resource_type} translations. {upgrade_message}",
                "limit": limit,
                "used": counter,
                "resource_type": resource_type,
                "reset_at": (reset_date + timedelta(days=1)).isoformat()
            }
        )
    
    # Increment counter
    setattr(user, counter_attr, counter + 1)
    db.commit()


def get_rate_limit_info(user: User) -> dict:
    """
    Get current rate limit information for all resource types for a user.
    
    Args:
        user: The user to check
        
    Returns:
        dict: Rate limit information for each resource type
    """
    tier_limits = RATE_LIMITS.get(user.tier, {})
    now = datetime.utcnow()
    
    # File translations
    file_limit = tier_limits.get("file")
    if user.last_reset_date.date() < now.date():
        file_used = 0
        file_reset = now
    else:
        file_used = user.translations_today
        file_reset = user.last_reset_date + timedelta(days=1)
    
    # Folder translations
    folder_limit = tier_limits.get("folder", 0)
    if user.last_folder_reset_date.date() < now.date():
        folder_used = 0
        folder_reset = now
    else:
        folder_used = user.folder_translations_today
        folder_reset = user.last_folder_reset_date + timedelta(days=1)
    
    # Repo translations
    repo_limit = tier_limits.get("repo", 0)
    if user.last_repo_reset_date.date() < now.date():
        repo_used = 0
        repo_reset = now
    else:
        repo_used = user.repo_translations_today
        repo_reset = user.last_repo_reset_date + timedelta(days=1)
    
    return {
        "tier": user.tier,
        "file": {
            "limit": file_limit,
            "used": file_used,
            "remaining": None if file_limit is None else max(0, file_limit - file_used),
            "reset_at": file_reset.isoformat()
        },
        "folder": {
            "limit": folder_limit,
            "used": folder_used,
            "remaining": None if folder_limit is None else max(0, folder_limit - folder_used),
            "reset_at": folder_reset.isoformat(),
            "enabled": folder_limit is None or folder_limit > 0
        },
        "repo": {
            "limit": repo_limit,
            "used": repo_used,
            "remaining": None if repo_limit is None else max(0, repo_limit - repo_used),
            "reset_at": repo_reset.isoformat(),
            "enabled": repo_limit is None or repo_limit > 0
        }
    }


def get_billing_user_for_project(project_id: str, db) -> User:
    """
    Get the user whose rate limits should be checked for a project.
    Returns the organization owner.
    """
    project = db.query(Project).filter(Project.id == project_id).first()
    if not project:
        return None
    
    org = db.query(Organization).filter(Organization.id == project.organization_id).first()
    if not org:
        return None
    
    owner = db.query(User).filter(User.id == org.owner_id).first()
    return owner


def check_and_update_rate_limit_for_project(
    user: User,
    project_id: str,
    db: Session,
    resource_type: str
) -> None:
    """
    Check and update rate limit for a project-scoped translation.
    First validates that user has access to the project.
    """
    from ..models import database  # Import here to avoid circular dependency
    
    # Validate project exists and user has access
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Check if user is a member of the project's organization
    org_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == user.id
    ).first()
    
    if not org_member:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this project"
        )
    
    # Now proceed with normal rate limiting
    check_and_update_rate_limit(user, db, resource_type)
