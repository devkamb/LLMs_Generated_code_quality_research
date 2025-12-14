from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func
from datetime import datetime, timedelta

from ...models import database, schemas
from ...models.database import get_db
from ..dependencies import get_current_user

router = APIRouter()

TIER_PROJECT_LIMITS = {
    "free": 0,
    "premium": 5,
    "pro": None  
}


def verify_org_membership(org_id: str, user_id: str, db: Session) -> database.OrganizationMember:
    
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == user_id
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not a member of this organization"
        )
    
    return membership


@router.post("/", response_model=schemas.ProjectResponse, status_code=status.HTTP_201_CREATED)
def create_project(
    project_in: schemas.ProjectCreate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Create a new project within an organization."""
    
    # Verify user is a member of the organization
    verify_org_membership(str(project_in.organization_id), current_user.id, db)
    
    # Get organization
    org = db.query(database.Organization).filter(
        database.Organization.id == str(project_in.organization_id)
    ).first()
    
    if not org:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    # Check project limit based on OWNER's tier (not current user's tier)
    owner = db.query(database.User).filter(database.User.id == org.owner_id).first()
    if owner:
        limit = TIER_PROJECT_LIMITS.get(owner.tier, 0)
        
        if limit is not None:  
            
            project_count = db.query(database.Project).filter(
                database.Project.organization_id == str(project_in.organization_id),
                database.Project.is_archived == False
            ).count()
            
            if project_count >= limit:
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Project limit reached. {owner.tier.capitalize()} tier allows {limit} projects per organization."
                )
    
    # Create project
    new_project = database.Project(
        organization_id=str(project_in.organization_id),
        name=project_in.name,
        description=project_in.description,
        default_source_lang=project_in.default_source_lang,
        default_target_lang=project_in.default_target_lang
    )
    
    db.add(new_project)
    db.commit()
    db.refresh(new_project)
    
    return new_project


@router.get("/org/{org_id}", response_model=List[schemas.ProjectResponse])
def list_organization_projects(
    org_id: str,
    include_archived: bool = False,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
   
    # Verify user is a member of the organization
    verify_org_membership(org_id, current_user.id, db)
    
    # Build query
    query = db.query(database.Project).filter(
        database.Project.organization_id == org_id
    )
    
    # Filter archived projects unless requested
    if not include_archived:
        query = query.filter(database.Project.is_archived == False)
    
    projects = query.all()
    
    return projects


@router.get("/{project_id}", response_model=schemas.ProjectResponse)
def get_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Get a specific project by ID"""
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Check if user has access (either through organization membership or direct ownership)
    org_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not org_member:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this project"
        )
    
    return project


@router.patch("/{project_id}", response_model=schemas.ProjectResponse)
def update_project(
    project_id: str,
    project_update: schemas.ProjectUpdate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    
    # Get project
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Verify user is a member of the organization
    verify_org_membership(project.organization_id, current_user.id, db)
    
    # Update fields
    if project_update.name is not None:
        project.name = project_update.name
    
    if project_update.description is not None:
        project.description = project_update.description
    
    if project_update.default_source_lang is not None:
        project.default_source_lang = project_update.default_source_lang
    
    if project_update.default_target_lang is not None:
        project.default_target_lang = project_update.default_target_lang
    
    if project_update.is_archived is not None:
        project.is_archived = project_update.is_archived
    
    project.updated_at = datetime.utcnow()
    
    db.commit()
    db.refresh(project)
    
    return project


@router.delete("/{project_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_project(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
  
    # Get project
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Verify user is owner or admin of the organization
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can delete projects"
        )
    
    # Delete project (translations will have project_id set to NULL due to ondelete='SET NULL')
    db.delete(project)
    db.commit()
    
    return None


@router.get("/{project_id}/translations")
def get_project_translations(
    project_id: str,
    page: int = 1,
    per_page: int = 20,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Get all translations for a specific project."""
    
    # Get project
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Verify user is a member of the organization
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not a member of this project's organization"
        )
    
    # Calculate offset
    skip = (page - 1) * per_page
    
    # Get translations for this project (from all org members)
    total = db.query(database.Translation).filter(
        database.Translation.project_id == project_id
    ).count()
    
    translations = db.query(database.Translation).filter(
        database.Translation.project_id == project_id
    ).order_by(
        database.Translation.created_at.desc()
    ).offset(skip).limit(per_page).all()
    
    return {
        "translations": translations,
        "total": total,
        "page": page,
        "per_page": per_page
    }


@router.get("/{project_id}/stats")
def get_project_stats(
    project_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Get translation statistics for a specific project."""
    
    # Get project
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Verify user is a member of the organization
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not a member of this project's organization"
        )
    
    # Get all translations for project
    translations = db.query(database.Translation).filter(
        database.Translation.project_id == project_id
    ).all()
    
    total = len(translations)
    completed = sum(1 for t in translations if t.status == "completed")
    failed = sum(1 for t in translations if t.status == "error")
    success_rate = (completed / total * 100) if total > 0 else 0
    
    # Duration stats
    durations = [t.duration_ms for t in translations if t.duration_ms is not None]
    total_duration = sum(durations) if durations else 0
    avg_duration = (total_duration / len(durations)) if durations else 0
    
    # Framework usage
    source_frameworks = {}
    target_frameworks = {}
    for t in translations:
        if t.source_lang:
            source_frameworks[t.source_lang] = source_frameworks.get(t.source_lang, 0) + 1
        if t.target_lang:
            target_frameworks[t.target_lang] = target_frameworks.get(t.target_lang, 0) + 1
    
    # Recent activity (last 7 days)
    week_ago = datetime.utcnow() - timedelta(days=7)
    recent_translations = [t for t in translations if t.created_at >= week_ago]
    
    # Group by day
    daily_counts = {}
    for t in recent_translations:
        day = t.created_at.strftime("%Y-%m-%d")
        daily_counts[day] = daily_counts.get(day, 0) + 1
    
    recent_activity = [{"date": k, "count": v} for k, v in sorted(daily_counts.items())]
    
    return {
        "total_translations": total,
        "completed": completed,
        "failed": failed,
        "success_rate": round(success_rate, 2),
        "total_duration_ms": total_duration,
        "avg_duration_ms": round(avg_duration, 2),
        "source_frameworks": source_frameworks,
        "target_frameworks": target_frameworks,
        "recent_activity": recent_activity
    }
