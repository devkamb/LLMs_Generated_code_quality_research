from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from sqlalchemy import func, desc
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
    """Update a project"""
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Verify user is admin of the organization
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can update projects"
        )
    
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
    """Delete a project"""
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    # Verify user is owner of the organization
    org = db.query(database.Organization).filter(
        database.Organization.id == project.organization_id
    ).first()
    
    if not org or org.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the organization owner can delete projects"
        )
    
    db.delete(project)
    db.commit()
    
    return None


@router.get("/{project_id}/translations", response_model=schemas.ProjectTranslationsResponse)
def get_project_translations(
    project_id: str,
    page: int = 1,
    per_page: int = 20,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Get translations for a project"""
    # Verify access
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    org_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not org_member:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this project"
        )
    
    # Get translations
    total = db.query(database.Translation).filter(
        database.Translation.project_id == project_id
    ).count()
    
    translations = db.query(database.Translation).filter(
        database.Translation.project_id == project_id
    ).order_by(
        database.Translation.created_at.desc()
    ).offset((page - 1) * per_page).limit(per_page).all()
    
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
    """Get statistics for a project"""
    # Verify access
    project = db.query(database.Project).filter(
        database.Project.id == project_id
    ).first()
    
    if not project:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Project not found"
        )
    
    org_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == project.organization_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not org_member:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You don't have access to this project"
        )
    
    # Get all translations for the project
    translations = db.query(database.Translation).filter(
        database.Translation.project_id == project_id
    ).all()
    
    total = len(translations)
    completed = sum(1 for t in translations if t.status == "completed")
    failed = sum(1 for t in translations if t.status == "error")
    success_rate = (completed / total * 100) if total > 0 else 0
    
    total_duration = sum(t.duration_ms or 0 for t in translations)
    avg_duration = total_duration / total if total > 0 else 0
    
    # Framework usage
    source_frameworks = {}
    target_frameworks = {}
    for t in translations:
        if t.source_lang:
            source_frameworks[t.source_lang] = source_frameworks.get(t.source_lang, 0) + 1
        target_frameworks[t.target_lang] = target_frameworks.get(t.target_lang, 0) + 1
    
    # Recent activity (last 7 days)
    seven_days_ago = datetime.utcnow() - timedelta(days=7)
    recent_activity = []
    for i in range(7):
        day = seven_days_ago + timedelta(days=i)
        day_start = day.replace(hour=0, minute=0, second=0, microsecond=0)
        day_end = day_start + timedelta(days=1)
        
        count = db.query(database.Translation).filter(
            database.Translation.project_id == project_id,
            database.Translation.created_at >= day_start,
            database.Translation.created_at < day_end
        ).count()
        
        recent_activity.append({
            "date": day_start.isoformat(),
            "count": count
        })
    
    # Top contributors - get users with most translations for this project
    # Use SQLAlchemy properly with labels
    contributor_stats = db.query(
        database.User.id,
        database.User.full_name,
        database.User.email,
        func.count(database.Translation.id).label('translation_count')
    ).join(
        database.Translation,
        database.Translation.user_id == database.User.id
    ).filter(
        database.Translation.project_id == project_id
    ).group_by(
        database.User.id
    ).order_by(
        desc('translation_count')
    ).limit(10).all()
    
    # Format the results
    top_contributors = []
    for user_id, full_name, email, count in contributor_stats:
        user_name = full_name if full_name else email.split('@')[0]
        top_contributors.append({
            "user_name": user_name,
            "translation_count": count
        })
    
    return {
        "total_translations": total,
        "completed": completed,
        "failed": failed,
        "success_rate": success_rate,
        "total_duration_ms": total_duration,
        "avg_duration_ms": avg_duration,
        "source_frameworks": source_frameworks,
        "target_frameworks": target_frameworks,
        "recent_activity": recent_activity,
        "top_contributors": top_contributors
    }
