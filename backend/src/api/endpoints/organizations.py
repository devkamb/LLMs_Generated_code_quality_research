from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from datetime import datetime

from ...models import database, schemas
from ...models.database import get_db
from ..dependencies import get_current_user

router = APIRouter()

TIER_PROJECT_LIMITS = {
    "free": 0,        
    "premium": 5,     
    "pro": None     
}


@router.post("/", response_model=schemas.OrganizationResponse, status_code=status.HTTP_201_CREATED)
def create_organization(
    org_in: schemas.OrganizationCreate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Create a new organization and set the creator as owner."""
    
    # Check if user has at least Premium tier
    if current_user.tier == "free":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Organizations require at least a Premium subscription. Please upgrade your account."
        )

    existing_org = db.query(database.Organization).filter(
        database.Organization.slug == org_in.slug
    ).first()
    
    if existing_org:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Organization with slug '{org_in.slug}' already exists"
        )

    # Create organization
    new_org = database.Organization(
        name=org_in.name,
        slug=org_in.slug,
        owner_id=current_user.id,
        billing_email=org_in.billing_email or current_user.email
    )
    db.add(new_org)
    db.flush()  

    # Add creator as owner member
    owner_member = database.OrganizationMember(
        organization_id=new_org.id,
        user_id=current_user.id,
        role="owner",
        accepted_at=datetime.utcnow()
    )
    db.add(owner_member)
    
    db.commit()
    db.refresh(new_org)
    
    return new_org


@router.get("/", response_model=List[schemas.OrganizationResponse])
def list_organizations(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    # Get all organization IDs where user is a member
    memberships = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.user_id == current_user.id
    ).all()
    
    org_ids = [m.organization_id for m in memberships]
    
    if not org_ids:
        return []
    
    # Get organizations
    organizations = db.query(database.Organization).filter(
        database.Organization.id.in_(org_ids)
    ).offset(skip).limit(limit).all()
    
    return organizations


@router.get("/{org_id}", response_model=schemas.OrganizationResponse)
def get_organization(
    org_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    # Verify user is a member
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not a member of this organization"
        )
    
    # Get organization
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    return organization


@router.patch("/{org_id}", response_model=schemas.OrganizationResponse)
def update_organization(
    org_id: str,
    org_update: schemas.OrganizationUpdate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
   
    # Verify user is owner or admin
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can update settings"
        )
    
    # Get organization
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    # Update fields
    if org_update.name is not None:
        organization.name = org_update.name
    
    if org_update.billing_email is not None:
        organization.billing_email = org_update.billing_email
    
    organization.updated_at = datetime.utcnow()
    
    db.commit()
    db.refresh(organization)
    
    return organization


@router.delete("/{org_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_organization(
    org_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    
    # Get organization
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    # Verify user is the owner
    if organization.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the organization owner can delete the organization"
        )
    
    # Delete organization (cascade will handle members and projects)
    db.delete(organization)
    db.commit()
    
    return None


@router.get("/{org_id}/members", response_model=List[schemas.OrganizationMemberResponse])
def list_organization_members(
    org_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
   
    # Verify user is a member
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You are not a member of this organization"
        )
    
    # Get all members
    members = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id
    ).all()
    
    return members
