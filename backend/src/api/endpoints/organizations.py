from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload
from datetime import datetime, timedelta
import secrets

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
    
    # Check slug uniqueness if being updated
    if org_update.slug and org_update.slug != organization.slug:
        existing = db.query(database.Organization).filter(
            database.Organization.slug == org_update.slug,
            database.Organization.id != org_id
        ).first()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="This slug is already taken"
            )
    
    # Update fields
    if org_update.name is not None:
        organization.name = org_update.name
    if org_update.slug is not None:
        organization.slug = org_update.slug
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
def get_organization_members(
    org_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Get all members of an organization."""
    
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
    
    # Get all members with user data using eager loading
    members = db.query(database.OrganizationMember).options(
        joinedload(database.OrganizationMember.user)
    ).filter(
        database.OrganizationMember.organization_id == org_id
    ).all()
    
    return members


@router.patch("/{org_id}/members/{member_id}", response_model=schemas.OrganizationMemberResponse)
def update_member_role(
    org_id: str,
    member_id: str,
    role_update: schemas.MemberRoleUpdate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Update a member's role in the organization."""
    
    # Get organization
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    # Verify current user is the owner
    if organization.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the organization owner can change member roles"
        )
    
    # Get the member to update
    member = db.query(database.OrganizationMember).options(
        joinedload(database.OrganizationMember.user)
    ).filter(
        database.OrganizationMember.id == member_id,
        database.OrganizationMember.organization_id == org_id
    ).first()
    
    if not member:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Member not found"
        )
    
    # Cannot change owner's role
    if member.user_id == organization.owner_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot change the owner's role. Transfer ownership instead."
        )
    
    # Update role
    member.role = role_update.role
    db.commit()
    db.refresh(member)
    
    return member


@router.delete("/{org_id}/members/{member_id}", status_code=status.HTTP_204_NO_CONTENT)
def remove_member(
    org_id: str,
    member_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Remove a member from the organization or leave the organization."""
    
    # Get organization
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    # Get the member to remove
    member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.id == member_id,
        database.OrganizationMember.organization_id == org_id
    ).first()
    
    if not member:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Member not found"
        )
    
    # Check if user is removing themselves (leaving)
    is_self_removal = member.user_id == current_user.id
    
    # Owner cannot leave their own organization
    if is_self_removal and member.user_id == organization.owner_id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Organization owner cannot leave. Transfer ownership first or delete the organization."
        )
    
    # If not self-removal, verify current user is owner or admin
    if not is_self_removal:
        current_membership = db.query(database.OrganizationMember).filter(
            database.OrganizationMember.organization_id == org_id,
            database.OrganizationMember.user_id == current_user.id,
            database.OrganizationMember.role.in_(["owner", "admin"])
        ).first()
        
        if not current_membership:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Only organization owners and admins can remove members"
            )
        
        # Admins cannot remove the owner
        if member.user_id == organization.owner_id:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Cannot remove the organization owner"
            )
    
    # Remove member
    db.delete(member)
    db.commit()
    
    return None


@router.post("/{org_id}/transfer", response_model=schemas.OrganizationResponse)
def transfer_ownership(
    org_id: str,
    transfer: schemas.OwnershipTransfer,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Transfer organization ownership to another member."""
    
    # Get organization
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    # Verify current user is the owner
    if organization.owner_id != current_user.id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only the organization owner can transfer ownership"
        )
    
    # Cannot transfer to self
    if str(transfer.new_owner_id) == current_user.id:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Cannot transfer ownership to yourself"
        )
    
    # Verify new owner is a member
    new_owner_membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == str(transfer.new_owner_id)
    ).first()
    
    if not new_owner_membership:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="New owner must be a member of the organization"
        )
    
    # Get current owner's membership
    current_owner_membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id
    ).first()
    
    # Update organization owner
    organization.owner_id = str(transfer.new_owner_id)
    organization.updated_at = datetime.utcnow()
    
    # Update roles
    new_owner_membership.role = "owner"
    current_owner_membership.role = "admin"
    
    db.commit()
    db.refresh(organization)
    
    return organization


@router.get("/{org_id}/invites", response_model=List[schemas.InviteLinkResponse])
def list_organization_invites(
    org_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """List all active invite links for an organization."""
    
    # Verify user is owner or admin
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can view invites"
        )
    
    # Get all invite links
    invites = db.query(database.OrganizationInvite).filter(
        database.OrganizationInvite.organization_id == org_id
    ).order_by(database.OrganizationInvite.created_at.desc()).all()
    
    return invites


@router.post("/{org_id}/invite-links", response_model=schemas.InviteLinkResponse)
def create_invite_link(
    org_id: str,
    invite_data: schemas.InviteLinkCreate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Create a new invite link for the organization."""
    
    # Verify user is owner or admin
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can create invite links"
        )
    
    # Generate unique invite code
    code = secrets.token_urlsafe(16)
    
    # Calculate expiration
    expires_at = None
    if invite_data.expires_in_days:
        expires_at = datetime.utcnow() + timedelta(days=invite_data.expires_in_days)
    
    # Create invite
    new_invite = database.OrganizationInvite(
        organization_id=org_id,
        code=code,
        created_by=current_user.id,
        role=invite_data.role,
        max_uses=invite_data.max_uses,
        expires_at=expires_at
    )
    
    db.add(new_invite)
    db.commit()
    db.refresh(new_invite)
    
    return new_invite


@router.delete("/{org_id}/invite-links/{invite_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_invite_link(
    org_id: str,
    invite_id: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Delete an invite link."""
    
    # Verify user is owner or admin
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can delete invite links"
        )
    
    # Get invite
    invite = db.query(database.OrganizationInvite).filter(
        database.OrganizationInvite.id == invite_id,
        database.OrganizationInvite.organization_id == org_id
    ).first()
    
    if not invite:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invite link not found"
        )
    
    db.delete(invite)
    db.commit()
    
    return None


@router.post("/{org_id}/invites")
def invite_member_by_email(
    org_id: str,
    invite: schemas.OrganizationMemberCreate,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Invite a member to the organization by email."""
    
    # Verify user is owner or admin
    membership = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.role.in_(["owner", "admin"])
    ).first()
    
    if not membership:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Only organization owners and admins can invite members"
        )
    
    # Find user by email
    invited_user = db.query(database.User).filter(
        database.User.email == invite.email
    ).first()
    
    if not invited_user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No user found with email {invite.email}"
        )
    
    # Check if already a member
    existing_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == invited_user.id
    ).first()
    
    if existing_member:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{invite.email} is already a member of this organization"
        )
    
    # Create membership
    new_member = database.OrganizationMember(
        organization_id=org_id,
        user_id=invited_user.id,
        role=invite.role,
        invited_at=datetime.utcnow(),
        accepted_at=datetime.utcnow()  # Auto-accept for now
    )
    
    db.add(new_member)
    db.commit()
    db.refresh(new_member)
    
    return {
        "message": f"Successfully invited {invite.email} to the organization",
        "member": new_member
    }
