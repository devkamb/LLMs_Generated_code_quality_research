from typing import List
from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session, joinedload
from datetime import datetime, timedelta
import secrets
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
import os

from ...models import database, schemas
from ...models.database import get_db
from ..dependencies import get_current_user

router = APIRouter()

TIER_PROJECT_LIMITS = {
    "free": 0,        
    "premium": 5,     
    "pro": None     
}

def send_organization_invite_email(
    to_email: str,
    organization_name: str,
    inviter_name: str,
    role: str,
    invite_code: str
) -> bool:
    """Send organization invitation email"""
    try:
        smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = "eitantuchin@gmail.com"
        smtp_password = os.environ.get("SMTP_PASSWORD")
        from_email = "no-reply@migrately.com"
        
        if not smtp_user or not smtp_password:
            print("Warning: SMTP credentials not configured")
            return False
        
        # Create join URL
        join_url = f"https://code-translation-frontend-283805296028.us-central1.run.app/join/{invite_code}"
        
        subject = f"You've been invited to join {organization_name} on Migrately"
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; border-radius: 10px 10px 0 0; }}
                .content {{ background: #f9f9f9; padding: 30px; border-radius: 0 0 10px 10px; }}
                .invite-box {{ background: white; border: 2px solid #667eea; padding: 20px; border-radius: 8px; margin: 20px 0; text-align: center; }}
                .button {{ display: inline-block; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 14px 32px; text-decoration: none; border-radius: 5px; margin-top: 20px; font-weight: bold; }}
                .role-badge {{ display: inline-block; background: #667eea; color: white; padding: 4px 12px; border-radius: 12px; font-size: 12px; text-transform: uppercase; margin-top: 10px; }}
                .footer {{ text-align: center; padding: 20px; color: #666; font-size: 12px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🏢 Organization Invitation</h1>
                    <p>Migrately - Code Translation Service</p>
                </div>
                <div class="content">
                    <div class="invite-box">
                        <h2>You've Been Invited!</h2>
                        <p><strong>{inviter_name}</strong> has invited you to join:</p>
                        <h3 style="color: #667eea; margin: 15px 0;">{organization_name}</h3>
                        <div class="role-badge">Role: {role.upper()}</div>
                    </div>
                    
                    <p>Join your team on Migrately to collaborate on code translations and projects.</p>
                    
                    <h3>What you can do as a {role}:</h3>
                    <ul style="color: #555;">
                        {'<li>View and manage projects</li><li>Invite new members</li><li>Manage organization settings</li>' if role == 'admin' else '<li>View projects</li><li>Create translations</li><li>Collaborate with team members</li>'}
                    </ul>
                    
                    <center>
                        <a href="{join_url}" class="button">Accept Invitation</a>
                    </center>
                    
                    <p style="margin-top: 30px; font-size: 14px; color: #666;">
                        This invitation will expire in 7 days. If the button doesn't work, copy and paste this link:<br>
                        <code style="background: #f0f0f0; padding: 5px 10px; border-radius: 3px; display: inline-block; margin-top: 5px;">{join_url}</code>
                    </p>
                </div>
                <div class="footer">
                    <p>This invitation was sent by {inviter_name} on behalf of {organization_name}.</p>
                    <p>If you weren't expecting this invitation, you can safely ignore this email.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        text_content = f"""
        Organization Invitation - Migrately
        
        You've been invited to join {organization_name}!
        
        {inviter_name} has invited you to join their organization as a {role}.
        
        What you can do as a {role}:
        {"- View and manage projects\n- Invite new members\n- Manage organization settings" if role == 'admin' else "- View projects\n- Create translations\n- Collaborate with team members"}
        
        Accept this invitation by clicking here: {join_url}
        
        This invitation will expire in 7 days.
        
        ---
        This invitation was sent by {inviter_name} on behalf of {organization_name}.
        If you weren't expecting this invitation, you can safely ignore this email.
        """
        
        message = MIMEMultipart("alternative")
        message["Subject"] = subject
        message["From"] = from_email
        message["To"] = to_email
        
        part1 = MIMEText(text_content, "plain")
        part2 = MIMEText(html_content, "html")
        message.attach(part1)
        message.attach(part2)
        
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(from_email, to_email, message.as_string())
            
        return True
    except Exception as e:
        print(f"Failed to send organization invite email: {str(e)}")
        return False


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
    
    # Get organization details for email
    organization = db.query(database.Organization).filter(
        database.Organization.id == org_id
    ).first()
    
    if not organization:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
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
    
    # Check if there's already a pending invite for this user
    existing_invite = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == org_id,
        database.OrganizationMember.user_id == invited_user.id,
        database.OrganizationMember.accepted_at == None
    ).first()
    
    if existing_invite:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"{invite.email} already has a pending invitation"
        )
    
    # Create pending membership (no accepted_at yet)
    new_member = database.OrganizationMember(
        organization_id=org_id,
        user_id=invited_user.id,
        role=invite.role,
        invited_at=datetime.utcnow(),
        accepted_at=None  # Pending acceptance
    )
    
    db.add(new_member)
    db.commit()
    db.refresh(new_member)
    
    # Generate an invite link code for them to use
    invite_link = database.OrganizationInvite(
        organization_id=org_id,
        code=secrets.token_urlsafe(16),
        created_by=current_user.id,
        role=invite.role,
        max_uses=1,  # Single use for this specific user
        expires_at=datetime.utcnow() + timedelta(days=7)
    )
    db.add(invite_link)
    db.commit()
    db.refresh(invite_link)
    
    # Send invitation email with the join link
    inviter_name = current_user.full_name or current_user.email
    email_sent = send_organization_invite_email(
        to_email=invite.email,
        organization_name=organization.name,
        inviter_name=inviter_name,
        role=invite.role,
        invite_code=invite_link.code
    )
    
    if not email_sent:
        print(f"Warning: Failed to send invitation email to {invite.email}")
    
    return {
        "message": f"Invitation sent to {invite.email}",
        "member": new_member,
        "email_sent": email_sent
    }


@router.get("/join/{code}/info")
def get_invite_info(
    code: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Get information about an invite without accepting it."""
    
    # Find the invite link
    invite = db.query(database.OrganizationInvite).filter(
        database.OrganizationInvite.code == code
    ).first()
    
    if not invite:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invite not found"
        )
    
    # Check if expired
    if invite.expires_at and invite.expires_at < datetime.utcnow():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This invitation has expired"
        )
    
    # Check if max uses reached
    if invite.max_uses and invite.uses >= invite.max_uses:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This invitation has reached its maximum number of uses"
        )
    
    # Check if user is already a member
    existing_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == invite.organization_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.accepted_at != None
    ).first()
    
    if existing_member:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You are already a member of this organization"
        )
    
    # Get organization details
    org = db.query(database.Organization).filter(
        database.Organization.id == invite.organization_id
    ).first()
    
    if not org:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Organization not found"
        )
    
    return {
        "valid": True,
        "organization_name": org.name,
        "role": invite.role
    }


@router.post("/join/{code}")
def accept_invite(
    code: str,
    db: Session = Depends(get_db),
    current_user: database.User = Depends(get_current_user)
):
    """Accept an organization invitation."""
    
    # Find the invite link
    invite = db.query(database.OrganizationInvite).filter(
        database.OrganizationInvite.code == code
    ).first()
    
    if not invite:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Invite not found"
        )
    
    # Check if expired
    if invite.expires_at and invite.expires_at < datetime.utcnow():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This invitation has expired"
        )
    
    # Check if max uses reached
    if invite.max_uses and invite.uses >= invite.max_uses:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="This invitation has reached its maximum number of uses"
        )
    
    # Check if user is already a member
    existing_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == invite.organization_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.accepted_at != None
    ).first()
    
    if existing_member:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="You are already a member of this organization"
        )
    
    # Check for pending membership (from email invite)
    pending_member = db.query(database.OrganizationMember).filter(
        database.OrganizationMember.organization_id == invite.organization_id,
        database.OrganizationMember.user_id == current_user.id,
        database.OrganizationMember.accepted_at == None
    ).first()
    
    if pending_member:
        # Accept the pending membership
        pending_member.accepted_at = datetime.utcnow()
    else:
        # Create new membership
        new_member = database.OrganizationMember(
            organization_id=invite.organization_id,
            user_id=current_user.id,
            role=invite.role,
            invited_at=datetime.utcnow(),
            accepted_at=datetime.utcnow()
        )
        db.add(new_member)
    
    # Increment invite uses
    invite.uses += 1
    
    db.commit()
    
    return {
        "message": "Successfully joined organization",
        "organization_id": invite.organization_id
    }
