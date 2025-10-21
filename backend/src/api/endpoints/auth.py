from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import random
import string
from ...models import schemas
from ...models.database import get_db
from ...core.security import create_access_token, verify_password, get_password_hash
from ...models.database import User, PasswordReset

router = APIRouter()

def get_user(db: Session, email: str):
    # This is a placeholder. This will be implemented once the database is working.
    return db.query(User).filter(User.email == email).first()

@router.post("/login", response_model=schemas.Token)
def login_for_access_token(db: Session = Depends(get_db), form_data: OAuth2PasswordRequestForm = Depends()):
    user = get_user(db, form_data.username)
    if not user or not verify_password(form_data.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect email or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    
    # Update last_login timestamp
    user.last_login = datetime.utcnow()
    db.commit()
    db.refresh(user)
    
    access_token = create_access_token(
        data={"sub": user.email}
    )
    return {"access_token": access_token, "token_type": "bearer"}


def generate_pin() -> str:
    """Generate a 6-digit PIN code."""
    return ''.join(random.choices(string.digits, k=6))


@router.post("/request-password-reset")
def request_password_reset(
    request: schemas.PasswordResetRequest,
    db: Session = Depends(get_db)
):
    """
    Request a password reset. Sends a 6-digit PIN to the user's email.
    """
    # Find user by email
    user = db.query(User).filter(User.email == request.email).first()
    if not user:
        # Don't reveal if email exists or not (security best practice)
        return {"message": "If the email exists, a reset code will be sent."}
    
    # Invalidate any existing unused reset tokens for this user
    db.query(PasswordReset).filter(
        PasswordReset.user_id == user.id,
        PasswordReset.used == False
    ).update({"used": True})
    db.commit()
    
    # Generate 6-digit PIN
    pin_code = generate_pin()
    
    # Create reset token (expires in 15 minutes)
    reset_token = PasswordReset(
        user_id=user.id,
        email=user.email,
        pin_code=pin_code,
        expires_at=datetime.utcnow() + timedelta(minutes=15),
        used=False
    )
    db.add(reset_token)
    db.commit()
    
    # TODO: Send email with PIN code
    # For now, we'll just log it (in production, use an email service)
    print(f"Password reset PIN for {user.email}: {pin_code}")
    
    # In development, return the PIN (remove this in production!)
    if True:  # Change to check for development environment
        return {
            "message": "Reset code sent to email",
            "pin": pin_code,  # Only for development!
            "email": user.email
        }
    
    return {"message": "If the email exists, a reset code will be sent."}


@router.post("/verify-reset-pin")
def verify_reset_pin(
    request: schemas.VerifyPinRequest,
    db: Session = Depends(get_db)
):
    """
    Verify the PIN code and return a temporary token for password reset.
    """
    # Find the reset token
    reset_token = db.query(PasswordReset).filter(
        PasswordReset.email == request.email,
        PasswordReset.pin_code == request.pin,
        PasswordReset.used == False
    ).first()
    
    if not reset_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired PIN code"
        )
    
    # Check if expired
    if reset_token.expires_at < datetime.utcnow():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="PIN code has expired"
        )
    
    # Return success with the reset token ID (to use in the actual reset)
    return {
        "message": "PIN verified successfully",
        "reset_token": reset_token.id
    }


@router.post("/reset-password")
def reset_password(
    request: schemas.ResetPasswordRequest,
    db: Session = Depends(get_db)
):
    """
    Reset the password using the verified reset token.
    """
    # Find the reset token
    reset_token = db.query(PasswordReset).filter(
        PasswordReset.id == request.reset_token,
        PasswordReset.used == False
    ).first()
    
    if not reset_token:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired reset token"
        )
    
    # Check if expired
    if reset_token.expires_at < datetime.utcnow():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Reset token has expired"
        )
    
    # Get the user
    user = db.query(User).filter(User.id == reset_token.user_id).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    # Update password
    user.hashed_password = get_password_hash(request.new_password)
    
    # Mark token as used
    reset_token.used = True
    
    db.commit()
    
    return {"message": "Password reset successfully"}
