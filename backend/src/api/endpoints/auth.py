from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from datetime import datetime, timedelta
import random
import string
import secrets
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from ...models import schemas
from ...models.database import get_db
from ...core.security import create_access_token, verify_password, get_password_hash
from ...models.database import User, PasswordReset
import os

router = APIRouter()

# Store password reset PINs in memory (in production, use Redis or database)
# Format: {email: {"pin": "123456", "expires_at": datetime, "token": "random_token"}}
password_reset_pins: dict[str, dict] = {}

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


def send_password_reset_email(to_email: str, pin: str) -> bool:
    """Send password reset PIN via email"""
    try:
        smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = "eitantuchin@gmail.com"
        smtp_password = os.environ.get("SMTP_PASSWORD")
        from_email = "no-reply@migrately.com"
        
        if not smtp_user or not smtp_password:
            print("Warning: SMTP credentials not configured")
            return False
        
        subject = "Password Reset Code - Migrately"
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; border-radius: 10px 10px 0 0; }}
                .content {{ background: #f9f9f9; padding: 30px; border-radius: 0 0 10px 10px; }}
                .pin-box {{ background: white; border: 3px solid #667eea; padding: 20px; border-radius: 10px; text-align: center; margin: 25px 0; }}
                .pin-code {{ font-size: 36px; font-weight: bold; color: #667eea; letter-spacing: 8px; font-family: monospace; }}
                .warning {{ background: #fff3cd; border: 1px solid #ffc107; color: #856404; padding: 12px; border-radius: 5px; margin-top: 20px; font-size: 14px; }}
                .footer {{ text-align: center; padding: 20px; color: #666; font-size: 12px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🔐 Password Reset Request</h1>
                    <p>Migrately - Code Translation Service</p>
                </div>
                <div class="content">
                    <p>Hello,</p>
                    <p>We received a request to reset your password. Use the code below to verify your identity and reset your password:</p>
                    
                    <div class="pin-box">
                        <p style="margin: 0 0 10px 0; color: #666; font-size: 14px;">Your Verification Code</p>
                        <div class="pin-code">{pin}</div>
                        <p style="margin: 10px 0 0 0; color: #999; font-size: 12px;">Valid for 15 minutes</p>
                    </div>
                    
                    <p>Enter this code on the password reset page to continue.</p>
                    
                    <div class="warning">
                        <strong>⚠️ Security Notice:</strong><br>
                        If you didn't request this password reset, please ignore this email and your password will remain unchanged. For security, this code will expire in 15 minutes.
                    </div>
                </div>
                <div class="footer">
                    <p>This is an automated message from Migrately.</p>
                    <p>Never share your verification code with anyone.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        text_content = f"""
        Password Reset Request - Migrately
        
        Hello,
        
        We received a request to reset your password. Use the code below to verify your identity and reset your password:
        
        VERIFICATION CODE: {pin}
        
        This code is valid for 15 minutes.
        
        Enter this code on the password reset page to continue.
        
        ⚠️ SECURITY NOTICE:
        If you didn't request this password reset, please ignore this email and your password will remain unchanged.
        
        Never share your verification code with anyone.
        
        ---
        This is an automated message from Migrately.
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
        print(f"Failed to send password reset email: {str(e)}")
        return False

@router.post("/request-password-reset")
def request_password_reset(
    request: schemas.PasswordResetRequest,
    db: Session = Depends(get_db)
):
    """
    Request a password reset. Sends a 6-digit PIN to the user's email.
    """
    # Check if user exists
    user = db.query(User).filter(User.email == request.email).first()
    
    # Always return success to prevent email enumeration
    # But only send email if user exists
    if user:
        # Generate 6-digit PIN
        pin = ''.join([str(secrets.randbelow(10)) for _ in range(6)])
        
        # Generate reset token for later use
        reset_token = secrets.token_urlsafe(32)
        
        # Store PIN with expiration (15 minutes)
        password_reset_pins[request.email] = {
            "pin": pin,
            "expires_at": datetime.utcnow() + timedelta(minutes=15),
            "token": reset_token,
            "verified": False
        }
        
        # Send email
        email_sent = send_password_reset_email(request.email, pin)
        
        if not email_sent:
            print(f"Warning: Failed to send password reset email to {request.email}")
    
    # Always return success message
    return {
        "message": "If an account exists with this email, a password reset code has been sent."
    }


@router.post("/verify-reset-pin")
def verify_reset_pin(
    request: schemas.VerifyPinRequest,
    db: Session = Depends(get_db)
):
    """
    Verify the 6-digit PIN and return a reset token.
    """
    # Check if there's a pending reset for this email
    reset_data = password_reset_pins.get(request.email)
    
    if not reset_data:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No password reset request found for this email"
        )
    
    # Check if expired
    if datetime.utcnow() > reset_data["expires_at"]:
        del password_reset_pins[request.email]
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Password reset code has expired. Please request a new one."
        )
    
    # Verify PIN
    if reset_data["pin"] != request.pin:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid verification code"
        )
    
    # Mark as verified
    reset_data["verified"] = True
    
    # Return reset token
    return {
        "reset_token": reset_data["token"],
        "message": "PIN verified successfully"
    }


@router.post("/reset-password")
def reset_password(
    request: schemas.ResetPasswordWithTokenRequest,
    db: Session = Depends(get_db)
):
    """
    Reset password using the verified token.
    """
    # Find the email associated with this token
    email = None
    for user_email, reset_data in password_reset_pins.items():
        if reset_data.get("token") == request.reset_token and reset_data.get("verified"):
            email = user_email
            break
    
    if not email:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or expired reset token"
        )
    
    # Get user
    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )
    
    # Update password
    user.hashed_password = get_password_hash(request.new_password)
    db.commit()
    
    # Clean up reset data
    del password_reset_pins[email]
    
    return {"message": "Password reset successfully"}
