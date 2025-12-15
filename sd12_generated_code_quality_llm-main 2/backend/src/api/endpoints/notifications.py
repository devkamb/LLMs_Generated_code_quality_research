from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, EmailStr
from typing import Optional
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
import os
from src.api.dependencies import get_current_user
from src.models.database import User

router = APIRouter()

class TranslationEmailRequest(BaseModel):
    user_email: EmailStr
    source_framework: Optional[str] = None
    target_framework: str
    success: bool
    file_count: Optional[int] = 1

def send_email(to_email: str, subject: str, html_content: str, text_content: str):
    """Send email using SMTP"""
    try:
        # Get email configuration from environment variables
        smtp_host = os.getenv("SMTP_HOST", "smtp.gmail.com")
        smtp_port = int(os.getenv("SMTP_PORT", "587"))
        smtp_user = "eitantuchin@gmail.com"
        smtp_password = os.environ.get("SMTP_PASSWORD")
        from_email = "no-reply@migrately.com"
        
        if not smtp_user or not smtp_password:
            print("Warning: SMTP credentials not configured")
            return False
        
        # Create message
        message = MIMEMultipart("alternative")
        message["Subject"] = subject
        message["From"] = from_email
        message["To"] = to_email
        
        # Add both text and HTML parts
        part1 = MIMEText(text_content, "plain")
        part2 = MIMEText(html_content, "html")
        message.attach(part1)
        message.attach(part2)
        
        # Send email
        with smtplib.SMTP(smtp_host, smtp_port) as server:
            server.starttls()
            server.login(smtp_user, smtp_password)
            server.sendmail(from_email, to_email, message.as_string())
            
        return True
    except Exception as e:
        print(f"Failed to send email: {str(e)}")
        return False

@router.post("/translation-complete")
async def send_translation_complete_email(
    request: TranslationEmailRequest,
    current_user: User = Depends(get_current_user)
):
    """
    Send email notification when a translation is completed.
    """
    try:
        # Verify the email belongs to the current user
        if request.user_email != current_user.email:
            raise HTTPException(status_code=403, detail="Cannot send email to different user")
        
        # Format source framework display
        source_display = request.source_framework or "Auto-detected"
        
        # Create email subject
        if request.success:
            subject = "✅ Translation Completed Successfully - Migrately"
        else:
            subject = "❌ Translation Failed - Migrately"
        
        # Create email content
        file_text = f"{request.file_count} file(s)" if request.file_count and request.file_count > 1 else "your code"
        
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <style>
                body {{ font-family: Arial, sans-serif; line-height: 1.6; color: #333; }}
                .container {{ max-width: 600px; margin: 0 auto; padding: 20px; }}
                .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 30px; text-align: center; border-radius: 10px 10px 0 0; }}
                .content {{ background: #f9f9f9; padding: 30px; border-radius: 0 0 10px 10px; }}
                .status-box {{ background: {'#d4edda' if request.success else '#f8d7da'}; border: 1px solid {'#c3e6cb' if request.success else '#f5c6cb'}; color: {'#155724' if request.success else '#721c24'}; padding: 15px; border-radius: 5px; margin: 20px 0; }}
                .detail-row {{ margin: 10px 0; }}
                .label {{ font-weight: bold; color: #667eea; }}
                .footer {{ text-align: center; padding: 20px; color: #666; font-size: 12px; }}
                .button {{ display: inline-block; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 12px 30px; text-decoration: none; border-radius: 5px; margin-top: 20px; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🔄 Migrately</h1>
                    <p>Code Translation Service</p>
                </div>
                <div class="content">
                    <div class="status-box">
                        <h2>{'✅ Translation Completed' if request.success else '❌ Translation Failed'}</h2>
                        <p>{'Your translation has been completed successfully!' if request.success else 'Unfortunately, your translation encountered an error.'}</p>
                    </div>
                    
                    <h3>Translation Details:</h3>
                    <div class="detail-row">
                        <span class="label">Source Framework:</span> {source_display}
                    </div>
                    <div class="detail-row">
                        <span class="label">Target Framework:</span> {request.target_framework}
                    </div>
                    <div class="detail-row">
                        <span class="label">Files Processed:</span> {request.file_count or 1}
                    </div>
                    <div class="detail-row">
                        <span class="label">Time:</span> {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
                    </div>
                    
                    <center>
                        <a href="https://code-translation-frontend-283805296028.us-central1.run.app/history" class="button">View Translation History</a>
                    </center>
                </div>
                <div class="footer">
                    <p>This is an automated notification from Migrately.</p>
                    <p>To manage your notification preferences, visit your <a href="https://code-translation-frontend-283805296028.us-central1.run.app/profile">profile settings</a>.</p>
                </div>
            </div>
        </body>
        </html>
        """
        
        text_content = f"""
        Migrately - Code Translation Service
        
        {'✅ Translation Completed Successfully' if request.success else '❌ Translation Failed'}
        
        {'Your translation has been completed successfully!' if request.success else 'Unfortunately, your translation encountered an error.'}
        
        Translation Details:
        - Source Framework: {source_display}
        - Target Framework: {request.target_framework}
        - Files Processed: {request.file_count or 1}
        - Time: {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}
        
        View your translation history at: https://code-translation-frontend-283805296028.us-central1.run.app/history
        
        ---
        This is an automated notification from Migrately.
        To manage your notification preferences, visit: https://code-translation-frontend-283805296028.us-central1.run.app/profile
        """
        
        # Send the email
        success = send_email(request.user_email, subject, html_content, text_content)
        
        if not success:
            # Don't fail the request if email fails, just log it
            print(f"Warning: Failed to send email to {request.user_email}")
        
        return {"message": "Email notification sent" if success else "Email notification queued"}
        
    except HTTPException:
        raise
    except Exception as e:
        print(f"Error sending translation email: {str(e)}")
        # Don't fail the request if email fails
        return {"message": "Email notification failed", "error": str(e)}
