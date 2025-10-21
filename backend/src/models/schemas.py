from pydantic import BaseModel, EmailStr, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
from uuid import UUID

class AppBaseModel(BaseModel):
    class Config:
        protected_namespaces = ()

# User schemas for web authentication
class UserBase(AppBaseModel):
    email: EmailStr

class UserCreate(UserBase):
    full_name: Optional[str] = None
    password: str = Field(..., min_length=8)

class UserUpdate(AppBaseModel):
    """Schema for updating user profile"""
    email: Optional[EmailStr] = None
    full_name: Optional[str] = None

class UserResponse(UserBase):
    id: UUID
    full_name: Optional[str] = None
    is_active: bool
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True

# Token schemas for authentication
class Token(BaseModel):
    access_token: str
    token_type: str

class TokenData(BaseModel):
    email: Optional[str] = None

class TranslationCreate(AppBaseModel):
    source_code: str = Field(..., description="Source code to translate")
    source_lang: Optional[str] = Field(None, description="Source language/framework")
    target_lang: str = Field(..., description="Target language/framework")
    model_used: Optional[str] = Field("gpt-4", description="AI model to use")
    reasoning_level: Optional[str] = Field("low", description="Reasoning level")
    prompt_template: Optional[str] = Field("base", description="Prompt template")

    pass

class TranslationResponse(AppBaseModel):
    id: UUID
    source_code: str
    source_lang: Optional[str]
    target_lang: str
    translated_code: Optional[str]
    model_used: Optional[str]
    reasoning_level: Optional[str]
    run_id: Optional[str]
    duration_ms: Optional[int]  # Changed from str to int to match database
    params: Optional[Dict[str, Any]]
    status: str
    error_message: Optional[str]
    
    # Metrics from research system (match database types)
    loc_difference: Optional[int]  # Changed from str to int
    levenshtein_similarity: Optional[str]
    cyclomatic_complexity: Optional[int]  # Changed from str to int
    readability_score: Optional[str]
    # duplication_redundancy removed - not in database model
    
    created_at: datetime
    
    class Config:
        from_attributes = True

class TranslationListResponse(AppBaseModel):
    translations: List[TranslationResponse]
    total: int
    page: int
    per_page: int

    pass

class TranslateAPIRequest(AppBaseModel):
    source: str
    source_lang: Optional[str] = None
    target_lang: str

    pass

class TranslateAPIResponse(AppBaseModel):
    translated: str
    detected_lang: str  
    target_lang: str
    model: str
    prompt: str
    params: Dict[str, Any]
    run_id: str
    duration_ms: int

    pass

# Backwards-compatibility aliases expected by existing endpoints
TranslateRequest = TranslateAPIRequest
TranslateResponse = TranslateAPIResponse

# Auth response for CLI
class AuthResponse(AppBaseModel):
    success: bool
    message: str
    user_id: Optional[UUID] = None

    pass


class HealthResponse(AppBaseModel):
    status: str
    service: str

    pass

class DatabaseStatusResponse(AppBaseModel):
    status: str
    database: str
    host: Optional[str] = None
    version: Optional[str] = None

    pass


# Password Reset schemas
class PasswordResetRequest(AppBaseModel):
    """Request to send password reset PIN"""
    email: EmailStr


class VerifyPinRequest(AppBaseModel):
    """Verify the 6-digit PIN code"""
    email: EmailStr
    pin: str = Field(..., min_length=6, max_length=6, description="6-digit PIN code")


class ResetPasswordRequest(AppBaseModel):
    """Reset password with verified token"""
    reset_token: str = Field(..., description="Reset token from PIN verification")
    new_password: str = Field(..., min_length=8, description="New password (min 8 characters)")


# Translation Statistics schema
class TranslationStats(AppBaseModel):
    """Statistics about user's translations"""
    total_translations: int
    completed: int
    failed: int
    success_rate: float
    total_duration_ms: int
    avg_duration_ms: float
