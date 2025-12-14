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
    tier: Optional[str] = Field(default="free", pattern="^(free|premium|pro)$")  # For testing only

class UserUpdate(AppBaseModel):
    """Schema for updating user profile"""
    email: Optional[EmailStr] = None
    full_name: Optional[str] = None

class TierUpdate(AppBaseModel):
    """Schema for updating user tier"""
    tier: str = Field(..., pattern="^(free|premium|pro)$")

class UserResponse(UserBase):
    id: UUID
    full_name: Optional[str] = None
    is_active: bool
    tier: str = "free"
    translations_today: int = 0
    folder_translations_today: int = 0
    repo_translations_today: int = 0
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

    pass

class TranslationResponse(AppBaseModel):
    id: UUID
    project_id: Optional[str]
    batch_id: Optional[str]  # Added for batch translation grouping
    source_code: str
    source_lang: Optional[str]
    target_lang: str
    translated_code: Optional[str]
    model_used: Optional[str]
    temperature: Optional[float]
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

class TranslationCreate(AppBaseModel):
    """Schema for creating a new translation"""
    project_id: Optional[str] = None
    source_code: str
    source_lang: Optional[str] = None
    target_lang: str
    translated_code: Optional[str] = None
    model_used: Optional[str] = None
    temperature: Optional[float] = None
    run_id: Optional[str] = None
    duration_ms: Optional[int] = None
    params: Optional[Dict[str, Any]] = None
    status: str = "completed"
    error_message: Optional[str] = None
    loc_difference: Optional[int] = None
    levenshtein_similarity: Optional[str] = None
    cyclomatic_complexity: Optional[int] = None
    readability_score: Optional[str] = None

class TranslationAssign(AppBaseModel):
    """Schema for assigning a translation to a project"""
    project_id: str

class ProjectStats(AppBaseModel):
    """Statistics for a project"""
    total_translations: int
    completed: int
    failed: int
    success_rate: float
    total_duration_ms: int
    avg_duration_ms: float
    frameworks_used: Dict[str, int]
    recent_activity: List[Dict[str, Any]]

class GenerationRequest(BaseModel):
    code: str
    target_framework: str
    source_framework: Optional[str] = None
    project_id: Optional[str] = None
    params: Optional[Dict[str, Any]] = None

class GenerationResponse(BaseModel):
    generated_code: str
    target_framework: str
    source_framework: Optional[str] = None
    model: str
    temperature: float

# Batch file translation schemas
class FileTranslationItem(BaseModel):
    """Single file in batch translation"""
    filename: str
    content: str
    path: str  # Relative path in folder structure

class BatchTranslationRequest(BaseModel):
    """Request to translate multiple files"""
    files: List[FileTranslationItem]
    target_framework: str
    source_framework: Optional[str] = None
    project_id: Optional[str] = None

class FileTranslationResult(BaseModel):
    """Result of translating a single file"""
    filename: str
    path: str
    original_content: str
    translated_content: str
    success: bool
    error_message: Optional[str] = None
    model: str
    temperature: float

class BatchTranslationResponse(BaseModel):
    """Response containing all translated files"""
    results: List[FileTranslationResult]
    total_files: int
    successful: int
    failed: int
    target_framework: str
    source_framework: Optional[str] = None

# Repository upload schemas
class RepoUploadRequest(BaseModel):
    """Request to translate entire repository"""
    repo_url: str = Field(..., description="GitHub or GitLab repository URL")
    target_framework: str
    source_framework: Optional[str] = None
    project_id: Optional[str] = None

class RepoTranslationResponse(BaseModel):
    """Response from repository translation"""
    results: List[FileTranslationResult]
    total_files: int
    successful: int
    failed: int
    target_framework: str
    source_framework: Optional[str] = None
    repo_url: str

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
    pin: str = Field(..., min_length=6, max_length=6, pattern=r'^\d{6}$')


class ResetPasswordWithTokenRequest(AppBaseModel):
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

# Organization schemas
class OrganizationCreate(AppBaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    slug: str = Field(..., min_length=1, max_length=255, pattern=r'^[a-z0-9-]+$')
    billing_email: Optional[EmailStr] = None


class OrganizationUpdate(AppBaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    billing_email: Optional[EmailStr] = None
    slug: Optional[str] = Field(None, min_length=1, max_length=255, pattern=r'^[a-z0-9-]+$')


class OrganizationResponse(AppBaseModel):
    id: UUID
    name: str
    slug: str
    owner_id: Optional[UUID]
    billing_email: Optional[str]
    stripe_customer_id: Optional[str]
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


# Organization Member schemas
class OrganizationMemberCreate(AppBaseModel):
    email: EmailStr
    role: str = Field(default="member", pattern=r'^(owner|admin|member)$')

class UserBasic(AppBaseModel):
    id: UUID
    email: EmailStr
    full_name: Optional[str] = None

    class Config:
        from_attributes = True
class OrganizationMemberResponse(AppBaseModel):
    id: UUID
    organization_id: UUID
    user_id: UUID
    role: str
    invited_at: datetime
    accepted_at: Optional[datetime]
    user: Optional[UserBasic] = None

    class Config:
        from_attributes = True

class MemberRoleUpdate(AppBaseModel):
    """Schema for updating a member's role"""
    role: str = Field(..., pattern=r'^(admin|member)$')


class OwnershipTransfer(AppBaseModel):
    """Schema for transferring organization ownership"""
    new_owner_id: UUID

# Project schemas
class ProjectCreate(AppBaseModel):
    organization_id: UUID
    name: str = Field(..., min_length=1, max_length=255)
    description: Optional[str] = None
    default_source_lang: Optional[str] = None
    default_target_lang: Optional[str] = None


class ProjectUpdate(AppBaseModel):
    name: Optional[str] = Field(None, min_length=1, max_length=255)
    description: Optional[str] = None
    default_source_lang: Optional[str] = None
    default_target_lang: Optional[str] = None
    is_archived: Optional[bool] = None


class ProjectResponse(AppBaseModel):
    id: UUID
    organization_id: UUID
    name: str
    description: Optional[str]
    default_source_lang: Optional[str]
    default_target_lang: Optional[str]
    is_archived: bool
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True


class ProjectTranslation(AppBaseModel):
    """Translation belonging to a project"""
    id: UUID
    user_id: UUID
    project_id: UUID
    source_code: str
    source_lang: Optional[str]
    target_lang: str
    translated_code: Optional[str]
    model_used: Optional[str]
    status: str
    created_at: datetime
    duration_ms: Optional[int]

    class Config:
        from_attributes = True


class ProjectTranslationsResponse(AppBaseModel):
    """Response containing project translations with pagination"""
    translations: List[ProjectTranslation]
    total: int
    page: int
    per_page: int

        
class InviteLinkCreate(AppBaseModel):
    role: str = Field(default="member", pattern=r'^(admin|member)$')
    max_uses: Optional[int] = Field(default=None, ge=1)
    expires_in_days: Optional[int] = Field(default=7, ge=1, le=90)


class InviteLinkResponse(AppBaseModel):
    id: UUID
    organization_id: UUID
    code: str
    created_by: UUID
    role: str
    max_uses: Optional[int]
    uses: int
    expires_at: Optional[datetime]
    created_at: datetime

    class Config:
        from_attributes = True
