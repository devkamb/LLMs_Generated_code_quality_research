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
    duration_ms: Optional[str]
    params: Optional[Dict[str, Any]]
    status: str
    error_message: Optional[str]
    
    # Metrics from research system
    loc_difference: Optional[str]
    levenshtein_similarity: Optional[str]
    cyclomatic_complexity: Optional[str]
    readability_score: Optional[str]
    duplication_redundancy: Optional[str]
    
    created_at: datetime
    
    class Config:
        from_attributes = True

class TranslationListResponse(AppBaseModel):
    translations: List[TranslationResponse]
    total: int
    page: int
    per_page: int

    pass

class GenerationRequest(BaseModel):
    code: str
    target_framework: str
    source_framework: Optional[str] = None
    encrypted_api_key: str
    encryption_key: str

class GenerationResponse(BaseModel):
    generated_code: str
    target_framework: str
    source_framework: Optional[str] = None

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
