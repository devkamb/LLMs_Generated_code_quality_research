from pydantic import BaseModel, EmailStr, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
from uuid import UUID

# User schemas for CLI authentication
class UserBase(BaseModel):
    email: EmailStr

class UserCreate(UserBase):
    api_key: str = Field(..., description="OpenAI API key for CLI authentication")

class UserLogin(BaseModel):
    email: EmailStr
    api_key: str = Field(..., description="OpenAI API key for authentication")

class UserResponse(UserBase):
    id: UUID
    is_active: bool
    created_at: datetime
    updated_at: datetime
    
    class Config:
        from_attributes = True

class TranslationCreate(BaseModel):
    source_code: str = Field(..., description="Source code to translate")
    source_lang: Optional[str] = Field(None, description="Source language/framework")
    target_lang: str = Field(..., description="Target language/framework")
    model_used: Optional[str] = Field("gpt-4", description="AI model to use")
    reasoning_level: Optional[str] = Field("low", description="Reasoning level")
    prompt_template: Optional[str] = Field("base", description="Prompt template")

class TranslationResponse(BaseModel):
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

class TranslationListResponse(BaseModel):
    translations: List[TranslationResponse]
    total: int
    page: int
    per_page: int

class TranslateAPIRequest(BaseModel):
    source: str
    source_lang: Optional[str] = None
    target_lang: str

class TranslateAPIResponse(BaseModel):
    translated: str
    detected_lang: str  
    target_lang: str
    model: str
    prompt: str
    params: Dict[str, Any]
    run_id: str
    duration_ms: int

TranslateRequest = TranslateAPIRequest
TranslateResponse = TranslateAPIResponse

# Auth response for CLI
class AuthResponse(BaseModel):
    success: bool
    message: str
    user_id: Optional[UUID] = None


class HealthResponse(BaseModel):
    status: str
    service: str

class DatabaseStatusResponse(BaseModel):
    status: str
    database: str
    host: Optional[str] = None
    version: Optional[str] = None
