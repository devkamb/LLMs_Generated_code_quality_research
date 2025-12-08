from pydantic_settings import BaseSettings
from typing import Optional
import os
from dotenv import load_dotenv

load_dotenv()

class Settings(BaseSettings):
    database_url: Optional[str] = None
    sql_debug: bool = False
    
    db_host: Optional[str] = None  
    db_user: str = "mysql" 
    db_password: Optional[str] = None  
    db_name: str = "code_translator"
    
    google_application_credentials: str = "research/google-cloud-key.json"
    gcp_project_id: str = "coms-4020-team-12"
    
    secret_key: str = "dev-secret-key-change-in-production"
    algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    
    openai_api_key: Optional[str] = None
    
    # LLM Provider Configuration
    llm_provider: str = "groq"  # Options: "groq", "openai", "openrouter"
    
    # Groq Configuration
    groq_api_key: Optional[str] = None
    groq_model_name: str = "llama-3.1-8b-instant"
    
    # OpenAI Configuration
    openai_model_name: str = "gpt-4o-mini"
    
    class Config:
        env_file = ".env"
        case_sensitive = False

    @property
    def database_url_computed(self) -> str:
        """Compute database URL based on environment"""
        if self.database_url:
            return self.database_url
            
        # Fallback 
        if self.db_host and self.db_user:
            return (
                f"mysql+pymysql://{self.db_user.strip()}:{self.db_password.strip() or ''}"
                f"@{self.db_host.strip()}:3306/{self.db_name.strip()}"
            )
    
        return f"mysql+pymysql://{os.getenv('DATABASE_USER')}:{os.getenv('DATABASE_PASSWORD')}@{os.getenv('DATABASE_HOST')}:3306/code_translator"



settings = Settings()
