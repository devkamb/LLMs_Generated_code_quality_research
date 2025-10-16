from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import List
import uuid
import time
from passlib.hash import bcrypt

from .models.database import get_db, User, Translation
from .models.migrations import run_migrations
from .models.schemas import (
    HealthResponse, 
    DatabaseStatusResponse, 
    TranslateRequest, 
    TranslateResponse, 
    UserCreate, 
    UserLogin, 
    AuthResponse,
    TranslationResponse,
    TranslationListResponse
)
from .core.config import settings

app = FastAPI(
    title="Code Translation API",
    version="1.0.0",
    description="FastAPI backend for translating code between frameworks"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    """Run database migrations on startup"""
    try:
        from .models.database import create_database_engine
        engine = create_database_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        print("Database connection verified")
        # run_migrations()
    except Exception as e:
        print(f"Failed to run migrations: {e}")

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {"status": "healthy", "service": "code-translation-api"}

@app.get("/ready", response_model=HealthResponse)
async def readiness_check():
    return {"status": "ready", "service": "code-translation-api"}

@app.get("/db-status", response_model=DatabaseStatusResponse)
async def database_status(db: Session = Depends(get_db)):
    """Check database connectivity"""
    try:
        db.execute(text("SELECT 1"))
        
        version_result = db.execute(text("SELECT VERSION()"))
        mysql_version = version_result.scalar_one()
        
        return {
            "status": "connected", 
            "database": "mysql",
            "host": settings.db_host,
            "version": mysql_version
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database connection failed: {str(e)}")

@app.post("/api/translate", response_model=TranslateResponse)
async def translate_code(request: TranslateRequest, db: Session = Depends(get_db)):
    start_time = time.time()
    
    translated_code = f"""import jax
import jax.numpy as jnp

def forward(x, params):
    return jnp.relu(x @ params['W'])
"""
    
    duration_ms = int((time.time() - start_time) * 1000)
    run_id = str(uuid.uuid4())
    
    return TranslateResponse(
        translated=translated_code,
        detected_lang=request.source_lang or "Python (PyTorch)",
        target_lang=request.target_lang,
        model="gpt-4",
        prompt="base",
        params={"temperature": 0.7, "max_tokens": 2000},
        run_id=run_id,
        duration_ms=duration_ms
    )

@app.post("/api/auth/register", response_model=AuthResponse)
async def register_user(user_data: UserCreate, db: Session = Depends(get_db)):
    try:
        existing_user = db.query(User).filter(User.email == user_data.email).first()
        if existing_user:
            return AuthResponse(success=False, message="User already exists")
        
        new_user = User(
            email=user_data.email,
            api_key_hash=bcrypt.hash(user_data.api_key)
        )
        
        db.add(new_user)
        db.commit()
        db.refresh(new_user)
        
        return AuthResponse(
            success=True, 
            message="User registered successfully",
            user_id=new_user.id
        )
    except Exception as e:
        return AuthResponse(success=False, message=f"Registration failed: {str(e)}")

@app.post("/api/auth/login", response_model=AuthResponse)
async def login_user(login_data: UserLogin, db: Session = Depends(get_db)):
    try:
        user = db.query(User).filter(User.email == login_data.email).first()
        if not user:
            return AuthResponse(success=False, message="User not found")
        
        if bcrypt.verify(login_data.api_key, user.api_key_hash):
            return AuthResponse(
                success=True,
                message="Login successful",
                user_id=user.id
            )
        else:
            return AuthResponse(success=False, message="Invalid credentials")
    except Exception as e:
        return AuthResponse(success=False, message=f"Login failed: {str(e)}")

@app.get("/api/translations", response_model=TranslationListResponse)
async def get_translations(
    skip: int = 0, 
    limit: int = 100, 
    user_id: str = None,
    db: Session = Depends(get_db)
):
    query = db.query(Translation)
    if user_id:
        query = query.filter(Translation.user_id == user_id)
    
    total = query.count()
    translations = query.offset(skip).limit(limit).all()
    
    return TranslationListResponse(
        translations=translations,
        total=total,
        page=skip // limit + 1,
        per_page=limit
    )
