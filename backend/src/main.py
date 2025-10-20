from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .models.schemas import HealthResponse
from .api.api import api_router
from backend.src.api.routes import eval_preview, model_summary, code_quality_feedback

app = FastAPI(
    title="Code Translation API",
    version="1.0.0",
    description="FastAPI backend for translating code between frameworks"
)

# add deployed frontend url
app.add_middleware(
    CORSMiddleware,
    allow_origins=["https://code-translation-frontend-283805296028.us-central1.run.app", "http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(eval_preview.router, prefix="/api", tags=["evaluation"])
app.include_router(model_summary.router, prefix="/api", tags=["Model Summary"])
app.include_router(code_quality_feedback.router, prefix="/api", tags=["Code Quality"])


@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {"status": "healthy", "service": "code-translation-api"}

app.include_router(api_router, prefix="/api/v1")

"""
@app.post("/api/translate", response_model=TranslateResponse)
async def translate_code(request: TranslateRequest, db: Session = Depends(get_db)):
    start_time = time.time()
   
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
"""