from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

from .models.schemas import HealthResponse
from .api.api import api_router

# Load environment variables from .env file
load_dotenv()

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

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return {"status": "healthy", "service": "code-translation-api"}

app.include_router(api_router, prefix="/api/v1")