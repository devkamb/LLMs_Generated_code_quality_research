from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import text
from .models.database import get_db
from .models.migrations import run_migrations
from .models.schemas import HealthResponse, DatabaseStatusResponse
from .core.config import settings

app = FastAPI(title="Code Translation API", version="1.0.0")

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
        run_migrations()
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

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
