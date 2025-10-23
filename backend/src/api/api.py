from fastapi import APIRouter

from backend.src.api.endpoints import translations

from .endpoints import auth, users, generate

api_router = APIRouter()
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(generate.router, prefix="/generate", tags=["generate"])
api_router.include_router(translations.router, prefix="/translations", tags=["translations"])
