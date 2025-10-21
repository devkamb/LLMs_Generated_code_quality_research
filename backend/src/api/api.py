from fastapi import APIRouter

from .endpoints import auth, users, translate, translations

api_router = APIRouter()
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(translate.router, prefix="/translate", tags=["translate"])
api_router.include_router(translations.router, prefix="/translations", tags=["translations"])
