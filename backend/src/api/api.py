from fastapi import APIRouter


from .endpoints import auth, users, generate, translations, organizations, projects, notifications

api_router = APIRouter()
api_router.include_router(auth.router, prefix="/auth", tags=["auth"])
api_router.include_router(users.router, prefix="/users", tags=["users"])
api_router.include_router(generate.router, prefix="/generate", tags=["generate"])
api_router.include_router(translations.router, prefix="/translations", tags=["translations"])
api_router.include_router(organizations.router, prefix="/organizations", tags=["organizations"])
api_router.include_router(projects.router, prefix="/projects", tags=["projects"])
api_router.include_router(notifications.router, prefix="/notifications", tags=["notifications"])
