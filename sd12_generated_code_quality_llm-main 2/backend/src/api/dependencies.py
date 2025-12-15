from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from jose import JWTError, jwt
from sqlalchemy.orm import Session
from .. import models
from ..models.database import get_db
from ..core.config import settings
from ..models import schemas

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/login")

def get_current_user(db: Session = Depends(get_db), token: str = Depends(oauth2_scheme)):
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        # Resolve settings attributes (snake_case in Settings) with fallbacks
        secret_key = getattr(settings, "secret_key", "dev-secret-key-change-in-production")
        algorithm = getattr(settings, "algorithm", "HS256")
        payload = jwt.decode(token, secret_key, algorithms=[algorithm])
        email: str = payload.get("sub")
        if email is None:
            raise credentials_exception
        token_data = schemas.TokenData(email=email)
    except JWTError:
        raise credentials_exception
    user = db.query(models.database.User).filter(models.database.User.email == token_data.email).first()
    if user is None:
        raise credentials_exception
    return user
