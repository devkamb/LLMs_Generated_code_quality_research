from passlib.context import CryptContext
from datetime import datetime, timedelta
from typing import Optional
from jose import JWTError, jwt
from .config import settings

"""Password hashing utilities.

We now use only `pbkdf2_sha256` for portability (pure Python, no 72-byte limit like bcrypt).
If you later reintroduce bcrypt, add it to `schemes` and keep pbkdf2 as fallback.
"""
pwd_context = CryptContext(
    schemes=["pbkdf2_sha256"],
    default="pbkdf2_sha256",
    deprecated="auto",
)


def verify_password(plain_password: str, hashed_password: str) -> bool:
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password: str) -> str:
    # pbkdf2_sha256 has no 72-byte limitation; just hash directly.
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: Optional[timedelta] = None):
    """Create a JWT access token.

    Handles mismatch between attribute names defined in Settings (snake_case) and the
    uppercase names previously referenced here. Uses getattr with fallbacks.
    """
    to_encode = data.copy()

    # Resolve expiry minutes; fallback to 30 if missing
    expire_minutes = getattr(settings, "access_token_expire_minutes", 30)
    if expires_delta is None:
        expires_delta = timedelta(minutes=expire_minutes)
    expire = datetime.utcnow() + expires_delta
    to_encode.update({"exp": expire})

    # Resolve secret key & algorithm (snake_case in settings)
    secret_key = getattr(settings, "secret_key", "dev-secret-key-change-in-production")
    algorithm = getattr(settings, "algorithm", "HS256")

    encoded_jwt = jwt.encode(to_encode, secret_key, algorithm=algorithm)
    return encoded_jwt
