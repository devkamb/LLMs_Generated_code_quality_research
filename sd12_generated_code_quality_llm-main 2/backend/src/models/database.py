from sqlalchemy import create_engine, Column, String, DateTime, Text, JSON, ForeignKey, Boolean, Integer, text, Float
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship
import uuid
from datetime import datetime
import os
from typing import Generator
from ..core.config import settings

Base = declarative_base()

class User(Base):
    """User model for authentication and tracking translations.

    Note: The original migration created a column named `cli_api_key_hash`, but the live
    database (Cloud SQL) uses `api_key_hash`. We expose it directly as `api_key_hash` now.
    """
    __tablename__ = "users"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    full_name = Column(String(255), nullable=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    # Column is NOT NULL in live DB; provide both Python and server defaults so inserts always supply a value.
    api_key_hash = Column("api_key_hash", String(255), nullable=False, default="", server_default="")
    is_active = Column(Boolean, default=True)
    
    # User tier and rate limiting
    tier = Column(String(50), default="free", nullable=False)  # "free", "premium", or "pro"
    translations_today = Column(Integer, default=0, nullable=False)
    last_reset_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    folder_translations_today = Column(Integer, default=0, nullable=False)
    last_folder_reset_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    repo_translations_today = Column(Integer, default=0, nullable=False)
    last_repo_reset_date = Column(DateTime, default=datetime.utcnow, nullable=False)
    
    last_login = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationship to translations
    translations = relationship("Translation", back_populates="user", cascade="all, delete-orphan")
    owned_organizations = relationship("Organization", back_populates="owner", foreign_keys="Organization.owner_id")
    organization_memberships = relationship("OrganizationMember", back_populates="user", cascade="all, delete-orphan")


class PasswordReset(Base):
    """Password reset tokens with 6-digit PIN codes."""
    __tablename__ = "password_resets"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    email = Column(String(255), nullable=False, index=True)
    pin_code = Column(String(6), nullable=False)  # 6-digit PIN
    used = Column(Boolean, default=False)  # Changed from is_used to used
    expires_at = Column(DateTime, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationship to user
    user = relationship("User")


class Translation(Base):
    """Translation model for storing code translation requests and results."""
    __tablename__ = "translations"
    
    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    user_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    project_id = Column(String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=True)
    batch_id = Column(String(36), nullable=True, index=True)  # Groups batch translations together
    
    # Translation data
    source_code = Column(Text, nullable=False)
    source_lang = Column(String(100))
    target_lang = Column(String(100), nullable=False)
    translated_code = Column(Text)
    
    # Model details
    model_used = Column(String(100))
    temperature = Column(Float)
    prompt_template = Column(String(100))
    run_id = Column(String(100))
    duration_ms = Column(Integer)
    
    # metadata
    params = Column(JSON, nullable=True)
    status = Column(String(50), default="completed")
    error_message = Column(Text, nullable=True)
    
    # Possible Metrics
    loc_difference = Column(Integer, nullable=True)
    levenshtein_similarity = Column(String(50), nullable=True)
    cyclomatic_complexity = Column(Integer, nullable=True)
    readability_score = Column(String(50), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)
    
    # Relationships
    user = relationship("User", back_populates="translations")
    project = relationship("Project", back_populates="translations")


class Organization(Base):
    """Organization model for team/company accounts."""
    __tablename__ = "organizations"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String(255), nullable=False)
    slug = Column(String(255), unique=True, nullable=False, index=True)
    owner_id = Column(String(36), ForeignKey("users.id"), nullable=False)
    billing_email = Column(String(255), nullable=True)
    stripe_customer_id = Column(String(255), nullable=True, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    owner = relationship("User", back_populates="owned_organizations", foreign_keys=[owner_id])
    members = relationship("OrganizationMember", back_populates="organization", cascade="all, delete-orphan")
    projects = relationship("Project", back_populates="organization", cascade="all, delete-orphan")
    invites = relationship("OrganizationInvite", back_populates="organization", cascade="all, delete-orphan")

class OrganizationMember(Base):
    """Junction table for user-organization membership with roles."""
    __tablename__ = "organization_members"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    organization_id = Column(String(36), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False)
    user_id = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(50), nullable=False, default="member")
    invited_at = Column(DateTime, default=datetime.utcnow)
    accepted_at = Column(DateTime, nullable=True)

    # Relationships
    user = relationship("User", back_populates="organization_memberships")
    organization = relationship("Organization", back_populates="members")

class Project(Base):
    """Project model for organizing translations within an organization."""
    __tablename__ = "projects"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    organization_id = Column(String(36), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)
    default_source_lang = Column(String(100), nullable=True)
    default_target_lang = Column(String(100), nullable=True)
    is_archived = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    # Relationships
    organization = relationship("Organization", back_populates="projects")
    translations = relationship("Translation", back_populates="project")


class OrganizationInvite(Base):
    __tablename__ = "organization_invites"

    id = Column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    organization_id = Column(String(36), ForeignKey("organizations.id", ondelete="CASCADE"), nullable=False)
    code = Column(String(255), unique=True, nullable=False, index=True)
    created_by = Column(String(36), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    role = Column(String(50), nullable=False, default="member")
    max_uses = Column(Integer, nullable=True)
    uses = Column(Integer, default=0, nullable=False)
    expires_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    # Relationships
    organization = relationship("Organization", back_populates="invites")
    creator = relationship("User")

def create_database_engine():
    """Create SQLAlchemy engine with connection pooling.
    
    Returns:
        SQLAlchemy Engine: Configured database engine
    """
    database_url = settings.database_url_computed
    
    engine = create_engine(
        database_url,
        echo=settings.sql_debug,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,
        pool_recycle=3600,
    )
    
    return engine

def get_session_maker():
    """Get SQLAlchemy session maker"""
    engine = create_database_engine()
    return sessionmaker(autocommit=False, autoflush=False, bind=engine)

def get_db() -> Generator:
    """FastAPI dependency for database sessions.
    
    Yields:
        Session: SQLAlchemy database session
    """
    SessionLocal = get_session_maker()
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def create_tables():
    """Initialize database tables if they don't exist."""
    try:
        engine = create_database_engine()
        
        # Test connection first
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        
        # Create tables
        Base.metadata.create_all(bind=engine)
        print("Database tables created successfully")
        
    except Exception as e:
        print(f"Database error: {e}")
        raise
