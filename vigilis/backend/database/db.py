"""
Database Connection and Session Management
"""
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from contextlib import contextmanager
import yaml
from pathlib import Path
from typing import Generator
from .models import Base


# Load config
with open("config.yaml", 'r') as f:
    config = yaml.safe_load(f)

# Database configuration
db_type = config['database']['type']

if db_type == 'sqlite':
    db_path = config['database']['sqlite']['path']
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    DATABASE_URL = f"sqlite:///{db_path}"
    engine_kwargs = {"connect_args": {"check_same_thread": False}}
    
elif db_type == 'postgresql':
    pg_config = config['database']['postgresql']
    DATABASE_URL = (
        f"postgresql://{pg_config['username']}:{pg_config['password']}"
        f"@{pg_config['host']}:{pg_config['port']}/{pg_config['database']}"
    )
    engine_kwargs = {}
else:
    raise ValueError(f"Unsupported database type: {db_type}")

# Create engine
engine = create_engine(DATABASE_URL, **engine_kwargs)

# Create session factory
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db():
    """Initialize database (create tables)."""
    Base.metadata.create_all(bind=engine)
    print(f"Database initialized: {DATABASE_URL}")


def close_db():
    """Close database connections."""
    engine.dispose()
    print("Database connections closed")


def get_db() -> Generator[Session, None, None]:
    """
    Get database session.
    Use as dependency in FastAPI routes.
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_context():
    """
    Get database session as context manager.
    Use in non-FastAPI code.
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


if __name__ == "__main__":
    # Initialize database
    init_db()
    print("Database tables created successfully")