"""
Database Setup — SQLAlchemy ORM
--------------------------------
This file does two things:
1. Creates a connection to PostgreSQL (the engine)
2. Defines what our 'transactions' table looks like (the model)

Why SQLAlchemy?
- Write Python instead of raw SQL strings
- Protects against SQL injection by design
- Works with PostgreSQL, SQLite, MySQL — swap databases without rewriting logic
- Industry standard — knowing this helps in most Python backend jobs
"""

from sqlalchemy import (
    create_engine,
    Column,
    Integer,
    String,
    Float,
    Date,
    DateTime,
    Index,
)
from sqlalchemy.orm import DeclarativeBase, sessionmaker
from datetime import datetime
import os
from dotenv import load_dotenv

# Load .env file so os.getenv() can read our secrets
load_dotenv()

# ── Database Connection ────────────────────────────────────────────────────────

DATABASE_URL = os.getenv(
    'DATABASE_URL',
    'postgresql://bankuser:bankpass123@localhost:5432/bankagent'
    # The second argument is a fallback default if the env var isn't set.
    # Useful for running tests without a .env file.
)

# create_engine() sets up the connection pool to PostgreSQL.
# It does NOT connect immediately — it connects lazily when first needed.
#
# echo=False in production so SQL statements don't flood your logs.
# We'll use echo=True only when debugging.
engine = create_engine(
    DATABASE_URL,
    echo=False,
    # pool_size: number of persistent connections kept open
    # overflow: extra connections allowed under heavy load
    pool_size=5,
    max_overflow=10,
)

# SessionLocal is a factory — call it to get a new database session.
# Each session is one "unit of work" with the database.
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False)


# ── Base Class ─────────────────────────────────────────────────────────────────

class Base(DeclarativeBase):
    """
    All ORM models inherit from this base.
    It keeps track of all models so create_all() can find them.
    """
    pass


# ── Transaction Model ──────────────────────────────────────────────────────────

class Transaction(Base):
    """
    Represents one row in the 'transactions' table.

    Each Python attribute maps to one database column.
    When you do: txn = Transaction(date=..., amount=...)
    SQLAlchemy knows exactly which SQL columns to populate.

    Table design decisions:
    - amount is negative for spending, positive for income
      (one column is cleaner than separate debit/credit columns)
    - category is stored so we don't re-categorize every time we query
    - source_file tracks which uploaded file this came from
      (useful for deduplication and auditing)
    - created_at is automatic — we never set it manually
    """

    __tablename__ = 'transactions'

    # Primary key — auto-increments, we never set this manually
    id = Column(Integer, primary_key=True, autoincrement=True)

    # Core transaction fields
    date        = Column(Date,        nullable=False)
    description = Column(String(500), nullable=False, default='')
    amount      = Column(Float,       nullable=False)
    category    = Column(String(100), nullable=False, default='Other')

    # Optional fields — not all banks provide these
    balance     = Column(Float,       nullable=True)

    # Metadata — helps with debugging and deduplication
    source_file = Column(String(300), nullable=True)   # e.g. "january_hdfc.pdf"
    created_at  = Column(DateTime,   default=datetime.utcnow)

    # ── Indexes ────────────────────────────────────────────────────────────────
    # Without indexes, every query scans ALL rows.
    # With indexes, PostgreSQL can jump directly to matching rows.
    #
    # We add indexes on columns we will filter/sort by frequently:
    #   - date      → "show me January transactions"
    #   - category  → "show me all Food transactions"
    __table_args__ = (
        Index('ix_transactions_date',     'date'),
        Index('ix_transactions_category', 'category'),
    )

    def __repr__(self):
        """How this object looks when you print() it — helpful for debugging."""
        return (
            f"<Transaction("
            f"date={self.date}, "
            f"description='{self.description[:30]}', "
            f"amount={self.amount}, "
            f"category='{self.category}'"
            f")>"
        )

    def to_dict(self) -> dict:
        """
        Convert this model to a plain dictionary.

        Why needed?
        SQLAlchemy objects can't be directly serialized to JSON.
        FastAPI needs plain dicts/lists to send as API responses.
        The LLM needs plain dicts to include in prompts.
        """
        return {
            'id':          self.id,
            'date':        str(self.date),        # "2024-01-15"
            'description': self.description,
            'amount':      self.amount,
            'category':    self.category,
            'balance':     self.balance,
            'source_file': self.source_file,
        }


# ── Helper Functions ───────────────────────────────────────────────────────────

def create_tables():
    """
    Create all tables in the database if they don't already exist.

    Safe to call multiple times — it uses CREATE TABLE IF NOT EXISTS
    under the hood. Won't overwrite or delete existing data.

    Call this once at app startup.
    """
    Base.metadata.create_all(engine)
    print("Database tables created (or already exist).")


def get_session():
    """
    Provide a database session and guarantee it is closed after use.

    Usage in FastAPI:
        session: Session = Depends(get_session)

    Usage in plain Python:
        with get_session() as session:
            results = session.query(Transaction).all()

    Why use a context manager (with statement)?
    If an error occurs mid-way through a database operation,
    we need to ROLLBACK (undo) the incomplete changes.
    If everything succeeds, we COMMIT (save) the changes.
    The context manager handles both cases automatically.
    """
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()  # Undo any partial changes on error
        raise
    finally:
        session.close()     # Always release the connection back to the pool
