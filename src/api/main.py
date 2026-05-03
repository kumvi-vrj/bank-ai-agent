"""
FastAPI Application — Bank AI Agent
-------------------------------------
This file is the entry point for the REST API.

Why FastAPI?
- Auto-generates interactive docs at /docs (Swagger UI)
- Validates request/response shapes automatically
- Much faster than Flask for async workloads
- Native Python type hints everywhere

How requests flow through this app:
  HTTP Request
      ↓
  FastAPI router (matches URL + method)
      ↓
  Endpoint function (validates inputs)
      ↓
  Business logic (parsers, LLM, database)
      ↓
  HTTP Response (auto-serialized to JSON)
"""

import os
import uuid
import logging
import tempfile
from typing import Optional, List

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy.orm import Session

# Prometheus monitoring (optional — graceful if not available)
try:
    from prometheus_fastapi_instrumentator import Instrumentator
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

from src.storage.database import create_tables, get_session
from src.storage.operations import (
    save_transactions,
    get_all_transactions,
    get_spending_summary,
    get_stats,
    get_top_merchants,
)
from src.parsers.csv_parser import parse_csv_statement
from src.parsers.pdf_parser import parse_pdf_statement
from src.parsers.categorizer import categorize_transactions
from src.llm.analyzer import generate_spending_report, answer_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# ── App Setup ──────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Bank AI Agent",
    description="Upload bank statements and ask questions about your spending using AI",
    version="1.0.0",
)

# CORS — allows the Streamlit frontend (running on a different port) to call this API
# In production you'd restrict this to specific origins
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Allow all origins for development
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus Metrics ─────────────────────────────────────────────────────────
# This auto-instruments all endpoints — request count, latency, etc.
# The /metrics endpoint is then scraped by Prometheus

if PROMETHEUS_AVAILABLE:
    Instrumentator().instrument(app).expose(app)

# ── In-memory conversation store ───────────────────────────────────────────────
# Why in-memory? Simple to start. In production, use Redis so multiple
# API instances can share conversation state.
#
# Key: session_id (UUID string)
# Value: list of {"role": "user/assistant", "content": "..."} dicts

conversation_store: dict = {}


# ── Database dependency ────────────────────────────────────────────────────────
# FastAPI's Depends() system — every endpoint that needs a DB session
# gets one automatically. The session is closed after the request.

def get_db():
    """
    Dependency that provides a database session.

    Why use yield instead of return?
    yield pauses this function after giving the session to the endpoint.
    After the endpoint finishes, execution resumes here — allowing cleanup.
    This guarantees the session is always closed, even if the endpoint crashes.

    Why call get_session() directly instead of wrapping in 'with'?
    get_session() is itself a generator function (uses yield internally).
    FastAPI's Depends system knows how to drive a generator — it calls next()
    to get the session, then throws GeneratorExit to trigger cleanup.
    We just delegate to it here.
    """
    yield from get_session()


# ── Startup event ──────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup():
    """Run when the server starts. Creates DB tables if they don't exist."""
    logger.info("Starting Bank AI Agent API...")
    create_tables()
    logger.info("Database tables ready")


# ══════════════════════════════════════════════════════════════════════════════
# Request / Response Models
# ══════════════════════════════════════════════════════════════════════════════
# Pydantic models define the shape of JSON requests and responses.
# FastAPI uses them to validate input and serialize output automatically.

class AskRequest(BaseModel):
    """Request body for the /ask endpoint."""
    question: str
    session_id: Optional[str] = None  # None = start a new conversation


class AskResponse(BaseModel):
    """Response from the /ask endpoint."""
    answer: str
    session_id: str  # Client uses this in future requests to continue the conversation


class UploadResponse(BaseModel):
    """Response after uploading a bank statement."""
    message: str
    filename: str
    saved: int
    skipped: int
    total: int


class TransactionOut(BaseModel):
    """A single transaction in API responses."""
    id: int
    date: str
    description: str
    amount: float
    category: str
    balance: Optional[float]
    source_file: Optional[str]


# ══════════════════════════════════════════════════════════════════════════════
# Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health")
def health_check():
    """
    Health check endpoint.

    Why do we need this?
    Kubernetes and load balancers ping this to know if the service is alive.
    If it returns anything other than 200, the container gets restarted.
    Keep this simple — just confirm the app is running.
    """
    return {"status": "healthy", "service": "bank-ai-agent"}


@app.post("/upload", response_model=UploadResponse)
async def upload_statement(
    file: UploadFile = File(...),        # The uploaded file
    db: Session = Depends(get_db),       # DB session injected automatically
):
    """
    Upload a bank statement (CSV or PDF).

    What happens here:
    1. Save the uploaded file to a temp location (we need a real path for parsers)
    2. Detect file type from extension
    3. Parse transactions using the appropriate parser
    4. Categorize each transaction
    5. Save to database (duplicates are skipped automatically)
    6. Return summary of what was saved

    Why temp file?
    Uploaded files come as bytes streams. Our parsers (pdfplumber, pandas)
    need a file path on disk. We write to /tmp, parse, then delete.
    """
    filename = file.filename or "unknown"
    ext = filename.lower().split('.')[-1]

    if ext not in ('csv', 'pdf'):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: .{ext}. Please upload a CSV or PDF."
        )

    # Write uploaded file to a temp file on disk
    # delete=False because Windows can't read an open temp file; we delete manually
    suffix = f".{ext}"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        content = await file.read()
        tmp.write(content)
        tmp_path = tmp.name

    try:
        # Parse based on file type
        logger.info(f"Parsing {ext.upper()} file: {filename}")
        if ext == 'csv':
            transactions = parse_csv_statement(tmp_path)
        else:
            transactions = parse_pdf_statement(tmp_path)

        if not transactions:
            raise HTTPException(
                status_code=422,
                detail="No transactions found in the file. Check the format."
            )

        # Add categories
        categorize_transactions(transactions)

        # Save to database
        result = save_transactions(db, transactions, source_file=filename)
        logger.info(f"Saved {result['saved']} transactions from {filename}")

        return UploadResponse(
            message="File processed successfully",
            filename=filename,
            saved=result['saved'],
            skipped=result['skipped'],
            total=result['total'],
        )

    except HTTPException:
        raise  # Re-raise our own HTTP errors as-is

    except Exception as e:
        logger.error(f"Failed to process {filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    finally:
        # Always clean up the temp file
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)


@app.get("/report")
def get_report(
    db: Session = Depends(get_db),
    start_date: Optional[str] = Query(None, description="Filter from date (YYYY-MM-DD)"),
    end_date:   Optional[str] = Query(None, description="Filter to date (YYYY-MM-DD)"),
):
    """
    Generate a full AI spending report.

    The LLM reads your transaction data and writes a structured report with:
    - Executive summary
    - Top spending categories
    - Spending patterns
    - Areas of concern
    - What you're doing well
    - 3 actionable recommendations

    Query params allow date filtering:
    GET /report?start_date=2024-01-01&end_date=2024-01-31
    """
    transactions   = get_all_transactions(db, start_date=start_date, end_date=end_date)
    spending_summary = get_spending_summary(db, start_date=start_date, end_date=end_date)
    stats          = get_stats(db)

    if not transactions:
        raise HTTPException(
            status_code=404,
            detail="No transactions found. Upload a bank statement first."
        )

    report = generate_spending_report(transactions, spending_summary, stats)
    return {"report": report, "transaction_count": len(transactions)}


@app.post("/ask", response_model=AskResponse)
def ask_question(
    body: AskRequest,
    db: Session = Depends(get_db),
):
    """
    Ask a natural language question about your spending.

    Supports multi-turn conversations — follow-up questions work because
    we store conversation history on the server keyed by session_id.

    First call: don't send session_id (or send null) → get a new session_id back
    Follow-up:  send the same session_id → LLM remembers previous answers

    Example flow:
        POST /ask {"question": "How much did I spend on food?"}
        → {"answer": "Rs 1,280 on food", "session_id": "abc-123"}

        POST /ask {"question": "Which was most expensive?", "session_id": "abc-123"}
        → {"answer": "KFC at Rs 450", "session_id": "abc-123"}
    """
    transactions     = get_all_transactions(db)
    spending_summary = get_spending_summary(db)
    stats            = get_stats(db)

    if not transactions:
        raise HTTPException(
            status_code=404,
            detail="No transactions found. Upload a bank statement first."
        )

    # Get or create session
    session_id = body.session_id or str(uuid.uuid4())
    history    = conversation_store.get(session_id, [])

    answer, updated_history = answer_question(
        question             = body.question,
        transactions         = transactions,
        spending_summary     = spending_summary,
        stats                = stats,
        conversation_history = history,
    )

    # Save updated history (capped at 20 messages to prevent unbounded growth)
    conversation_store[session_id] = updated_history[-20:]

    return AskResponse(answer=answer, session_id=session_id)


@app.get("/transactions", response_model=List[TransactionOut])
def list_transactions(
    db:         Session      = Depends(get_db),
    category:   Optional[str] = Query(None),
    start_date: Optional[str] = Query(None),
    end_date:   Optional[str] = Query(None),
    limit:      int           = Query(100, ge=1, le=1000),
):
    """
    List transactions with optional filters.

    Examples:
        GET /transactions                              → last 100
        GET /transactions?category=Food+%26+Dining   → food only
        GET /transactions?start_date=2024-01-01&end_date=2024-01-31
        GET /transactions?limit=500
    """
    return get_all_transactions(
        db,
        category=category,
        start_date=start_date,
        end_date=end_date,
        limit=limit,
    )


@app.get("/summary")
def get_summary(
    db:         Session      = Depends(get_db),
    start_date: Optional[str] = Query(None),
    end_date:   Optional[str] = Query(None),
):
    """
    Get spending summary grouped by category + overall stats.
    Used by the frontend to draw pie charts and stats cards.
    """
    spending_summary = get_spending_summary(db, start_date=start_date, end_date=end_date)
    stats            = get_stats(db)
    top_merchants    = get_top_merchants(db, limit=5)

    return {
        "stats":           stats,
        "by_category":     spending_summary,
        "top_merchants":   top_merchants,
    }


@app.delete("/conversations/{session_id}")
def clear_conversation(session_id: str):
    """
    Clear conversation history for a session.
    Useful when the user wants to start a fresh conversation.
    """
    if session_id in conversation_store:
        del conversation_store[session_id]
        return {"message": f"Conversation {session_id} cleared"}
    raise HTTPException(status_code=404, detail="Session not found")
