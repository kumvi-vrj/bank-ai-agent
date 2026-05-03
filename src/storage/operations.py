"""
Database Operations
--------------------
All the functions that read from and write to the transactions table.

Why separate from database.py?
database.py defines the structure (table schema, connection setup).
operations.py defines the behaviour (what you can do with the data).
This separation means if you ever switch databases, you only change
database.py — the operations logic stays the same.
"""

from sqlalchemy.orm import Session
from sqlalchemy import func, asc, desc, case
from datetime import date, datetime
from typing import List, Dict, Optional
import logging

from .database import Transaction

logger = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# WRITE operations
# ══════════════════════════════════════════════════════════════════════════════

def save_transactions(
    session: Session,
    transactions: List[Dict],
    source_file: str = ''
) -> Dict:
    """
    Save a list of parsed transaction dicts to the database.

    Handles duplicates — if the same transaction already exists,
    skip it rather than saving it twice.

    Why check for duplicates?
    If someone uploads the same bank statement twice by mistake,
    you'd end up with every transaction counted twice. That would
    completely break the spending analysis.

    Returns a summary of what was saved vs skipped.
    """
    saved_count   = 0
    skipped_count = 0

    for txn_data in transactions:

        # ── Duplicate Check ────────────────────────────────────────────────
        # A transaction is considered a duplicate if it has the same:
        # date + description + amount
        # This combination is almost always unique in real bank statements.
        existing = session.query(Transaction).filter(
            Transaction.date        == txn_data['date'],
            Transaction.description == txn_data['description'],
            Transaction.amount      == txn_data['amount'],
        ).first()

        if existing:
            logger.debug(
                f"Skipping duplicate: {txn_data['date']} "
                f"'{txn_data['description']}' {txn_data['amount']}"
            )
            skipped_count += 1
            continue

        # ── Create and Save ────────────────────────────────────────────────
        # Convert date string "2024-01-15" to a Python date object.
        # PostgreSQL accepts strings, but SQLite (used in tests) requires
        # a real date object. Converting here makes the code portable.
        raw_date = txn_data['date']
        if isinstance(raw_date, str):
            raw_date = datetime.strptime(raw_date, '%Y-%m-%d').date()

        txn = Transaction(
            date        = raw_date,
            description = txn_data['description'],
            amount      = txn_data['amount'],
            category    = txn_data.get('category', 'Other'),
            balance     = txn_data.get('balance'),
            source_file = source_file,
        )
        session.add(txn)
        saved_count += 1

    # Commit once after all rows — much faster than committing per row.
    # Why? Each commit is a round-trip to the database. Batching them
    # into one commit is 10-100x faster for large files.
    session.commit()

    logger.info(f"Saved {saved_count} transactions, skipped {skipped_count} duplicates")

    return {
        'saved':   saved_count,
        'skipped': skipped_count,
        'total':   len(transactions),
    }


# ══════════════════════════════════════════════════════════════════════════════
# READ operations
# ══════════════════════════════════════════════════════════════════════════════

def get_all_transactions(
    session:    Session,
    start_date: Optional[str] = None,
    end_date:   Optional[str] = None,
    category:   Optional[str] = None,
    limit:      int = 500,
) -> List[Dict]:
    """
    Fetch transactions from the database as a list of dicts.

    Supports optional filtering by date range and category.
    Always returns newest transactions first.

    Why return dicts instead of Transaction objects?
    Transaction objects are SQLAlchemy-specific. Outside this module,
    we want plain Python dicts that work with JSON, the LLM, and the API.
    The to_dict() method on our model handles the conversion.

    Why a limit?
    Claude's context window has a token limit. Sending 2000 transactions
    would cost a lot and potentially exceed limits. 500 is a safe default
    that covers most use cases.
    """
    query = session.query(Transaction)

    # Apply optional filters
    if start_date:
        query = query.filter(Transaction.date >= start_date)
    if end_date:
        query = query.filter(Transaction.date <= end_date)
    if category:
        query = query.filter(Transaction.category == category)

    # Newest first, with a limit
    transactions = query.order_by(desc(Transaction.date)).limit(limit).all()

    return [t.to_dict() for t in transactions]


def get_spending_summary(
    session:    Session,
    start_date: Optional[str] = None,
    end_date:   Optional[str] = None,
) -> Dict:
    """
    Summarize spending by category — total amount and count per category.

    This is the key data we send to Claude for analysis.
    Instead of sending 500 raw transactions, we send a compact summary:
    {
        "Food & Dining":  {"total_spent": 4500.0, "count": 18},
        "Transport":      {"total_spent": 1200.0, "count": 9},
        ...
    }

    Why aggregate in the database instead of Python?
    The database does aggregation much faster than Python loops,
    especially as data grows. This is what SQL was built for.
    GROUP BY + SUM in SQL is orders of magnitude faster than
    a Python for-loop for large datasets.
    """
    query = session.query(
        Transaction.category,
        func.sum(Transaction.amount).label('total'),
        func.count(Transaction.id).label('count'),
    )

    # Apply optional date filters
    if start_date:
        query = query.filter(Transaction.date >= start_date)
    if end_date:
        query = query.filter(Transaction.date <= end_date)

    # Group by category — this is the SQL GROUP BY clause
    results = query.group_by(Transaction.category).all()

    # Format into a clean dict
    summary = {}
    for row in results:
        summary[row.category] = {
            'total_spent': round(abs(row.total), 2),  # Always positive for display
            'net_amount':  round(row.total, 2),        # Actual sign (negative = spent)
            'count':       row.count,
        }

    return summary


def get_monthly_summary(session: Session) -> List[Dict]:
    """
    Summarize spending month by month.

    Returns a list like:
    [
        {"month": "2024-01", "total_spent": 18000.0, "total_income": 50000.0},
        {"month": "2024-02", "total_spent": 15000.0, "total_income": 50000.0},
    ]

    Why is this useful?
    The LLM can use this to answer questions like:
    "Which month did I spend the most?" or
    "Is my spending going up or down over time?"
    """
    # Extract year-month from date, group by it
    # func.to_char is PostgreSQL-specific for date formatting
    results = session.query(
        func.to_char(Transaction.date, 'YYYY-MM').label('month'),
        func.sum(
            # Only sum negative amounts (spending)
            case((Transaction.amount < 0, Transaction.amount), else_=0)
        ).label('total_spent'),
        func.sum(
            # Only sum positive amounts (income)
            case((Transaction.amount > 0, Transaction.amount), else_=0)
        ).label('total_income'),
        func.count(Transaction.id).label('count'),
    ).group_by('month').order_by(asc('month')).all()

    return [
        {
            'month':        row.month,
            'total_spent':  round(abs(row.total_spent or 0), 2),
            'total_income': round(row.total_income or 0, 2),
            'count':        row.count,
        }
        for row in results
    ]


def get_top_merchants(session: Session, limit: int = 10) -> List[Dict]:
    """
    Find the merchants/descriptions you spend the most money on.

    Returns top N merchants by total amount spent:
    [
        {"description": "SWIGGY", "total_spent": 4200.0, "count": 14},
        {"description": "AMAZON", "total_spent": 3800.0, "count": 6},
        ...
    ]

    Useful for answering: "Where is most of my money going?"
    """
    results = session.query(
        Transaction.description,
        func.sum(Transaction.amount).label('total'),
        func.count(Transaction.id).label('count'),
    ).filter(
        Transaction.amount < 0   # Only spending, not income
    ).group_by(
        Transaction.description
    ).order_by(
        asc('total')             # Most negative = highest spending
    ).limit(limit).all()

    return [
        {
            'description': row.description,
            'total_spent': round(abs(row.total), 2),
            'count':       row.count,
        }
        for row in results
    ]


def get_stats(session: Session) -> Dict:
    """
    High-level statistics — one quick overview of all the data.

    Used for:
    - The dashboard header in the UI
    - Giving the LLM overall context before diving into details
    """
    total_transactions = session.query(func.count(Transaction.id)).scalar() or 0
    total_spent   = session.query(func.sum(Transaction.amount)).filter(Transaction.amount < 0).scalar() or 0
    total_income  = session.query(func.sum(Transaction.amount)).filter(Transaction.amount > 0).scalar() or 0
    earliest_date = session.query(func.min(Transaction.date)).scalar()
    latest_date   = session.query(func.max(Transaction.date)).scalar()

    return {
        'total_transactions': total_transactions,
        'total_spent':        round(abs(total_spent), 2),
        'total_income':       round(total_income, 2),
        'net_savings':        round(total_income + total_spent, 2),  # income - spending
        'date_range': {
            'from': str(earliest_date) if earliest_date else None,
            'to':   str(latest_date)   if latest_date   else None,
        },
    }
