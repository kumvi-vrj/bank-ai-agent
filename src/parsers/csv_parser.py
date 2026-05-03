"""
CSV Bank Statement Parser
--------------------------
Reads CSV bank statement files and converts them into a standard
list of transaction dictionaries.

Why a standard format?
Every bank exports CSV with different column names. HDFC uses "Narration",
ICICI uses "Description", Axis uses "Particulars". By normalizing everything
into the same shape here, the rest of the app (database, LLM, UI) never
has to worry about which bank the file came from.

Output format every transaction will follow:
{
    "date":        "2024-01-15",   # ISO format string, always
    "description": "SWIGGY ORDER", # cleaned string
    "amount":      -450.0,         # negative = spending, positive = income
    "balance":     12000.0         # account balance after transaction (or None)
}
"""

import pandas as pd
from datetime import datetime, date
from typing import List, Dict, Optional
import logging

# Why logging instead of print()?
# print() is fine for scripts. In a real app running inside Docker/K8s,
# logs are captured by monitoring systems. logging lets you set levels
# (DEBUG, INFO, WARNING, ERROR) and filter them without changing code.
logger = logging.getLogger(__name__)


# ── Column Name Mapping ────────────────────────────────────────────────────────
# Different banks use different names for the same concept.
# We map ALL known variants to our standard internal names.
# To support a new bank, just add its column names here — no other code changes.

DATE_COLUMNS = [
    'date', 'transaction date', 'trans date', 'value date',
    'posting date', 'txn date', 'tran date',
]

DESCRIPTION_COLUMNS = [
    'description', 'narration', 'particulars', 'details',
    'transaction details', 'remarks', 'transaction remarks',
    'transaction narration', 'transaction description', 'memo',
]

DEBIT_COLUMNS = [
    'debit', 'withdrawal', 'withdrawal amt', 'debit amount',
    'dr', 'dr amount', 'withdrawal amount',
]

CREDIT_COLUMNS = [
    'credit', 'deposit', 'deposit amt', 'credit amount',
    'cr', 'cr amount', 'deposit amount',
]

AMOUNT_COLUMNS = [
    'amount', 'transaction amount', 'txn amount', 'tran amount',
]

BALANCE_COLUMNS = [
    'balance', 'closing balance', 'available balance',
    'running balance', 'ledger balance',
]


def _find_column(df_columns: List[str], candidates: List[str]) -> str | None:
    """
    Search df columns (lowercased) for the first match from candidates list.
    Returns the ORIGINAL column name (not lowercased) so pandas can use it.

    Why lowercase comparison?
    'Date' vs 'date' vs 'DATE' — all mean the same thing.
    Lowercasing both sides before comparing avoids case-sensitivity bugs.
    """
    lower_map = {col.strip().lower(): col for col in df_columns}
    for candidate in candidates:
        if candidate.lower() in lower_map:
            return lower_map[candidate.lower()]
    return None


def _parse_date(value: str) -> Optional[date]:
    """
    Try multiple date formats until one works.

    Why try multiple formats?
    DD/MM/YYYY is common in India. MM/DD/YYYY is used in the US.
    DD-MM-YYYY, DD MMM YYYY, YYYY-MM-DD are all real-world formats
    seen in bank exports. We try them all rather than hardcoding one.
    """
    if not value or str(value).strip() in ('', 'nan', 'None'):
        return None

    value = str(value).strip()

    formats = [
        '%d/%m/%Y',   # 15/01/2024  — most Indian banks
        '%d-%m-%Y',   # 15-01-2024
        '%Y-%m-%d',   # 2024-01-15  — ISO format
        '%d/%m/%y',   # 15/01/24    — 2-digit year
        '%d-%m-%y',   # 15-01-24
        '%d %b %Y',   # 15 Jan 2024
        '%d %B %Y',   # 15 January 2024
        '%b %d, %Y',  # Jan 15, 2024
        '%m/%d/%Y',   # 01/15/2024  — US format
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue

    logger.warning(f"Could not parse date: '{value}' — skipping row")
    return None


def _parse_amount(value) -> Optional[float]:
    """
    Convert messy amount strings to float.

    Handles:
    - '1,234.56'  (comma thousand separator)
    - '1234.56'
    - '(450.00)'  (accounting negative — parentheses mean negative)
    - '-450.00'
    - ''  or  '-'  or  'N/A'  (missing values)
    """
    if value is None:
        return None

    value = str(value).strip()

    if value in ('', '-', 'N/A', 'n/a', 'nan', 'None'):
        return None

    # Accounting format: (450.00) means -450.00
    is_negative = False
    if value.startswith('(') and value.endswith(')'):
        is_negative = True
        value = value[1:-1]

    # Remove currency symbols and comma separators
    value = value.replace(',', '').replace('$', '').replace('₹', '').replace('Rs', '').strip()

    try:
        result = float(value)
        return -abs(result) if is_negative else result
    except ValueError:
        logger.warning(f"Could not parse amount: '{value}'")
        return None


def _detect_header_row(filepath: str) -> int:
    """
    Some bank CSVs have metadata rows at the top before the actual headers.

    Example (HDFC):
        Row 0: "Account No : 1234567890"
        Row 1: "Statement From : 01/01/2024 To 31/01/2024"
        Row 2: Date, Narration, Value Dt, ...   <-- actual header

    We scan the first 10 rows and return the index of the one
    that contains the most date/description/amount-like column names.

    Why not just skip_rows=2?
    Because different exports from the same bank might have different
    numbers of metadata rows. Auto-detection is more robust.
    """
    all_candidates = (
        DATE_COLUMNS + DESCRIPTION_COLUMNS +
        DEBIT_COLUMNS + CREDIT_COLUMNS +
        AMOUNT_COLUMNS + BALANCE_COLUMNS
    )

    best_row = 0
    best_score = 0

    try:
        # Read raw without assuming any header
        raw = pd.read_csv(filepath, header=None, nrows=10, dtype=str)
        for i, row in raw.iterrows():
            score = sum(
                1 for cell in row
                if isinstance(cell, str) and cell.strip().lower() in all_candidates
            )
            if score > best_score:
                best_score = score
                best_row = i
    except Exception:
        pass  # If detection fails, assume row 0

    return best_row


def parse_csv_statement(filepath: str) -> List[Dict]:
    """
    Main entry point — parse a CSV bank statement file.

    Returns a list of transaction dicts in our standard format.
    Skips rows it cannot parse rather than crashing.

    Why skip instead of crash?
    Real bank CSVs often have footer rows like:
    "Opening Balance: 5000"  or  "Total Debits: 12000"
    These aren't transactions. Skipping bad rows is safer than failing
    the entire file because of 2 summary rows.
    """
    logger.info(f"Parsing CSV: {filepath}")

    # Step 1: Auto-detect where the actual header row is
    header_row = _detect_header_row(filepath)
    logger.info(f"Detected header at row {header_row}")

    # Step 2: Read CSV with the correct header row
    try:
        df = pd.read_csv(
            filepath,
            header=header_row,
            dtype=str,          # Read everything as string first — we parse manually
            skip_blank_lines=True,
        )
    except Exception as e:
        raise ValueError(f"Could not read CSV file '{filepath}': {e}")

    # Step 3: Clean column names (strip whitespace)
    df.columns = [str(c).strip() for c in df.columns]
    logger.info(f"Columns found: {df.columns.tolist()}")

    # Step 4: Find our standard columns in whatever names this bank uses
    date_col   = _find_column(df.columns, DATE_COLUMNS)
    desc_col   = _find_column(df.columns, DESCRIPTION_COLUMNS)
    debit_col  = _find_column(df.columns, DEBIT_COLUMNS)
    credit_col = _find_column(df.columns, CREDIT_COLUMNS)
    amount_col = _find_column(df.columns, AMOUNT_COLUMNS)
    bal_col    = _find_column(df.columns, BALANCE_COLUMNS)

    if not date_col:
        raise ValueError(
            f"No date column found in {filepath}. "
            f"Columns present: {df.columns.tolist()}"
        )

    logger.info(
        f"Mapped columns — date: '{date_col}', desc: '{desc_col}', "
        f"debit: '{debit_col}', credit: '{credit_col}', "
        f"amount: '{amount_col}', balance: '{bal_col}'"
    )

    # Step 5: Process each row
    transactions = []
    skipped = 0

    for idx, row in df.iterrows():

        # --- Parse date ---
        date_obj = _parse_date(row.get(date_col, ''))
        if not date_obj:
            skipped += 1
            continue  # Skip rows without a valid date (summary/footer rows)

        # --- Parse amount ---
        amount = None

        if debit_col and credit_col:
            # Two-column format: separate debit and credit columns
            debit  = _parse_amount(row.get(debit_col, ''))  or 0.0
            credit = _parse_amount(row.get(credit_col, '')) or 0.0
            amount = credit - debit  # income positive, spending negative

        elif amount_col:
            # Single amount column — positive/negative already encoded
            amount = _parse_amount(row.get(amount_col, ''))

        if amount is None:
            skipped += 1
            continue  # Skip rows where we can't determine the amount

        # --- Parse description ---
        description = ''
        if desc_col:
            description = str(row.get(desc_col, '')).strip()
            # Replace multiple spaces/newlines with single space
            description = ' '.join(description.split())

        # --- Parse balance ---
        balance = None
        if bal_col:
            balance = _parse_amount(row.get(bal_col, ''))

        transactions.append({
            'date':        date_obj.isoformat(),   # Always "YYYY-MM-DD"
            'description': description,
            'amount':      round(amount, 2),
            'balance':     round(balance, 2) if balance is not None else None,
        })

    logger.info(
        f"CSV parsing complete — "
        f"{len(transactions)} transactions extracted, {skipped} rows skipped"
    )

    return transactions
