"""
PDF Bank Statement Parser
--------------------------
Reads PDF bank statement files and converts them into the same standard
list of transaction dictionaries as the CSV parser.

Why is PDF parsing harder than CSV?
CSV is structured data — rows and columns with clear separators.
PDF is a DISPLAY format — it just positions text visually on a page.
There are no real "rows" or "columns" at the file level.

pdfplumber tries to reconstruct tables by analyzing text positions.
It works well for most bank PDFs, but some banks use image-based PDFs
or non-standard layouts where we need a regex fallback.

Two-strategy approach:
1. Table extraction  — works when pdfplumber detects a proper table
2. Regex fallback    — works when text is present but no clear table structure
"""

import pdfplumber
import re
from datetime import datetime, date
from typing import List, Dict, Optional
import logging

logger = logging.getLogger(__name__)

# Reuse the same column name candidates as the CSV parser
DATE_COLUMNS = [
    'date', 'transaction date', 'trans date', 'value date',
    'posting date', 'txn date', 'tran date',
]

DESCRIPTION_COLUMNS = [
    'description', 'narration', 'particulars', 'details',
    'transaction details', 'remarks', 'transaction narration',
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
    'amount', 'transaction amount', 'txn amount',
]

BALANCE_COLUMNS = [
    'balance', 'closing balance', 'available balance', 'running balance',
]


def _parse_date(value: str) -> Optional[date]:
    """Try multiple date formats. Same logic as CSV parser."""
    if not value or str(value).strip() in ('', 'nan', 'None', '-'):
        return None

    value = str(value).strip()

    formats = [
        '%d/%m/%Y', '%d-%m-%Y', '%Y-%m-%d',
        '%d/%m/%y', '%d-%m-%y',
        '%d %b %Y', '%d %B %Y',
        '%b %d, %Y', '%m/%d/%Y',
    ]

    for fmt in formats:
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue

    return None


def _parse_amount(value) -> Optional[float]:
    """Convert amount string to float. Same logic as CSV parser."""
    if value is None:
        return None

    value = str(value).strip()

    if value in ('', '-', 'N/A', 'n/a', 'nan', 'None'):
        return None

    is_negative = False
    if value.startswith('(') and value.endswith(')'):
        is_negative = True
        value = value[1:-1]

    value = value.replace(',', '').replace('$', '').replace('₹', '').replace('Rs', '').strip()

    try:
        result = float(value)
        return -abs(result) if is_negative else result
    except ValueError:
        return None


def _find_column_index(headers: List[str], candidates: List[str]) -> int:
    """
    Find which column index corresponds to a concept (date, amount, etc.)
    given a list of header strings.

    Returns -1 if not found.

    Why return index instead of name?
    In PDF tables, we access cells by position (row[0], row[1], row[2])
    not by column name. So we need to know which index to use.
    """
    for i, header in enumerate(headers):
        if header.strip().lower() in [c.lower() for c in candidates]:
            return i
    return -1


def _extract_from_table(table: List[List]) -> List[Dict]:
    """
    Extract transactions from a structured table detected by pdfplumber.

    pdfplumber returns a table as a list of lists:
    [
        ['Date', 'Description', 'Debit', 'Credit', 'Balance'],  # headers
        ['15/01/2024', 'SWIGGY', '450.00', '', '12000.00'],
        ['16/01/2024', 'SALARY', '', '50000.00', '62000.00'],
        ...
    ]
    """
    if not table or len(table) < 2:
        return []

    # First row is headers — normalize to lowercase strings
    raw_headers = table[0]
    if not raw_headers or all(h is None for h in raw_headers):
        return []

    headers = [str(h).strip() if h else '' for h in raw_headers]
    logger.debug(f"Table headers: {headers}")

    # Find which column index corresponds to each concept
    date_idx   = _find_column_index(headers, DATE_COLUMNS)
    desc_idx   = _find_column_index(headers, DESCRIPTION_COLUMNS)
    debit_idx  = _find_column_index(headers, DEBIT_COLUMNS)
    credit_idx = _find_column_index(headers, CREDIT_COLUMNS)
    amt_idx    = _find_column_index(headers, AMOUNT_COLUMNS)
    bal_idx    = _find_column_index(headers, BALANCE_COLUMNS)

    if date_idx == -1:
        logger.debug("No date column found in this table — skipping")
        return []

    transactions = []

    for row in table[1:]:  # Skip the header row
        if not row or all(cell is None for cell in row):
            continue  # Skip completely empty rows

        # Safely get cell value by index
        def get_cell(idx):
            if idx == -1 or idx >= len(row):
                return None
            return row[idx]

        # Parse date
        date_obj = _parse_date(str(get_cell(date_idx) or ''))
        if not date_obj:
            continue  # Skip non-transaction rows

        # Parse amount
        amount = None
        if debit_idx != -1 and credit_idx != -1:
            debit  = _parse_amount(get_cell(debit_idx))  or 0.0
            credit = _parse_amount(get_cell(credit_idx)) or 0.0
            amount = credit - debit
        elif amt_idx != -1:
            amount = _parse_amount(get_cell(amt_idx))

        if amount is None:
            continue

        # Parse description
        description = ''
        if desc_idx != -1:
            description = ' '.join(str(get_cell(desc_idx) or '').split())

        # Parse balance
        balance = _parse_amount(get_cell(bal_idx)) if bal_idx != -1 else None

        transactions.append({
            'date':        date_obj.isoformat(),
            'description': description,
            'amount':      round(amount, 2),
            'balance':     round(balance, 2) if balance is not None else None,
        })

    return transactions


def _extract_from_text(text: str) -> List[Dict]:
    """
    Regex-based fallback for PDFs where pdfplumber finds no tables.

    This handles PDFs that are text-based but don't have a clear grid
    structure — the bank just dumps text onto the page.

    Strategy: look for lines that start with a date pattern,
    then try to extract an amount from the same line.

    Why regex as fallback instead of primary?
    Regex is fragile — it breaks if the bank changes their format slightly.
    Table extraction is more structural and reliable.
    We only use regex when table extraction produces nothing.
    """
    transactions = []

    # Pattern: line starting with a date followed by text and ending in a number
    # Covers formats like: "15/01/2024  SWIGGY ORDER UPI    450.00  12000.00"
    date_pattern = re.compile(
        r'(\d{1,2}[\/\-]\d{1,2}[\/\-]\d{2,4}|\d{1,2}\s+\w{3}\s+\d{4})'
    )

    # Amount pattern: number with optional commas, decimal point
    amount_pattern = re.compile(r'([\d,]+\.\d{2})')

    lines = text.split('\n')

    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Check if line starts with / contains a date
        date_match = date_pattern.search(line)
        if not date_match:
            continue

        date_obj = _parse_date(date_match.group(1))
        if not date_obj:
            continue

        # Find all amounts on this line
        amounts = amount_pattern.findall(line)
        if not amounts:
            continue

        # Last amount is usually the balance, second-to-last is transaction amount
        # If only one amount, treat it as the transaction amount
        if len(amounts) >= 2:
            amount_val = _parse_amount(amounts[-2])
            balance_val = _parse_amount(amounts[-1])
        else:
            amount_val = _parse_amount(amounts[0])
            balance_val = None

        if amount_val is None:
            continue

        # Description: text between date and first amount
        date_end = date_match.end()
        first_amount_start = line.find(amounts[0])
        description = line[date_end:first_amount_start].strip()
        description = ' '.join(description.split())  # Normalize whitespace

        transactions.append({
            'date':        date_obj.isoformat(),
            'description': description,
            'amount':      round(amount_val, 2),
            'balance':     round(balance_val, 2) if balance_val else None,
        })

    return transactions


def parse_pdf_statement(filepath: str) -> List[Dict]:
    """
    Main entry point — parse a PDF bank statement.

    For each page:
    1. Try table extraction first (more accurate)
    2. Fall back to regex text extraction if no tables found

    Combines results from all pages and returns as a single list.
    """
    logger.info(f"Parsing PDF: {filepath}")

    all_transactions = []

    try:
        with pdfplumber.open(filepath) as pdf:
            logger.info(f"PDF has {len(pdf.pages)} page(s)")

            for page_num, page in enumerate(pdf.pages, start=1):
                page_transactions = []

                # ── Strategy 1: Table Extraction ──────────────────────────────
                try:
                    tables = page.extract_tables({
                        # Settings to improve table detection accuracy
                        "vertical_strategy":   "lines",   # Use lines to detect columns
                        "horizontal_strategy": "lines",   # Use lines to detect rows
                        "snap_tolerance":      3,         # Pixels of tolerance for alignment
                    })

                    if tables:
                        for table in tables:
                            extracted = _extract_from_table(table)
                            page_transactions.extend(extracted)

                        if page_transactions:
                            logger.info(
                                f"Page {page_num}: table extraction found "
                                f"{len(page_transactions)} transactions"
                            )

                except Exception as e:
                    logger.warning(f"Page {page_num}: table extraction failed — {e}")

                # ── Strategy 2: Regex Text Fallback ───────────────────────────
                # Only use if table extraction found nothing on this page
                if not page_transactions:
                    try:
                        text = page.extract_text()
                        if text:
                            page_transactions = _extract_from_text(text)
                            if page_transactions:
                                logger.info(
                                    f"Page {page_num}: regex fallback found "
                                    f"{len(page_transactions)} transactions"
                                )
                            else:
                                logger.info(f"Page {page_num}: no transactions found")

                    except Exception as e:
                        logger.warning(f"Page {page_num}: text extraction failed — {e}")

                all_transactions.extend(page_transactions)

    except Exception as e:
        raise ValueError(f"Could not open PDF '{filepath}': {e}")

    logger.info(f"PDF parsing complete — {len(all_transactions)} total transactions")
    return all_transactions
