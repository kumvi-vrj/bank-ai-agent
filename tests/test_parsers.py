"""
Tests for CSV parser, PDF parser, and categorizer.

Why write tests at all?
When you change the parser later (adding a new bank format, fixing a bug),
tests instantly tell you if something that worked before is now broken.
Without tests, you find out from users — which is much worse.

Test structure: Arrange → Act → Assert
- Arrange: set up the data/state
- Act:     call the function you're testing
- Assert:  verify the result is what you expected
"""

import pytest
import os
from src.parsers.csv_parser import (
    parse_csv_statement,
    _parse_date,
    _parse_amount,
    _find_column,
    _detect_header_row,
)
from src.parsers.categorizer import (
    categorize_transaction,
    categorize_transactions,
    get_category_summary,
)

# Path to our sample file — relative to project root
SAMPLE_CSV = os.path.join(os.path.dirname(__file__), '..', 'sample_data', 'sample_statement.csv')


# ══════════════════════════════════════════════════════════════════════════════
# Tests for _parse_date helper
# ══════════════════════════════════════════════════════════════════════════════

class TestParseDate:
    """Test the date parser handles all real-world formats."""

    def test_dd_mm_yyyy_slash(self):
        result = _parse_date('15/01/2024')
        assert result is not None
        assert result.year == 2024
        assert result.month == 1
        assert result.day == 15

    def test_dd_mm_yyyy_dash(self):
        result = _parse_date('15-01-2024')
        assert result is not None
        assert result.day == 15

    def test_iso_format(self):
        result = _parse_date('2024-01-15')
        assert result is not None
        assert result.year == 2024

    def test_two_digit_year(self):
        result = _parse_date('15/01/24')
        assert result is not None
        assert result.day == 15

    def test_text_month_short(self):
        result = _parse_date('15 Jan 2024')
        assert result is not None
        assert result.month == 1

    def test_text_month_long(self):
        result = _parse_date('15 January 2024')
        assert result is not None
        assert result.month == 1

    def test_empty_string_returns_none(self):
        assert _parse_date('') is None

    def test_garbage_returns_none(self):
        assert _parse_date('not a date') is None

    def test_nan_returns_none(self):
        assert _parse_date('nan') is None

    def test_dash_only_returns_none(self):
        assert _parse_date('-') is None


# ══════════════════════════════════════════════════════════════════════════════
# Tests for _parse_amount helper
# ══════════════════════════════════════════════════════════════════════════════

class TestParseAmount:
    """Test the amount parser handles all real-world formats."""

    def test_simple_float(self):
        assert _parse_amount('450.00') == 450.0

    def test_with_comma_separator(self):
        assert _parse_amount('1,234.56') == 1234.56

    def test_large_amount_with_commas(self):
        assert _parse_amount('1,00,000.00') == 100000.0

    def test_accounting_negative(self):
        # (450.00) means -450.00 in accounting format
        assert _parse_amount('(450.00)') == -450.0

    def test_negative_with_minus(self):
        assert _parse_amount('-450.00') == -450.0

    def test_with_rupee_symbol(self):
        assert _parse_amount('₹1,234.56') == 1234.56

    def test_empty_string_returns_none(self):
        assert _parse_amount('') is None

    def test_dash_returns_none(self):
        assert _parse_amount('-') is None

    def test_na_returns_none(self):
        assert _parse_amount('N/A') is None

    def test_none_input_returns_none(self):
        assert _parse_amount(None) is None


# ══════════════════════════════════════════════════════════════════════════════
# Tests for _find_column helper
# ══════════════════════════════════════════════════════════════════════════════

class TestFindColumn:
    """Test column name detection across different bank formats."""

    def test_finds_exact_match(self):
        columns = ['Date', 'Description', 'Debit', 'Credit', 'Balance']
        from src.parsers.csv_parser import DATE_COLUMNS
        result = _find_column(columns, DATE_COLUMNS)
        assert result == 'Date'

    def test_case_insensitive(self):
        columns = ['DATE', 'NARRATION', 'DEBIT', 'CREDIT', 'BALANCE']
        from src.parsers.csv_parser import DATE_COLUMNS
        result = _find_column(columns, DATE_COLUMNS)
        assert result == 'DATE'

    def test_finds_narration(self):
        columns = ['Date', 'Narration', 'Amount']
        from src.parsers.csv_parser import DESCRIPTION_COLUMNS
        result = _find_column(columns, DESCRIPTION_COLUMNS)
        assert result == 'Narration'

    def test_finds_particulars(self):
        columns = ['Date', 'Particulars', 'Debit', 'Credit']
        from src.parsers.csv_parser import DESCRIPTION_COLUMNS
        result = _find_column(columns, DESCRIPTION_COLUMNS)
        assert result == 'Particulars'

    def test_returns_none_when_not_found(self):
        columns = ['Col1', 'Col2', 'Col3']
        from src.parsers.csv_parser import DATE_COLUMNS
        result = _find_column(columns, DATE_COLUMNS)
        assert result is None


# ══════════════════════════════════════════════════════════════════════════════
# Tests for parse_csv_statement (integration-level)
# ══════════════════════════════════════════════════════════════════════════════

class TestParseCsvStatement:
    """Test the full CSV parsing pipeline using our sample file."""

    def test_returns_list(self):
        result = parse_csv_statement(SAMPLE_CSV)
        assert isinstance(result, list)

    def test_finds_all_transactions(self):
        result = parse_csv_statement(SAMPLE_CSV)
        # Our sample has 16 data rows
        assert len(result) == 16

    def test_each_transaction_has_required_fields(self):
        result = parse_csv_statement(SAMPLE_CSV)
        for txn in result:
            assert 'date' in txn,        f"Missing 'date' in {txn}"
            assert 'description' in txn, f"Missing 'description' in {txn}"
            assert 'amount' in txn,      f"Missing 'amount' in {txn}"
            assert 'balance' in txn,     f"Missing 'balance' in {txn}"

    def test_dates_are_iso_strings(self):
        result = parse_csv_statement(SAMPLE_CSV)
        for txn in result:
            # ISO format: "YYYY-MM-DD" — exactly 10 characters
            assert len(txn['date']) == 10, f"Date not ISO format: {txn['date']}"
            assert txn['date'][4] == '-',  f"Date not ISO format: {txn['date']}"

    def test_amounts_are_floats(self):
        result = parse_csv_statement(SAMPLE_CSV)
        for txn in result:
            assert isinstance(txn['amount'], float), \
                f"Amount is {type(txn['amount'])}, expected float"

    def test_debits_are_negative(self):
        # In our sample, debits (spending) should be stored as negative amounts
        result = parse_csv_statement(SAMPLE_CSV)
        swiggy = next(t for t in result if 'SWIGGY' in t['description'])
        assert swiggy['amount'] < 0, "Debit transactions should be negative"

    def test_credits_are_positive(self):
        result = parse_csv_statement(SAMPLE_CSV)
        salary = next(t for t in result if 'SALARY' in t['description'])
        assert salary['amount'] > 0, "Credit transactions should be positive"

    def test_specific_transaction_values(self):
        result = parse_csv_statement(SAMPLE_CSV)
        swiggy = next(t for t in result if 'SWIGGY' in t['description'])
        assert swiggy['date'] == '2024-01-15'
        assert swiggy['amount'] == -450.0
        assert swiggy['balance'] == 25550.0

    def test_invalid_file_raises_error(self):
        with pytest.raises((ValueError, FileNotFoundError)):
            parse_csv_statement('nonexistent_file.csv')


# ══════════════════════════════════════════════════════════════════════════════
# Tests for categorizer
# ══════════════════════════════════════════════════════════════════════════════

class TestCategorizeTransaction:
    """Test individual transaction categorization."""

    def test_swiggy_is_food(self):
        assert categorize_transaction('SWIGGY ORDER UPI') == 'Food & Dining'

    def test_zomato_is_food(self):
        assert categorize_transaction('ZOMATO FOOD ORDER') == 'Food & Dining'

    def test_uber_is_transport(self):
        assert categorize_transaction('UBER RIDE UPI') == 'Transport'

    def test_amazon_is_shopping(self):
        assert categorize_transaction('AMAZON PURCHASE') == 'Shopping'

    def test_netflix_is_entertainment(self):
        assert categorize_transaction('NETFLIX SUBSCRIPTION') == 'Entertainment'

    def test_salary_is_income(self):
        assert categorize_transaction('SALARY CREDIT NEFT') == 'Income'

    def test_bigbasket_is_groceries(self):
        assert categorize_transaction('BIGBASKET GROCERIES') == 'Groceries'

    def test_atm_is_cash(self):
        assert categorize_transaction('HDFC BANK ATM WD') == 'Cash Withdrawal'

    def test_unknown_is_other(self):
        assert categorize_transaction('XYZ RANDOM MERCHANT 12345') == 'Other'

    def test_empty_string_is_other(self):
        assert categorize_transaction('') == 'Other'

    def test_case_insensitive(self):
        # Keywords should match regardless of uppercase/lowercase in description
        assert categorize_transaction('swiggy order') == 'Food & Dining'
        assert categorize_transaction('SWIGGY ORDER') == 'Food & Dining'
        assert categorize_transaction('Swiggy Order') == 'Food & Dining'


class TestCategorizeTransactions:
    """Test bulk categorization on a list of transactions."""

    def test_adds_category_field(self):
        transactions = [
            {'date': '2024-01-15', 'description': 'SWIGGY', 'amount': -450.0, 'balance': None},
            {'date': '2024-01-16', 'description': 'SALARY', 'amount': 50000.0, 'balance': None},
        ]
        result = categorize_transactions(transactions)
        for txn in result:
            assert 'category' in txn

    def test_correct_categories_assigned(self):
        transactions = [
            {'date': '2024-01-15', 'description': 'SWIGGY', 'amount': -450.0, 'balance': None},
            {'date': '2024-01-16', 'description': 'SALARY CREDIT', 'amount': 50000.0, 'balance': None},
        ]
        result = categorize_transactions(transactions)
        assert result[0]['category'] == 'Food & Dining'
        assert result[1]['category'] == 'Income'

    def test_returns_same_list(self):
        transactions = [
            {'date': '2024-01-15', 'description': 'SWIGGY', 'amount': -450.0, 'balance': None},
        ]
        result = categorize_transactions(transactions)
        # Should return the same list (modified in-place)
        assert result is transactions


class TestGetCategorySummary:
    """Test the summary aggregation used to brief the LLM."""

    def setup_method(self):
        """Create test transactions used across all tests in this class."""
        self.transactions = [
            {'date': '2024-01-15', 'description': 'SWIGGY', 'amount': -450.0, 'balance': None, 'category': 'Food & Dining'},
            {'date': '2024-01-16', 'description': 'ZOMATO', 'amount': -380.0, 'balance': None, 'category': 'Food & Dining'},
            {'date': '2024-01-17', 'description': 'UBER',   'amount': -230.0, 'balance': None, 'category': 'Transport'},
            {'date': '2024-01-18', 'description': 'SALARY', 'amount': 50000.0,'balance': None, 'category': 'Income'},
        ]

    def test_returns_dict(self):
        result = get_category_summary(self.transactions)
        assert isinstance(result, dict)

    def test_correct_categories_present(self):
        result = get_category_summary(self.transactions)
        assert 'Food & Dining' in result
        assert 'Transport' in result
        assert 'Income' in result

    def test_totals_are_correct(self):
        result = get_category_summary(self.transactions)
        assert result['Food & Dining']['total'] == -830.0   # -450 + -380
        assert result['Transport']['total'] == -230.0

    def test_counts_are_correct(self):
        result = get_category_summary(self.transactions)
        assert result['Food & Dining']['count'] == 2
        assert result['Transport']['count'] == 1

    def test_transactions_list_included(self):
        result = get_category_summary(self.transactions)
        assert 'transactions' in result['Food & Dining']
        assert len(result['Food & Dining']['transactions']) == 2
