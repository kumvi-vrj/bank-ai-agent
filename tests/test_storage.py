"""
Tests for database operations.

Important: these tests use SQLite (a file-based database) instead of
PostgreSQL. Why?

1. No Docker required — tests run anywhere, including CI/CD pipelines
2. SQLite is created fresh for each test — no leftover data between tests
3. SQLAlchemy works identically with both — same code, different database

This is called "test isolation" — each test starts with a clean slate
so tests don't interfere with each other.
"""

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from src.storage.database import Base, Transaction
from src.storage.operations import (
    save_transactions,
    get_all_transactions,
    get_spending_summary,
    get_top_merchants,
    get_stats,
)


# ── Test Database Setup ────────────────────────────────────────────────────────

@pytest.fixture
def db_session():
    """
    Create a fresh in-memory SQLite database for each test.

    What is a pytest fixture?
    A fixture is a function that sets up something a test needs.
    When a test function has a parameter with the same name as a fixture,
    pytest automatically calls the fixture and passes the result in.

    'scope' not set here — defaults to 'function' scope,
    meaning a brand new database is created for EVERY test.
    This guarantees tests are completely isolated from each other.
    """
    # SQLite in-memory — lives only for the duration of this test
    engine = create_engine('sqlite:///:memory:')

    # Create all tables
    Base.metadata.create_all(engine)

    Session = sessionmaker(bind=engine)
    session = Session()

    yield session   # Hand the session to the test

    # Cleanup after test
    session.close()
    Base.metadata.drop_all(engine)


@pytest.fixture
def sample_transactions():
    """
    A reusable set of test transactions.
    Any test that needs data can use this fixture.
    """
    return [
        {'date': '2024-01-15', 'description': 'SWIGGY ORDER',    'amount': -450.0,   'balance': 25550.0, 'category': 'Food & Dining'},
        {'date': '2024-01-16', 'description': 'SALARY CREDIT',   'amount': 50000.0,  'balance': 75550.0, 'category': 'Income'},
        {'date': '2024-01-17', 'description': 'UBER RIDE',        'amount': -230.0,   'balance': 75320.0, 'category': 'Transport'},
        {'date': '2024-01-18', 'description': 'AMAZON PURCHASE',  'amount': -1200.0,  'balance': 74120.0, 'category': 'Shopping'},
        {'date': '2024-01-19', 'description': 'ZOMATO ORDER',     'amount': -380.0,   'balance': 73740.0, 'category': 'Food & Dining'},
    ]


# ══════════════════════════════════════════════════════════════════════════════
# Tests for save_transactions
# ══════════════════════════════════════════════════════════════════════════════

class TestSaveTransactions:

    def test_saves_all_transactions(self, db_session, sample_transactions):
        result = save_transactions(db_session, sample_transactions, 'test.csv')
        assert result['saved'] == 5

    def test_returns_correct_counts(self, db_session, sample_transactions):
        result = save_transactions(db_session, sample_transactions, 'test.csv')
        assert result['saved']   == 5
        assert result['skipped'] == 0
        assert result['total']   == 5

    def test_skips_duplicates(self, db_session, sample_transactions):
        # Save once
        save_transactions(db_session, sample_transactions, 'test.csv')
        # Save same data again
        result = save_transactions(db_session, sample_transactions, 'test.csv')

        assert result['saved']   == 0   # Nothing new saved
        assert result['skipped'] == 5   # All 5 were duplicates

    def test_data_persists_in_database(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions, 'test.csv')

        # Query directly from DB to verify
        count = db_session.query(Transaction).count()
        assert count == 5

    def test_source_file_is_stored(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions, 'my_statement.csv')

        txn = db_session.query(Transaction).first()
        assert txn.source_file == 'my_statement.csv'

    def test_category_is_stored(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)

        food_txns = db_session.query(Transaction).filter(
            Transaction.category == 'Food & Dining'
        ).all()
        assert len(food_txns) == 2   # SWIGGY and ZOMATO


# ══════════════════════════════════════════════════════════════════════════════
# Tests for get_all_transactions
# ══════════════════════════════════════════════════════════════════════════════

class TestGetAllTransactions:

    def test_returns_all_transactions(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_all_transactions(db_session)
        assert len(result) == 5

    def test_returns_list_of_dicts(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_all_transactions(db_session)

        assert isinstance(result, list)
        for item in result:
            assert isinstance(item, dict)

    def test_each_dict_has_required_keys(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_all_transactions(db_session)

        for txn in result:
            assert 'id'          in txn
            assert 'date'        in txn
            assert 'description' in txn
            assert 'amount'      in txn
            assert 'category'    in txn

    def test_filter_by_category(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_all_transactions(db_session, category='Food & Dining')
        assert len(result) == 2
        for txn in result:
            assert txn['category'] == 'Food & Dining'

    def test_filter_by_date_range(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_all_transactions(
            db_session,
            start_date='2024-01-16',
            end_date='2024-01-17'
        )
        assert len(result) == 2

    def test_returns_newest_first(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_all_transactions(db_session)

        # First result should be the latest date
        assert result[0]['date'] == '2024-01-19'
        assert result[-1]['date'] == '2024-01-15'

    def test_empty_database_returns_empty_list(self, db_session):
        result = get_all_transactions(db_session)
        assert result == []


# ══════════════════════════════════════════════════════════════════════════════
# Tests for get_spending_summary
# ══════════════════════════════════════════════════════════════════════════════

class TestGetSpendingSummary:

    def test_returns_dict(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_spending_summary(db_session)
        assert isinstance(result, dict)

    def test_all_categories_present(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_spending_summary(db_session)
        assert 'Food & Dining' in result
        assert 'Transport'     in result
        assert 'Shopping'      in result
        assert 'Income'        in result

    def test_food_total_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_spending_summary(db_session)
        # SWIGGY 450 + ZOMATO 380 = 830
        assert result['Food & Dining']['total_spent'] == 830.0

    def test_count_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_spending_summary(db_session)
        assert result['Food & Dining']['count'] == 2

    def test_total_spent_is_always_positive(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        result = get_spending_summary(db_session)
        for category, data in result.items():
            assert data['total_spent'] >= 0, \
                f"total_spent should be positive for {category}"


# ══════════════════════════════════════════════════════════════════════════════
# Tests for get_stats
# ══════════════════════════════════════════════════════════════════════════════

class TestGetStats:

    def test_transaction_count_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        stats = get_stats(db_session)
        assert stats['total_transactions'] == 5

    def test_total_spent_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        stats = get_stats(db_session)
        # 450 + 230 + 1200 + 380 = 2260
        assert stats['total_spent'] == 2260.0

    def test_total_income_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        stats = get_stats(db_session)
        assert stats['total_income'] == 50000.0

    def test_net_savings_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        stats = get_stats(db_session)
        # 50000 income - 2260 spending = 47740
        assert stats['net_savings'] == 47740.0

    def test_date_range_is_correct(self, db_session, sample_transactions):
        save_transactions(db_session, sample_transactions)
        stats = get_stats(db_session)
        assert stats['date_range']['from'] == '2024-01-15'
        assert stats['date_range']['to']   == '2024-01-19'

    def test_empty_database_returns_zeros(self, db_session):
        stats = get_stats(db_session)
        assert stats['total_transactions'] == 0
        assert stats['total_spent']        == 0
        assert stats['total_income']       == 0
