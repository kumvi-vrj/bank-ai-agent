"""
Tests for the FastAPI endpoints.

Strategy:
- Use FastAPI's TestClient (built on httpx) — no real server needed
- Use SQLite in-memory for the database (same as test_storage.py)
- Mock the LLM calls with unittest.mock — we don't want to hit Groq on every test run
  (slow, costs quota, requires internet)

Why mock the LLM?
The goal here is to test our API logic, not whether Groq works.
Groq is an external service we trust. What we own is: routing, validation,
session handling, error responses. That's what we test.

unittest.mock.patch() temporarily replaces a function with a fake one.
After the test, it restores the original. Think of it as swapping a real engine
with a dummy one to test the car's dashboard works.
"""

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from unittest.mock import patch

from src.api.main import app, get_db
from src.storage.database import Base
from src.storage.operations import save_transactions


# ── Test DB Setup ──────────────────────────────────────────────────────────────

@pytest.fixture
def db_session():
    """Fresh SQLite in-memory DB for each test."""
    # StaticPool: all connections share the same in-memory DB.
    # Without it, SQLAlchemy's pool creates new connections that see a blank DB.
    engine = create_engine(
        'sqlite:///:memory:',
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(engine)
    Session = sessionmaker(bind=engine)
    session = Session()
    yield session
    session.close()
    Base.metadata.drop_all(engine)


@pytest.fixture
def client(db_session):
    """
    TestClient that uses our test DB instead of PostgreSQL.

    How dependency override works:
    FastAPI lets you replace any Depends() with a test version.
    We override get_db so every endpoint gets the SQLite session,
    not the PostgreSQL one.
    """
    def override_get_db():
        yield db_session

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def client_with_data(client, db_session):
    """TestClient with sample transactions already in the DB."""
    transactions = [
        {'date': '2024-01-15', 'description': 'SWIGGY ORDER',   'amount': -450.0,  'balance': 25550.0, 'category': 'Food & Dining'},
        {'date': '2024-01-16', 'description': 'SALARY CREDIT',  'amount': 50000.0, 'balance': 75550.0, 'category': 'Income'},
        {'date': '2024-01-17', 'description': 'UBER RIDE',       'amount': -230.0,  'balance': 75320.0, 'category': 'Transport'},
        {'date': '2024-01-18', 'description': 'AMAZON PURCHASE', 'amount': -1200.0, 'balance': 74120.0, 'category': 'Shopping'},
        {'date': '2024-01-19', 'description': 'ZOMATO ORDER',    'amount': -380.0,  'balance': 73740.0, 'category': 'Food & Dining'},
    ]
    save_transactions(db_session, transactions)
    return client


# ══════════════════════════════════════════════════════════════════════════════
# /health
# ══════════════════════════════════════════════════════════════════════════════

class TestHealthEndpoint:

    def test_returns_200(self, client):
        response = client.get('/health')
        assert response.status_code == 200

    def test_returns_healthy_status(self, client):
        response = client.get('/health')
        assert response.json()['status'] == 'healthy'

    def test_returns_service_name(self, client):
        response = client.get('/health')
        assert 'bank-ai-agent' in response.json()['service']


# ══════════════════════════════════════════════════════════════════════════════
# POST /upload
# ══════════════════════════════════════════════════════════════════════════════

class TestUploadEndpoint:

    def test_upload_csv_returns_200(self, client):
        csv_content = b"""Date,Description,Debit,Credit,Balance
15/01/2024,SWIGGY ORDER,450,,25550
16/01/2024,SALARY CREDIT,,50000,75550
"""
        response = client.post(
            '/upload',
            files={'file': ('statement.csv', csv_content, 'text/csv')}
        )
        assert response.status_code == 200

    def test_upload_returns_saved_count(self, client):
        csv_content = b"""Date,Description,Debit,Credit,Balance
15/01/2024,SWIGGY ORDER,450,,25550
16/01/2024,SALARY CREDIT,,50000,75550
"""
        response = client.post(
            '/upload',
            files={'file': ('statement.csv', csv_content, 'text/csv')}
        )
        data = response.json()
        assert 'saved' in data
        assert data['saved'] == 2

    def test_upload_skips_duplicates(self, client):
        csv_content = b"""Date,Description,Debit,Credit,Balance
15/01/2024,SWIGGY ORDER,450,,25550
"""
        # Upload same file twice
        client.post('/upload', files={'file': ('s.csv', csv_content, 'text/csv')})
        response = client.post('/upload', files={'file': ('s.csv', csv_content, 'text/csv')})

        data = response.json()
        assert data['saved']   == 0
        assert data['skipped'] == 1

    def test_unsupported_file_type_returns_400(self, client):
        response = client.post(
            '/upload',
            files={'file': ('data.xlsx', b'binary', 'application/octet-stream')}
        )
        assert response.status_code == 400

    def test_error_message_mentions_file_type(self, client):
        response = client.post(
            '/upload',
            files={'file': ('data.xlsx', b'binary', 'application/octet-stream')}
        )
        assert 'xlsx' in response.json()['detail'].lower() or \
               'unsupported' in response.json()['detail'].lower()

    def test_empty_csv_returns_422(self, client):
        # CSV with header but no data rows
        csv_content = b"Date,Description,Debit,Credit,Balance\n"
        response = client.post(
            '/upload',
            files={'file': ('empty.csv', csv_content, 'text/csv')}
        )
        assert response.status_code == 422


# ══════════════════════════════════════════════════════════════════════════════
# GET /transactions
# ══════════════════════════════════════════════════════════════════════════════

class TestTransactionsEndpoint:

    def test_returns_200(self, client_with_data):
        response = client_with_data.get('/transactions')
        assert response.status_code == 200

    def test_returns_list(self, client_with_data):
        response = client_with_data.get('/transactions')
        assert isinstance(response.json(), list)

    def test_returns_all_transactions(self, client_with_data):
        response = client_with_data.get('/transactions')
        assert len(response.json()) == 5

    def test_filter_by_category(self, client_with_data):
        response = client_with_data.get('/transactions?category=Food+%26+Dining')
        data = response.json()
        assert len(data) == 2
        for txn in data:
            assert txn['category'] == 'Food & Dining'

    def test_limit_parameter(self, client_with_data):
        response = client_with_data.get('/transactions?limit=2')
        assert len(response.json()) == 2

    def test_empty_db_returns_empty_list(self, client):
        response = client.get('/transactions')
        assert response.json() == []

    def test_each_transaction_has_required_fields(self, client_with_data):
        data = client_with_data.get('/transactions').json()
        for txn in data:
            assert 'id'          in txn
            assert 'date'        in txn
            assert 'description' in txn
            assert 'amount'      in txn
            assert 'category'    in txn


# ══════════════════════════════════════════════════════════════════════════════
# GET /summary
# ══════════════════════════════════════════════════════════════════════════════

class TestSummaryEndpoint:

    def test_returns_200(self, client_with_data):
        response = client_with_data.get('/summary')
        assert response.status_code == 200

    def test_response_has_required_keys(self, client_with_data):
        data = client_with_data.get('/summary').json()
        assert 'stats'         in data
        assert 'by_category'   in data
        assert 'top_merchants' in data

    def test_stats_has_correct_structure(self, client_with_data):
        stats = client_with_data.get('/summary').json()['stats']
        assert 'total_transactions' in stats
        assert 'total_spent'        in stats
        assert 'total_income'       in stats
        assert 'net_savings'        in stats

    def test_stats_values_are_correct(self, client_with_data):
        stats = client_with_data.get('/summary').json()['stats']
        assert stats['total_transactions'] == 5
        assert stats['total_income']       == 50000.0
        # 450 + 230 + 1200 + 380 = 2260
        assert stats['total_spent']        == 2260.0


# ══════════════════════════════════════════════════════════════════════════════
# GET /report — LLM mocked
# ══════════════════════════════════════════════════════════════════════════════

class TestReportEndpoint:

    def test_returns_404_when_no_data(self, client):
        response = client.get('/report')
        assert response.status_code == 404

    def test_returns_200_when_data_exists(self, client_with_data):
        with patch('src.api.main.generate_spending_report', return_value='Mock report content'):
            response = client_with_data.get('/report')
        assert response.status_code == 200

    def test_response_has_report_key(self, client_with_data):
        with patch('src.api.main.generate_spending_report', return_value='Mock report content'):
            data = client_with_data.get('/report').json()
        assert 'report' in data

    def test_response_has_transaction_count(self, client_with_data):
        with patch('src.api.main.generate_spending_report', return_value='Mock report'):
            data = client_with_data.get('/report').json()
        assert data['transaction_count'] == 5

    def test_report_content_is_returned(self, client_with_data):
        with patch('src.api.main.generate_spending_report', return_value='Test report content here'):
            data = client_with_data.get('/report').json()
        assert data['report'] == 'Test report content here'


# ══════════════════════════════════════════════════════════════════════════════
# POST /ask — LLM mocked
# ══════════════════════════════════════════════════════════════════════════════

class TestAskEndpoint:

    def test_returns_404_when_no_data(self, client):
        response = client.post('/ask', json={'question': 'How much did I spend?'})
        assert response.status_code == 404

    def test_returns_200_with_data(self, client_with_data):
        with patch('src.api.main.answer_question', return_value=('Mock answer', [])):
            response = client_with_data.post('/ask', json={'question': 'How much did I spend?'})
        assert response.status_code == 200

    def test_response_has_answer(self, client_with_data):
        with patch('src.api.main.answer_question', return_value=('You spent Rs 2,260', [])):
            data = client_with_data.post('/ask', json={'question': 'How much?'}).json()
        assert data['answer'] == 'You spent Rs 2,260'

    def test_response_has_session_id(self, client_with_data):
        with patch('src.api.main.answer_question', return_value=('answer', [])):
            data = client_with_data.post('/ask', json={'question': 'How much?'}).json()
        assert 'session_id' in data
        assert len(data['session_id']) > 0

    def test_new_session_created_when_none_provided(self, client_with_data):
        with patch('src.api.main.answer_question', return_value=('answer', [])):
            data = client_with_data.post('/ask', json={'question': 'How much?'}).json()
        # UUID format has hyphens
        assert '-' in data['session_id']

    def test_same_session_id_returned_when_provided(self, client_with_data):
        my_session = 'my-custom-session-123'
        with patch('src.api.main.answer_question', return_value=('answer', [])):
            data = client_with_data.post('/ask', json={
                'question': 'follow up',
                'session_id': my_session
            }).json()
        assert data['session_id'] == my_session

    def test_conversation_history_passed_on_followup(self, client_with_data):
        """Verify that second question receives the history from the first question."""
        call_args = []

        def fake_answer(question, transactions, spending_summary, stats, conversation_history=None):
            call_args.append(conversation_history or [])
            return ('answer', [
                {'role': 'user',      'content': question},
                {'role': 'assistant', 'content': 'answer'},
            ])

        with patch('src.api.main.answer_question', side_effect=fake_answer):
            # First question
            r1 = client_with_data.post('/ask', json={'question': 'Q1'}).json()
            session_id = r1['session_id']

            # Follow-up with same session
            client_with_data.post('/ask', json={'question': 'Q2', 'session_id': session_id})

        # First call: empty history (new conversation)
        assert call_args[0] == []
        # Second call: history from first exchange (2 messages)
        assert len(call_args[1]) == 2
