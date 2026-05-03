# Bank Statement AI Agent

An end-to-end AI agent that reads bank statements, categorizes transactions,
and answers natural language questions about your spending using Claude LLM.

## Tech Stack
- **Backend**: Python, FastAPI
- **LLM**: Claude (Anthropic)
- **Database**: PostgreSQL
- **Frontend**: Streamlit
- **Containerization**: Docker
- **Orchestration**: Kubernetes
- **Monitoring**: Prometheus + Grafana
- **CI/CD**: GitHub Actions

## Project Structure
```
bank-ai-agent/
├── src/
│   ├── parsers/     # PDF and CSV bank statement parsers
│   ├── storage/     # PostgreSQL database models and queries
│   ├── llm/         # Claude API integration
│   ├── api/         # FastAPI REST API
│   └── ui/          # Streamlit frontend
├── tests/           # Unit and integration tests
├── k8s/             # Kubernetes manifests
├── monitoring/      # Prometheus config
└── .github/         # CI/CD workflows
```

## Getting Started

### 1. Clone and set up environment
```bash
git clone <your-repo-url>
cd bank-ai-agent
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure secrets
```bash
cp .env.example .env
# Edit .env and add your ANTHROPIC_API_KEY
```

### 3. Start the database
```bash
docker-compose up -d db
```

### 4. Run the API
```bash
uvicorn src.api.main:app --reload --port 8000
```

### 5. Run the UI
```bash
streamlit run src/ui/app.py
```

## Running with Docker
```bash
docker-compose up --build
```

## Running Tests
```bash
pytest tests/ -v
```
