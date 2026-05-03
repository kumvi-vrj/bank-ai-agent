"""
Streamlit Frontend — Bank AI Agent
------------------------------------
This file is the entire web UI.

How Streamlit works:
- This script runs top-to-bottom every time the user interacts with anything
- st.session_state persists values across reruns (like a conversation history)
- Widgets (buttons, file uploaders, text inputs) trigger reruns when used
- Layout: sidebar for navigation, main area for content

Run it with:
    streamlit run src/ui/app.py

It communicates with our FastAPI backend via HTTP requests (the requests library).
Why not import the Python functions directly?
Because in production, the UI and API run in separate containers.
Always talk over HTTP — it mirrors how they'll run in Kubernetes.
"""

import requests
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from datetime import datetime

# ── Config ─────────────────────────────────────────────────────────────────────
# The API base URL. When running locally, FastAPI is on port 8000.
# In Kubernetes this will point to the internal service DNS name.

API_URL = "http://localhost:8000"

# ── Page Config ────────────────────────────────────────────────────────────────
# Must be the FIRST Streamlit call in the script.
# Sets the browser tab title, icon, and layout width.

st.set_page_config(
    page_title="Bank AI Agent",
    page_icon="🏦",
    layout="wide",                # Use full screen width
    initial_sidebar_state="expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
# Small tweaks to make the UI look polished.
# Streamlit has limited styling — CSS injection is the escape hatch.

st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #1f77b4;
        margin: 0.5rem 0;
    }
    .chat-user {
        background: #e3f2fd;
        padding: 0.75rem 1rem;
        border-radius: 12px 12px 4px 12px;
        margin: 0.5rem 0;
        margin-left: 20%;
        text-align: right;
    }
    .chat-assistant {
        background: #f5f5f5;
        padding: 0.75rem 1rem;
        border-radius: 12px 12px 12px 4px;
        margin: 0.5rem 0;
        margin-right: 20%;
    }
    .stAlert {
        border-radius: 8px;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# Helper functions — API calls
# ══════════════════════════════════════════════════════════════════════════════

def api_get(path: str, params: dict = None) -> dict | None:
    """
    Make a GET request to the FastAPI backend.

    Returns the JSON response dict, or None on error.
    Errors are shown to the user with st.error().

    Why wrap requests in helpers?
    Every API call needs the same error handling (connection refused,
    server errors, timeouts). Centralizing it here keeps endpoints clean.
    """
    try:
        r = requests.get(f"{API_URL}{path}", params=params, timeout=60)
        if r.status_code == 200:
            return r.json()
        elif r.status_code == 404:
            return None   # Not found — caller handles this gracefully
        else:
            st.error(f"API error {r.status_code}: {r.json().get('detail', r.text)}")
            return None
    except requests.ConnectionError:
        st.error("❌ Cannot connect to the API. Make sure FastAPI is running on port 8000.\n\n"
                 "Run: `python -m uvicorn src.api.main:app --port 8000`")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def api_post(path: str, json: dict = None, files: dict = None) -> dict | None:
    """Make a POST request to the FastAPI backend."""
    try:
        r = requests.post(f"{API_URL}{path}", json=json, files=files, timeout=120)
        if r.status_code in (200, 201):
            return r.json()
        else:
            detail = r.json().get('detail', r.text) if r.headers.get('content-type', '').startswith('application/json') else r.text
            st.error(f"API error {r.status_code}: {detail}")
            return None
    except requests.ConnectionError:
        st.error("❌ Cannot connect to the API. Make sure FastAPI is running on port 8000.")
        return None
    except Exception as e:
        st.error(f"Unexpected error: {e}")
        return None


def check_api_health() -> bool:
    """Returns True if the API is reachable and healthy."""
    try:
        r = requests.get(f"{API_URL}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


# ══════════════════════════════════════════════════════════════════════════════
# Sidebar — Navigation
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.title("🏦 Bank AI Agent")
    st.caption("AI-powered spending analysis")

    st.divider()

    # Navigation — which page to show
    page = st.radio(
        "Navigate to:",
        ["📤 Upload Statement", "📊 Dashboard", "📝 AI Report", "💬 Ask AI"],
        index=0,
    )

    st.divider()

    # API health indicator
    if check_api_health():
        st.success("✅ API Connected")
    else:
        st.error("❌ API Offline")
        st.caption("Start with:\n`uvicorn src.api.main:app --port 8000`")

    st.divider()
    st.caption("Built with FastAPI + Streamlit + Groq/Llama 3.3")


# ══════════════════════════════════════════════════════════════════════════════
# Page 1: Upload Statement
# ══════════════════════════════════════════════════════════════════════════════

if page == "📤 Upload Statement":
    st.title("📤 Upload Bank Statement")
    st.markdown("""
    Upload your bank statement in **CSV** or **PDF** format.
    The AI will automatically:
    - Parse all transactions
    - Detect income vs. expenses
    - Categorize each transaction (Food, Transport, Shopping, etc.)
    - Store everything for analysis
    """)

    st.divider()

    # File uploader widget
    # accept_multiple_files=True lets users upload several statements at once
    uploaded_files = st.file_uploader(
        "Drop your bank statement here",
        type=["csv", "pdf"],
        accept_multiple_files=True,
        help="Supported: HDFC, ICICI, Axis, SBI CSV exports and PDF statements",
    )

    if uploaded_files:
        if st.button("🚀 Process Files", type="primary", use_container_width=True):
            total_saved = 0
            total_skipped = 0

            for uploaded_file in uploaded_files:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    # Send file to the API
                    # uploaded_file.getvalue() gives us the raw bytes
                    result = api_post(
                        "/upload",
                        files={"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                    )

                if result:
                    total_saved   += result['saved']
                    total_skipped += result['skipped']
                    if result['saved'] > 0:
                        st.success(f"✅ **{uploaded_file.name}**: {result['saved']} new transactions saved")
                    else:
                        st.info(f"ℹ️ **{uploaded_file.name}**: All {result['skipped']} transactions already exist (no duplicates saved)")

            st.divider()

            # Summary
            col1, col2 = st.columns(2)
            with col1:
                st.metric("New transactions saved", total_saved)
            with col2:
                st.metric("Duplicates skipped", total_skipped)

            if total_saved > 0:
                st.balloons()
                st.success("🎉 Done! Head to **Dashboard** or **Ask AI** to analyze your spending.")

    else:
        # Show sample format when no file is uploaded
        with st.expander("📋 Expected CSV format"):
            st.markdown("""
            Your CSV should have columns like:
            ```
            Date, Description, Debit, Credit, Balance
            15/01/2024, SWIGGY ORDER, 450, , 25550
            16/01/2024, SALARY CREDIT, , 50000, 75550
            ```
            Column names are auto-detected — works with HDFC, ICICI, Axis exports.
            """)


# ══════════════════════════════════════════════════════════════════════════════
# Page 2: Dashboard
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📊 Dashboard":
    st.title("📊 Spending Dashboard")

    # Load data
    with st.spinner("Loading your data..."):
        summary = api_get("/summary")
        transactions_raw = api_get("/transactions", params={"limit": 500})

    if not summary:
        st.warning("No data yet. Upload a bank statement first.")
        st.stop()

    stats = summary["stats"]
    by_category = summary["by_category"]
    top_merchants = summary["top_merchants"]

    # ── Stats Cards ────────────────────────────────────────────────────────────
    st.subheader("Overview")
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Income",
            f"Rs {stats['total_income']:,.0f}",
        )
    with col2:
        st.metric(
            "Total Spent",
            f"Rs {stats['total_spent']:,.0f}",
        )
    with col3:
        savings_pct = (stats['net_savings'] / stats['total_income'] * 100) if stats['total_income'] else 0
        st.metric(
            "Net Savings",
            f"Rs {stats['net_savings']:,.0f}",
            delta=f"{savings_pct:.1f}% savings rate",
        )
    with col4:
        st.metric(
            "Transactions",
            stats['total_transactions'],
        )

    if stats['date_range']['from']:
        st.caption(f"Period: {stats['date_range']['from']} → {stats['date_range']['to']}")

    st.divider()

    # ── Charts ─────────────────────────────────────────────────────────────────
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.subheader("Spending by Category")

        # Build dataframe for the pie chart
        # Filter out Income and Investments for the spending pie
        spend_categories = {
            cat: data for cat, data in by_category.items()
            if cat not in ('Income',) and data['total_spent'] > 0
        }

        if spend_categories:
            pie_df = pd.DataFrame([
                {"Category": cat, "Amount": data["total_spent"]}
                for cat, data in sorted(spend_categories.items(), key=lambda x: x[1]['total_spent'], reverse=True)
            ])

            fig = px.pie(
                pie_df,
                values="Amount",
                names="Category",
                hole=0.4,           # Donut chart — modern look
                color_discrete_sequence=px.colors.qualitative.Set3,
            )
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(showlegend=False, margin=dict(t=0, b=0, l=0, r=0))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No spending data available")

    with col_right:
        st.subheader("Top Spending Categories")

        if by_category:
            bar_df = pd.DataFrame([
                {"Category": cat, "Amount": data["total_spent"], "Count": data["count"]}
                for cat, data in sorted(by_category.items(), key=lambda x: x[1]['total_spent'], reverse=True)
                if cat != 'Income' and data['total_spent'] > 0
            ]).head(8)

            if not bar_df.empty:
                fig2 = px.bar(
                    bar_df,
                    x="Amount",
                    y="Category",
                    orientation="h",
                    color="Amount",
                    color_continuous_scale="Blues",
                    text=bar_df["Amount"].apply(lambda x: f"Rs {x:,.0f}"),
                )
                fig2.update_traces(textposition='outside')
                fig2.update_layout(
                    showlegend=False,
                    coloraxis_showscale=False,
                    margin=dict(t=0, b=0, l=0, r=80),
                    xaxis_title="",
                    yaxis_title="",
                )
                st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # ── Top Merchants ──────────────────────────────────────────────────────────
    col_merch, col_txns = st.columns([1, 2])

    with col_merch:
        st.subheader("Top Merchants")
        if top_merchants:
            for i, m in enumerate(top_merchants[:8], 1):
                st.markdown(
                    f"**{i}. {m['description'].title()}**  \n"
                    f"Rs {m['total_spent']:,.0f} · {m['count']} transactions"
                )
        else:
            st.info("No merchant data")

    with col_txns:
        st.subheader("Recent Transactions")
        if transactions_raw:
            df = pd.DataFrame(transactions_raw)
            # Format for display
            df['amount_fmt'] = df['amount'].apply(
                lambda x: f"🟢 Rs {x:,.2f}" if x > 0 else f"🔴 Rs {abs(x):,.2f}"
            )
            st.dataframe(
                df[['date', 'description', 'amount_fmt', 'category']].rename(columns={
                    'date': 'Date',
                    'description': 'Description',
                    'amount_fmt': 'Amount',
                    'category': 'Category',
                }),
                use_container_width=True,
                hide_index=True,
                height=350,
            )

    st.divider()

    # ── Date filter ────────────────────────────────────────────────────────────
    with st.expander("🔍 Filter by date range"):
        col_d1, col_d2 = st.columns(2)
        with col_d1:
            start = st.date_input("From")
        with col_d2:
            end = st.date_input("To")

        if st.button("Apply filter"):
            filtered = api_get("/transactions", params={
                "start_date": str(start),
                "end_date": str(end),
                "limit": 500,
            })
            if filtered:
                df_filtered = pd.DataFrame(filtered)
                st.dataframe(df_filtered, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# Page 3: AI Report
# ══════════════════════════════════════════════════════════════════════════════

elif page == "📝 AI Report":
    st.title("📝 AI Spending Report")
    st.markdown("""
    The AI reads all your transactions and writes a structured report with:
    - Executive summary
    - Top spending areas
    - Spending patterns
    - Areas of concern
    - What you're doing well
    - 3 actionable recommendations
    """)

    # Optional date filter
    with st.expander("🗓️ Filter date range (optional)"):
        col1, col2 = st.columns(2)
        with col1:
            report_start = st.date_input("From date", key="report_start")
        with col2:
            report_end = st.date_input("To date", key="report_end")
        use_filter = st.checkbox("Apply date filter")

    st.divider()

    # Cache the report in session state so it doesn't regenerate on every click
    # Why session_state?
    # Streamlit reruns the whole script on every interaction.
    # session_state persists values across reruns — like a global variable
    # that survives page refreshes.
    if "report_text" not in st.session_state:
        st.session_state.report_text = None

    if st.button("✨ Generate AI Report", type="primary", use_container_width=True):
        params = {}
        if use_filter:
            params["start_date"] = str(report_start)
            params["end_date"]   = str(report_end)

        with st.spinner("🤖 The AI is analyzing your transactions... (this takes 10-20 seconds)"):
            result = api_get("/report", params=params if params else None)

        if result:
            st.session_state.report_text = result["report"]
            st.session_state.report_count = result["transaction_count"]

    if st.session_state.report_text:
        st.caption(f"Analysis based on {st.session_state.get('report_count', '?')} transactions")
        st.divider()

        # Display the markdown report
        # The LLM returns markdown — st.markdown renders it properly
        st.markdown(st.session_state.report_text)

        st.divider()

        # Download button — save the report as a text file
        st.download_button(
            label="⬇️ Download Report",
            data=st.session_state.report_text,
            file_name=f"spending_report_{datetime.now().strftime('%Y%m%d')}.md",
            mime="text/markdown",
        )
    else:
        st.info("👆 Click 'Generate AI Report' to analyze your spending")


# ══════════════════════════════════════════════════════════════════════════════
# Page 4: Ask AI (Chat Interface)
# ══════════════════════════════════════════════════════════════════════════════

elif page == "💬 Ask AI":
    st.title("💬 Ask AI About Your Spending")
    st.markdown("""
    Ask anything about your transactions. The AI remembers the conversation
    so you can ask follow-up questions.
    """)

    # ── Session state for chat ─────────────────────────────────────────────────
    # We store the chat messages and session_id in session_state.
    # messages: list of {"role": "user"|"assistant", "content": "..."}
    # session_id: UUID that links this conversation to server-side history

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = None

    # Clear conversation button
    col_title, col_clear = st.columns([4, 1])
    with col_clear:
        if st.button("🗑️ Clear chat"):
            # Delete server-side history
            if st.session_state.chat_session_id:
                try:
                    requests.delete(f"{API_URL}/conversations/{st.session_state.chat_session_id}", timeout=5)
                except Exception:
                    pass
            st.session_state.chat_messages = []
            st.session_state.chat_session_id = None
            st.rerun()

    st.divider()

    # ── Suggested questions ────────────────────────────────────────────────────
    if not st.session_state.chat_messages:
        st.markdown("**Try asking:**")
        suggestions = [
            "How much did I spend on food this month?",
            "What are my top 3 spending categories?",
            "Am I spending too much on entertainment?",
            "How much did I save overall?",
            "Which merchant do I spend the most at?",
            "What was my biggest single expense?",
        ]

        # Show suggestions in a 2-column grid
        cols = st.columns(2)
        for i, suggestion in enumerate(suggestions):
            with cols[i % 2]:
                if st.button(suggestion, use_container_width=True, key=f"suggest_{i}"):
                    # Treat clicking a suggestion the same as typing it
                    st.session_state.pending_question = suggestion
                    st.rerun()

        st.divider()

    # ── Display chat history ───────────────────────────────────────────────────
    for msg in st.session_state.chat_messages:
        if msg["role"] == "user":
            with st.chat_message("user"):
                st.write(msg["content"])
        else:
            with st.chat_message("assistant", avatar="🤖"):
                st.markdown(msg["content"])

    # ── Handle pending question from suggestion buttons ────────────────────────
    # When a suggestion button is clicked, we store it in session_state and
    # rerun. On the next run, we pick it up here and treat it like typed input.
    pending = st.session_state.pop("pending_question", None)

    # ── Chat input box ─────────────────────────────────────────────────────────
    # st.chat_input() is a sticky input box at the bottom of the page.
    # It only triggers a rerun when the user hits Enter.
    typed = st.chat_input("Ask about your spending...")

    # Process whichever input arrived (suggestion click OR typed message)
    question_to_ask = pending or typed

    if question_to_ask:
        # Show user message immediately
        st.session_state.chat_messages.append({"role": "user", "content": question_to_ask})

        with st.chat_message("user"):
            st.write(question_to_ask)

        # Get AI answer
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("🤖 Thinking..."):
                result = api_post("/ask", json={
                    "question": question_to_ask,
                    "session_id": st.session_state.chat_session_id,
                })

            if result:
                st.session_state.chat_session_id = result["session_id"]
                answer = result["answer"]
                st.markdown(answer)
                st.session_state.chat_messages.append({"role": "assistant", "content": answer})
            else:
                st.error("Could not get an answer. Is the API running?")
