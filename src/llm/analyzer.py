"""
LLM Analyzer — Groq + Llama 3.3 70B
--------------------------------------
This is the brain of the application.

It takes your transaction data and uses an LLM to:
1. Generate a full spending report with insights
2. Answer any question you ask about your spending
3. Maintain conversation history so follow-up questions work

Why Groq?
Groq runs Llama 3.3 70B on custom hardware (LPU chips) making it
extremely fast — responses in under 2 seconds. Free tier with no
credit card required.

Why Llama 3.3 70B?
It's one of the best open-source models available. At 70 billion
parameters it handles complex financial analysis very well.

Swapping to Claude/Gemini later:
Change the client and model name — the rest of the code stays identical.
"""

import os
import json
import logging
from typing import List, Dict, Tuple, Optional
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Client Setup ───────────────────────────────────────────────────────────────
# Create the client once at module level — reused for all requests.
# Why not create it per request?
# Creating a client involves reading env vars and setting up connections.
# Doing it once at startup is faster and cleaner.

client = Groq(api_key=os.getenv('GROQ_API_KEY'))

# Model to use — Llama 3.3 70B is the best free model on Groq
MODEL = 'llama-3.3-70b-versatile'

# ── System Prompt ──────────────────────────────────────────────────────────────
# The system prompt sets the LLM's role and behaviour for the entire session.
# Think of it as briefing an analyst before they start work.
# Good system prompts are specific, not generic.

SYSTEM_PROMPT = """You are a personal finance analyst assistant.
You have been given the user's real bank transaction data.

Your responsibilities:
1. Analyze spending patterns clearly and honestly
2. Identify the top spending categories and specific merchants
3. Highlight any concerning patterns (overspending, frequent small purchases adding up)
4. Recognize positive financial habits (savings, investments)
5. Answer specific questions accurately using only the data provided

Rules you must follow:
- Always be specific with numbers (e.g., "Rs 4,500 on food" not "a lot on food")
- Never make up transactions that are not in the data
- If asked about something not in the data, say so clearly
- Format currency as Rs X,XXX.XX
- Keep responses clear and well structured with headers
- Be encouraging but honest about problem areas"""


# ══════════════════════════════════════════════════════════════════════════════
# Core LLM call
# ══════════════════════════════════════════════════════════════════════════════

def _call_llm(messages: List[Dict]) -> str:
    """
    Make a single call to the LLM and return the response text.

    Why separate this into its own function?
    Every feature (report, Q&A) calls the LLM differently but they all
    need the same error handling and logging. Centralizing it here means
    we fix error handling once and all features benefit.

    The messages list follows the OpenAI chat format:
    [
        {"role": "system",    "content": "You are..."},
        {"role": "user",      "content": "How much did I spend?"},
        {"role": "assistant", "content": "You spent Rs 4,500..."},
        {"role": "user",      "content": "Which was the biggest?"},
    ]
    This format is universal — Groq, OpenAI, Claude all use it.
    """
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.3,   # Lower = more factual, less creative
                               # Good for financial analysis where accuracy matters
            max_tokens=4096,   # Max length of the response
        )
        return response.choices[0].message.content

    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise


# ══════════════════════════════════════════════════════════════════════════════
# Feature 1: Spending Report
# ══════════════════════════════════════════════════════════════════════════════

def generate_spending_report(
    transactions: List[Dict],
    spending_summary: Dict,
    stats: Dict,
) -> str:
    """
    Generate a full AI spending report from transaction data.

    Why send both summary AND raw transactions?
    - Summary gives the big picture (Rs 4,500 on food across 12 transactions)
    - Raw transactions let the LLM answer specific questions if asked
      ("What was my biggest single purchase?")

    Why not send ALL transactions?
    LLMs have context window limits (max tokens they can process).
    Sending 1000 transactions would be expensive and slow.
    The summary captures the important patterns efficiently.
    """

    # Format the spending summary nicely for the prompt
    summary_lines = []
    for category, data in sorted(
        spending_summary.items(),
        key=lambda x: x[1]['total_spent'],
        reverse=True
    ):
        summary_lines.append(
            f"  - {category}: Rs {data['total_spent']:,.2f} "
            f"({data['count']} transactions)"
        )
    summary_text = '\n'.join(summary_lines)

    # Send only the 100 most recent transactions to keep prompt size manageable
    recent_txns = transactions[:100]
    transactions_text = json.dumps(recent_txns, indent=2)

    prompt = f"""Here is my complete bank statement analysis:

## Overall Stats
- Total transactions: {stats['total_transactions']}
- Total income:  Rs {stats['total_income']:,.2f}
- Total spent:   Rs {stats['total_spent']:,.2f}
- Net savings:   Rs {stats['net_savings']:,.2f}
- Period: {stats['date_range']['from']} to {stats['date_range']['to']}

## Spending by Category
{summary_text}

## Recent Transactions (last 100)
{transactions_text}

Please write a comprehensive personal finance report with these sections:
1. **Executive Summary** — income vs spending in 2-3 sentences
2. **Top Spending Areas** — where is most money going?
3. **Spending Patterns** — any interesting habits or trends?
4. **Areas of Concern** — anything I should watch out for?
5. **What You Are Doing Well** — positive financial habits
6. **3 Actionable Recommendations** — specific things I can do to improve"""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": prompt},
    ]

    logger.info("Generating spending report...")
    report = _call_llm(messages)
    logger.info("Report generated successfully")
    return report


# ══════════════════════════════════════════════════════════════════════════════
# Feature 2: Q&A with conversation memory
# ══════════════════════════════════════════════════════════════════════════════

def answer_question(
    question: str,
    transactions: List[Dict],
    spending_summary: Dict,
    stats: Dict,
    conversation_history: Optional[List[Dict]] = None,
) -> Tuple[str, List[Dict]]:
    """
    Answer a specific question about spending.
    Maintains conversation history for follow-up questions.

    Returns:
        (answer_text, updated_conversation_history)

    Why return the history?
    The caller (FastAPI endpoint) stores the history and passes it back
    on the next question. This gives Claude memory of the conversation.

    Example multi-turn conversation:
        User:      "How much did I spend on food?"
        Assistant: "You spent Rs 4,500 on food across 12 transactions"
        User:      "Which restaurant was most expensive?"  ← needs context!
        Assistant: "Zomato had your biggest order at Rs 850"

    Without history, the second question has no context and fails.
    """

    if conversation_history is None:
        conversation_history = []

    # Build context — only include this in the FIRST message of a conversation
    # After that, the history already contains the context
    if not conversation_history:
        summary_lines = []
        for category, data in sorted(
            spending_summary.items(),
            key=lambda x: x[1]['total_spent'],
            reverse=True
        ):
            summary_lines.append(
                f"  - {category}: Rs {data['total_spent']:,.2f} "
                f"({data['count']} transactions)"
            )

        context = f"""Here is the user's financial data for reference:

Overall Stats:
- Income: Rs {stats['total_income']:,.2f}
- Spent:  Rs {stats['total_spent']:,.2f}
- Period: {stats['date_range']['from']} to {stats['date_range']['to']}

Spending by Category:
{chr(10).join(summary_lines)}

Recent Transactions:
{json.dumps(transactions[:100], indent=2)}

User question: {question}"""

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": context},
        ]
    else:
        # Follow-up question — just append to existing history
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            *conversation_history,
            {"role": "user", "content": question},
        ]

    answer = _call_llm(messages)

    # Update history for next turn
    # We store only user/assistant messages (not system)
    if not conversation_history:
        updated_history = [
            {"role": "user",      "content": context},
            {"role": "assistant", "content": answer},
        ]
    else:
        updated_history = [
            *conversation_history,
            {"role": "user",      "content": question},
            {"role": "assistant", "content": answer},
        ]

    return answer, updated_history
