"""
Transaction Categorizer
------------------------
Assigns a spending category to each transaction based on keyword matching.

Why keyword-based and not LLM-based?
Calling the LLM for every transaction would be slow and expensive.
If you have 300 transactions, that's 300 API calls just for categorization.

Keyword matching:
- Handles 80-90% of transactions instantly
- Zero cost
- Works offline
- Predictable (same input always gives same output)

The LLM is reserved for the overall analysis and Q&A — tasks where
natural language understanding genuinely adds value.
"""

from typing import List, Dict

# ── Category Rules ─────────────────────────────────────────────────────────────
# Structure: { "Category Name": ["keyword1", "keyword2", ...] }
#
# Keywords are matched against the LOWERCASE transaction description.
# Order matters — the FIRST matching category wins.
# Put more specific categories before general ones.
# E.g. "amazon prime" should match "Entertainment" before "Shopping".

CATEGORY_RULES: Dict[str, List[str]] = {

    # ── Income ── (check first so salary credits aren't miscategorized)
    'Income': [
        'salary', 'sal cr', 'payroll', 'neft cr', 'imps cr',
        'inward neft', 'inward imps', 'credit interest',
        'interest credit', 'stipend', 'bonus',
    ],

    # ── Investments & Savings ──
    'Investments': [
        'mutual fund', 'zerodha', 'groww', 'upstox', 'angel broking',
        'icicidirect', 'hdfc securities', 'sip', 'elss',
        'nps', 'ppf', 'fd booking', 'fixed deposit', 'rd installment',
        'recurring deposit', 'gold bond',
    ],

    # ── Insurance ──
    'Insurance': [
        'lic', 'life insurance', 'health insurance', 'star health',
        'hdfc life', 'icici pru', 'bajaj allianz', 'policy premium',
        'term insurance', 'car insurance', 'bike insurance',
    ],

    # ── Food & Dining ──
    'Food & Dining': [
        'swiggy', 'zomato', 'restaurant', 'cafe', 'coffee',
        'pizza', 'burger', 'mcdonald', 'kfc', 'domino',
        'subway', 'hotel dining', 'food court', 'dhaba',
        'biryani', 'canteen', 'mess', 'tiffin',
    ],

    # ── Groceries ──
    'Groceries': [
        'bigbasket', 'grofers', 'blinkit', 'zepto', 'instamart',
        'dmart', 'd-mart', 'reliance fresh', 'more supermarket',
        'spencer', 'nature basket', 'supermarket', 'grocery',
        'vegetables', 'kirana', 'milk', 'fruits',
    ],

    # ── Transport ──
    'Transport': [
        'uber', 'ola', 'rapido', 'auto rickshaw',
        'metro', 'dmrc', 'bmrc', 'local train',
        'irctc', 'railway', 'train ticket',
        'indigo', 'air india', 'spicejet', 'vistara', 'akasa',
        'airline', 'flight', 'airport',
        'petrol', 'fuel', 'hp petrol', 'indian oil', 'bharat petroleum',
        'fastag', 'toll',
    ],

    # ── Shopping ──
    'Shopping': [
        'amazon', 'flipkart', 'myntra', 'ajio', 'nykaa',
        'meesho', 'snapdeal', 'shopclues', 'tata cliq',
        'reliance digital', 'croma', 'vijay sales',
        'mall', 'retail', 'store purchase',
    ],

    # ── Entertainment ──
    'Entertainment': [
        'netflix', 'spotify', 'amazon prime', 'hotstar', 'disney',
        'youtube premium', 'apple music', 'gaana', 'jiosaavn',
        'bookmyshow', 'pvr', 'inox', 'cinepolis', 'cinema',
        'gaming', 'steam', 'playstation', 'xbox',
    ],

    # ── Health ──
    'Health': [
        'pharmacy', 'medical store', 'hospital', 'clinic', 'doctor',
        'apollo pharmacy', 'medplus', 'pharmeasy', '1mg', 'netmeds',
        'diagnostic', 'lab test', 'pathology', 'dental', 'vision',
        'gym', 'fitness', 'cult.fit', 'healthifyme',
    ],

    # ── Utilities & Bills ──
    'Utilities': [
        'electricity', 'bescom', 'tata power', 'adani electricity',
        'water bill', 'gas bill', 'piped gas', 'mahanagar gas',
        'internet', 'broadband', 'airtel', 'jio', 'bsnl',
        'mobile recharge', 'prepaid recharge', 'postpaid bill',
        'landline', 'cable tv', 'dth',
    ],

    # ── Education ──
    'Education': [
        'udemy', 'coursera', 'linkedin learning', 'pluralsight',
        'college fee', 'university fee', 'school fee', 'tuition',
        'coaching', 'institute', 'exam fee', 'certification',
        'books', 'stationery', 'notebook',
    ],

    # ── Housing & Rent ──
    'Housing': [
        'rent', 'house rent', 'maintenance', 'society maintenance',
        'property tax', 'home loan', 'housing loan emi',
        'nobroker', 'magicbricks', '99acres',
    ],

    # ── EMIs & Loan Repayments ──
    'Loan & EMI': [
        'emi', 'loan repayment', 'loan emi', 'personal loan',
        'car loan', 'bike loan', 'credit card payment',
        'bajaj finance', 'hdfc loan', 'icici loan',
    ],

    # ── ATM & Cash ──
    'Cash Withdrawal': [
        'atm', 'cash withdrawal', 'atm wd', 'atm wdl',
    ],

    # ── Transfers ──
    'Transfers': [
        'neft', 'imps', 'upi transfer', 'rtgs',
        'transfer to', 'transfer from', 'sent to', 'received from',
    ],

    # ── Bank Charges ──
    'Bank Charges': [
        'annual fee', 'service charge', 'bank charge', 'late fee',
        'overdraft', 'cheque bounce', 'sms charges',
    ],
}


def categorize_transaction(description: str) -> str:
    """
    Match a single transaction description to a category.

    Returns category name as a string.
    Returns 'Other' if no keyword matches.

    Why 'Other' instead of None or empty string?
    'Other' is a valid category you can display and filter on.
    None would require null checks everywhere.
    Empty string would break groupings in charts.
    """
    if not description:
        return 'Other'

    description_lower = description.lower()

    for category, keywords in CATEGORY_RULES.items():
        for keyword in keywords:
            if keyword in description_lower:
                return category

    return 'Other'


def categorize_transactions(transactions: List[Dict]) -> List[Dict]:
    """
    Add a 'category' field to every transaction dict in the list.

    Modifies in-place AND returns the list — convenient for chaining:
        transactions = categorize_transactions(parse_csv_statement(file))
    """
    for txn in transactions:
        txn['category'] = categorize_transaction(txn.get('description', ''))
    return transactions


def get_category_summary(transactions: List[Dict]) -> Dict[str, Dict]:
    """
    Summarize spending by category.

    Returns:
    {
        "Food & Dining": {"total": 4500.0, "count": 12, "transactions": [...]},
        "Transport":     {"total": 1200.0, "count": 8,  "transactions": [...]},
        ...
    }

    Why include the transaction list inside each category?
    The LLM can use this to answer detailed questions like
    "Which Swiggy order was the most expensive?" without
    needing to search through all transactions.
    """
    summary: Dict[str, Dict] = {}

    for txn in transactions:
        category = txn.get('category', 'Other')
        amount = txn.get('amount', 0.0)

        if category not in summary:
            summary[category] = {
                'total':        0.0,
                'count':        0,
                'transactions': [],
            }

        summary[category]['total']  += amount
        summary[category]['count']  += 1
        summary[category]['transactions'].append(txn)

    # Round totals for clean display
    for cat in summary:
        summary[cat]['total'] = round(summary[cat]['total'], 2)

    return summary
