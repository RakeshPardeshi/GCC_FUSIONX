"""
Generate LLM-based strategy summaries for a single customer.
Usage:
    python scripts/03_llm_summaries.py <customer_id>

This script will:
- Load master and modeling outputs
- Build a prompt with customer signals
- Call OpenAI (if OPENAI_API_KEY set) to generate strategies
- Fallback to heuristic summaries if no API key or API call fails
"""
import os
import sys
import json
import pandas as pd
from textwrap import dedent

ROOT = os.path.dirname(os.path.dirname(__file__))
MASTER_PATH = os.path.join(ROOT, 'data', 'master', 'customer_360.parquet')
MODEL_OUT = os.path.join(ROOT, 'data', 'intermediate', 'modeling_output.parquet')
OUT_DIR = os.path.join(ROOT, 'data', 'intermediate')
os.makedirs(OUT_DIR, exist_ok=True)


import json
import re

def parse_llm_strategies(response):
    # 1. Get the nested string from the 'raw_text' key
    raw_content = response.get("raw_text", "")
    
    # 2. Remove Markdown code blocks (```json ... ```) using Regex
    # This looks for everything between the triple backticks
    clean_json_str = re.sub(r"```json\n|\n```", "", raw_content).strip()
    
    try:
        # 3. Parse the cleaned string into a dictionary
        strategy_dict = json.loads(clean_json_str)
        return strategy_dict
    except json.JSONDecodeError as e:
        print(f"Failed to parse inner JSON: {e}")
        return None


customer_id = None
if len(sys.argv) > 1:
    customer_id = sys.argv[1]
else:
    print('Usage: python scripts/03_llm_summaries.py <customer_id>')
    sys.exit(1)

# Load data
master = pd.read_parquet(MASTER_PATH) if os.path.exists(MASTER_PATH) else pd.DataFrame()
model = pd.read_parquet(MODEL_OUT) if os.path.exists(MODEL_OUT) else pd.DataFrame()

if master.empty:
    print('Master dataset not found at', MASTER_PATH)
    sys.exit(2)

# Merge
if not model.empty:
    df = master.merge(model[['customer_id','churn_risk','priority_score','upsell_proxy_score','cross_sell_proxy_score','upsell_label','cross_sell_label']], on='customer_id', how='left')
else:
    df = master

if customer_id not in df['customer_id'].values:
    print('Customer id not found in master:', customer_id)
    sys.exit(3)

row = df[df['customer_id']==customer_id].iloc[0].to_dict()

# Build prompt
prompt = dedent(f"""
You are a SaaS customer success expert. Given the customer signals below, generate concise recommendations.

### INSTRUCTIONS:
1) Retention strategy for churn risk (3 bullet actions)
2) Expansion strategy (how to expand usage or ARR) (3 bullets)
3) Upsell strategy (3 bullets)
4) Cross-sell strategy (3 bullets)

### CONSTRAINT:
Respond ONLY with a valid JSON object. 
Do NOT include markdown formatting, triple backticks (```), or any lead-in text like "Here is your JSON". 

### SCHEMA:
{{
  "retention_strategy": ["string", "string", "string"],
  "expansion_strategy": ["string", "string", "string"],
  "upsell_strategy": ["string", "string", "string"],
  "cross_sell_strategy": ["string", "string", "string"]
}}

Customer signals:
{json.dumps(row, default=str, indent=2)}
""")

llm_output = None

# --- OPTION 1: OPENAI MODEL ---
if os.environ.get('OPENAI_API_KEY'):
    try:
        from openai import OpenAI
        client = OpenAI(api_key = os.environ.get("OPENAI_API_KEY"),)   
                 # defaults to os.environ.get("OPENAI_API_KEY")

        resp =client.chat.completions.create(model="gpt-3.5-turbo",
        messages=[
                {"role":"system","content":"You are a helpful customer success and revenue operations assistant."},
                {"role":"user","content":prompt}
            ],
            response_format={ "type": "json_object" },
            max_tokens=600,
            temperature=0.2)
        content = resp.choices[0].message.content.strip()

        try:
            llm_output = json.loads(content)
        except Exception:
            llm_output = {"raw_text": content}
    except Exception as e:
        print(f"OpenAI Call Failed: {e}")
        llm_output = None

# --- OPTION 2: HEURISTIC MODEL (Fallback) ---
if llm_output is None:
    # Logic triggered if API key is missing or OpenAI call failed
    retention = []
    expansion = []
    upsell = []
    cross = []

    churn_risk = float(row.get('churn_risk') or 0)
    health = float(row.get('health_score') or row.get('health_score_provisional') or 0)
    adv_mean = float(row.get('adv_mean') or 0)

    if churn_risk > 0.6 or health < 40:
        retention = [
            "Immediate CSM outreach: schedule a technical review call within 7 days.",
            "Offer short-term incentives or pilot for sticky features.",
            "Resolve top support issues: prioritize P1/P2 tickets immediately."
        ]
    else:
        retention = [
            "Quarterly business review to surface expansion opportunities.",
            "Proactive adoption playbooks and tailored success plans.",
            "Monitor CSAT and fast-track support when sentiment drops."
        ]

    if adv_mean < 0.4 and (row.get('usage_per_user',0) > 5):
        upsell = [
            "Offer advanced analytics addon trial targeted to power users.",
            "Host a workshop showcasing ROI from automation features.",
            "Provide packaged pricing for feature bundles to reduce friction."
        ]
    else:
        upsell = [
            "Identify power users and propose higher-tier plans with premium support.",
            "Bundle high-value features into a promotional upgrade.",
            "Leverage customer success stories to demonstrate expanded value."
        ]

    if row.get('feature_adoption_integrations',0) < 0.3:
        cross = [
            "Propose integrations services to reduce manual work.",
            "Run a discovery session to map complementary modules.",
            "Offer implementation credits for first-time integration adopters."
        ]
    else:
        cross = [
            "Identify adjacent modules frequently licensed together.",
            "Use technical proof-of-value to reduce integration friction.",
            "Introduce success metrics to justify cross-sell investments."
        ]

    expansion = [
        "Run an outcomes workshop to quantify additional seats/modules required.",
        "Create a pilot expansion with KPIs and a short-term pricing incentive.",
        "Align executive sponsor to accelerate procurement."
    ]

    llm_output = {
        "retention_strategy": retention,
        "expansion_strategy": expansion,
        "upsell_strategy": upsell,
        "cross_sell_strategy": cross,
        "note": "heuristic_fallback"
    }

# Save and print
out_path = os.path.join(OUT_DIR, f'llm_summaries_{customer_id}.json')
with open(out_path, 'w', encoding='utf-8') as f:
    json.dump(llm_output, f, indent=2, ensure_ascii=False)

print(json.dumps(llm_output, indent=2, ensure_ascii=False))