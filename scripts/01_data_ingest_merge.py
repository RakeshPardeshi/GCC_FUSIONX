# scripts/01_data_ingest_merge.py

"""
Create a master Customer 360 dataset from the workbook.
Saves outputs to data/intermediate/ and data/master/.
"""

import os
import pandas as pd
import numpy as np

INPUT_XLSX = "data/raw/Problem_Statement 3.xlsx"  # place workbook here
OUT_DIR = "data/master"
INTER_DIR = "data/intermediate"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(INTER_DIR, exist_ok=True)

def safe_read_excel(path):
    x = pd.ExcelFile(path)
    sheets = {name: x.parse(name) for name in x.sheet_names}
    return sheets

def preprocess_customer_master(df):
    df = df.copy()
    for c in ["contract_start_date", "renewal_date"]:
        if c in df.columns:
            df[c] = pd.to_datetime(df[c], errors="coerce")
    return df

def aggregate_weekly_usage(df):
    df = df.copy()
    df['week_start'] = pd.to_datetime(df['week_start'], errors='coerce')
    # basic aggregates by customer
    agg = df.groupby('customer_id').agg(
        usage_last_week = ('usage_score', 'last'),
        usage_mean_12w = ('usage_score', 'mean'),
        active_users_mean = ('active_users', 'mean'),
        sessions_mean = ('sessions', 'mean'),
        feature_core_mean = ('feature_adoption_core', 'mean'),
        feature_ai_mean = ('feature_adoption_ai_assist', 'mean'),
        weeks_reported = ('week_start', 'nunique')
    ).reset_index()
    return agg

def aggregate_support(df):
    df = df.copy()
    df['week_start'] = pd.to_datetime(df['week_start'], errors='coerce')
    agg = df.groupby('customer_id').agg(
        tickets_last_week = ('tickets_created', 'last'),
        tickets_mean = ('tickets_created', 'mean'),
        sla_breaches_mean = ('sla_breaches', 'mean'),
        avg_first_response_hrs_mean = ('avg_first_response_hrs', 'mean'),
        avg_resolution_hrs_mean = ('avg_resolution_hrs', 'mean'),
        csat_mean = ('csat_score', 'mean'),
        reopen_rate_mean = ('reopen_rate', 'mean'),
    ).reset_index()
    return agg

def aggregate_billing(df):
    df = df.copy()
    df['invoice_date'] = pd.to_datetime(df['invoice_date'], errors='coerce')
    # billing summary per customer
    agg = df.groupby('customer_id').agg(
        invoices_count = ('invoice_id', 'nunique'),
        invoice_amount_sum = ('invoice_amount_inr', 'sum'),
        invoice_amount_mean = ('invoice_amount_inr', 'mean'),
        days_overdue_max = ('days_overdue', 'max'),
        billing_issues_count = ('billing_issue_flag', 'sum')
    ).reset_index()
    # compute unpaid_count separately (lambda inside agg caused TypeError)
    unpaid = df.assign(unpaid_flag = ~df['invoice_status'].str.lower().eq('paid')).groupby('customer_id')['unpaid_flag'].sum().rename('unpaid_count').reset_index()
    agg = agg.merge(unpaid, on='customer_id', how='left')
    return agg

def aggregate_crm(df):
    df = df.copy()
    df['week_start'] = pd.to_datetime(df['week_start'], errors='coerce')
    agg = df.groupby('customer_id').agg(
        emails_mean = ('emails_sent', 'mean'),
        meetings_mean = ('meetings_held', 'mean'),
        calls_mean = ('calls_made', 'mean'),
        qbr_count = ('qbr_completed', 'sum'),
    ).reset_index()
    return agg

def build_master(sheets):
    # Expected sheet names from the prompt; fall back to common names
    cm = sheets.get('Customer_Master') #or sheets.get('Customer Master') or sheets.get('Customer_Master ')
    usage = sheets.get('Usage_Weekly') #or sheets.get('Usage Weekly') or sheets.get('Usage_Weekly ')
    support = sheets.get('Support_Weekly') #or sheets.get('Support Weekly')
    billing = sheets.get('Billing_Invoices') #or sheets.get('Billing Invoices')
    crm = sheets.get('CRM_Activity_Weekly') #or sheets.get('CRM Activity Weekly')
    outcomes = sheets.get('Customer_Outcomes') #or sheets.get('Customer Outcomes')

    if cm is None:
        raise RuntimeError("Customer_Master sheet not found in workbook.")

    cm = preprocess_customer_master(cm)
    dfs = [cm]

    # optional aggregations
    if usage is not None:
        usage_agg = aggregate_weekly_usage(usage)
        usage_agg.to_parquet(os.path.join(INTER_DIR, "usage_agg.parquet"))
        dfs.append(usage_agg)
    if support is not None:
        sup_agg = aggregate_support(support)
        sup_agg.to_parquet(os.path.join(INTER_DIR, "support_agg.parquet"))
        dfs.append(sup_agg)
    if billing is not None:
        bill_agg = aggregate_billing(billing)
        bill_agg.to_parquet(os.path.join(INTER_DIR, "billing_agg.parquet"))
        dfs.append(bill_agg)
    if crm is not None:
        crm_agg = aggregate_crm(crm)
        crm_agg.to_parquet(os.path.join(INTER_DIR, "crm_agg.parquet"))
        dfs.append(crm_agg)
    if outcomes is not None:
        dfs.append(outcomes)

    # sequential left merges on customer_id
    master = dfs[0]
    for d in dfs[1:]:
        if 'customer_id' in d.columns:
            master = master.merge(d, on='customer_id', how='left')
        else:
            # try different join key
            pass

    # Basic derived fields
    master['arr_inr'] = pd.to_numeric(master.get('arr_inr', master.get('arr_inr')), errors='coerce')
    master['days_to_renewal'] = (master['renewal_date'] - pd.Timestamp.today()).dt.days
    # provisional health_score: weighted combination (will be improved later)
    master['health_score_provisional'] = (
        (master.get('usage_mean_12w', 0).fillna(0) * 0.4) +
        ( (5 - master.get('csat_mean', 3)).fillna(0) * 10 * 0.2 ) +  # transform csat lower->worse
        ( (1 - (master.get('billing_issues_count', 0)/ (1+master.get('invoices_count',1)))).fillna(0) * 100 * 0.2 ) +
        (master.get('meetings_mean', 0).fillna(0) * 0.2)
    )

    # persist master
    master_path = os.path.join(OUT_DIR, "customer_360.parquet")
    master.to_parquet(master_path, index=False)
    master.to_csv(os.path.join(OUT_DIR, "customer_360.csv"), index=False)
    print(f"Master dataset written to {master_path}")
    return master

def main():
    sheets = safe_read_excel(INPUT_XLSX)
    master = build_master(sheets)
    print("Done. Rows in master:", len(master))

if __name__ == "__main__":
    main()