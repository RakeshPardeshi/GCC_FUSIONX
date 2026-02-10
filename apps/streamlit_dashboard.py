"""
Streamlit Customer 360 Dashboard
- Loads master and modeling outputs from data folders
- Shows unified customer profile, health score, churn risk, opportunity scores
- Allows selecting a customer to view LLM-generated strategies (calls external script)

Run:
streamlit run apps/streamlit_dashboard.py
"""
import os
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(__file__))
MASTER_PATH = os.path.join(ROOT, 'data', 'master', 'customer_360.parquet')
MODEL_OUT = os.path.join(ROOT, 'data', 'intermediate', 'modeling_output.parquet')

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


@st.cache_data
def load_data():
    master = pd.read_parquet(MASTER_PATH) if os.path.exists(MASTER_PATH) else pd.DataFrame()
    model = pd.read_parquet(MODEL_OUT) if os.path.exists(MODEL_OUT) else pd.DataFrame()
    # include proxy scores from modeling output so dashboard can show opportunities
    merge_cols = ['customer_id','churn_risk','priority_score','upsell_label','cross_sell_label','upsell_proxy_score','cross_sell_proxy_score']
    available_merge = [c for c in merge_cols if not model.empty and c in model.columns]
    if not master.empty and not model.empty and len(available_merge) > 0:
        # always merge on customer_id and whatever proxy/label columns are present
        cols_to_merge = ['customer_id'] + [c for c in available_merge if c != 'customer_id']
        merged = master.merge(model[cols_to_merge], on='customer_id', how='left')
    else:
        merged = master.copy()
    # ensure opportunity columns exist with safe defaults to avoid KeyErrors
    for col in ['upsell_proxy_score','cross_sell_proxy_score','upsell_label','cross_sell_label','churn_risk','priority_score']:
        if col not in merged.columns:
            merged[col] = 0 if 'label' in col else 0.0
    return merged, master, model

merged, master, model = load_data()

# Ensure merged has a health_score column for display (fallback to provisional)
if 'health_score' not in merged.columns:
    if 'health_score_provisional' in merged.columns:
        merged['health_score'] = merged['health_score_provisional']
    else:
        merged['health_score'] = 0.0

st.set_page_config(page_title='GCC FUSIONX', layout='wide')
st.title('Customer Growth Command Center')

if merged.empty:
    st.warning('Master or modeling outputs not found. Run ingestion and modeling scripts first.')
else:
    # Create tabs for Portfolio, Customer 360, and Churn & Expansion
    tab_portfolio, tab_customer, tab_churn = st.tabs(['Portfolio View', 'Customer 360', 'Churn & Expansion'])

    # Portfolio View: filters + priority accounts
    with tab_portfolio:
        left, right = st.columns([1,3])
        with left:
            st.subheader('Filters')
            region = st.multiselect('Region', options=sorted(merged['region'].dropna().unique().tolist()), default=sorted(merged['region'].dropna().unique().tolist()))
            segment = st.multiselect('Segment', options=sorted(merged['segment'].dropna().unique().tolist()), default=sorted(merged['segment'].dropna().unique().tolist()))
            tier = st.multiselect('Tier', options=sorted(merged['customer_tier'].dropna().unique().tolist()), default=sorted(merged['customer_tier'].dropna().unique().tolist()))
            churn_top_n = st.number_input('Show top N priority accounts', min_value=1, max_value=100, value=10)

        df_filt = merged[merged['region'].isin(region) & merged['segment'].isin(segment) & merged['customer_tier'].isin(tier)].copy()

        # Ensure health_score exists (fallback to provisional) to avoid KeyError in displays
        if 'health_score' not in df_filt.columns:
            if 'health_score_provisional' in df_filt.columns:
                df_filt['health_score'] = df_filt['health_score_provisional']
            else:
                df_filt['health_score'] = 0.0

        with right:
            st.subheader('Priority Accounts')
            st.dataframe(df_filt.sort_values('priority_score', ascending=False).head(int(churn_top_n))[['customer_id','customer_name','region','segment','arr_inr','health_score','churn_risk','priority_score']])

        st.markdown('---')
        st.subheader('Summary KPIs')
        cols = st.columns(4)
        cols[0].metric('Total Customers', int(len(merged)))
        cols[1].metric('Avg Health Score', f"{merged.get('health_score', merged.get('health_score_provisional')).mean():.1f}")
        cols[2].metric('Avg Churn Risk', f"{merged['churn_risk'].fillna(0).mean():.2f}")
        cols[3].metric('Total ARR', f"{int(merged['arr_inr'].fillna(0).sum()):,}")

        # Additional KPI: observed churn rate (from outcomes if available)
        try:
            if 'churned_flag' in merged.columns:
                churn_rate = merged['churned_flag'].fillna(0).mean()
            else:
                # try raw outcomes sheet
                raw_xlsx = os.path.join(ROOT, 'data', 'raw', 'Problem_Statement 3.xlsx')
                if os.path.exists(raw_xlsx):
                    co = pd.read_excel(raw_xlsx, sheet_name='Customer_Outcomes') if 'Customer_Outcomes' in pd.ExcelFile(raw_xlsx).sheet_names else pd.DataFrame()
                    churn_rate = co['churned_flag'].fillna(0).mean() if not co.empty and 'churned_flag' in co.columns else 0.0
                else:
                    churn_rate = 0.0
        except Exception:
            churn_rate = 0.0
        st.write(f"Observed churn rate (snapshot): {churn_rate:.2%}")

        # Weekly trends: usage, CSAT, billing (if raw weekly sheets available)
        st.markdown('---')
        st.subheader('Weekly Trends (usage / CSAT / billing)')
        try:
            raw_xlsx = os.path.join(ROOT, 'data', 'raw', 'Problem_Statement 3.xlsx')
            if os.path.exists(raw_xlsx):
                xls = pd.ExcelFile(raw_xlsx)
                # usage trends
                if 'Usage_Weekly' in xls.sheet_names:
                    usage = pd.read_excel(raw_xlsx, sheet_name='Usage_Weekly')
                    usage['week_start'] = pd.to_datetime(usage['week_start'], errors='coerce')
                    usage_trend = usage.groupby('week_start').agg(avg_usage=('usage_score','mean'), avg_active=('active_users','mean'), avg_sessions=('sessions','mean')).sort_index()
                    st.write('Usage')
                    st.line_chart(usage_trend)
                # csat trends
                if 'Support_Weekly' in xls.sheet_names:
                    support = pd.read_excel(raw_xlsx, sheet_name='Support_Weekly')
                    support['week_start'] = pd.to_datetime(support['week_start'], errors='coerce')
                    csat_trend = support.groupby('week_start')['csat_score'].mean().sort_index()
                    st.write('CSAT')
                    st.line_chart(csat_trend)
                # billing trends (invoice amounts by week)
                if 'Billing_Invoices' in xls.sheet_names:
                    bills = pd.read_excel(raw_xlsx, sheet_name='Billing_Invoices')
                    bills['invoice_date'] = pd.to_datetime(bills['invoice_date'], errors='coerce')
                    bills['week'] = bills['invoice_date'].dt.to_period('W').apply(lambda r: r.start_time)
                    billing_trend = bills.groupby('week')['invoice_amount_inr'].sum().sort_index()
                    st.write('Billing (sum invoice amount per week)')
                    st.line_chart(billing_trend)
            else:
                st.info('Raw weekly sheets not found in data/raw; weekly trends unavailable.')
        except Exception as e:
            st.info('Could not build weekly trends: ' + str(e))

    # Customer 360 tab: detailed profile + explainability + LLM actions
    with tab_customer:
        st.subheader('Customer 360 Profile')
        # allow selecting from filtered df if exists else all
        selector_df = df_filt if 'df_filt' in locals() and not df_filt.empty else merged
        cust = st.selectbox('Select customer', options=selector_df['customer_id'].unique())
        if cust:
            row = merged[merged['customer_id']==cust].iloc[0]
            c1, c2, c3 = st.columns(3)
            c1.metric('Health Score', f"{row.get('health_score', row.get('health_score_provisional', 'NA')):.1f}")
            c2.metric('Churn Risk', f"{row.get('churn_risk', 0):.2f}")
            c3.metric('Priority (ARR x Risk)', f"{row.get('priority_score', 0):,.0f}")



            st.markdown('---')
            # Create three columns for the tables in one row
            col_info, col_usage, col_opps = st.columns(3)

            with col_info:
                st.markdown('### 📋 Basic Info')
                basic_info = {
                    'Metric': ['Customer ID', 'Name', 'Segment', 'Region', 'Industry', 'ARR (INR)', 'Renewal Date'],
                    'Value': [
                        str(row.get('customer_id', 'N/A')),
                        str(row.get('customer_name', 'N/A')),
                        str(row.get('segment', 'N/A')),
                        str(row.get('region', 'N/A')),
                        str(row.get('industry', 'N/A')),
                        str(row.get('arr_inr', 'N/A')),
                        str(row.get('renewal_date', 'N/A'))
                    ]
                }
                st.table(pd.DataFrame(basic_info))

            with col_usage:
                st.markdown('### 📊 Usage & Support')
                usage_snapshot = {
                    'Metric': ['Usage Score', 'Active Users (mean)', 'Sessions (mean)', 'CSAT (mean)', 'Tickets (mean)'],
                    'Value': [
                        str(round(float(row.get('usage_mean_12w', 0) or 0), 2)),
                        str(round(float(row.get('active_users_mean', 0) or 0), 2)),
                        str(round(float(row.get('sessions_mean', 0) or 0), 2)),
                        str(round(float(row.get('csat_mean', 0) or 0), 2)),
                        str(round(float(row.get('tickets_mean', 0) or 0), 2))
                    ]
                }
                st.table(pd.DataFrame(usage_snapshot))

            with col_opps:
                st.markdown('### 🚀 Opportunity Signals')
                opp_signals = {
                    'Metric': ['Upsell Proxy', 'Cross-sell Proxy', 'Upsell Label', 'Cross-sell Label'],
                    'Value': [
                        str(round(float(row.get('upsell_proxy_score', 0) or 0), 3)),
                        str(round(float(row.get('cross_sell_proxy_score', 0) or 0), 3)),
                        str(row.get('upsell_label', 'N/A')),
                        str(row.get('cross_sell_label', 'N/A'))
                    ]
                }
                st.table(pd.DataFrame(opp_signals))
            
            st.markdown('---')









            # Explainability (existing logic)
            st.markdown('**Dissatisfaction drivers (explainability)**')
            try:
                import lightgbm as lgb
                import shap
                import numpy as np

                # load modeling dataframe to get feature values for this customer
                model_df_path = os.path.join(ROOT, 'data', 'intermediate', 'modeling_output.parquet')
                if os.path.exists(model_df_path):
                    model_df = pd.read_parquet(model_df_path)
                else:
                    model_df = pd.DataFrame()

                churn_model_path = os.path.join(ROOT, 'models', 'churn_model.txt')
                if os.path.exists(churn_model_path) and not model_df.empty and cust in model_df['customer_id'].values:
                    booster = lgb.Booster(model_file=churn_model_path)
                    # Align to model's expected feature names
                    expected_feats = booster.feature_name()
                    # create missing features with zeros
                    for f in expected_feats:
                        if f not in model_df.columns:
                            model_df[f] = 0.0
                    # drop any extra columns and order exactly as expected
                    X_row = model_df.loc[model_df['customer_id']==cust, expected_feats]
                    if X_row.shape[0] > 1:
                        X_row = X_row.iloc[[0]]
                    # compute shap values
                    explainer = shap.TreeExplainer(booster)
                    shap_vals = explainer.shap_values(X_row)
                    if isinstance(shap_vals, (list, tuple)):
                        vals = shap_vals[1].flatten()
                    else:
                        vals = shap_vals.flatten()
                    df_shap = pd.Series(vals, index=expected_feats).sort_values(key=lambda s: np.abs(s), ascending=False).head(10)

                    st.write('Top drivers (SHAP) for churn risk — positive increases risk, negative reduces risk')
                    st.bar_chart(pd.DataFrame({'shap_value': df_shap.abs(), 'signed': df_shap}).rename_axis('feature'))

                else:
                    sample_path = os.path.join(ROOT, 'data', 'intermediate', 'churn_model_shap_sample.parquet')
                    if os.path.exists(sample_path):
                        s = pd.read_parquet(sample_path)
                        mean_abs = s.abs().mean().sort_values(ascending=False).head(10)
                        st.write('Top drivers (SHAP sample fallback)')
                        st.bar_chart(mean_abs)
                    else:
                        st.info('SHAP explanation not available (model or sample missing).')
            except Exception as e:
                st.info('Explainability not available: ' + str(e))

            st.markdown('**Actions**')
            if st.button('Generate Strategies for this customer'):
                st.info('Calling summarization script...')
                try:
                    from subprocess import check_output, CalledProcessError
                    import json
                    out = check_output(["python", os.path.join(ROOT, 'scripts', '03_llm_summaries.py'), str(cust)], universal_newlines=True)
                    print(out)  # for debugging
                    # Parse the JSON response
                    data = json.loads(out)

                    # 2. Handle the "Double Wrap"
                    # If data is a string, it means the script returned a JSON string inside a JSON string
                    if isinstance(data, str):
                        data = json.loads(data)
            
                    # 3. Handle the 'raw_text' wrapper specifically
                    if isinstance(data, dict) and "raw_text" in data:
                        import re
                        # Extract content and strip markdown backticks
                        inner_str = data["raw_text"]
                        clean_content = re.sub(r"```json|```", "", inner_str).strip()
                        data = json.loads(clean_content)

                    # 4. Final Safety Check: Ensure data is now a dict
                    if not isinstance(data, dict):
                        st.error("Data format is invalid. Expected a dictionary.")
                        st.stop()


                    #data = parse_llm_strategies(out)
                    st.success('Strategies Generated Successfully')

                    # Create organized UI for the output
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        with st.expander("🛡️ Retention Strategy", expanded=True):
                            for item in data.get('retention_strategy', []):
                                st.write(f"- {item}")
                        
                        with st.expander("📈 Expansion Strategy", expanded=True):
                            for item in data.get('expansion_strategy', []):
                                st.write(f"- {item}")

                    with col_b:
                        with st.expander("⬆️ Upsell Strategy", expanded=True):
                            for item in data.get('upsell_strategy', []):
                                st.write(f"- {item}")
                        
                        with st.expander("🔗 Cross-sell Strategy", expanded=True):
                            for item in data.get('cross_sell_strategy', []):
                                st.write(f"- {item}")
                    
                    if data.get('note') == 'heuristic_fallback':
                        st.warning("⚠️ Note: Using Heuristic Model (OpenAI Key not detected).")

                except CalledProcessError as e:
                    st.error(f'Script error: {e.output if hasattr(e, "output") else e}')
                except Exception as e:
                    st.error(f'System error: {str(e)}')

            if st.button('Export customer report (CSV)'):
                cust_df = merged[merged['customer_id']==cust]
                fn = f"customer_report_{cust}_{pd.Timestamp.today().strftime('%Y%m%d')}.csv"
                cust_df.to_csv(fn, index=False)
                with open(fn, 'rb') as f:
                    st.download_button('Download CSV', f, file_name=fn)

    # Churn & Expansion tab: prioritized lists and top opportunities
    with tab_churn:
        st.subheader('Prioritized Churn & Growth Opportunities')
        col1, col2 = st.columns([1,1])

        with col1:
            top_n_churn = st.number_input('Top N churners', min_value=1, max_value=100, value=10, key='top_churn')
            churn_df = merged[['customer_id','customer_name','churn_risk','arr_inr','health_score']].copy()
            churn_df['churn_risk'] = churn_df['churn_risk'].fillna(0)
            churn_df = churn_df.sort_values('churn_risk', ascending=False).head(int(top_n_churn))
            st.subheader(f'Top {int(top_n_churn)} churn risk accounts')
            st.dataframe(churn_df.reset_index(drop=True))

        with col2:
            top_n_upsell = st.number_input('Top N upsell', min_value=1, max_value=100, value=10, key='top_upsell')
            up_df = merged.sort_values('upsell_proxy_score', ascending=False).head(int(top_n_upsell))[['customer_id','customer_name','upsell_proxy_score','upsell_label','arr_inr']]
            st.subheader(f'Top {int(top_n_upsell)} upsell opportunities')
            st.dataframe(up_df.reset_index(drop=True))

        st.markdown('---')
        top_n_cross = st.number_input('Top N cross-sell', min_value=1, max_value=100, value=10, key='top_cross')
        cross_df = merged.sort_values('cross_sell_proxy_score', ascending=False).head(int(top_n_cross))[['customer_id','customer_name','cross_sell_proxy_score','cross_sell_label','arr_inr']]
        st.subheader(f'Top {int(top_n_cross)} cross-sell opportunities')
        st.dataframe(cross_df.reset_index(drop=True))
