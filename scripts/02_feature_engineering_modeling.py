"""
Step 2: Feature engineering, health score, and modeling
- Loads the master Customer 360 from data/master/customer_360.parquet or CSV
- Builds engineered features, computes a normalized health score
- Trains LightGBM models for churn and expansion (if labels exist)
- Creates proxy heuristic scores for upsell & cross-sell opportunities and trains models to predict those proxies
- Saves trained models, scalers and artifacts to `models/`
- Writes model metrics and feature importances to `data/intermediate/`

Execution:
python .\scripts\02_feature_engineering_modeling.py

"""
import os
import sys
import json
from datetime import datetime
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler, MinMaxScaler
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report
from pandas.api.types import is_numeric_dtype

# LightGBM and SHAP
try:
    import lightgbm as lgb
    import shap
except Exception:
    lgb = None
    shap = None

ROOT = os.path.dirname(os.path.dirname(__file__))
DATA_MASTER = os.path.join(ROOT, 'data', 'master', 'customer_360.parquet')
DATA_MASTER_CSV = os.path.join(ROOT, 'data', 'master', 'customer_360.csv')
OUT_INTER = os.path.join(ROOT, 'data', 'intermediate')
MODEL_DIR = os.path.join(ROOT, 'models')
os.makedirs(OUT_INTER, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42

def load_master():
    if os.path.exists(DATA_MASTER):
        df = pd.read_parquet(DATA_MASTER)
    elif os.path.exists(DATA_MASTER_CSV):
        df = pd.read_csv(DATA_MASTER_CSV, parse_dates=[c for c in ['contract_start_date','renewal_date'] if c in pd.read_csv(DATA_MASTER_CSV,nrows=0).columns])
    else:
        raise FileNotFoundError('customer_360.parquet or CSV not found in data/master. Run step 1 ingest first.')
    return df


def basic_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    # Ensure consistent dtypes
    for c in ['arr_inr','usage_mean_12w','active_users_mean','sessions_mean','tickets_mean','csat_mean','invoice_amount_sum']:
        if c in d.columns:
            d[c] = pd.to_numeric(d[c], errors='coerce')
    # Derived features
    d['log_arr'] = np.log1p(d['arr_inr'].fillna(0))
    d['renewal_months'] = (pd.to_datetime(d['renewal_date']) - pd.Timestamp.today()).dt.days / 30.0
    d['invoices_per_month'] = d['invoices_count'] / (1 + d.get('weeks_reported', 12)/4)

    # Fill na for modeling
    d.fillna(0, inplace=True)

    # Encode categorical columns
    for col in ['segment','region','industry','customer_tier']:
        if col in d.columns:
            le = LabelEncoder()
            d[col+'_enc'] = le.fit_transform(d[col].astype(str))
            # save encoder mapping
            mapping = dict(zip(le.classes_.tolist(), range(len(le.classes_))))
            with open(os.path.join(OUT_INTER, f'{col}_encoder.json'), 'w') as f:
                json.dump(mapping, f)

    return d


def compute_health_score(d: pd.DataFrame) -> pd.DataFrame:
    # Components to include: normalized usage, csat, billing issues (inverse), meetings, days to renewal (urgency)
    comp_cols = {}
    scaler = MinMaxScaler()
    comps = pd.DataFrame(index=d.index)
    # usage component
    comps['usage_norm'] = scaler.fit_transform(d[['usage_mean_12w']].fillna(0))
    # csat: higher is better, but dataset shows csat ~ [2..4], scale
    comps['csat_norm'] = scaler.fit_transform(d[['csat_mean']].fillna(d['csat_mean'].median()))
    # billing issues inverse
    billing_issue_ratio = (d.get('billing_issues_count', 0) / (1 + d.get('invoices_count', 0))).fillna(0)
    comps['billing_ok'] = 1 - scaler.fit_transform(billing_issue_ratio.values.reshape(-1,1)).flatten()
    # engagement: meetings + calls + emails
    engagement = d.get('meetings_mean',0)*2 + d.get('calls_mean',0) + d.get('emails_mean',0)*0.5
    comps['engagement_norm'] = scaler.fit_transform(np.array(engagement).reshape(-1,1)).flatten()
    # renewal urgency: closer renewal -> lower days -> lower score ; invert and scale
    dm = d.get('renewal_months', 12).fillna(12)
    comps['renewal_ok'] = scaler.fit_transform((dm.clip(0,24).values.reshape(-1,1))).flatten()

    # weights (can be tuned later)
    w = dict(usage=0.35, csat=0.25, billing=0.15, engagement=0.15, renewal=0.1)
    d['health_score'] = (
        comps['usage_norm'] * w['usage'] +
        comps['csat_norm'] * w['csat'] +
        comps['billing_ok'] * w['billing'] +
        comps['engagement_norm'] * w['engagement'] +
        comps['renewal_ok'] * w['renewal']
    ) * 100

    # persist scaler info (simple stats)
    d[['health_score']].to_csv(os.path.join(OUT_INTER, 'health_scores.csv'), index=False)
    return d


def create_proxy_opportunities(d: pd.DataFrame) -> pd.DataFrame:
    # Proxy heuristics for upsell and cross-sell
    df = d.copy()
    # Upsell proxy: high sessions/active_users but low adoption of advanced features (analytics/automation/integrations/ai)
    adv_feats = ['feature_adoption_analytics','feature_adoption_automation','feature_adoption_integrations','feature_adoption_ai_assist']
    for f in adv_feats:
        if f not in df.columns:
            df[f] = 0.0
    df['adv_mean'] = df[adv_feats].mean(axis=1)
    df['usage_per_user'] = df['sessions_mean'] / (1 + df['active_users_mean'])
    df['upsell_proxy_score'] = ( (df['usage_per_user'] - df['usage_per_user'].min()) / (df['usage_per_user'].max()-df['usage_per_user'].min()+1e-9) ) * (1 - df['adv_mean'])

    # cross-sell proxy: low integrations adoption but moderate-high tickets and integration top ticket category proxy unavailable -> use feature_adoption_integrations
    df['cross_sell_proxy_score'] = (1 - df['feature_adoption_integrations']) * (df['tickets_mean'] / (1 + df['tickets_mean'].max()))

    # binary labels for training models later (thresholds adjustable)
    df['upsell_label'] = (df['upsell_proxy_score'] > df['upsell_proxy_score'].quantile(0.7)).astype(int)
    df['cross_sell_label'] = (df['cross_sell_proxy_score'] > df['cross_sell_proxy_score'].quantile(0.7)).astype(int)

    # expansion label: use expanded_flag if available else construct from proxy: high usage increase -> expansion
    if 'expanded_flag' in df.columns:
        df['expand_label'] = df['expanded_flag'].fillna(0).astype(int)
    else:
        df['expand_label'] = 0

    # churn label
    if 'churned_flag' in df.columns:
        df['churn_label'] = df['churned_flag'].fillna(0).astype(int)
    else:
        df['churn_label'] = 0

    df.to_parquet(os.path.join(OUT_INTER, 'opportunity_proxies.parquet'), index=False)
    return df


def train_lgb_classifier(X, y, name='model', params=None):
    if lgb is None:
        raise RuntimeError('lightgbm not available; please install lightgbm')
    params = params or {'objective':'binary','metric':'auc','verbosity':-1, 'seed':RANDOM_STATE}
    # Only stratify when each class has at least 2 samples
    stratify_arg = None
    try:
        vc = y.value_counts()
        if vc.min() >= 2:
            stratify_arg = y
    except Exception:
        stratify_arg = None
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=stratify_arg)
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val)
    # Use callback-based early stopping for compatibility across LightGBM versions
    try:
        callbacks = [lgb.early_stopping(stopping_rounds=20)]
    except Exception:
        # fallback: no callbacks
        callbacks = None
    if callbacks:
        model = lgb.train(params, dtrain, valid_sets=[dtrain,dval], num_boost_round=200, callbacks=callbacks)
    else:
        model = lgb.train(params, dtrain, valid_sets=[dtrain,dval], num_boost_round=200)

    # metrics
    preds = model.predict(X_val)
    auc = roc_auc_score(y_val, preds) if len(np.unique(y_val))>1 else None
    preds_bin = (preds > 0.5).astype(int)
    acc = accuracy_score(y_val, preds_bin)

    # save model
    model.save_model(os.path.join(MODEL_DIR, f'{name}.txt'))

    # SHAP explainer
    if shap is not None:
        try:
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(X_val)
            # shap output for binary classifiers may be a list: [neg_class, pos_class]
            if isinstance(shap_vals, (list, tuple)):
                arr = shap_vals[1]
            else:
                arr = shap_vals
            sv = pd.DataFrame(arr, columns=X_val.columns)
            sv.to_parquet(os.path.join(OUT_INTER, f'{name}_shap_sample.parquet'))
        except Exception:
            # shap failed or unexpected shape; skip saving shap sample
            pass

    return dict(model_path=os.path.join(MODEL_DIR, f'{name}.txt'), auc=auc, accuracy=acc)


def modeling_pipeline(df: pd.DataFrame):
    dfm = df.copy()
    features = [c for c in dfm.columns if c not in ['customer_id','customer_name','churned_flag','expanded_flag','churn_label','expand_label','upsell_label','cross_sell_label']]
    # keep only numeric features or encoded categoricals
    features = [c for c in features if ('_enc' in c) or (c in dfm.columns and is_numeric_dtype(dfm[c]))]

    results = {}
    # churn model
    if dfm['churn_label'].sum() > 0:
        X = dfm[features]
        y = dfm['churn_label']
        res = train_lgb_classifier(X, y, name='churn_model')
        results['churn'] = res
    else:
        print('No churn positives in dataset; skipping churn model training')

    # expansion model
    if dfm['expand_label'].sum() > 0:
        X = dfm[features]
        y = dfm['expand_label']
        res = train_lgb_classifier(X, y, name='expand_model')
        results['expand'] = res
    else:
        print('No expansion positives available; skipping expand model training')

    # upsell model (train on proxy label)
    if dfm['upsell_label'].sum() > 0:
        X = dfm[features]
        y = dfm['upsell_label']
        res = train_lgb_classifier(X, y, name='upsell_model')
        results['upsell'] = res
    else:
        print('No upsell positives; skipping')

    # cross-sell model
    if dfm['cross_sell_label'].sum() > 0:
        X = dfm[features]
        y = dfm['cross_sell_label']
        res = train_lgb_classifier(X, y, name='cross_sell_model')
        results['cross_sell'] = res
    else:
        print('No cross-sell positives; skipping')

    # Save a prioritized list by churn risk * ARR
    if 'churn_model' in results:
        # load model and produce predicted risk for all
        mpath = results['churn']['model_path']
        booster = lgb.Booster(model_file=mpath)
        pred_risk = booster.predict(dfm[features])
        dfm['churn_risk'] = pred_risk
    else:
        # use estimated_risk_score if present
        if 'estimated_risk_score' in dfm.columns:
            dfm['churn_risk'] = dfm['estimated_risk_score'] / 100.0
        else:
            dfm['churn_risk'] = 0.0

    dfm['priority_score'] = dfm['churn_risk'] * dfm['arr_inr']
    dfm.sort_values('priority_score', ascending=False, inplace=True)
    dfm.to_parquet(os.path.join(OUT_INTER, 'modeling_output.parquet'), index=False)
    return results, dfm


def main():
    df = load_master()
    df = basic_feature_engineering(df)
    df = compute_health_score(df)
    df = create_proxy_opportunities(df)
    results, dfm = modeling_pipeline(df)
    print('Modeling completed. Results:', results)
    print('Top priorities saved to data/intermediate/modeling_output.parquet')

if __name__ == '__main__':
    main()
