"""
Agentic orchestrator: Run end-to-end pipeline and optionally run continuously on a weekly cadence.

Usage examples:
- One-off run: python agents/04_orchestrator.py --once --top-n 10
- Run as a long-running weekly agent: python agents/04_orchestrator.py --daemon --interval-days 7 --top-n 20

What it does:
1. Runs data ingest (scripts/01_data_ingest_merge.py)
2. Runs feature engineering & modeling (scripts/02_feature_engineering_modeling.py)
3. Loads modeling output and generates LLM summaries for top-N priority accounts using scripts/03_llm_summaries.py
4. Writes a weekly portfolio report into reports/weekly/

Notes:
- For production scheduling on Windows use Task Scheduler to run this script weekly instead of daemon mode.
- The script expects a Python venv with required packages installed and that the repository root is the current working directory.
"""
import argparse
import subprocess
import sys
import os
import time
import logging
from datetime import datetime
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(__file__))
SCRIPTS = os.path.join(ROOT, 'scripts')
DATA_INTER = os.path.join(ROOT, 'data', 'intermediate')
REPORTS_DIR = os.path.join(ROOT, 'reports', 'weekly')
os.makedirs(REPORTS_DIR, exist_ok=True)
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')

PY = sys.executable  # use same python interpreter


def run_script(path):
    logging.info('Running script: %s', path)
    try:
        subprocess.check_call([PY, path])
        logging.info('Completed: %s', path)
        return True
    except subprocess.CalledProcessError as e:
        logging.error('Script failed (%s): %s', path, e)
        return False


def generate_llm_for_customers(customer_ids, top_n=None):
    success = []
    for cid in customer_ids:
        logging.info('Generating LLM summary for %s', cid)
        try:
            subprocess.check_call([PY, os.path.join(SCRIPTS, '03_llm_summaries.py'), cid])
            success.append(cid)
        except subprocess.CalledProcessError as e:
            logging.error('LLM script failed for %s: %s', cid, e)
    return success


def load_priority_list():
    path = os.path.join(DATA_INTER, 'modeling_output.parquet')
    if not os.path.exists(path):
        logging.warning('Modeling output not found at %s', path)
        return pd.DataFrame()
    return pd.read_parquet(path)


def write_weekly_report(df, top_n=50):
    if df.empty:
        logging.warning('No data to write for weekly report')
        return None
    rpt = df.sort_values('priority_score', ascending=False).head(top_n)
    fname = os.path.join(REPORTS_DIR, f'weekly_portfolio_{datetime.utcnow().strftime("%Y%m%d")}.csv')
    rpt.to_csv(fname, index=False)
    logging.info('Weekly report written: %s', fname)
    return fname


def pipeline_once(top_n=10, generate_llm=True):
    # Step 1: ingest
    ok = run_script(os.path.join(SCRIPTS, '01_data_ingest_merge.py'))
    if not ok:
        logging.error('Ingest failed; aborting pipeline')
        return False
    # Step 2: modeling
    ok = run_script(os.path.join(SCRIPTS, '02_feature_engineering_modeling.py'))
    if not ok:
        logging.error('Modeling failed; aborting pipeline')
        return False
    # Step 3: load modeling outputs and prepare report
    df = load_priority_list()
    if df.empty:
        logging.error('No modeling output available after modeling step')
        return False
    # write report
    rpt_path = write_weekly_report(df, top_n=top_n)
    # Step 4: generate LLM summaries for top N
    if generate_llm:
        top_customers = df.sort_values('priority_score', ascending=False).head(top_n)['customer_id'].tolist()
        generated = generate_llm_for_customers(top_customers)
        logging.info('LLM summaries generated for %d customers', len(generated))
    return True


def daemon_loop(interval_days=7, top_n=10):
    logging.info('Starting daemon loop: interval_days=%s top_n=%s', interval_days, top_n)
    while True:
        try:
            pipeline_once(top_n=top_n, generate_llm=True)
        except Exception as e:
            logging.exception('Pipeline run failed: %s', e)
        logging.info('Sleeping for %s days', interval_days)
        time.sleep(interval_days * 24 * 3600)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Orchestrate end-to-end customer intelligence pipeline')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--once', action='store_true', help='Run pipeline once')
    group.add_argument('--daemon', action='store_true', help='Run pipeline continuously at interval-days')
    parser.add_argument('--interval-days', type=int, default=7, help='Days between runs in daemon mode')
    parser.add_argument('--top-n', type=int, default=20, help='Top-N customers to generate LLM summaries for and include in report')

    args = parser.parse_args()
    if args.once:
        ok = pipeline_once(top_n=args.top_n, generate_llm=True)
        sys.exit(0 if ok else 1)
    if args.daemon:
        daemon_loop(interval_days=args.interval_days, top_n=args.top_n)
