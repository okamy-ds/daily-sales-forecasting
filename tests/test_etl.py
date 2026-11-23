import pandas as pd
import numpy as np
import pytest
from src.etl_eda import run_etl_eda
import yaml
from pathlib import Path


@pytest.fixture
def config():
    root = Path(__file__).resolve().parent.parent
    with open(root / "config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def test_daily_sales_schema(config):
    df = run_etl_eda(config)
    expected_cols = ['date', 'daily_sales', 'receipt_count', 'avg_check']
    assert list(df.columns) == expected_cols


def test_calendar_length(config):
    df = run_etl_eda(config)
    start = pd.to_datetime(config['calendar']['start_date'])
    end = pd.to_datetime(config['calendar']['end_date'])
    expected_days = (end - start).days + 1
    assert len(df) == expected_days


def test_math_example(config):
    df = run_etl_eda(config)
    assert (df['daily_sales'] >= 0).all()
    assert (df['receipt_count'] >= 0).all()
    
    zero_receipts = df[df['receipt_count'] == 0]
    assert zero_receipts['avg_check'].isna().all()