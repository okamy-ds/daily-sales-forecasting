import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import bonus_closures as bc
from src.features_baselines import run_features_baselines
from src.models import run_models


PLANNED_DATES = [
    "2023-03-06", "2023-07-03", "2023-11-06",
    "2024-01-07", "2024-02-19", "2024-03-18",
    "2024-05-09", "2024-07-15", "2024-09-16",
]
RANDOM_CLOSURES = ["2023-05-12", "2024-06-11", "2024-10-22"]


@pytest.fixture
def config(tmp_path):
    raw = tmp_path / "raw"
    processed = tmp_path / "processed"
    reports = tmp_path / "reports"
    figures = tmp_path / "figures"
    for d in (raw, processed, reports, figures):
        d.mkdir(parents=True, exist_ok=True)
    return {
        "mode": "full",
        "calendar": {
            "start_date": "2023-01-01",
            "end_date": "2024-12-31",
            "train_end": "2023-12-31",
            "val_months": ["2024-01", "2024-02", "2024-03"],
            "test_start": "2024-04-01",
        },
        "paths": {
            "sample_dir": str(raw),
            "raw_dir": str(raw),
            "processed_dir": str(processed),
            "reports_dir": str(reports),
            "figures_dir": str(figures),
        },
        "closures": {
            "planned_dates": list(PLANNED_DATES),
            "n_random_closures": len(RANDOM_CLOSURES),
        },
    }


@pytest.fixture
def synthetic_pipeline_data(config):
    dates = pd.date_range(
        config["calendar"]["start_date"], config["calendar"]["end_date"], freq="D"
    )
    i = np.arange(len(dates), dtype=float)
    dow = dates.day_of_week.to_numpy()
    sales = 15000.0 + 10.0 * i + 2500.0 * (dow >= 4)

    all_closed = set(PLANNED_DATES) | set(RANDOM_CLOSURES)
    str_dates = dates.strftime("%Y-%m-%d")
    is_closed = np.isin(str_dates, list(all_closed)).astype(int)
    sales = np.where(is_closed == 1, 0.0, sales)

    daily = pd.DataFrame({"date": str_dates, "daily_sales": sales})
    closures = pd.DataFrame({"date": str_dates, "is_closed": is_closed})

    Path(config["paths"]["processed_dir"]).joinpath("daily_sales.csv").write_text(
        daily.to_csv(index=False), encoding="utf-8"
    )
    Path(config["paths"]["raw_dir"]).joinpath("closures.csv").write_text(
        closures.to_csv(index=False), encoding="utf-8"
    )

    run_features_baselines(config)
    run_models(config)
    return daily, closures


def test_run_bonus_closures_happy_path(config, synthetic_pipeline_data):
    val_table, test_table = bc.run_bonus_closures(config)

    assert list(val_table["rule"]) == bc.RULE_ORDER
    assert int(val_table["is_selected"].sum()) == 1
    assert (val_table["n_days"] == 91).all()

    selected_rule = val_table.loc[val_table["is_selected"], "rule"].iloc[0]
    assert selected_rule in ("zero_planned_closed", "train_open_zero_planned")

    reports = Path(config["paths"]["reports_dir"])
    figures = Path(config["paths"]["figures_dir"])
    processed = Path(config["paths"]["processed_dir"])
    assert (reports / "bonus_closures_validation.csv").is_file()
    assert (reports / "bonus_closures_test.csv").is_file()
    assert (processed / "bonus_closures_test_predictions.csv").is_file()
    assert (figures / "bonus_closures_comparison.png").is_file()

    # На плановых закрытиях теста ошибка становится 0, общий MAE снижается
    planned_sel = test_table.loc[
        (test_table["slice"] == "closed_planned") & (test_table["rule"] == selected_rule)
    ].iloc[0]
    assert planned_sel["n_days"] == 3
    assert planned_sel["mae"] == pytest.approx(0.0)

    all_base = test_table.loc[
        (test_table["slice"] == "all") & (test_table["rule"] == "base_no_closure")
    ].iloc[0]
    all_sel = test_table.loc[
        (test_table["slice"] == "all") & (test_table["rule"] == selected_rule)
    ].iloc[0]
    assert all_sel["mae"] < all_base["mae"]


def test_base_no_closure_matches_stage4_predictions(config, synthetic_pipeline_data):
    bc.run_bonus_closures(config)
    processed = Path(config["paths"]["processed_dir"])
    stage4 = pd.read_csv(processed / "predictions.csv")
    stage4_test = stage4.loc[stage4["split"] == "test"].reset_index(drop=True)
    selected_model = json.loads(
        (processed / "selected_model.json").read_text(encoding="utf-8")
    )["selected_model"]

    bonus_preds = pd.read_csv(processed / "bonus_closures_test_predictions.csv")
    assert np.allclose(bonus_preds["pred_base_no_closure"], stage4_test[selected_model], atol=1e-9)
    assert (bonus_preds.filter(like="pred_").to_numpy() >= 0).all()


def test_unplanned_closures_never_leak_into_predictions(config, synthetic_pipeline_data):
    bc.run_bonus_closures(config)
    processed = Path(config["paths"]["processed_dir"])
    preds_before = pd.read_csv(processed / "bonus_closures_test_predictions.csv")

    # Меняем флаг is_closed для внепланового закрытия (не трогая planned_dates в config)
    closures_path = Path(config["paths"]["raw_dir"]) / "closures.csv"
    closures = pd.read_csv(closures_path)
    closures.loc[closures["date"] == "2024-06-11", "is_closed"] = 0
    closures.loc[closures["date"] == "2024-08-15", "is_closed"] = 1
    closures.to_csv(closures_path, index=False)

    bc.run_bonus_closures(config)
    preds_after = pd.read_csv(processed / "bonus_closures_test_predictions.csv")

    pred_cols = [c for c in preds_before.columns if c.startswith("pred_")]
    assert np.allclose(preds_before[pred_cols], preds_after[pred_cols], atol=1e-12)


def test_test_period_does_not_affect_rule_selection(config, synthetic_pipeline_data):
    val_before, _ = bc.run_bonus_closures(config)

    daily_path = Path(config["paths"]["processed_dir"]) / "daily_sales.csv"
    daily = pd.read_csv(daily_path)
    daily.loc[daily["date"] >= "2024-04-01", "daily_sales"] *= 3.0
    daily.to_csv(daily_path, index=False)
    run_features_baselines(config)
    run_models(config)

    val_after, _ = bc.run_bonus_closures(config)
    assert val_before.equals(val_after)


def test_select_best_rule_tie_breaking_tolerance():
    df = pd.DataFrame([
        {"rule": "base_no_closure", "mae": 100.05},
        {"rule": "zero_planned_closed", "mae": 90.01},
        {"rule": "feature_planned_closed", "mae": 90.005},
        {"rule": "train_open_zero_planned", "mae": 90.00},
    ])
    # Все три правила в пределах 0.01 руб. от 90.00 -> выбирается простейшее zero_planned_closed
    assert bc._select_best_rule(df) == "zero_planned_closed"

    df2 = pd.DataFrame([
        {"rule": "base_no_closure", "mae": 100.0},
        {"rule": "zero_planned_closed", "mae": 90.02},
        {"rule": "feature_planned_closed", "mae": 90.00},
        {"rule": "train_open_zero_planned", "mae": 90.00},
    ])
    assert bc._select_best_rule(df2) == "feature_planned_closed"


def test_invalid_inputs_raise_errors(config, synthetic_pipeline_data):
    sel_path = Path(config["paths"]["processed_dir"]) / "selected_model.json"
    bad_sel = json.loads(sel_path.read_text(encoding="utf-8"))
    bad_sel["selected_model"] = "pred_unknown"
    sel_path.write_text(json.dumps(bad_sel), encoding="utf-8")
    with pytest.raises(ValueError, match="Неизвестная базовая модель"):
        bc.run_bonus_closures(config)

    bad_sel["selected_model"] = "pred_lr_lags"
    sel_path.write_text(json.dumps(bad_sel), encoding="utf-8")

    closures_path = Path(config["paths"]["raw_dir"]) / "closures.csv"
    pd.read_csv(closures_path).iloc[:-2].to_csv(closures_path, index=False)
    with pytest.raises(ValueError, match="не хватает дат"):
        bc.run_bonus_closures(config)

    closures_path.unlink()
    with pytest.raises(FileNotFoundError, match="Отсутствует обязательный файл"):
        bc.run_bonus_closures(config)


def test_reproducibility(config, synthetic_pipeline_data):
    bc.run_bonus_closures(config)
    reports = Path(config["paths"]["reports_dir"])
    first_val = (reports / "bonus_closures_validation.csv").read_bytes()
    first_test = (reports / "bonus_closures_test.csv").read_bytes()

    bc.run_bonus_closures(config)
    assert (reports / "bonus_closures_validation.csv").read_bytes() == first_val
    assert (reports / "bonus_closures_test.csv").read_bytes() == first_test