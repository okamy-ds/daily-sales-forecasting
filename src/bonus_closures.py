"""Доп задача (§12 ТЗ): учёт заранее известных плановых закрытий магазина"""

from decimal import Decimal
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .features_baselines import CALENDAR_FEATURES, LAG_FEATURES, TREND_FEATURES


BASE_MODEL_FEATURES: dict[str, list[str]] = {
    "pred_lr_trend": TREND_FEATURES,
    "pred_lr_calendar": CALENDAR_FEATURES,
    "pred_lr_lags": LAG_FEATURES,
}

# Порядок сложности правил для разрешения ничьей в пределах 0.01 руб
RULE_ORDER: list[str] = [
    "base_no_closure",
    "zero_planned_closed",
    "feature_planned_closed",
    "train_open_zero_planned",
]

RULE_LABELS: dict[str, str] = {
    "base_no_closure": "Базовая модель\n(без закрытий)",
    "zero_planned_closed": "Обнуление\nплановых закрытий",
    "feature_planned_closed": "Признак\nis_planned_closed",
    "train_open_zero_planned": "Обучение на открытых\n+ обнуление",
}


def _load_inputs(config: dict) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Загружает features.csv, feature_windows.csv, selected_model.json и closures.csv."""
    processed = Path(config["paths"]["processed_dir"])
    dir_key = "sample_dir" if config["mode"] == "sample" else "raw_dir"
    raw_dir = Path(config["paths"][dir_key])

    features_path = processed / "features.csv"
    windows_path = processed / "feature_windows.csv"
    selected_path = processed / "selected_model.json"
    closures_path = raw_dir / "closures.csv"

    for path in (features_path, windows_path, selected_path, closures_path):
        if not path.is_file():
            raise FileNotFoundError(f"Отсутствует обязательный файл: {path}")

    features = pd.read_csv(features_path, parse_dates=["date"])
    windows = pd.read_csv(
        windows_path,
        parse_dates=["train_start", "train_end", "eval_start", "eval_end"],
    )
    selected_info = json.loads(selected_path.read_text(encoding="utf-8"))
    base_model = selected_info["selected_model"]
    if base_model not in BASE_MODEL_FEATURES:
        raise ValueError(f"Неизвестная базовая модель в selected_model.json: {base_model}")

    if not (windows["train_end"] < windows["eval_start"]).all():
        raise ValueError("Обучение пересекается с проверкой в feature_windows.csv")

    closures = pd.read_csv(closures_path, parse_dates=["date"])
    if not {"date", "is_closed"}.issubset(closures.columns):
        raise ValueError("В closures.csv должны быть столбцы date и is_closed")

    planned_dates = config.get("closures", {}).get("planned_dates", [])
    planned_ts = pd.to_datetime(planned_dates)

    df = features.merge(closures[["date", "is_closed"]], on="date", how="left")
    if df["is_closed"].isna().any():
        raise ValueError("В closures.csv не хватает дат из features.csv")
    df["is_closed"] = df["is_closed"].astype(int)
    # В модель и правила передаётся только заранее известный плановый календарь из config.yaml
    df["is_planned_closed"] = df["date"].isin(planned_ts).astype(int)
    df = df.sort_values("date").reset_index(drop=True)
    return df, windows, base_model


def _predict_rule_window(
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
    base_features: list[str],
    rule: str,
) -> np.ndarray:
    """Обучает модель на окне train и строит прогноз на evaluation по заданному правилу."""
    if rule == "base_no_closure":
        model = LinearRegression().fit(train[base_features], train["daily_sales"])
        pred = model.predict(evaluation[base_features])
        return np.maximum(pred, 0.0)

    if rule == "zero_planned_closed":
        model = LinearRegression().fit(train[base_features], train["daily_sales"])
        pred = np.maximum(model.predict(evaluation[base_features]), 0.0)
        return np.where(evaluation["is_planned_closed"].to_numpy() == 1, 0.0, pred)

    if rule == "feature_planned_closed":
        cols = [*base_features, "is_planned_closed"]
        model = LinearRegression().fit(train[cols], train["daily_sales"])
        pred = model.predict(evaluation[cols])
        return np.maximum(pred, 0.0)

    if rule == "train_open_zero_planned":
        train_open = train.loc[train["is_planned_closed"] == 0]
        if train_open.empty:
            raise ValueError("В обучающем окне нет открытых (не планово закрытых) дней")
        model = LinearRegression().fit(train_open[base_features], train_open["daily_sales"])
        pred = np.maximum(model.predict(evaluation[base_features]), 0.0)
        return np.where(evaluation["is_planned_closed"].to_numpy() == 1, 0.0, pred)

    raise ValueError(f"Неизвестное правило обработки закрытий: {rule}")


def _run_rules_on_split(
    df: pd.DataFrame,
    windows: pd.DataFrame,
    base_features: list[str],
    rules: list[str],
) -> pd.DataFrame:
    """Выполняет прогнозирование для набора правил по переданным временным окнам"""
    parts = []
    for window in windows.itertuples(index=False):
        train = df.loc[df["date"].between(window.train_start, window.train_end)]
        evaluation = df.loc[df["date"].between(window.eval_start, window.eval_end)]
        if train.empty or evaluation.empty:
            raise ValueError(f"Пустое окно {window.window}")

        block = evaluation[["date", "split", "daily_sales", "is_closed", "is_planned_closed"]].copy()
        block = block.rename(columns={"daily_sales": "y_true"})
        for rule in rules:
            block[f"pred_{rule}"] = _predict_rule_window(train, evaluation, base_features, rule)
        parts.append(block)

    return pd.concat(parts, ignore_index=True)


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    if len(y_true) == 0:
        return {"mae": float("nan"), "rmse": float("nan"), "mean_signed_error": float("nan")}
    err = y_pred - y_true
    return {
        "mae": float(np.abs(err).mean()),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mean_signed_error": float(err.mean()),
    }


def _select_best_rule(val_table: pd.DataFrame) -> str:
    """Выбирает лучшее правило по общему MAE на валидации (допуск 0.01 руб. в пользу простого)"""
    maes = val_table["mae"].map(lambda v: Decimal(str(v)))
    within = val_table.loc[maes <= maes.min() + Decimal("0.01")].copy()
    within["complexity"] = within["rule"].map(RULE_ORDER.index)
    return str(within.loc[within["complexity"].idxmin(), "rule"])


def _build_validation_table(val_preds: pd.DataFrame, base_model: str) -> pd.DataFrame:
    rows = []
    open_mask = val_preds["is_closed"] == 0
    planned_mask = val_preds["is_planned_closed"] == 1

    for rule in RULE_ORDER:
        col = f"pred_{rule}"
        overall = _calc_metrics(val_preds["y_true"].to_numpy(), val_preds[col].to_numpy())
        open_m = _calc_metrics(
            val_preds.loc[open_mask, "y_true"].to_numpy(),
            val_preds.loc[open_mask, col].to_numpy(),
        )
        planned_m = _calc_metrics(
            val_preds.loc[planned_mask, "y_true"].to_numpy(),
            val_preds.loc[planned_mask, col].to_numpy(),
        )
        rows.append(
            {
                "rule": rule,
                "base_model": base_model,
                "n_days": len(val_preds),
                "mae": overall["mae"],
                "rmse": overall["rmse"],
                "mean_signed_error": overall["mean_signed_error"],
                "open_mae": open_m["mae"],
                "planned_closed_mae": planned_m["mae"],
            }
        )

    table = pd.DataFrame(rows)
    best_rule = _select_best_rule(table)
    table["is_selected"] = table["rule"] == best_rule
    return table


def _build_test_table(test_preds: pd.DataFrame, base_model: str, selected_rule: str) -> pd.DataFrame:
    """Сравнивает базовую модель без закрытий и выбранное на валидации правило по срезам теста"""
    slices = [
        ("all", np.ones(len(test_preds), dtype=bool)),
        ("open", (test_preds["is_closed"] == 0).to_numpy()),
        ("closed_all", (test_preds["is_closed"] == 1).to_numpy()),
        ("closed_planned", (test_preds["is_planned_closed"] == 1).to_numpy()),
        (
            "closed_random",
            ((test_preds["is_closed"] == 1) & (test_preds["is_planned_closed"] == 0)).to_numpy(),
        ),
    ]

    rules_to_eval = ["base_no_closure"]
    if selected_rule != "base_no_closure":
        rules_to_eval.append(selected_rule)

    rows = []
    for slice_name, mask in slices:
        sub = test_preds.loc[mask]
        for rule in rules_to_eval:
            col = f"pred_{rule}"
            m = _calc_metrics(sub["y_true"].to_numpy(), sub[col].to_numpy())
            rows.append(
                {
                    "slice": slice_name,
                    "rule": rule,
                    "base_model": base_model,
                    "n_days": int(mask.sum()),
                    "mae": m["mae"],
                    "rmse": m["rmse"],
                    "mean_signed_error": m["mean_signed_error"],
                }
            )
    return pd.DataFrame(rows)


def _plot_comparison(
    val_table: pd.DataFrame,
    test_table: pd.DataFrame,
    selected_rule: str,
    out_path: Path,
) -> None:
    plt.close("all")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Левый график: выбор правила на валидации
    labels = [RULE_LABELS[r] for r in val_table["rule"]]
    colors = ["#2ca02c" if sel else "#4c72b0" for sel in val_table["is_selected"]]
    bars = axes[0].bar(labels, val_table["mae"], color=colors, alpha=0.9)
    axes[0].set_title("Валидация (янв–мар 2024): выбор правила по MAE")
    axes[0].set_ylabel("MAE, руб.")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].tick_params(axis="x", labelsize=8)
    for bar, value in zip(bars, val_table["mae"]):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            value,
            f"{value:.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Правый график: тест (базовая модель vs выбранное правило по срезам)
    slice_order = ["all", "open", "closed_all", "closed_planned", "closed_random"]
    slice_names = ["Все дни", "Открытые", "Все закрытия", "Плановые", "Внеплановые"]

    base_sub = test_table.loc[test_table["rule"] == "base_no_closure"].set_index("slice")
    sel_sub = test_table.loc[test_table["rule"] == selected_rule].set_index("slice")

    valid_idx = [i for i, s in enumerate(slice_order) if base_sub.loc[s, "n_days"] > 0]
    x = np.arange(len(valid_idx))
    width = 0.36

    base_vals = [base_sub.loc[slice_order[i], "mae"] for i in valid_idx]
    sel_vals = [sel_sub.loc[slice_order[i], "mae"] for i in valid_idx]
    x_labels = [
        f"{slice_names[i]}\n(n={int(base_sub.loc[slice_order[i], 'n_days'])})"
        for i in valid_idx
    ]

    b1 = axes[1].bar(
        x - width / 2, base_vals, width, label="Базовая (без закрытий)", color="#4c72b0"
    )
    b2 = axes[1].bar(
        x + width / 2, sel_vals, width, label=f"Выбрано: {selected_rule}", color="#2ca02c"
    )
    axes[1].set_title("Тест (апр–дек 2024): эффект учёта плановых закрытий")
    axes[1].set_ylabel("MAE, руб.")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(x_labels, fontsize=8)
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)

    for group in (b1, b2):
        for bar in group:
            val = bar.get_height()
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                val,
                f"{val:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.88, bottom=0.18, wspace=0.25)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def run_bonus_closures(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Запускает доп. эксперимент с плановыми закрытиями, сохраняет таблицы и график."""
    df, windows, base_model = _load_inputs(config)
    base_features = BASE_MODEL_FEATURES[base_model]

    val_windows = windows.loc[windows["split"] == "val"]
    test_windows = windows.loc[windows["split"] == "test"]
    if val_windows.empty or test_windows.empty:
        raise ValueError("В feature_windows.csv должны быть окна val и test")

    # 1. Сравниваем правила на валидации и фиксируем лучшее до теста
    val_preds = _run_rules_on_split(df, val_windows, base_features, RULE_ORDER)
    val_table = _build_validation_table(val_preds, base_model)
    selected_rule = str(val_table.loc[val_table["is_selected"], "rule"].iloc[0])

    # 2. Оцениваем на тесте только базовую модель и выбранное на валидации правило
    test_rules = ["base_no_closure"]
    if selected_rule != "base_no_closure":
        test_rules.append(selected_rule)
    test_preds = _run_rules_on_split(df, test_windows, base_features, test_rules)
    test_table = _build_test_table(test_preds, base_model, selected_rule)

    # 3. Сохраняем результаты
    reports_dir = Path(config["paths"]["reports_dir"])
    figures_dir = Path(config["paths"]["figures_dir"])
    processed_dir = Path(config["paths"]["processed_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    val_table.to_csv(reports_dir / "bonus_closures_validation.csv", index=False)
    test_table.to_csv(reports_dir / "bonus_closures_test.csv", index=False)
    test_preds.to_csv(
        processed_dir / "bonus_closures_test_predictions.csv",
        index=False,
        date_format="%Y-%m-%d",
    )
    _plot_comparison(
        val_table,
        test_table,
        selected_rule,
        figures_dir / "bonus_closures_comparison.png",
    )

    base_test_mae = test_table.loc[
        (test_table["slice"] == "all") & (test_table["rule"] == "base_no_closure"), "mae"
    ].iat[0]
    sel_test_mae = test_table.loc[
        (test_table["slice"] == "all") & (test_table["rule"] == selected_rule), "mae"
    ].iat[0]
    print(
        f"Доп. задача (закрытия): по валидации выбрано правило '{selected_rule}' "
        f"(поверх {base_model}). "
        f"Тест MAE: {base_test_mae:.2f} -> {sel_test_mae:.2f} руб. "
        f"(Δ = {sel_test_mae - base_test_mae:+.2f} руб.)"
    )
    return val_table, test_table


if __name__ == "__main__":
    import yaml

    with open("config.yaml", encoding="utf-8") as file:
        cfg = yaml.safe_load(file)
    run_bonus_closures(cfg)