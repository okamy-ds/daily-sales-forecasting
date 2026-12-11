"""Этап 5: метрики MAE/RMSE, разбивки и графики на едином списке дат."""

from pathlib import Path
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns


# Соответствие именам моделей из models.py (models_validation.csv)
MODEL_NAME_MAP = {
    "trend": "pred_lr_trend",
    "calendar": "pred_lr_calendar",
    "lags": "pred_lr_lags",
}
REQUIRED_BASELINES = ["pred_mean", "pred_lag_7"]
EXTRA_BASELINES = ["pred_lag_1", "pred_rolling_mean_7"]
EXTRA_REGRESSIONS = list(MODEL_NAME_MAP.values())
ALL_PRED_COLS = REQUIRED_BASELINES + EXTRA_BASELINES + EXTRA_REGRESSIONS
DOW_NAMES = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]


def _paths(config: dict) -> dict[str, Path]:
    dir_key = "sample_dir" if config["mode"] == "sample" else "raw_dir"
    return {
        "raw": Path(config["paths"][dir_key]),
        "processed": Path(config["paths"]["processed_dir"]),
        "reports": Path(config["paths"]["reports_dir"]),
        "figures": Path(config["paths"]["figures_dir"]),
    }


def _load_inputs(config: dict):
    p = _paths(config)
    predictions = pd.read_csv(p["processed"] / "predictions.csv", parse_dates=["date"])
    baselines = pd.read_csv(p["processed"] / "baselines.csv", parse_dates=["date"])
    features = pd.read_csv(
        p["processed"] / "features.csv",
        parse_dates=["date"],
        usecols=["date", "day_of_week"],
    )
    closures = pd.read_csv(
        p["raw"] / "closures.csv",
        parse_dates=["date"],
        usecols=["date", "is_closed"],
    )
    windows = pd.read_csv(
        p["processed"] / "feature_windows.csv",
        parse_dates=["train_start", "train_end", "eval_start", "eval_end"],
    )
    with open(p["processed"] / "selected_model.json", encoding="utf-8") as fh:
        selected = json.load(fh)
    return predictions, baselines, features, closures, windows, selected


def _merge_inputs(predictions: pd.DataFrame, baselines: pd.DataFrame,
                  features: pd.DataFrame, closures: pd.DataFrame):
    df = predictions.merge(
        baselines[["date", "split", "y_true", *REQUIRED_BASELINES, *EXTRA_BASELINES]],
        on=["date", "split"],
        how="inner",
        suffixes=("", "_bl"),
    )
    if not np.allclose(df["y_true"], df["y_true_bl"]):
        raise ValueError("y_true в predictions.csv и baselines.csv расходится")
    df = df.drop(columns=["y_true_bl"])

    df = df.merge(features, on="date", how="left")
    if df["day_of_week"].isna().any():
        raise ValueError("Не удалось подтянуть day_of_week из features.csv")

    df = df.merge(closures, on="date", how="left")
    if df["is_closed"].isna().any():
        raise ValueError("Не удалось подтянуть is_closed из closures.csv")
    df["is_closed"] = df["is_closed"].astype(int)

    missing = set(ALL_PRED_COLS) - set(df.columns)
    if missing:
        raise ValueError(f"Нет столбцов прогнозов: {sorted(missing)}")
    if not (df[ALL_PRED_COLS] >= 0).all().all():
        raise ValueError("Обнаружены отрицательные прогнозы")

    return df, ALL_PRED_COLS


def _assert_split_sizes(df: pd.DataFrame, windows: pd.DataFrame) -> None:
    expected = {}
    for split, part in windows.groupby("split"):
        total = sum((end - start).days + 1
                    for start, end in zip(part["eval_start"], part["eval_end"]))
        expected[split] = total
    actual = df["split"].value_counts().to_dict()
    for split, n in expected.items():
        if actual.get(split, 0) != n:
            raise ValueError(
                f"split={split}: ожидалось {n} дней, получено {actual.get(split, 0)}"
            )


def _assert_windows_ordered(windows: pd.DataFrame) -> None:
    if not (windows["train_end"] < windows["eval_start"]).all():
        raise ValueError("Обучение пересекается с проверкой в feature_windows.csv")
    val = windows[windows["split"] == "val"].sort_values("eval_start")
    if len(val) > 1:
        prev_end = val["eval_end"].to_numpy()[:-1]
        next_start = val["eval_start"].to_numpy()[1:]
        if (prev_end >= next_start).any():
            raise ValueError("Месячные валидационные окна пересекаются")
    test = windows[windows["split"] == "test"]
    if not val.empty and not test.empty:
        if test["eval_start"].iloc[0] <= val["eval_end"].iloc[-1]:
            raise ValueError("Тест начинается до окончания валидации")


def _mae_rmse(group: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    y = group["y_true"].to_numpy()
    rows = []
    for col in pred_cols:
        err = group[col].to_numpy() - y
        rows.append({
            "model": col,
            "n_days": len(group),
            "mae": float(np.abs(err).mean()),
            "rmse": float(np.sqrt((err ** 2).mean())),
            "mean_signed_error": float(err.mean()),
        })
    return pd.DataFrame(rows)


def _crosscheck_val(df: pd.DataFrame, selected: dict, config: dict) -> None:
    """Сверяет метрики val с models_validation.csv и selected_model.json."""
    p = _paths(config)
    val = df[df["split"] == "val"]
    fresh = _mae_rmse(val, EXTRA_REGRESSIONS)

    path = p["reports"] / "models_validation.csv"
    if path.is_file():
        saved = pd.read_csv(path)
        saved = saved[saved["period"] == "all"].copy()
        if not saved.empty:
            saved["model_column"] = saved["model"].map(MODEL_NAME_MAP)
            merged = fresh.merge(
                saved,
                left_on="model",
                right_on="model_column",
                suffixes=("_fresh", "_saved"),
            )
            if len(merged) != len(MODEL_NAME_MAP):
                raise ValueError("Не удалось сопоставить метрики с models_validation.csv")
            if not np.allclose(merged["mae_fresh"], merged["mae_saved"], atol=1e-6):
                raise ValueError("MAE регрессий расходятся с models_validation.csv")
            if not np.allclose(merged["rmse_fresh"], merged["rmse_saved"], atol=1e-6):
                raise ValueError("RMSE регрессий расходятся с models_validation.csv")

    name = selected["selected_model"]
    if name not in fresh["model"].values:
        raise ValueError(f"selected_model={name!r} отсутствует в predictions.csv")
    row = fresh.loc[fresh["model"] == name].iloc[0]
    if not np.isclose(row["mae"], float(selected["val_mae"]), atol=1e-6):
        raise ValueError("val_mae в selected_model.json не совпадает с расчётом")
    if not np.isclose(row["rmse"], float(selected["val_rmse"]), atol=1e-6):
        raise ValueError("val_rmse в selected_model.json не совпадает с расчётом")


def _add_errors(df: pd.DataFrame, pred_cols: list[str]) -> pd.DataFrame:
    for col in pred_cols:
        err = df[col] - df["y_true"]
        df[f"abs_err_{col}"] = err.abs()
        df[f"sq_err_{col}"] = err.pow(2)
        df[f"signed_err_{col}"] = err
    return df


def _save_tables(df: pd.DataFrame, selected_col: str, config: dict) -> None:
    p = _paths(config)
    p["reports"].mkdir(parents=True, exist_ok=True)

    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    primary = [selected_col, *REQUIRED_BASELINES]

    # --- валидация: все прогнозы + флаг выбранной модели ---
    val_overall = _mae_rmse(val, ALL_PRED_COLS)
    val_overall["is_selected"] = val_overall["model"] == selected_col
    val_overall.to_csv(p["reports"] / "val_metrics_overall.csv", index=False)

    val_by_month = pd.concat(
        [_mae_rmse(group, ALL_PRED_COLS).assign(month=month)
         for month, group in val.groupby(val["date"].dt.strftime("%Y-%m"))],
        ignore_index=True,
    )
    val_by_month.to_csv(p["reports"] / "val_metrics_by_month.csv", index=False)

    # --- тест: основное сравнение (selected + 2 обязательных бейзлайна) ---
    _mae_rmse(test, primary).to_csv(
        p["reports"] / "test_metrics_overall.csv", index=False)

    test_by_month = pd.concat(
        [_mae_rmse(group, primary).assign(month=month)
         for month, group in test.groupby(test["date"].dt.strftime("%Y-%m"))],
        ignore_index=True,
    )
    test_by_month.to_csv(p["reports"] / "test_metrics_by_month.csv", index=False)

    test_by_dow = pd.concat(
        [_mae_rmse(group, primary).assign(day_of_week=dow)
         for dow, group in test.groupby("day_of_week")],
        ignore_index=True,
    )
    test_by_dow.to_csv(p["reports"] / "test_metrics_by_dow.csv", index=False)

    test_by_closure = pd.concat(
        [_mae_rmse(group, primary).assign(is_closed=flag)
         for flag, group in test.groupby("is_closed")],
        ignore_index=True,
    )
    test_by_closure.to_csv(p["reports"] / "test_metrics_closures.csv", index=False)

    top = (
        test.assign(abs_err=test[f"abs_err_{selected_col}"])
            .sort_values("abs_err", ascending=False)
            .head(10)[["date", "day_of_week", "is_closed", "y_true",
                       selected_col, "abs_err", f"signed_err_{selected_col}"]]
    )
    top.to_csv(p["reports"] / "test_top_errors.csv", index=False)

    # --- справочный блок по остальным моделям на тесте ---
    _mae_rmse(test, [*EXTRA_BASELINES, *EXTRA_REGRESSIONS]).to_csv(
        p["reports"] / "test_metrics_reference.csv", index=False)


def _plot_predictions(df: pd.DataFrame, pred_cols: list[str],
                      title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(df["date"], df["y_true"], label="факт", color="black", linewidth=1.4)
    for col in pred_cols:
        ax.plot(df["date"], df[col], label=col, alpha=0.75, linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Дата")
    ax.set_ylabel("Сумма продаж, руб.")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.subplots_adjust(left=0.08, right=0.95, top=0.9, bottom=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_errors_by_month(df: pd.DataFrame, pred_cols: list[str],
                          path: Path) -> None:
    rows = []
    for month, group in df.groupby(df["date"].dt.strftime("%Y-%m")):
        for col in pred_cols:
            err = (group[col] - group["y_true"]).abs()
            rows.append({"month": month, "model": col, "mae": err.mean()})
    data = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(13, 5))
    sns.barplot(data=data, x="month", y="mae", hue="model", ax=ax)
    ax.set_title("MAE по месяцам (тест)")
    ax.set_xlabel("Месяц")
    ax.set_ylabel("MAE, руб.")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.9, bottom=0.15)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_errors_by_dow(df: pd.DataFrame, pred_cols: list[str],
                        path: Path) -> None:
    rows = []
    for dow, group in df.groupby("day_of_week"):
        for col in pred_cols:
            err = (group[col] - group["y_true"]).abs()
            rows.append({"day": DOW_NAMES[int(dow)], "model": col, "mae": err.mean()})
    data = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.barplot(data=data, x="day", y="mae", hue="model", ax=ax)
    ax.set_title("MAE по дням недели (тест)")
    ax.set_xlabel("День недели")
    ax.set_ylabel("MAE, руб.")
    ax.legend(fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.subplots_adjust(left=0.08, right=0.95, top=0.9, bottom=0.15)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_residuals(df: pd.DataFrame, pred_col: str, path: Path) -> None:
    residuals = df[pred_col] - df["y_true"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(residuals, bins=40, edgecolor="black", alpha=0.75, color="steelblue")
    axes[0].axvline(0, color="red", linestyle="--")
    axes[0].set_title("Распределение остатков")
    axes[0].set_xlabel("pred - true, руб.")
    axes[0].set_ylabel("Количество дней")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(df["date"], residuals, marker=".", linestyle="none",
                 color="steelblue", alpha=0.6)
    axes[1].axhline(0, color="red", linestyle="--")
    axes[1].set_title("Остатки во времени")
    axes[1].set_xlabel("Дата")
    axes[1].set_ylabel("pred - true, руб.")
    axes[1].grid(True, alpha=0.3)

    fig.autofmt_xdate()
    fig.subplots_adjust(left=0.08, right=0.95, top=0.9, bottom=0.2)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _plot_closures(df: pd.DataFrame, pred_col: str, path: Path) -> None:
    closed = df[df["is_closed"] == 1].reset_index(drop=True)
    opened = df[df["is_closed"] == 0]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    if not closed.empty:
        x = np.arange(len(closed))
        axes[0].bar(x, closed[pred_col], color="salmon", label="прогноз")
        axes[0].axhline(0, color="black", linewidth=0.8)
        axes[0].set_title(f"Прогноз в дни закрытия (n={len(closed)})")
        axes[0].set_xlabel("Индекс дня закрытия")
        axes[0].set_ylabel("Прогноз, руб.")

    opened_mae = (opened[pred_col] - opened["y_true"]).abs().mean() if len(opened) else np.nan
    closed_mae = (closed[pred_col] - closed["y_true"]).abs().mean() if len(closed) else np.nan
    bars = axes[1].bar(["Открытые дни", "Закрытые дни"], [opened_mae, closed_mae],
                       color=["steelblue", "salmon"])
    axes[1].set_title("MAE по типу дня")
    axes[1].set_ylabel("MAE, руб.")
    for bar, value in zip(bars, [opened_mae, closed_mae]):
        if np.isfinite(value):
            axes[1].text(bar.get_x() + bar.get_width() / 2, value,
                         f"{value:.0f}", ha="center", va="bottom")

    fig.subplots_adjust(left=0.08, right=0.95, top=0.9, bottom=0.15)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _save_figures(df: pd.DataFrame, selected_col: str, config: dict) -> None:
    plt.close('all')
    p = _paths(config)
    p["figures"].mkdir(parents=True, exist_ok=True)

    val = df[df["split"] == "val"].copy()
    test = df[df["split"] == "test"].copy()
    primary = [selected_col, *REQUIRED_BASELINES]

    _plot_predictions(
        val, [*EXTRA_REGRESSIONS, *REQUIRED_BASELINES],
        "Валидация: факт vs прогнозы",
        p["figures"] / "val_predictions.png",
    )
    _plot_predictions(
        test, primary,
        "Тест: факт vs прогнозы",
        p["figures"] / "test_predictions.png",
    )
    _plot_errors_by_month(test, primary, p["figures"] / "test_errors_by_month.png")
    _plot_errors_by_dow(test, primary, p["figures"] / "test_errors_by_dow.png")
    _plot_residuals(test, selected_col, p["figures"] / "test_residuals.png")
    _plot_closures(test, selected_col, p["figures"] / "test_closures_errors.png")


def run_evaluation(config: dict) -> pd.DataFrame:
    predictions, baselines, features, closures, windows, selected = _load_inputs(config)
    df, pred_cols = _merge_inputs(predictions, baselines, features, closures)
    _assert_split_sizes(df, windows)
    _assert_windows_ordered(windows)
    _crosscheck_val(df, selected, config)

    selected_col = selected["selected_model"]
    df = _add_errors(df, pred_cols)
    _save_tables(df, selected_col, config)
    _save_figures(df, selected_col, config)

    p = _paths(config)
    print(f"Этап 5: выбранная модель — {selected_col}. "
          f"Отчёты в {p['reports']}, графики в {p['figures']}")
    return df


if __name__ == "__main__":
    import yaml

    with open("config.yaml", encoding="utf-8") as fh:
        config = yaml.safe_load(fh)
    run_evaluation(config)