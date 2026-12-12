from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import generator as gen


PLANNED_CLOSURES = [
    "2023-01-01", "2023-01-07", "2023-03-06", "2023-05-09",
    "2023-07-03", "2023-09-04", "2023-11-06",
    "2024-01-01", "2024-01-07", "2024-02-19", "2024-03-18",
    "2024-05-09", "2024-07-15", "2024-09-16", "2024-11-18",
]


def make_config(
    base_dir: Path,
    mode: str = "sample",
    random_seed: int = 42,
    sample_seed: int = 101,
    max_total_rows: int = 200_000,
    n_random_closures: int = 4,
) -> dict:
    return {
        "mode": mode,
        "random_seed": random_seed,
        "sample_seed": sample_seed,
        "calendar": {
            "start_date": "2023-01-01",
            "end_date": "2024-12-31",
            "train_end": "2023-12-31",
            "val_months": ["2024-01", "2024-02", "2024-03"],
            "test_start": "2024-04-01",
        },
        "constraints": {
            "max_total_rows": max_total_rows,
            "n_products": 50,
            "n_categories": 5,
        },
        "paths": {
            "sample_dir": str(base_dir / "sample"),
            "raw_dir": str(base_dir / "raw"),
        },
        "closures": {
            "planned_dates": list(PLANNED_CLOSURES),
            "n_random_closures": n_random_closures,
        },
    }


def load_tables(out_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "products": pd.read_csv(out_dir / "products.csv"),
        "receipts": pd.read_csv(out_dir / "receipts.csv"),
        "items": pd.read_csv(out_dir / "receipt_items.csv"),
        "closures": pd.read_csv(out_dir / "closures.csv"),
    }


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """Один полный прогон mode='full' (seed=42) во временной папке для блока проверок"""
    base_dir = tmp_path_factory.mktemp("generator_full")
    cfg = make_config(base_dir, mode="full", random_seed=42)
    gen.run_generator(cfg)
    out_dir = Path(cfg["paths"]["raw_dir"])
    return {"config": cfg, "out_dir": out_dir, **load_tables(out_dir)}


@pytest.fixture(scope="module")
def sample_run(tmp_path_factory):
    """Один прогон mode='sample' (seed=101) во временной папке"""
    base_dir = tmp_path_factory.mktemp("generator_sample")
    cfg = make_config(base_dir, mode="sample", sample_seed=101)
    gen.run_generator(cfg)
    out_dir = Path(cfg["paths"]["sample_dir"])
    return {"config": cfg, "out_dir": out_dir, **load_tables(out_dir)}


# --- Юнит-тесты справочников и отдельных компонентов генератора ---


def test_catalog_and_profiles_consistency():
    categories = set(gen.PRODUCT_CATALOG.keys())
    assert categories == set(gen.CATEGORY_PRIORS.keys())
    assert categories == set(gen.CATEGORY_SEASONALITY.keys())

    for cat, prior in gen.CATEGORY_PRIORS.items():
        assert prior > 0, f"Неположительный приоритет категории {cat}"
        seasonality = gen.CATEGORY_SEASONALITY[cat]
        assert len(seasonality) == 12
        assert all(m > 0 for m in seasonality)

    for values, probs in gen.BASKET_PROFILES.values():
        assert set(values).issubset({1, 2, 3, 4, 5})
        assert np.isclose(probs.sum(), 1.0)
        assert (probs > 0).all()

    for values, probs in gen.QUANTITY_PROFILES.values():
        assert set(values).issubset({1, 2, 3, 4, 5})
        assert np.isclose(probs.sum(), 1.0)
        assert (probs > 0).all()


def test_generate_products_contract_and_assertions():
    products = gen.generate_products(n_products=50, n_categories=5)
    assert list(products.columns) == ["product_id", "name", "category", "unit_price"]
    assert len(products) == 50
    assert products["category"].nunique() == 5
    assert products["product_id"].is_unique
    assert products["name"].is_unique
    assert list(products["product_id"]) == list(range(1, 51))
    assert (products["unit_price"] > 0).all()
    assert np.isfinite(products["unit_price"]).all()

    with pytest.raises(AssertionError):
        gen.generate_products(n_products=49, n_categories=5)
    with pytest.raises(AssertionError):
        gen.generate_products(n_products=50, n_categories=4)


def test_build_closures_mask_planned_random_and_protected():
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    rng = np.random.default_rng(42)

    is_closed, is_planned = gen.build_closures_mask(
        dates, rng, planned_dates=PLANNED_CLOSURES, n_random_closures=4
    )
    assert is_closed.shape == (731,)
    assert is_planned.shape == (731,)
    assert set(np.unique(is_closed)).issubset({0, 1})
    assert set(np.unique(is_planned)).issubset({0, 1})
    assert int(is_planned.sum()) == len(PLANNED_CLOSURES)
    assert int(is_closed.sum()) == len(PLANNED_CLOSURES) + 4
    assert (is_closed >= is_planned).all()

    # Внеплановые закрытия не попадают на защищённые предпраздничные даты
    random_only = (is_closed == 1) & (is_planned == 0)
    protected = (
        ((dates.month == 12) & (dates.day >= 28))
        | ((dates.month == 1) & (dates.day == 6))
        | ((dates.month == 2) & (dates.day == 22))
        | ((dates.month == 3) & (dates.day == 7))
    )
    assert not (random_only & protected).any()

    # Граничные значения n_random_closures: 0 и отрицательное
    c_zero, p_zero = gen.build_closures_mask(
        dates, np.random.default_rng(1), planned_dates=PLANNED_CLOSURES, n_random_closures=0
    )
    assert np.array_equal(c_zero, p_zero)

    c_neg, p_neg = gen.build_closures_mask(
        dates, np.random.default_rng(1), planned_dates=PLANNED_CLOSURES, n_random_closures=-3
    )
    assert np.array_equal(c_neg, p_neg)


def test_ar1_and_markov_multipliers_bounds():
    n_days = 731
    ar1 = gen.generate_ar1_multiplier(np.random.default_rng(42), n_days)
    assert ar1.shape == (n_days,)
    assert ar1[0] == 1.0
    assert (ar1 >= 0.85).all() and (ar1 <= 1.15).all()

    ar1_repeat = gen.generate_ar1_multiplier(np.random.default_rng(42), n_days)
    assert np.array_equal(ar1, ar1_repeat)

    markov = gen.generate_markov_multiplier(np.random.default_rng(42), n_days)
    assert markov.shape == (n_days,)
    assert markov[0] == 1.0
    assert set(np.unique(markov)).issubset({0.90, 1.00, 1.10})
    # Запрещён прямой переход между спадом (0.90) и подъёмом (1.10)
    assert np.all(np.abs(np.diff(markov)) <= 0.10 + 1e-12)

    assert len(gen.generate_markov_multiplier(np.random.default_rng(42), 0)) == 0


def test_generate_daily_receipts_num_closures_and_modes():
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    is_closed, is_planned = gen.build_closures_mask(
        dates, np.random.default_rng(42), planned_dates=PLANNED_CLOSURES, n_random_closures=4
    )

    full_rec = gen.generate_daily_receipts_num(
        "full", dates, is_closed, is_planned, np.random.default_rng(42)
    )
    sample_rec = gen.generate_daily_receipts_num(
        "sample", dates, is_closed, is_planned, np.random.default_rng(42)
    )

    assert full_rec.shape == (731,)
    assert (full_rec >= 0).all() and (sample_rec >= 0).all()
    assert (full_rec[is_closed == 1] == 0).all()
    assert (sample_rec[is_closed == 1] == 0).all()
    assert full_rec[is_closed == 0].mean() > sample_rec[is_closed == 0].mean() * 5


def test_sample_items_per_receipt_regimes():
    wkday_dates = pd.date_range("2023-01-09", periods=30, freq="7D")  # Пн
    wkend_dates = pd.date_range("2023-01-14", periods=30, freq="7D")  # Сб
    prehol_dates = pd.DatetimeIndex(["2023-12-28", "2023-12-29", "2023-12-30", "2023-12-31"] * 5)

    rec_wkday = gen.sample_items_per_receipt(
        wkday_dates, np.full(len(wkday_dates), 20), np.zeros(len(wkday_dates), dtype=int),
        np.random.default_rng(42),
    )
    rec_wkend = gen.sample_items_per_receipt(
        wkend_dates, np.full(len(wkend_dates), 20), np.zeros(len(wkend_dates), dtype=int),
        np.random.default_rng(42),
    )
    rec_prehol = gen.sample_items_per_receipt(
        prehol_dates, np.full(len(prehol_dates), 20), np.zeros(len(prehol_dates), dtype=int),
        np.random.default_rng(42),
    )

    for arr in (rec_wkday, rec_wkend, rec_prehol):
        assert arr.min() >= 1 and arr.max() <= 5
    # Средний размер корзины растёт: будни < выходные < предпраздничные дни
    assert rec_wkday.mean() < rec_wkend.mean() < rec_prehol.mean()


def test_monthly_product_weights_and_seasonality():
    products = gen.generate_products(50, 5)
    weights = gen.compute_monthly_product_weights(products, np.random.default_rng(42))
    assert set(weights.keys()) == set(range(1, 13))

    for w in weights.values():
        assert len(w) == 50
        assert (w > 0).all()
        assert np.isclose(w.sum(), 1.0)
        # Товары имеют неодинаковую вероятность покупки
        assert np.std(w) > 0
        assert w.max() > w.min() * 2

    # Месячная сезонность: доля напитков в июле выше, чем в январе
    drinks_mask = (products["category"] == "Напитки").to_numpy()
    assert weights[7][drinks_mask].sum() > weights[1][drinks_mask].sum()


def test_sample_item_quantities_tiers():
    products = gen.generate_products(50, 5)
    all_ids = np.repeat(products["product_id"].to_numpy(), 50)
    quantities = gen.sample_item_quantities(all_ids, products, np.random.default_rng(42))

    assert len(quantities) == len(all_ids)
    assert np.issubdtype(quantities.dtype, np.integer)
    assert (quantities >= 1).all() and (quantities <= 5).all()

    # Бытовая химия и дорогие позиции (>= 200 руб) строго 1–2 шт
    tier0_ids = products.loc[
        (products["category"] == "Бытовая химия") | (products["unit_price"] >= 200.0),
        "product_id",
    ].to_numpy()
    tier0_mask = np.isin(all_ids, tier0_ids)
    assert set(np.unique(quantities[tier0_mask])).issubset({1, 2})


def test_generate_receipts_and_items_empty_and_row_cap():
    dates = pd.date_range("2023-01-01", "2023-01-10", freq="D")
    products = gen.generate_products(50, 5)
    zeros = np.zeros(len(dates), dtype=int)
    is_planned = np.zeros(len(dates), dtype=int)

    empty_r, empty_i = gen.generate_receipts_and_items(
        dates, zeros, is_planned, products, np.random.default_rng(42)
    )
    assert empty_r.empty and list(empty_r.columns) == ["receipt_id", "purchase_date"]
    assert empty_i.empty and list(empty_i.columns) == [
        "receipt_id", "line_id", "product_id", "quantity"
    ]

    # Жёсткий лимит max_total_rows подрезает число позиций, сохраняя >= 1 на каждый чек
    daily_rec = np.full(len(dates), 20, dtype=int)  # 200 чеков
    # 50 products + 200 receipts + 10 dates = 260 строк -> на items остаётся <= 240
    r_df, i_df = gen.generate_receipts_and_items(
        dates, daily_rec, is_planned, products, np.random.default_rng(42),
        max_total_rows=500,
    )
    assert len(r_df) == 200
    assert len(i_df) <= 240
    assert i_df.groupby("receipt_id").size().min() >= 1


# --- Интеграционные проверки контракта и требований ТЗ ---


def test_output_files_schemas_and_line_endings(full_run):
    out_dir = full_run["out_dir"]
    expected_schemas = {
        "products.csv": ["product_id", "name", "category", "unit_price"],
        "receipts.csv": ["receipt_id", "purchase_date"],
        "receipt_items.csv": ["receipt_id", "line_id", "product_id", "quantity"],
        "closures.csv": ["date", "is_closed"],
    }

    for filename, cols in expected_schemas.items():
        path = out_dir / filename
        assert path.is_file(), f"Файл {filename} не создан"
        raw_bytes = path.read_bytes()
        assert len(raw_bytes) > 0
        assert b"\r\n" not in raw_bytes, f"В {filename} обнаружены CRLF вместо LF"
        df = pd.read_csv(path)
        assert list(df.columns) == cols
        assert not df.isna().any().any(), f"Найдены пропуски в {filename}"


def test_relational_integrity_and_item_rules(full_run):
    products = full_run["products"]
    receipts = full_run["receipts"]
    items = full_run["items"]

    # Справочник: 50 товаров, 5 категорий, положительные фиксированные цены
    assert len(products) == 50
    assert products["category"].nunique() == 5
    assert (products["unit_price"] > 0).all()

    # Уникальность receipt_id и существование внешних ключей (FK)
    assert receipts["receipt_id"].is_unique
    assert set(items["product_id"]).issubset(set(products["product_id"]))
    assert set(items["receipt_id"]) == set(receipts["receipt_id"])

    # Уникальный составной ключ позиции (receipt_id, line_id)
    assert not items.duplicated(subset=["receipt_id", "line_id"]).any()

    # В каждом чеке от 1 до 5 разных товаров (без дублей product_id внутри чека)
    assert not items.duplicated(subset=["receipt_id", "product_id"]).any()
    items_per_receipt = items.groupby("receipt_id").size()
    assert len(items_per_receipt) == len(receipts)
    assert items_per_receipt.min() >= 1
    assert items_per_receipt.max() <= 5

    # line_id нумеруется подряд от 1 до k в каждом чеке
    assert (items.groupby("receipt_id")["line_id"].min() == 1).all()
    assert (items.groupby("receipt_id")["line_id"].max() == items_per_receipt).all()

    # Количество товара — целое число от 1 до 5
    assert pd.api.types.is_integer_dtype(items["quantity"])
    assert items["quantity"].between(1, 5).all()


def test_calendar_and_closures_rules(full_run):
    receipts = full_run["receipts"]
    closures = full_run["closures"]

    expected_dates = pd.date_range("2023-01-01", "2024-12-31", freq="D").strftime("%Y-%m-%d")
    assert len(closures) == 731
    assert list(closures["date"]) == list(expected_dates)
    assert set(closures["is_closed"].unique()) == {0, 1}

    # Все плановые закрытия + 4 случайных, распределены по обоим годам
    closed_dates = set(closures.loc[closures["is_closed"] == 1, "date"])
    assert set(PLANNED_CLOSURES).issubset(closed_dates)
    assert len(closed_dates) == len(PLANNED_CLOSURES) + 4
    closed_years = pd.to_datetime(list(closed_dates)).year
    assert (closed_years == 2023).any() and (closed_years == 2024).any()

    # В дни закрытия чеков нет; все даты покупок лежат внутри календаря
    receipt_dates = set(receipts["purchase_date"])
    assert receipt_dates.issubset(set(expected_dates))
    assert receipt_dates.isdisjoint(closed_dates)


def test_row_limits_and_mode_scales(full_run, sample_run):
    for run in (full_run, sample_run):
        total_rows = (
            len(run["products"])
            + len(run["receipts"])
            + len(run["items"])
            + len(run["closures"])
        )
        assert len(run["items"]) <= run["config"]["constraints"]["max_total_rows"]
        assert total_rows <= run["config"]["constraints"]["max_total_rows"]

    # Режим full заметно крупнее sample (~40 чеков/день против ~5 чеков/день)
    assert len(full_run["receipts"]) > len(sample_run["receipts"]) * 5


def test_demand_patterns_and_no_hidden_state_leakage(full_run):
    products = full_run["products"]
    receipts = full_run["receipts"]
    items = full_run["items"]
    closures = full_run["closures"]

    # Скрытые состояния спроса (AR1 / Markov) не передаются в выходные таблицы
    forbidden_cols = {"ar1", "markov", "state", "m_ar1", "m_markov", "lambda"}
    for name in ("products", "receipts", "items", "closures"):
        assert forbidden_cols.isdisjoint(set(full_run[name].columns))

    # Неравная популярность товаров
    product_counts = items["product_id"].value_counts()
    assert len(product_counts) == len(products)
    assert product_counts.max() > product_counts.min() * 3

    # Недельная сезонность и умеренный положительный тренд без взрыва спроса
    daily_counts = (
        receipts.groupby("purchase_date").size().reindex(closures["date"], fill_value=0)
    )
    open_mask = closures["is_closed"].to_numpy() == 0
    open_dates = pd.to_datetime(closures["date"])[open_mask]
    open_counts = daily_counts.to_numpy()[open_mask]

    weekday_mean = open_counts[open_dates.dt.day_of_week < 4].mean()
    weekend_mean = open_counts[open_dates.dt.day_of_week >= 4].mean()
    assert weekend_mean > weekday_mean

    mean_2023 = open_counts[open_dates.dt.year == 2023].mean()
    mean_2024 = open_counts[open_dates.dt.year == 2024].mean()
    assert mean_2024 > mean_2023
    assert open_counts.max() < 150

    # Сумма дневных продаж сходится с полной стоимостью всех товарных позиций
    merged = items.merge(products[["product_id", "unit_price"]], on="product_id", how="left")
    merged = merged.merge(receipts, on="receipt_id", how="left")
    merged["revenue"] = merged["quantity"] * merged["unit_price"]
    daily_rev = merged.groupby("purchase_date")["revenue"].sum()
    assert np.isclose(daily_rev.sum(), merged["revenue"].sum())


def test_reproducibility_byte_identical(tmp_path):
    cfg1 = make_config(tmp_path / "run1", mode="sample", sample_seed=101)
    cfg2 = make_config(tmp_path / "run2", mode="sample", sample_seed=101)

    gen.run_generator(cfg1)
    gen.run_generator(cfg2)

    dir1 = Path(cfg1["paths"]["sample_dir"])
    dir2 = Path(cfg2["paths"]["sample_dir"])
    for fname in ("products.csv", "receipts.csv", "receipt_items.csv", "closures.csv"):
        assert (dir1 / fname).read_bytes() == (dir2 / fname).read_bytes()


def test_different_seeds_change_generated_data(tmp_path):
    cfg1 = make_config(tmp_path / "seed1", mode="sample", sample_seed=101)
    cfg2 = make_config(tmp_path / "seed2", mode="sample", sample_seed=202)

    gen.run_generator(cfg1)
    gen.run_generator(cfg2)

    dir1 = Path(cfg1["paths"]["sample_dir"])
    dir2 = Path(cfg2["paths"]["sample_dir"])
    assert (dir1 / "products.csv").read_bytes() == (dir2 / "products.csv").read_bytes()
    assert (dir1 / "receipts.csv").read_bytes() != (dir2 / "receipts.csv").read_bytes()
    assert (dir1 / "receipt_items.csv").read_bytes() != (dir2 / "receipt_items.csv").read_bytes()