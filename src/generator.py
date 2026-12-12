from pathlib import Path

import numpy as np
import pandas as pd

# 5 категорий по 10 товаров: (название, фиксированная цена в рублях)
PRODUCT_CATALOG: dict[str, list[tuple[str, float]]] = {
    "Молочные продукты": [
        ("Молоко 3.2% 1л", 94.0),
        ("Кефир 2.5% 1л", 89.0),
        ("Сметана 20% 300г", 115.0),
        ("Творог 5% 200г", 109.0),
        ("Сыр Российский 200г", 215.0),
        ("Масло сливочное 180г", 195.0),
        ("Йогурт питьевой 300мл", 78.0),
        ("Ряженка 500мл", 74.0),
        ("Сливки 10% 200мл", 86.0),
        ("Творожный сыр 140г", 149.0),
    ],
    "Напитки": [
        ("Вода негазированная 1.5л", 55.0),
        ("Вода газированная 1.5л", 59.0),
        ("Сок яблочный 1л", 129.0),
        ("Сок апельсиновый 1л", 145.0),
        ("Морс клюквенный 1л", 138.0),
        ("Квас хлебный 1.5л", 119.0),
        ("Холодный чай 1л", 105.0),
        ("Лимонад 1л", 98.0),
        ("Чай черный листовой 100г", 189.0),
        ("Кофе молотый 250г", 369.0),
    ],
    "Бакалея": [
        ("Макароны спагетти 450г", 92.0),
        ("Гречка ядрица 800г", 108.0),
        ("Рис круглозерный 800г", 124.0),
        ("Овсяные хлопья 500г", 76.0),
        ("Мука пшеничная 1кг", 84.0),
        ("Сахар песок 1кг", 79.0),
        ("Масло подсолнечное 1л", 142.0),
        ("Яйца куриные С1 10шт", 128.0),
        ("Томатная паста 250г", 116.0),
        ("Горошек зеленый 400г", 96.0),
    ],
    "Овощи и фрукты": [
        ("Картофель 1кг", 64.0),
        ("Лук репчатый 1кг", 52.0),
        ("Морковь мытая 1кг", 68.0),
        ("Томаты 500г", 148.0),
        ("Огурцы свежие 500г", 126.0),
        ("Яблоки сезонные 1кг", 139.0),
        ("Бананы 1кг", 154.0),
        ("Апельсины 1кг", 179.0),
        ("Капуста белокочанная 1кг", 49.0),
        ("Зелень микс 100г", 89.0),
    ],
    "Бытовая химия": [
        ("Гель для мытья посуды 450мл", 169.0),
        ("Стиральный порошок 1.5кг", 389.0),
        ("Гель для стирки 1л", 429.0),
        ("Кондиционер для белья 1л", 269.0),
        ("Средство для сантехники 750мл", 219.0),
        ("Жидкое мыло 500мл", 149.0),
        ("Туалетная бумага 4 рул.", 159.0),
        ("Бумажные полотенца 2 рул.", 135.0),
        ("Губки для посуды 5шт", 79.0),
        ("Мешки для мусора 30л 30шт", 95.0),
    ],
}

# Частота определённых категорий в чеке
CATEGORY_PRIORS: dict[str, float] = {
    "Молочные продукты": 2.2,
    "Овощи и фрукты": 1.8,
    "Напитки": 1.4,
    "Бакалея": 1.2,
    "Бытовая химия": 0.55,
}

# Месячные множители популярности по категориям
CATEGORY_SEASONALITY: dict[str, tuple[float, ...]] = {
    "Молочные продукты": (
        1.02,
        1.02,
        1.00,
        1.00,
        0.98,
        0.95,
        0.94,
        0.95,
        1.00,
        1.02,
        1.03,
        1.05,
    ),
    "Напитки": (0.80, 0.80, 0.88, 1.00, 1.20, 1.45, 1.55, 1.45, 1.15, 0.90, 0.85, 1.15),
    "Бакалея": (1.10, 1.08, 1.02, 0.96, 0.90, 0.85, 0.84, 0.88, 1.00, 1.08, 1.12, 1.28),
    "Овощи и фрукты": (
        0.82,
        0.82,
        0.88,
        0.98,
        1.15,
        1.30,
        1.35,
        1.30,
        1.20,
        1.05,
        0.92,
        1.15,
    ),
    "Бытовая химия": (
        0.92,
        0.96,
        1.10,
        1.12,
        1.02,
        0.90,
        0.88,
        0.92,
        1.08,
        1.06,
        1.04,
        1.15,
    ),
}

# Категории по количеству позиций в корзине
BASKET_PROFILES: dict[int, tuple[np.ndarray, np.ndarray]] = {
    # 0: будни (Пн–Чт) и посленовогодний спад (среднее 2.11)
    0: (
        np.array([1, 2, 3, 4, 5]),
        np.array([0.35, 0.35, 0.18, 0.08, 0.04]),
    ),
    # 1: Пт–Вс и день перед плановым закрытием (среднее 3.15)
    1: (
        np.array([1, 2, 3, 4, 5]),
        np.array([0.10, 0.20, 0.30, 0.25, 0.15]),
    ),
    # 2: предпраздничные пики (среднее 3.78)
    2: (
        np.array([1, 2, 3, 4, 5]),
        np.array([0.04, 0.10, 0.22, 0.32, 0.32]),
    ),
}

# Категории по количеству товаров определенного вида в корзине
QUANTITY_PROFILES: dict[int, tuple[np.ndarray, np.ndarray]] = {
    # 0: бытовая химия и дорогие позиции (>= 200 руб) - почти всегда 1–2 шт
    0: (
        np.array([1, 2]),
        np.array([0.88, 0.12]),
    ),
    # 1: молочка и напитки (< 200 руб) - часто берут по 2–5 шт
    1: (
        np.array([1, 2, 3, 4, 5]),
        np.array([0.55, 0.25, 0.11, 0.06, 0.03]),
    ),
    # 2: бакалея и овощи+фрукты (< 200 руб) - умеренное количество
    2: (
        np.array([1, 2, 3, 4, 5]),
        np.array([0.65, 0.22, 0.08, 0.03, 0.02]),
    ),
}


def generate_products(n_products: int, n_categories: int) -> pd.DataFrame:
    """Собирает таблицу products.csv согласно требованиям config.yaml"""
    assert len(PRODUCT_CATALOG) == n_categories, (
        f"Ожидалось {n_categories} категорий, в каталоге {len(PRODUCT_CATALOG)}"
    )

    rows = []
    product_id = 1
    for category, items in PRODUCT_CATALOG.items():
        for name, price in items:
            rows.append(
                {
                    "product_id": product_id,
                    "name": name,
                    "category": category,
                    "unit_price": float(price),
                }
            )
            product_id += 1

    products_df = pd.DataFrame(rows)
    assert len(products_df) == n_products, (
        f"Ожидалось {n_products} товаров, в каталоге {len(products_df)}"
    )
    return products_df


def build_closures_mask(
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    planned_dates: list[str],
    n_random_closures: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Формирует маски всех закрытий и отдельно плановых закрытий из конфига"""
    n_days = len(dates)
    planned_ts = pd.to_datetime(planned_dates)
    is_planned_closed = dates.isin(planned_ts).astype(int)

    # Не ставим внеплановые закрытия поверх плановых и предпраздничных пиков
    protected_days = (
        (is_planned_closed == 1)
        | ((dates.month == 12) & (dates.day >= 28))
        | ((dates.month == 1) & (dates.day == 6))
        | ((dates.month == 2) & (dates.day == 22))
        | ((dates.month == 3) & (dates.day == 7))
    )
    candidate_idx = np.flatnonzero(~protected_days)

    is_random_closed = np.zeros(n_days, dtype=int)
    k = min(max(n_random_closures, 0), len(candidate_idx))
    if k > 0:
        chosen_idx = rng.choice(candidate_idx, size=k, replace=False)
        is_random_closed[chosen_idx] = 1

    is_closed = np.maximum(is_planned_closed, is_random_closed)
    return is_closed, is_planned_closed


def generate_ar1_multiplier(
    rng: np.random.Generator, n_days: int, phi: float = 0.55, sigma: float = 0.04
) -> np.ndarray:
    """Короткая дневная инерция (несколько дней): процесс AR(1) вокруг 1"""
    eps = rng.normal(0.0, sigma, size=n_days)
    state = np.zeros(n_days, dtype=float)

    for t in range(1, n_days):
        state[t] = phi * state[t - 1] + eps[t]

    return np.clip(1.0 + state, 0.85, 1.15)


def generate_markov_multiplier(rng: np.random.Generator, n_days: int) -> np.ndarray:
    """Долгосрочные режимы спроса (спад/норма/подъём) через цепь Маркова"""
    if n_days <= 0:
        return np.array([], dtype=float)

    # состояния: 0 - спад, 1 - норма, 2 - подъём
    state_multipliers = np.array([0.90, 1.00, 1.10])

    # стационарное распределение: 25% / 50% / 25%, средняя длительность режима ~14 дней
    transition_matrix = np.array(
        [
            [0.93, 0.07, 0.00],  # из спада (без прямого перехода в подъём)
            [0.035, 0.93, 0.035],  # из нормы
            [0.00, 0.07, 0.93],  # из подъёма (без прямого перехода в спад)
        ]
    )

    cdf = np.cumsum(transition_matrix, axis=1)
    cdf[:, -1] = 1.0

    u = rng.random(n_days)
    states = np.empty(n_days, dtype=int)
    states[0] = 1  # старт в норме

    for t in range(1, n_days):
        states[t] = np.searchsorted(cdf[states[t - 1]], u[t], side="right")

    return state_multipliers[states]


def generate_daily_receipts_num(
    mode: str,
    dates: pd.DatetimeIndex,
    is_closed: np.ndarray,
    is_planned_closed: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Считает ожидаемое и фактическое число чеков по каждому дню"""
    n_days = len(dates)

    # общий тренд через экспоненту
    t = np.arange(n_days, dtype=float)
    annual_growth = 0.10
    raw_trend = (1.0 + annual_growth) ** (t / 365.25)
    m_trend = raw_trend / raw_trend.mean()  # с нормированием

    m_yearly = 1.0 + 0.08 * np.sin(
        2 * np.pi * (dates.day_of_year.to_numpy() - 80) / 365.25
    )

    # фильтр дня недели
    dow_weights = np.array([0.85, 0.92, 0.95, 0.90, 1.25, 1.35, 1.15])
    dow_weights = dow_weights / dow_weights.mean()
    m_dow = dow_weights[dates.day_of_week.to_numpy()]

    # фильтр зарплаты и аванса покупателей
    m_payday = np.ones(n_days)
    m_payday[(dates.day >= 5) & (dates.day <= 10)] = 1.07
    m_payday[(dates.day >= 20) & (dates.day <= 25)] = 1.05
    m_payday = m_payday / m_payday.mean()  # нормировка, чтобы не сдвигать base

    # фильтр предпраздничных дней
    m_holidays = np.ones(n_days)
    m_holidays[(dates.month == 12) & (dates.day >= 28)] = 1.45  # предновогодний период
    m_holidays[(dates.month == 1) & (dates.day >= 2) & (dates.day <= 8)] = (
        0.80  # посленовогодний период
    )
    m_holidays[(dates.month == 1) & (dates.day == 6)] = 1.15  # канун Рождества
    m_holidays[(dates.month == 2) & (dates.day == 22)] = 1.20  # канун 23 февраля
    m_holidays[(dates.month == 3) & (dates.day == 7)] = 1.25  # канун 8 марта

    # фильтр дня перед плановым закрытием
    is_pre_closure = np.roll(is_planned_closed, -1)
    is_pre_closure[-1] = 0
    m_pre_closure = np.where(
        (is_pre_closure == 1) & (is_closed == 0) & (m_holidays == 1.0), 1.20, 1.0
    )

    was_closed_yesterday = np.roll(is_closed, 1)
    was_closed_yesterday[0] = 0
    m_post_closure = np.where(
        (was_closed_yesterday == 1) & (is_closed == 0) & (m_holidays == 1.0),
        1.12,
        1.0,
    )

    # короткая инерция
    m_ar1 = generate_ar1_multiplier(rng, n_days)

    # долгосрочные режимы спроса через цепи маркова
    m_markov = generate_markov_multiplier(rng, n_days)

    # основная формула предсказания числа чеков
    base = 5 if mode == "sample" else 40
    receipts_prediction = (
        base
        * m_trend
        * m_dow
        * m_holidays
        * m_ar1
        * m_markov
        * m_pre_closure
        * m_post_closure
        * m_yearly
        * m_payday
    )

    # дни закрытия
    receipts_prediction = np.where(is_closed == 1, 0.0, receipts_prediction)

    # переход  к целому числу чеков через распределение Пуассона
    return rng.poisson(lam=receipts_prediction)


def sample_items_per_receipt(
    dates: pd.DatetimeIndex,
    daily_rec_num: np.ndarray,
    is_planned_closed: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Генерирует число уникальных позиций в чеке (от 1 до 5) с учётом типа дня"""
    n_days = len(dates)
    day_regime = np.zeros(n_days, dtype=int)

    is_weekend = dates.day_of_week.to_numpy() >= 4  # (включая пятницу)
    is_pre_closure = np.roll(is_planned_closed, -1)
    is_pre_closure[-1] = 0

    is_post_ny_slump = (dates.month == 1) & (dates.day >= 2) & (dates.day <= 8)
    is_pre_holiday = (
        ((dates.month == 12) & (dates.day >= 28))
        | ((dates.month == 1) & (dates.day == 6))
        | ((dates.month == 2) & (dates.day == 22))
        | ((dates.month == 3) & (dates.day == 7))
    )

    # приоритет: базовый (0) < выходные/предзакрытие (1) < предпраздники (2)
    day_regime[(is_weekend | (is_pre_closure == 1)) & ~is_post_ny_slump] = 1
    day_regime[is_pre_holiday] = 2

    receipt_regimes = np.repeat(day_regime, daily_rec_num)
    items_per_receipt = np.empty(len(receipt_regimes), dtype=int)

    for regime_id, (values, probs) in BASKET_PROFILES.items():
        mask = receipt_regimes == regime_id
        if mask.any():
            items_per_receipt[mask] = rng.choice(
                values,
                size=int(mask.sum()),
                p=probs,
            )

    return items_per_receipt


def compute_monthly_product_weights(
    products_df: pd.DataFrame,
    rng: np.random.Generator,
    pareto_a: float = 2.0,
    pareto_floor: float = 0.3,
    price_elasticity: float = 0.5,
) -> dict[int, np.ndarray]:
    """Возвращает нормированные вероятности выбора товаров для каждого месяца"""
    categories = products_df["category"]
    prices = products_df["unit_price"].to_numpy(dtype=float)

    # базовый приоритет категории
    cat_w = categories.map(CATEGORY_PRIORS).fillna(1.0).to_numpy(dtype=float)

    # обратная зависимость от цены: недорогие товары берут чаще
    price_w = (np.median(prices) / prices) ** price_elasticity

    # разброс популярности внутри категорий (через Парето)
    intra_w = np.clip(rng.pareto(a=pareto_a, size=len(products_df)), 0.0, 4.0) + pareto_floor

    # нормируем (price_w * intra_w) внутри каждой категории, чтобы случайный выброс не перевешивал долю всей категории
    raw_intra = price_w * intra_w
    cat_totals = pd.Series(raw_intra).groupby(categories.to_numpy()).transform("sum").to_numpy()
    intra_norm = raw_intra / cat_totals

    base_weights = cat_w * intra_norm

    # применение месячной сезонности категорий и нормировка
    monthly_weights: dict[int, np.ndarray] = {}
    for month in range(1, 13):
        season_map = {
            cat: mults[month - 1] for cat, mults in CATEGORY_SEASONALITY.items()
        }
        season_w = categories.map(season_map).fillna(1.0).to_numpy(dtype=float)

        w = base_weights * season_w
        monthly_weights[month] = w / w.sum()

    return monthly_weights


def sample_item_quantities(
    item_product_ids: np.ndarray,
    products_df: pd.DataFrame,
    rng: np.random.Generator,
) -> np.ndarray:
    """Генерирует количество (от 1 до 5) для каждой позиции с учётом категории и цены"""
    is_fast_moving = products_df["category"].isin(["Молочные продукты", "Напитки"])
    is_expensive_or_chem = (products_df["category"] == "Бытовая химия") | (
        products_df["unit_price"] >= 200.0
    )

    product_tiers = np.full(len(products_df), 2, dtype=int)
    product_tiers[is_fast_moving.to_numpy()] = 1
    product_tiers[is_expensive_or_chem.to_numpy()] = 0

    tier_by_product = pd.Series(product_tiers, index=products_df["product_id"])
    item_tiers = tier_by_product.reindex(item_product_ids).to_numpy()

    quantities = np.empty(len(item_product_ids), dtype=int)
    for tier_id, (values, probs) in QUANTITY_PROFILES.items():
        mask = item_tiers == tier_id
        if mask.any():
            quantities[mask] = rng.choice(
                values,
                size=int(mask.sum()),
                p=probs,
            )

    return quantities


def generate_receipts_and_items(
    dates: pd.DatetimeIndex,
    daily_rec_num: np.ndarray,
    is_planned_closed: np.ndarray,
    products_df: pd.DataFrame,
    rng: np.random.Generator,
    max_total_rows: int = 200_000,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Генерирует таблицы receipts.csv и receipt_items.csv"""
    total_receipts = int(daily_rec_num.sum())
    if total_receipts == 0:
        empty_receipts = pd.DataFrame(columns=["receipt_id", "purchase_date"])
        empty_items = pd.DataFrame(
            columns=["receipt_id", "line_id", "product_id", "quantity"]
        )
        return empty_receipts, empty_items

    # Номер + дата чека
    receipt_ids = np.arange(1, total_receipts + 1, dtype=int)
    purchase_dates = np.repeat(dates.strftime("%Y-%m-%d").to_numpy(), daily_rec_num)
    receipt_months = np.repeat(dates.month.to_numpy(), daily_rec_num)
    receipts_df = pd.DataFrame(
        {"receipt_id": receipt_ids, "purchase_date": purchase_dates}
    )

    # число позиций в чеке (от 1 до 5 в зависимости от дня)
    items_per_receipt = sample_items_per_receipt(
        dates, daily_rec_num, is_planned_closed, rng
    )
    items_per_receipt = np.minimum(items_per_receipt, len(products_df))

    # базовый ограничитель на max_total_rows
    max_allowed_items = (
        max_total_rows - len(products_df) - len(receipts_df) - len(dates)
    )
    if items_per_receipt.sum() > max_allowed_items:
        scale = max_allowed_items / items_per_receipt.sum()
        items_per_receipt = np.maximum(
            1, np.floor(items_per_receipt * scale).astype(int)
        )

    # выбор товаров в чек с учётом категории, цены, Парето и сезонности по месяцам
    product_ids = products_df["product_id"].to_numpy()
    monthly_weights = compute_monthly_product_weights(products_df, rng)

    item_product_ids = np.concatenate(
        [
            rng.choice(
                product_ids, size=k, replace=False, p=monthly_weights[int(month)]
            )
            for k, month in zip(items_per_receipt, receipt_months, strict=True)
        ]
    )

    line_ids = np.concatenate([np.arange(1, k + 1) for k in items_per_receipt])
    item_receipt_ids = np.repeat(receipt_ids, items_per_receipt)

    # количество каждого товара в чеке (от 1 до 5 в зависимости от категории и цены)
    quantities = sample_item_quantities(item_product_ids, products_df, rng)

    receipt_items_df = pd.DataFrame(
        {
            "receipt_id": item_receipt_ids,
            "line_id": line_ids,
            "product_id": item_product_ids,
            "quantity": quantities,
        }
    )

    return receipts_df, receipt_items_df


def run_generator(config: dict) -> None:
    """Генерирует 4 выходные таблицы-файла csv: products.csv, receipts.csv, receipt_items.csv, closures.csv"""
    dates = pd.date_range(
        config["calendar"]["start_date"], config["calendar"]["end_date"], freq="D"
    )

    mode = config["mode"]
    seed = config["sample_seed"] if mode == "sample" else config["random_seed"]
    rng = np.random.default_rng(seed)

    closures_cfg = config.get("closures", {})
    is_closed, is_planned_closed = build_closures_mask(
        dates,
        rng,
        planned_dates=closures_cfg.get("planned_dates", []),
        n_random_closures=closures_cfg.get("n_random_closures", 0),
    )
    closures_df = pd.DataFrame(
        {"date": dates.strftime("%Y-%m-%d"), "is_closed": is_closed}
    )

    products_df = generate_products(
        config["constraints"]["n_products"], config["constraints"]["n_categories"]
    )

    receipts_num = generate_daily_receipts_num(
        mode, dates, is_closed, is_planned_closed, rng
    )
    receipts_df, receipt_items_df = generate_receipts_and_items(
        dates,
        receipts_num,
        is_planned_closed,
        products_df,
        rng,
        max_total_rows=config["constraints"]["max_total_rows"],
    )

    root_dir = Path(__file__).resolve().parent.parent
    dir_key = "sample_dir" if mode == "sample" else "raw_dir"
    out_dir = root_dir / config["paths"][dir_key]
    out_dir.mkdir(parents=True, exist_ok=True)

    products_df.to_csv(
        out_dir / "products.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    receipts_df.to_csv(
        out_dir / "receipts.csv", index=False, encoding="utf-8", lineterminator="\n"
    )
    receipt_items_df.to_csv(
        out_dir / "receipt_items.csv",
        index=False,
        encoding="utf-8",
        lineterminator="\n",
    )
    closures_df.to_csv(
        out_dir / "closures.csv", index=False, encoding="utf-8", lineterminator="\n"
    )

    total_rows = (
        len(products_df) + len(receipts_df) + len(receipt_items_df) + len(closures_df)
    )
    print(
        f"[{mode}] Сохранено в {out_dir}: "
        f"products={len(products_df)}, receipts={len(receipts_df)}, "
        f"items={len(receipt_items_df)}, closures={len(closures_df)} "
        f"(основных строк: {total_rows})"
    )
