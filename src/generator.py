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
    "Выпечка и хлеб": [
        ("Батон нарезной", 54.0),
        ("Хлеб Бородинский", 62.0),
        ("Хлеб цельнозерновой", 79.0),
        ("Багет французский", 68.0),
        ("Лаваш тонкий", 58.0),
        ("Булочка с корицей", 65.0),
        ("Круассан сливочный", 85.0),
        ("Сушки классические 250г", 72.0),
        ("Сухари ванильные 300г", 88.0),
        ("Пряники медовые 350г", 112.0),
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
}


def generate_products(n_products: int, n_categories: int) -> pd.DataFrame:
    """Собирает таблицу products.csv согласно требваниям config.yaml"""
    assert len(PRODUCT_CATALOG) == n_categories, (f"Ожидалось {n_categories} категорий, в каталоге {len(PRODUCT_CATALOG)}")

    rows = []
    product_id = 1
    for category, items in PRODUCT_CATALOG.items():
        for name, price in items:
            rows.append({
                "product_id": product_id,
                "name": name,
                "category": category,
                "unit_price": float(price),
            })
            product_id += 1

    products_df = pd.DataFrame(rows)
    assert len(products_df) == n_products, (f"Ожидалось {n_products} товаров, в каталоге {len(products_df)}")
    return products_df


def build_closures_mask(dates: pd.DatetimeIndex) -> np.ndarray:
    """Формирует бинарную маску плановых закрытий"""
    is_closed = np.zeros(len(dates), dtype=int)

    # Главные праздники
    major_holidays = (
        ((dates.month == 1) & (dates.day == 1))   # 1 января
        | ((dates.month == 1) & (dates.day == 7)) # 7 января
        | ((dates.month == 5) & (dates.day == 9)) # 9 мая
    )

    # Регулярный санитарный день
    sanitary = (dates.dayofweek == 0) & (dates.day <= 7)

    is_closed[major_holidays | sanitary] = 1
    return is_closed


def generate_ar1_multiplier(rng: np.random.Generator, n_days: int, phi: float = 0.55, sigma: float = 0.04) -> np.ndarray:
    """Короткая дневная инерция (несколько дней): процесс AR(1) вокруг 1"""
    eps = rng.normal(0.0, sigma, size=n_days)
    state = np.zeros(n_days, dtype=float)

    for t in range(1, n_days):
        state[t] = phi * state[t - 1] + eps[t]

    return np.clip(1.0 + state, 0.85, 1.15)


def generate_daily_receipts_num(mode: str, dates: pd.DatetimeIndex, is_closed: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Считает ожидаемое и фактическое число чеков по каждому дню"""
    n_days = len(dates)

    # общий тренд через экспоненту
    t = np.arange(n_days, dtype=float)
    annual_growth = 0.10
    raw_trend = (1.0 + annual_growth) ** (t / 365.25)
    m_trend = raw_trend / raw_trend.mean() # с нормированием

    # фильтр дня недели
    dow_weights = np.array([0.85, 0.92, 0.95, 0.90, 1.25, 1.35, 1.15])
    m_dow = dow_weights[dates.dayofweek.to_numpy()]

    # фильтр предпраздничных дней
    m_holidays = np.ones(n_days)
    m_holidays[(dates.month == 12) & (dates.day >= 28)] = 1.45  # предновогодний период
    m_holidays[(dates.month == 1) & (dates.day == 6)] = 1.15    # канун Рождества
    m_holidays[(dates.month == 2) & (dates.day == 22)] = 1.25   # канун 23 февраля
    m_holidays[(dates.month == 3) & (dates.day == 7)] = 1.25    # канун 8 марта

    # короткая инерция
    m_ar1 = generate_ar1_multiplier(rng, n_days)

    # формула предсказания числа чеков
    base = 5 if mode == "sample" else 40
    receipts_prediction = base * m_trend * m_dow * m_holidays * m_ar1

    # дни закрытия
    receipts_prediction = np.where(is_closed == 1, 0.0, receipts_prediction)

    # переход  к целому числу чеков через распределение Пуассона
    return rng.poisson(lam=receipts_prediction)


def generate_receipts_and_items(dates: pd.DatetimeIndex, daily_rec_counts: np.ndarray, products_df: pd.DataFrame, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Генерирует таблицы receipts.csv и receipt_items.csv"""
    total_receipts = int(daily_rec_counts.sum())
    if total_receipts == 0:
        empty_receipts = pd.DataFrame(columns=["receipt_id", "purchase_date"])
        empty_items = pd.DataFrame(columns=["receipt_id", "line_id", "product_id", "quantity"])
        return empty_receipts, empty_items

    # Номер + дата чека
    receipt_ids = np.arange(1, total_receipts+1, dtype=int)
    purchase_dates = np.repeat(dates.strftime("%Y-%m-%d").to_numpy(), daily_rec_counts)
    receipts_df = pd.DataFrame({"receipt_id": receipt_ids, "purchase_date": purchase_dates})

    # число позиций в чеке
    items_per_receipt = rng.integers(1, 5, size=total_receipts)

    # выбор товаров в чек с весами через Парето
    product_ids = products_df["product_id"].to_numpy()
    weights = rng.pareto(a=1.6, size=len(product_ids)) + 0.15
    weights /= weights.sum()

    item_product_ids = np.concatenate([
        rng.choice(product_ids, size=k, replace=False, p=weights)
        for k in items_per_receipt
    ])
    line_ids = np.concatenate([np.arange(1, k + 1) for k in items_per_receipt])
    item_receipt_ids = np.repeat(receipt_ids, items_per_receipt)

    # количество каждого товара в чеке (пока чеез простые вероятности)
    total_items = int(items_per_receipt.sum())
    quantities = rng.choice([1, 2, 3], size=total_items, p=[0.7, 0.2, 0.1])

    receipt_items_df = pd.DataFrame({"receipt_id": item_receipt_ids, "line_id": line_ids, "product_id": item_product_ids, "quantity": quantities})

    return receipts_df, receipt_items_df

def run_generator(config: dict) -> None:
    """Генерирует 4 выходные таблицы-файла csv: products.csv, receipts.csv, receipt_items.csv, closures.csv"""
    dates = pd.date_range(config["calendar"]["start_date"], config["calendar"]["end_date"], freq="D")

    mode = config["mode"]
    seed = config["sample_seed"] if mode == "sample" else config["random_seed"]
    rng = np.random.default_rng(seed)

    is_closed = build_closures_mask(dates)
    closures_df = pd.DataFrame({"date": dates.strftime("%Y-%m-%d"), "is_closed": is_closed})

    products_df = generate_products(config["constraints"]["n_products"], config["constraints"]["n_categories"])

    receipts_num = generate_daily_receipts_num(mode, dates, is_closed, rng)
    receipts_df, receipt_items_df = generate_receipts_and_items(dates, receipts_num, products_df, rng)

    root_dir = Path(__file__).resolve().parent.parent
    dir_key = "sample_dir" if mode == "sample" else "raw_dir"
    out_dir = root_dir / config["paths"][dir_key]
    out_dir.mkdir(parents=True, exist_ok=True)

    products_df.to_csv(out_dir / "products.csv", index=False, encoding="utf-8")
    receipts_df.to_csv(out_dir / "receipts.csv", index=False, encoding="utf-8")
    receipt_items_df.to_csv(out_dir / "receipt_items.csv", index=False, encoding="utf-8")
    closures_df.to_csv(out_dir / "closures.csv", index=False, encoding="utf-8")

    total_rows = len(products_df) + len(receipts_df) + len(receipt_items_df)
    print(
        f"[{mode}] Сохранено в {out_dir}: "
        f"products={len(products_df)}, receipts={len(receipts_df)}, "
        f"items={len(receipt_items_df)}, closures={len(closures_df)} "
        f"(основных строк: {total_rows})"
    )

    
