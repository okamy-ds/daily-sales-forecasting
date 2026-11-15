# Техническая спецификация проекта «ПродажиМагазин»

## 1. Контракты сырых данных (Этап 1 -> Этап 2)
Генератор (`src/generator.py`) сохраняет 4 CSV-файла в директорию `data/sample/` (в режиме `sample`) или `data/raw/` (в режиме `full`):

1. **`products.csv`** (50 строк):
   - `product_id` (int): уникальный ID товара (`1..50`)
   - `name` (str): наименование товара
   - `category` (str): одна из 5 товарных категорий
   - `unit_price` (float): цена за единицу (`> 0`)

2. **`receipts.csv`**:
   - `receipt_id` (int): уникальный ID чека
   - `purchase_date` (str): дата покупки в формате `YYYY-MM-DD`

3. **`receipt_items.csv`** (суммарно по всем таблицам строго `<= 200 000` строк):
   - `receipt_id` (int): внешний ключ на `receipts.receipt_id`
   - `line_id` (int): номер позиции внутри чека (`1, 2, ...`)
   - `product_id` (int): внешний ключ на `products.product_id`
   - `quantity` (int): количество единиц товара (`>= 1`)

4. **`closures.csv`** (скрытые параметры для анализа ошибок и доп. задачи с флагом закрытия):
   - `date` (str): дата в формате `YYYY-MM-DD`
   - `is_closed` (int): `1`, если магазин был планово закрыт, иначе `0`

---

## 2. Контракт дневной витрины (Этап 2 -> Этап 3)
Модуль `src/etl_eda.py` формирует `data/processed/daily_sales.csv` на непрерывном календаре (731 день для `full`):
- `date` (str `YYYY-MM-DD`)
- `daily_sales` (float): сумма `quantity * unit_price` за день (`0.0` в дни закрытия)
- `receipt_count` (int): число уникальных чеков за день (`0` в дни закрытия)
- `avg_check` (float / NaN): `daily_sales / receipt_count` (`NaN` при `receipt_count == 0`)

---

## 3. Контракт признаков и бейзлайнов (Этап 3 -> Этап 4 и 5)
Модуль `src/features_baselines.py` читает `daily_sales.csv` и сохраняет в `data/processed/`:
1. **`features.csv`** — таблица `daily_sales` с любым набором сгенерированных календарных, лаговых и оконных признаков (главное требование — отсутствие утечки текущего дня `t` и будущего).
2. **`baselines.csv`** — базовые прогнозы на период валидации и теста:
   - `date` (str `YYYY-MM-DD`)
   - `split` (str): `"val"` или `"test"`
   - `y_true` (float): фактическое значение `daily_sales`
   - `pred_<name>` (float): колонки базовых прогнозов с префиксом `pred_` (обязательны 3 бейзлайна по ТЗ: вчерашний день `t-1`, сезонный `t-7` и скользящее среднее за 7 предыдущих дней; можно добавлять свои дополнительные).

---

## 4. Контракт прогнозов моделей (Этап 4 -> Этап 5)
Модуль `src/models.py` читает `features.csv`, проводит валидацию расширяющимся окном и сохраняет `data/processed/predictions.csv`:
- `date` (str `YYYY-MM-DD`)
- `split` (str): `"val"` или `"test"`
- `y_true` (float): фактическое значение `daily_sales`
- `pred_<model_name>` (float): колонки прогнозов моделей с префиксом `pred_` (обязательны 3 линейные модели по ТЗ, например `LinearRegression`, `Ridge`, `Lasso`; можно добавлять дополнительные модификации и наборы признаков).

Модуль оценки (`src/evaluation.py`) автоматически считывает все колонки, начинающиеся с `pred_`, из `baselines.csv` и `predictions.csv` для расчёта MAE и RMSE.

---

## 5. Интерфейсы модулей (`src/`)
Каждый модуль предоставляет единую точку входа, принимающую словарь `config` из `config.yaml` (внутри модуля полная свобода в организации вспомогательных функций и пайплайнов):
- `src/generator.py`: `run_generator(config: dict) -> None`
- `src/etl_eda.py`: `run_etl_eda(config: dict) -> pd.DataFrame`
- `src/features_baselines.py`: `run_features_baselines(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]`
- `src/models.py`: `run_models(config: dict) -> pd.DataFrame`
- `src/evaluation.py`: `run_evaluation(config: dict) -> pd.DataFrame`