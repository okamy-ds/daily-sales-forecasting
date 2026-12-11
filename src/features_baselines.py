"""Этап 3: признаки, временные окна и базовые прогнозы дневных продаж."""

from pathlib import Path

import numpy as np
import pandas as pd


# Явные списки для моделей: не использовать все числовые столбцы подряд.
TREND_FEATURES = ['day_index']
# Понедельник (dow_0) — опорная категория при регрессии со свободным членом.
CALENDAR_FEATURES = TREND_FEATURES + [f'dow_{i}' for i in range(1, 7)]
LAG_FEATURES = CALENDAR_FEATURES + ['lag_1', 'lag_7', 'rolling_mean_7']
BASELINE_COLUMNS = ['pred_mean', 'pred_lag_1', 'pred_lag_7', 'pred_rolling_mean_7']


def build_features(daily: pd.DataFrame, calendar: dict) -> pd.DataFrame:
    """Строит признаки из полного дневного ряда; цель не входит в признаки."""
    required = {'date', 'daily_sales'}
    if not required.issubset(daily.columns):
        raise ValueError('В daily_sales.csv нужны date и daily_sales')

    # Текущие число чеков, средний чек и флаг закрытия не переносим.
    df = daily[['date', 'daily_sales']].copy()
    df['date'] = pd.to_datetime(df['date'], errors='raise')
    df['daily_sales'] = pd.to_numeric(df['daily_sales'], errors='raise')
    df = df.sort_values('date').reset_index(drop=True)

    expected = pd.date_range(calendar['start_date'], calendar['end_date'], freq='D')
    if not pd.DatetimeIndex(df['date']).equals(expected):
        raise ValueError('Нужен полный календарь без пропусков и повторов дат')
    if not np.isfinite(df['daily_sales']).all() or (df['daily_sales'] < 0).any():
        raise ValueError('Дневные продажи должны быть конечными и неотрицательными')
    if len(df) <= 7:
        raise ValueError('Нужно больше семи дней истории')

    df['day_index'] = (df['date'] - df['date'].iloc[0]).dt.days
    df['day_of_week'] = df['date'].dt.day_of_week  # понедельник = 0
    for i in range(7):
        df[f'dow_{i}'] = (df['day_of_week'] == i).astype(int)

    df['lag_1'] = df['daily_sales'].shift(1)
    df['lag_7'] = df['daily_sales'].shift(7)
    df['rolling_mean_7'] = df['daily_sales'].shift(1).rolling(7).mean()

    # У всех моделей одинаковые доступные даты, включая модель без лагов.
    return df.iloc[7:].reset_index(drop=True)


def build_windows(features: pd.DataFrame, calendar: dict) -> pd.DataFrame:
    """Формирует расширяющиеся месячные окна и один фиксированный тест."""
    train_end = pd.Timestamp(calendar['train_end'])
    test_start = pd.Timestamp(calendar['test_start'])
    end_date = pd.Timestamp(calendar['end_date'])
    train_start = features['date'].min()
    if train_start > train_end:
        raise ValueError('Нет доступных обучающих дней')

    windows = []
    next_start = train_end + pd.Timedelta(days=1)
    months = calendar['val_months']
    if not months:
        raise ValueError('Нужен хотя бы один месяц валидации')
    for month in months:
        period = pd.Period(str(month), freq='M')
        start = period.start_time.normalize()
        end = period.end_time.normalize()
        if start != next_start or end >= test_start:
            raise ValueError('Месяцы валидации должны идти подряд до теста')
        windows.append((str(period), 'val', train_start,
                        start - pd.Timedelta(days=1), start, end))
        next_start = end + pd.Timedelta(days=1)
    if next_start != test_start or test_start > end_date:
        raise ValueError('Тест должен начинаться сразу после валидации')
    windows.append(('test', 'test', train_start,
                    test_start - pd.Timedelta(days=1), test_start, end_date))
    return pd.DataFrame(windows, columns=[
        'window', 'split', 'train_start', 'train_end', 'eval_start', 'eval_end'
    ])


def add_splits(features: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Метка split — служебное поле, а не признак модели."""
    df = features.copy()
    df['split'] = 'train'
    for window in windows.itertuples(index=False):
        mask = df['date'].between(window.eval_start, window.eval_end)
        df.loc[mask, 'split'] = window.split
    return df


def build_baselines(features: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    """Четыре прогноза: два по PDF и два дополнительных по SPEC.md."""
    predictions = []
    for window in windows.itertuples(index=False):
        train = features.loc[features['date'].between(window.train_start, window.train_end)]
        evaluation = features.loc[features['date'].between(window.eval_start, window.eval_end)]
        if train.empty or evaluation.empty or train['date'].max() >= evaluation['date'].min():
            raise ValueError('Некорректное временное окно')

        result = evaluation[['date', 'split', 'daily_sales']].copy()
        result = result.rename(columns={'daily_sales': 'y_true'})
        # Среднее пересчитывается перед каждым месяцем валидации, но не внутри теста.
        result['pred_mean'] = train['daily_sales'].mean()
        result['pred_lag_1'] = evaluation['lag_1']
        result['pred_lag_7'] = evaluation['lag_7']
        result['pred_rolling_mean_7'] = evaluation['rolling_mean_7']
        predictions.append(result)

    return pd.concat(predictions, ignore_index=True)


def validate_results(daily: pd.DataFrame, features: pd.DataFrame,
                     baselines: pd.DataFrame, windows: pd.DataFrame) -> None:
    """Проверяет расчёты независимым срезом исходного ряда и границы окон."""
    raw = daily.copy()
    raw['date'] = pd.to_datetime(raw['date'])
    raw = raw.sort_values('date').reset_index(drop=True)
    sales = pd.to_numeric(raw['daily_sales']).to_numpy(dtype=float)

    if not features['date'].reset_index(drop=True).equals(raw['date'].iloc[7:].reset_index(drop=True)):
        raise ValueError('Неверный список дат признаков')
    if not np.allclose(features['daily_sales'], sales[7:]):
        raise ValueError('Цель не совпадает с исходным рядом')
    if not np.allclose(features['lag_1'], sales[6:-1]):
        raise ValueError('Неверный лаг 1')
    if not np.allclose(features['lag_7'], sales[:-7]):
        raise ValueError('Неверный лаг 7')
    expected_means = [sales[i-7:i].mean() for i in range(7, len(sales))]
    if not np.allclose(features['rolling_mean_7'], expected_means):
        raise ValueError('Среднее должно содержать только семь предыдущих дней')
    if not (features[[f'dow_{i}' for i in range(7)]].sum(axis=1) == 1).all():
        raise ValueError('Некорректное кодирование дня недели')
    if not np.isfinite(features[LAG_FEATURES].to_numpy()).all():
        raise ValueError('В признаках пропуски или бесконечность')
    if not (windows['train_end'] < windows['eval_start']).all():
        raise ValueError('Обучение пересекается с проверкой')
    expected = features.loc[features['split'].isin(['val', 'test'])].reset_index(drop=True)
    if not baselines[['date', 'split']].equals(expected[['date', 'split']]):
        raise ValueError('Даты прогнозов не совпадают с датами валидации и теста')
    if not np.allclose(baselines['y_true'], expected['daily_sales']):
        raise ValueError('Фактические значения не совпадают')
    values = baselines[BASELINE_COLUMNS].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Некорректные прогнозы')
    for prediction, feature in [('pred_lag_1', 'lag_1'), ('pred_lag_7', 'lag_7'),
                                ('pred_rolling_mean_7', 'rolling_mean_7')]:
        if not np.allclose(baselines[prediction], expected[feature]):
            raise ValueError(f'Неверный прогноз {prediction}')
    for window in windows.itertuples(index=False):
        train = features.loc[features['date'].between(window.train_start, window.train_end)]
        preds = baselines.loc[baselines['date'].between(window.eval_start, window.eval_end)]
        if not np.allclose(preds['pred_mean'], train['daily_sales'].mean()):
            raise ValueError('Постоянное среднее рассчитано за неверный период')


def run_features_baselines(config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Читает дневную витрину и сохраняет результаты этапа 3 по контракту."""
    processed = Path(config['paths']['processed_dir'])
    path = processed / 'daily_sales.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Нет {path}. Сначала запустите этап ETL.')
    daily = pd.read_csv(path)
    features = build_features(daily, config['calendar'])
    windows = build_windows(features, config['calendar'])
    features = add_splits(features, windows)
    baselines = build_baselines(features, windows)
    validate_results(daily, features, baselines, windows)

    # Даты в CSV строго YYYY-MM-DD. В возвращаемых DataFrame — datetime64.
    features.to_csv(processed / 'features.csv', index=False, date_format='%Y-%m-%d')
    baselines.to_csv(processed / 'baselines.csv', index=False, date_format='%Y-%m-%d')
    windows.to_csv(processed / 'feature_windows.csv', index=False, date_format='%Y-%m-%d')
    print('Этап 3: проверки пройдены. Сохранены features.csv, baselines.csv, feature_windows.csv')
    print(features['split'].value_counts(sort=False).to_string())
    return features, baselines


if __name__ == '__main__':
    import yaml

    with open('config.yaml', encoding='utf-8') as file:
        config = yaml.safe_load(file)
    run_features_baselines(config)
