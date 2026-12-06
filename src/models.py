"""Линейные модели однодневной выручки и валидация расширяющимся окном."""

from contextlib import ExitStack
from decimal import Decimal
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from .features_baselines import (
    CALENDAR_FEATURES,
    LAG_FEATURES,
    TREND_FEATURES,
    add_splits,
    build_windows,
)


MODEL_FEATURES = {
    'trend': TREND_FEATURES,
    'calendar': CALENDAR_FEATURES,
    'lags': LAG_FEATURES,
}


def _load_features(config: dict) -> pd.DataFrame:
    path = Path(config['paths']['processed_dir']) / 'features.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Нет {path}. Сначала подготовьте признаки этапа 3.')
    features = pd.read_csv(path)
    required = {'date', 'split', 'daily_sales', *LAG_FEATURES}
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f'{path}: отсутствуют столбцы {", ".join(sorted(missing))}')

    features['date'] = pd.to_datetime(features['date'], format='%Y-%m-%d')
    features = features.sort_values('date').reset_index(drop=True)
    dates = pd.DatetimeIndex(features['date'])
    calendar = config['calendar']
    expected = pd.date_range(calendar['start_date'], calendar['end_date'])[7:]
    duplicates = dates[dates.duplicated()]
    if len(duplicates):
        raise ValueError(f'{path}: повтор даты {duplicates[0]}')
    mismatches = expected.symmetric_difference(dates)
    if expected.empty or len(mismatches):
        raise ValueError(f'{path}: нарушено покрытие календаря {mismatches[:3].tolist()}')

    for column in ['daily_sales', *LAG_FEATURES]:
        values = pd.to_numeric(features[column], errors='coerce')
        invalid = ~np.isfinite(values)
        if invalid.any():
            date = features.loc[invalid, 'date'].iloc[0]
            raise ValueError(f'{path}: некорректное значение {column} за {date:%Y-%m-%d}')
        features[column] = values
    if (features['daily_sales'] < 0).any():
        raise ValueError(f'{path}: отрицательная daily_sales')
    return features


def _predict_window(train: pd.DataFrame, evaluation: pd.DataFrame,
                    feature_names: list[str]) -> np.ndarray:
    model = LinearRegression().fit(train[feature_names], train['daily_sales'])
    forecast = model.predict(evaluation[feature_names])
    if not np.isfinite(forecast).all():
        raise ValueError('Регрессия вернула неконечный прогноз')
    return np.maximum(forecast, 0.0)


def _predict_windows(features: pd.DataFrame, windows: pd.DataFrame) -> pd.DataFrame:
    predictions = []
    for window in windows.itertuples(index=False):
        dates = features['date']
        train = features.loc[dates.between(window.train_start, window.train_end)]
        evaluation = features.loc[dates.between(window.eval_start, window.eval_end)]
        result = evaluation[['date', 'split', 'daily_sales']].rename(
            columns={'daily_sales': 'y_true'}
        )
        for model, columns in MODEL_FEATURES.items():
            result[f'pred_{model}'] = _predict_window(train, evaluation, columns)
        predictions.append(result)
    return pd.concat(predictions, ignore_index=True)


def _validation_metrics(val_predictions: pd.DataFrame) -> pd.DataFrame:
    """Общий MAE и RMSE учитывают каждый валидационный день с равным весом."""
    months = val_predictions['date'].dt.strftime('%Y-%m')
    periods = list(val_predictions.groupby(months))
    periods.append(('all', val_predictions))
    rows = []
    for period, group in periods:
        for model, columns in MODEL_FEATURES.items():
            errors = group[f'pred_{model}'].to_numpy() - group['y_true'].to_numpy()
            rows.append({
                'model': model, 'n_features': len(columns), 'period': period,
                'n_days': len(group), 'mae': np.abs(errors).mean(),
                'rmse': np.sqrt(np.mean(np.square(errors))),
            })
    return pd.DataFrame(rows)


def _select_best_model(metrics: pd.DataFrame) -> str:
    overall = metrics.loc[metrics['period'] == 'all']
    candidates = _models_within_mae_tolerance(overall)
    return candidates.loc[candidates['n_features'].idxmin(), 'model']


def _models_within_mae_tolerance(overall: pd.DataFrame) -> pd.DataFrame:
    """Вернуть модели в пределах одной копейки от минимального общего MAE."""
    mae = overall['mae'].map(lambda value: Decimal(str(value)))
    return overall.loc[mae <= mae.min() + Decimal('0.01')]


def _save_results(config: dict, predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    paths = config['paths']
    predictions_path = Path(paths['processed_dir']) / 'predictions.csv'
    report_path = Path(paths['figures_dir']).parent / 'models_validation.csv'

    with ExitStack() as cleanup, ExitStack() as backup_cleanup:
        staged = {}
        for path, table in ((predictions_path, predictions), (report_path, metrics)):
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode='w', dir=path.parent, delete=False,
                                    newline='', encoding='utf-8') as stream:
                temporary = Path(stream.name)
                cleanup.callback(temporary.unlink, missing_ok=True)
                table.to_csv(stream, index=False, date_format='%Y-%m-%d')
            staged[path] = temporary

        # При отказе второй замены восстанавливается только первый файл.
        backup = None
        if predictions_path.exists():
            with NamedTemporaryFile(dir=predictions_path.parent, delete=False,
                                    prefix='predictions-', suffix='.bak') as stream:
                backup = Path(stream.name)
                backup_cleanup.callback(backup.unlink, missing_ok=True)
            copyfile(predictions_path, backup)

        staged[predictions_path].replace(predictions_path)
        try:
            staged[report_path].replace(report_path)
        except OSError as publish_error:
            try:
                if backup is None:
                    predictions_path.unlink(missing_ok=True)
                else:
                    backup.replace(predictions_path)
            except OSError as restore_error:
                backup_cleanup.pop_all()
                recovery = f' Резервная копия: {backup}.' if backup is not None else ''
                raise OSError(
                    f'Ошибка публикации {report_path}: {publish_error}. '
                    f'Не удалось восстановить исходное состояние {predictions_path}.'
                    f'{recovery}'
                ) from restore_error
            raise


def run_models(config: dict) -> pd.DataFrame:
    """Сохранить прогнозы и метрики валидации, вернуть прогнозы с датами."""
    features = _load_features(config)
    windows = build_windows(features, config['calendar'])
    expected = add_splits(features[['date']], windows)['split']
    invalid = features['split'].isna() | features['split'].ne(expected)
    if invalid.any():
        date = features.loc[invalid, 'date'].iloc[0]
        raise ValueError(f'features.csv: некорректный split за {date:%Y-%m-%d}')

    validation = _predict_windows(features, windows.loc[windows['split'] == 'val'])
    metrics = _validation_metrics(validation)
    winner = _select_best_model(metrics)
    metrics['is_best'] = metrics['model'] == winner

    test = _predict_windows(features, windows.loc[windows['split'] == 'test'])
    predictions = pd.concat([validation, test], ignore_index=True)
    _save_results(config, predictions, metrics)
    return predictions
