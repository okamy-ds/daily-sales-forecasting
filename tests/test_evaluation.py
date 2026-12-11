import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import evaluation


@pytest.fixture
def config(tmp_path):
    """Создаёт минимальную структуру директорий и конфиг."""
    processed = tmp_path / 'processed'
    reports = tmp_path / 'reports'
    figures = tmp_path / 'figures'
    raw = tmp_path / 'raw'
    for directory in (processed, reports, figures, raw):
        directory.mkdir(parents=True, exist_ok=True)
        
    return {
        'mode': 'sample',
        'paths': {
            'processed_dir': str(processed),
            'reports_dir': str(reports),
            'figures_dir': str(figures),
            'raw_dir': str(raw),
            'sample_dir': str(raw),
        },
        'calendar': {
            'start_date': '2023-01-01',
            'end_date': '2023-01-10',
            'train_end': '2023-01-04',
            'val_months': ['2023-01'],
            'test_start': '2023-01-05', # Для простоты тест начнём сразу
        }
    }


@pytest.fixture
def dummy_data(config):
    """
    Генерирует валидные данные для этапа оценки.
    Окна: train 1-4, val 5-6, test 7-10.
    """
    dates = pd.date_range(config['calendar']['start_date'], config['calendar']['end_date'])
    str_dates = dates.strftime('%Y-%m-%d').tolist()
    
    # 1. features.csv (должен содержать date и day_of_week)
    features = pd.DataFrame({
        'date': str_dates,
        'day_of_week': dates.day_of_week,
    })
    features.to_csv(Path(config['paths']['processed_dir']) / 'features.csv', index=False)

    # 2. closures.csv
    closures = pd.DataFrame({'date': str_dates, 'is_closed': 0})
    closures.loc[closures['date'] == '2023-01-08', 'is_closed'] = 1 # 1 день закрытия в тесте
    closures.to_csv(Path(config['paths']['raw_dir']) / 'closures.csv', index=False)

    # 3. feature_windows.csv
    windows = pd.DataFrame([
        {'window': '2023-01', 'split': 'val', 'train_start': '2023-01-01', 'train_end': '2023-01-04', 'eval_start': '2023-01-05', 'eval_end': '2023-01-06'},
        {'window': 'test', 'split': 'test', 'train_start': '2023-01-01', 'train_end': '2023-01-06', 'eval_start': '2023-01-07', 'eval_end': '2023-01-10'},
    ])
    windows.to_csv(Path(config['paths']['processed_dir']) / 'feature_windows.csv', index=False)

    # 4. predictions.csv (2 дня val, 4 дня test)
    val_dates = ['2023-01-05', '2023-01-06']
    test_dates = ['2023-01-07', '2023-01-08', '2023-01-09', '2023-01-10']
    
    preds = pd.DataFrame({
        'date': val_dates + test_dates,
        'split': ['val']*2 + ['test']*4,
        'y_true': [100.0, 200.0, 300.0, 0.0, 400.0, 500.0], # 08.01 - закрытие (0)
        'pred_lr_trend': [90.0, 190.0, 290.0, 10.0, 390.0, 490.0], # Ошибки: 10, 10, 10, 10, 10, 10
        'pred_lr_calendar': [110.0, 210.0, 310.0, 20.0, 410.0, 510.0], # Ошибки: 10, 10, 10, 20, 10, 10
        'pred_lr_lags': [100.0, 200.0, 300.0, 50.0, 400.0, 500.0], # Ошибки: 0, 0, 0, 50, 0, 0
    })
    preds.to_csv(Path(config['paths']['processed_dir']) / 'predictions.csv', index=False)

    # 5. baselines.csv
    baselines = pd.DataFrame({
        'date': val_dates + test_dates,
        'split': ['val']*2 + ['test']*4,
        'y_true': [100.0, 200.0, 300.0, 0.0, 400.0, 500.0],
        'pred_mean': [150.0, 150.0, 250.0, 250.0, 250.0, 250.0], # Ошибки: 50, 50, 50, 250, 150, 250
        'pred_lag_7': [100.0, 100.0, 200.0, 300.0, 0.0, 400.0],
        'pred_lag_1': [100.0, 100.0, 200.0, 300.0, 0.0, 400.0],
        'pred_rolling_mean_7': [100.0, 100.0, 200.0, 300.0, 0.0, 400.0],
    })
    baselines.to_csv(Path(config['paths']['processed_dir']) / 'baselines.csv', index=False)

    # 6. models_validation.csv (сохраняем MAE/RMSE для val, чтобы прошел crosscheck)
    # val: pred_lr_trend MAE=10, RMSE=10; pred_lr_calendar MAE=10, RMSE=10; pred_lr_lags MAE=0, RMSE=0
    metrics = pd.DataFrame([
        {'model': 'trend', 'period': 'all', 'n_features': 1, 'n_days': 2, 'mae': 10.0, 'rmse': 10.0},
        {'model': 'calendar', 'period': 'all', 'n_features': 7, 'n_days': 2, 'mae': 10.0, 'rmse': 10.0},
        {'model': 'lags', 'period': 'all', 'n_features': 10, 'n_days': 2, 'mae': 0.0, 'rmse': 0.0},
    ])
    metrics.to_csv(Path(config['paths']['reports_dir']) / 'models_validation.csv', index=False)

    # 7. selected_model.json
    selected = {"selected_model": "pred_lr_lags", "val_mae": 0.0, "val_rmse": 0.0}
    (Path(config['paths']['processed_dir']) / 'selected_model.json').write_text(json.dumps(selected))
    
    return preds, baselines, closures


def test_run_evaluation_happy_path(config, dummy_data):
    df = evaluation.run_evaluation(config)
    
    # Проверяем возвращаемый датафрейм
    assert len(df) == 6
    assert 'abs_err_pred_lr_lags' in df.columns
    assert 'sq_err_pred_lr_lags' in df.columns
    assert 'signed_err_pred_lr_lags' in df.columns
    
    # Проверяем, что создались все таблицы
    reports = Path(config['paths']['reports_dir'])
    expected_tables = [
        'val_metrics_overall.csv', 'val_metrics_by_month.csv',
        'test_metrics_overall.csv', 'test_metrics_by_month.csv',
        'test_metrics_by_dow.csv', 'test_metrics_closures.csv',
        'test_top_errors.csv', 'test_metrics_reference.csv'
    ]
    for table in expected_tables:
        assert (reports / table).is_file(), f"Не создан файл {table}"
        
    # Проверяем, что создались графики
    figures = Path(config['paths']['figures_dir'])
    expected_figures = [
        'val_predictions.png', 'test_predictions.png', 'test_errors_by_month.png',
        'test_errors_by_dow.png', 'test_residuals.png', 'test_closures_errors.png'
    ]
    for fig in expected_figures:
        assert (figures / fig).is_file(), f"Не создан график {fig}"


def test_metrics_calculation(config, dummy_data):
    evaluation.run_evaluation(config)
    
    # Проверяем test_metrics_overall.csv
    reports = Path(config['paths']['reports_dir'])
    test_metrics = pd.read_csv(reports / 'test_metrics_overall.csv').set_index('model')
    
    # Тест: 4 дня. Ошибки для pred_lr_lags: 0, 50, 0, 0 -> MAE = 12.5, RMSE = 25
    assert test_metrics.loc['pred_lr_lags', 'mae'] == pytest.approx(12.5)
    assert test_metrics.loc['pred_lr_lags', 'rmse'] == pytest.approx(25.0)
    
    # Ошибки для pred_mean (150, 150, 250, 250, 150, 250) -> в тесте: 50, 250, 150, 250.
    # Абс. ошибки: 50, 250, 150, 250. Сумма = 700. MAE = 175.
    assert test_metrics.loc['pred_mean', 'mae'] == pytest.approx(175.0)
    
    # Проверяем разбивку по закрытиям
    closures_metrics = pd.read_csv(reports / 'test_metrics_closures.csv')
    closed_row = closures_metrics[(closures_metrics['is_closed'] == 1) & (closures_metrics['model'] == 'pred_lr_lags')].iloc[0]
    assert closed_row['n_days'] == 1
    assert closed_row['mae'] == 50.0


@pytest.mark.parametrize('defect', ['y_true_mismatch', 'negative_pred'])
def test_invalid_inputs(config, dummy_data, defect):
    preds_path = Path(config['paths']['processed_dir']) / 'predictions.csv'
    df = pd.read_csv(preds_path)
    
    if defect == 'y_true_mismatch':
        df.loc[0, 'y_true'] = 999.9
        df.to_csv(preds_path, index=False)
        msg = "y_true в predictions.csv и baselines.csv расходится"
    elif defect == 'negative_pred':
        df.loc[0, 'pred_lr_trend'] = -10.0
        df.to_csv(preds_path, index=False)
        msg = "Обнаружены отрицательные прогнозы"
        
    with pytest.raises(ValueError, match=msg):
        evaluation.run_evaluation(config)


def test_invalid_split_sizes(config, dummy_data):
    preds_path = Path(config['paths']['processed_dir']) / 'predictions.csv'
    df = pd.read_csv(preds_path)
    df = df.iloc[:-1] # Удаляем один день теста
    df.to_csv(preds_path, index=False)
    
    with pytest.raises(ValueError, match="split=test: ожидалось 4 дней, получено 3"):
        evaluation.run_evaluation(config)


def test_overlapping_windows(config, dummy_data):
    windows_path = Path(config['paths']['processed_dir']) / 'feature_windows.csv'
    df = pd.read_csv(windows_path)
    df.loc[0, 'train_end'] = '2023-01-05' # Пересекается с eval_start val
    df.to_csv(windows_path, index=False)
    
    with pytest.raises(ValueError, match="Обучение пересекается с проверкой в feature_windows.csv"):
        evaluation.run_evaluation(config)


def test_crosscheck_val_mismatch(config, dummy_data):
    metrics_path = Path(config['paths']['reports_dir']) / 'models_validation.csv'
    df = pd.read_csv(metrics_path)
    df.loc[0, 'mae'] = 99.9 # Ломаем MAE для trend
    df.to_csv(metrics_path, index=False)
    
    with pytest.raises(ValueError, match="MAE регрессий расходятся с models_validation.csv"):
        evaluation.run_evaluation(config)


def test_crosscheck_selected_model_mismatch(config, dummy_data):
    json_path = Path(config['paths']['processed_dir']) / 'selected_model.json'
    selected = json.loads(json_path.read_text())
    selected['val_mae'] = 999.9
    json_path.write_text(json.dumps(selected))
    
    with pytest.raises(ValueError, match="val_mae в selected_model.json не совпадает с расчётом"):
        evaluation.run_evaluation(config)


def test_top_errors_sorting(config, dummy_data):
    evaluation.run_evaluation(config)
    
    reports = Path(config['paths']['reports_dir'])
    top = pd.read_csv(reports / 'test_top_errors.csv')
    
    # Проверяем, что таблица отсортирована по убыванию абсолютной ошибки
    assert len(top) == 4
    assert (top['abs_err'].diff().dropna() <= 0).all()
    # Самая большая ошибка должна быть у pred_lr_lags за 08 января (ошибка 50)
    assert top.iloc[0]['date'] == '2023-01-08'
    assert top.iloc[0]['abs_err'] == 50.0
    assert top.iloc[0]['is_closed'] == 1