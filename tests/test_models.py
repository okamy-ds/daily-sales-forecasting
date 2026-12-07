import json
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LinearRegression

from src import models
from src.features_baselines import (
    CALENDAR_FEATURES, LAG_FEATURES, TREND_FEATURES, run_features_baselines,
)


@pytest.fixture
def config(tmp_path):
    processed = tmp_path / 'processed'
    processed.mkdir()
    return {
        'calendar': {
            'start_date': '2023-01-01', 'end_date': '2024-12-31',
            'train_end': '2023-12-31', 'val_months': ['2024-01', '2024-02', '2024-03'],
            'test_start': '2024-04-01',
        },
        'paths': {'processed_dir': str(processed),
                  'reports_dir': str(tmp_path / 'metrics'),
                  'figures_dir': str(tmp_path / 'figures')},
    }


@pytest.fixture
def daily():
    dates = pd.date_range('2023-01-01', '2024-12-31')
    i = np.arange(len(dates))
    values = 100 + 2 * i + 30 * dates.day_of_week.to_numpy() + (i % 11) ** 2
    values[::97] = 0
    return pd.DataFrame({'date': dates, 'daily_sales': values})


def prepare(config, daily):
    directory = Path(config['paths']['processed_dir'])
    daily.to_csv(directory / 'daily_sales.csv', index=False)
    return run_features_baselines(config)


def report(config):
    path = Path(config['paths']['reports_dir']) / 'models_validation.csv'
    return pd.read_csv(path)


def selection(config):
    return json.loads(output_paths(config)[2].read_text(encoding='utf-8'))


def test_prediction_contract_and_expanding_fits(config, daily, monkeypatch):
    _, baselines = prepare(config, daily)
    calls = []
    original_fit = LinearRegression.fit

    def record_fit(estimator, X, y, *args, **kwargs):
        calls.append((tuple(X.columns), tuple(X['day_index'])))
        return original_fit(estimator, X, y, *args, **kwargs)

    monkeypatch.setattr(LinearRegression, 'fit', record_fit)
    result = models.run_models(config)
    expected = [(tuple(cols), tuple(range(7, 7 + size)))
                for size in (358, 389, 418, 449)
                for cols in (TREND_FEATURES, CALENDAR_FEATURES, LAG_FEATURES)]
    assert Counter(calls) == Counter(expected)
    assert list(result) == ['date', 'split', 'y_true', 'pred_lr_trend', 'pred_lr_calendar', 'pred_lr_lags']
    assert result.groupby('split').size().to_dict() == {'val': 91, 'test': 275}
    assert result['date'].is_unique
    assert_frame_equal(result[['date', 'split', 'y_true']],
                       baselines[['date', 'split', 'y_true']], check_dtype=False)
    forecasts = result.filter(like='pred_').to_numpy()
    assert np.isfinite(forecasts).all() and (forecasts >= 0).all()
    path = Path(config['paths']['processed_dir']) / 'predictions.csv'
    saved = pd.read_csv(path, parse_dates=['date'])
    assert_frame_equal(saved, result, check_dtype=False)
    scores = report(config)
    assert set(scores) == {'period', 'model', 'n_features', 'n_days', 'mae', 'rmse', 'is_best'}
    assert len(scores) == 12
    expected_days = {'2024-01': 31, '2024-02': 29, '2024-03': 31, 'all': 91}
    for _, group in scores.groupby('model'):
        assert dict(zip(group['period'], group['n_days'])) == expected_days
    best = scores.loc[scores['is_best']]
    assert best['model'].nunique() == 1 and len(best) == 4
    chosen = selection(config)
    overall = best.loc[best['period'] == 'all'].iloc[0]
    assert chosen['selected_model'] == f"pred_lr_{overall['model']}"
    val = saved.loc[saved['split'] == 'val']
    errors = val[chosen['selected_model']] - val['y_true']
    assert chosen['val_mae'] == pytest.approx(errors.abs().mean(), abs=1e-9)
    assert chosen['val_rmse'] == pytest.approx(np.sqrt((errors ** 2).mean()), abs=1e-9)
    assert chosen['val_mae'] == pytest.approx(overall['mae'], abs=1e-9)
    assert chosen['val_rmse'] == pytest.approx(overall['rmse'], abs=1e-9)
    assert_frame_equal(result, models.run_models(config))
    assert chosen == selection(config)
    assert_frame_equal(scores, report(config))


def test_test_day_cannot_change_earlier_predictions_or_selection(config, daily):
    prepare(config, daily)
    before = models.run_models(config)
    scores = report(config)
    chosen = selection(config)
    day = pd.Timestamp('2024-04-12')
    daily.loc[daily['date'] == day, 'daily_sales'] += 50000
    features, _ = prepare(config, daily)
    after = models.run_models(config)
    previous = before.loc[before['date'] <= day].filter(like='pred_')
    actual = after.loc[after['date'] <= day].filter(like='pred_')
    assert_frame_equal(previous, actual)
    assert_frame_equal(scores, report(config))
    assert chosen == selection(config)
    tomorrow = features.loc[features['date'] == day + pd.Timedelta(days=1)].iloc[0]
    assert tomorrow['lag_1'] == daily.loc[daily['date'] == day, 'daily_sales'].item()


def test_linear_trend_clipped_before_scoring(config, daily):
    day_index = np.arange(len(daily))
    daily['daily_sales'] = np.maximum(368 - day_index, 0)
    prepare(config, daily)
    result = models.run_models(config)
    january = result.loc[result['date'].dt.month.eq(1)]
    np.testing.assert_allclose(january['pred_lr_trend'], [3, 2, 1] + [0] * 28, atol=1e-10)
    scores = report(config)
    row = scores.loc[(scores['model'] == 'trend') & (scores['period'] == '2024-01')].iloc[0]
    assert row['mae'] == pytest.approx(0, abs=1e-10)


def test_metrics_pool_daily_errors():
    predictions = pd.DataFrame({
        'date': pd.to_datetime(['2024-01-01', '2024-01-02', '2024-02-01']),
        'split': 'val', 'y_true': 10, 'pred_lr_trend': [10, 10, 16],
        'pred_lr_calendar': [10, 10, 10], 'pred_lr_lags': [11, 11, 11],
    })
    scores = models._validation_metrics(predictions).set_index(['model', 'period'])
    for period, mae, rmse in [('2024-01', 0, 0), ('2024-02', 6, 6), ('all', 2, np.sqrt(12))]:
        row = scores.loc['trend', period]
        assert row['mae'] == pytest.approx(mae)
        assert row['rmse'] == pytest.approx(rmse)


@pytest.mark.parametrize(('maes', 'winner'), [
    ([12, 12, 12], 'trend'),
    ([12.01, 12.002, 12], 'trend'),
    ([12.01001, 12.01, 12], 'calendar'),
    ([12.018, 12.009, 12], 'calendar'),
    ([12.02, 12.011, 12], 'lags'),
    pytest.param([2.019, 2.01, 3.01], 'trend', id='below-one-kopeck'),
    pytest.param([2.02, 2.01, 3.01], 'trend', id='inclusive-one-kopeck'),
    pytest.param([2.020000000000001, 2.01, 3.01], 'calendar', id='above-one-kopeck'),
    pytest.param([1_000_000.02, 1_000_000, 1_000_001], 'calendar',
                 id='absolute-tolerance-at-large-mae'),
])
def test_selection_relative_to_global_minimum(maes, winner):
    metrics = pd.DataFrame({'model': ['trend', 'calendar', 'lags'], 'n_features': [1, 7, 10],
                            'period': 'all', 'mae': maes, 'rmse': [1, 2, 3], 'n_days': 91})
    assert models._select_best_model(metrics) == winner


def output_paths(config):
    paths = config['paths']
    return (
        Path(paths['processed_dir']) / 'predictions.csv',
        Path(paths['reports_dir']) / 'models_validation.csv',
        Path(paths['processed_dir']) / 'selected_model.json',
    )


def test_repeated_publication_replaces_all_results(config, daily):
    prepare(config, daily)
    original = models.run_models(config)
    original_metrics = report(config)
    original_choice = selection(config)
    prepare(config, daily.assign(daily_sales=daily['daily_sales'] * 2))
    updated = models.run_models(config)
    updated_choice = selection(config)
    for key in ('val_mae', 'val_rmse'):
        assert updated_choice[key] == pytest.approx(2 * original_choice[key])
    saved = pd.read_csv(output_paths(config)[0], parse_dates=['date'])
    assert_frame_equal(saved, updated, check_dtype=False)
    np.testing.assert_allclose(updated['y_true'], original['y_true'] * 2)
    np.testing.assert_allclose(report(config)[['mae', 'rmse']],
                               original_metrics[['mae', 'rmse']] * 2)


@pytest.mark.parametrize('previous_results', [True, False], ids=['retry', 'first-run'])
@pytest.mark.parametrize('blocked_file', ['predictions.csv', 'models_validation.csv', 'selected_model.json'])
def test_replace_failure_preserves_previous_results(config, daily, monkeypatch,
                                                    previous_results, blocked_file):
    paths = output_paths(config)
    before = {}
    if previous_results:
        prepare(config, daily)
        models.run_models(config)
        before = {path: path.read_bytes() for path in paths}
    prepare(config, daily.assign(daily_sales=daily['daily_sales'] * 2))
    directory_contents = {path for output in paths for path in output.parent.glob('*')}

    original_replace = Path.replace

    def replace(source, target):
        if target.name == blocked_file:
            raise PermissionError(f'Cannot replace {blocked_file}')
        return original_replace(source, target)

    monkeypatch.setattr(Path, 'replace', replace)
    with pytest.raises(PermissionError, match=blocked_file):
        models.run_models(config)

    assert {path: path.read_bytes() for path in paths if path.exists()} == before
    assert {path for output in paths for path in output.parent.glob('*')} == directory_contents


def test_write_failure_preserves_previous_results(config, daily, monkeypatch):
    prepare(config, daily)
    models.run_models(config)
    paths = output_paths(config)
    before = [path.read_bytes() for path in paths]
    prepare(config, daily.assign(daily_sales=daily['daily_sales'] * 2))
    original_to_csv = pd.DataFrame.to_csv

    def write_csv(table, stream, **kwargs):
        if 'is_best' in table:
            stream.write('incomplete report')
            raise OSError('Cannot write the report')
        return original_to_csv(table, stream, **kwargs)

    monkeypatch.setattr(pd.DataFrame, 'to_csv', write_csv)
    with pytest.raises(OSError, match='Cannot write the report'):
        models.run_models(config)
    assert [path.read_bytes() for path in paths] == before


@pytest.mark.skipif(sys.platform != 'win32', reason='Проверяет блокировку файла в Windows')
def test_open_report_preserves_previous_predictions_on_windows(config, daily):
    prepare(config, daily)
    models.run_models(config)
    paths = output_paths(config)
    report_path = paths[1]
    before = [path.read_bytes() for path in paths]
    prepare(config, daily.assign(daily_sales=daily['daily_sales'] * 2))

    with report_path.open('rb'):
        with pytest.raises(PermissionError):
            models.run_models(config)

    assert [path.read_bytes() for path in paths] == before


def test_missing_features_file(config):
    with pytest.raises(FileNotFoundError, match='features.csv'):
        models.run_models(config)


@pytest.mark.parametrize(('defect', 'message'), [
    ('column', 'lag_7'), ('duplicate', '2023-01-19'), ('gap', '2023-01-28'),
    ('split', '2023-01-28'), ('nan', 'lag_7'), ('inf', 'lag_7'),
])
def test_invalid_features(config, daily, defect, message):
    frame, _ = prepare(config, daily)
    if defect == 'column':
        frame = frame.drop(columns='lag_7')
    elif defect == 'duplicate':
        frame.loc[10, 'date'] = frame.loc[11, 'date']
    elif defect == 'gap':
        frame = frame.drop(index=20)
    elif defect == 'split':
        frame.loc[20, 'split'] = 'test'
    else:
        frame.loc[20, 'lag_7'] = float(defect)
    frame.to_csv(Path(config['paths']['processed_dir']) / 'features.csv', index=False)
    with pytest.raises(ValueError, match=message):
        models.run_models(config)


def test_missing_window_file(config, daily):
    prepare(config, daily)
    (Path(config['paths']['processed_dir']) / 'feature_windows.csv').unlink()
    with pytest.raises(FileNotFoundError, match='feature_windows.csv'):
        models.run_models(config)


@pytest.mark.parametrize('defect', [
    'column', 'missing_month', 'duplicate', 'window', 'split', 'train_start',
    'train_end', 'eval_start', 'eval_end', 'invalid_date',
])
def test_invalid_window_file_rejected_before_fit(config, daily, monkeypatch, defect):
    prepare(config, daily)
    path = Path(config['paths']['processed_dir']) / 'feature_windows.csv'
    windows = pd.read_csv(path)
    if defect == 'column':
        windows = windows.drop(columns='train_end')
    elif defect == 'missing_month':
        windows = windows.drop(index=1)
    elif defect == 'duplicate':
        windows = pd.concat([windows, windows.iloc[[0]]], ignore_index=True)
    elif defect == 'window':
        windows.loc[1, 'window'] = '2024-04'
    elif defect == 'split':
        windows.loc[1, 'split'] = 'test'
    elif defect == 'invalid_date':
        windows.loc[1, 'train_end'] = '2024-02-31'
    else:
        windows.loc[1, defect] = '2024-02-15'
    windows.to_csv(path, index=False)

    def unexpected_fit(*args, **kwargs):
        pytest.fail('Training started before window validation')

    monkeypatch.setattr(LinearRegression, 'fit', unexpected_fit)
    with pytest.raises(ValueError):
        models.run_models(config)
    assert not any(path.exists() for path in output_paths(config))


@pytest.mark.parametrize('previous_results', [True, False], ids=['retry', 'first-run'])
def test_json_write_failure_preserves_all_outputs(config, daily, monkeypatch, previous_results):
    prepare(config, daily)
    paths = output_paths(config)
    if previous_results:
        models.run_models(config)
        prepare(config, daily.assign(daily_sales=daily['daily_sales'] * 2))
    before = {path: path.read_bytes() for path in paths if path.exists()}

    def fail_write(obj, fp, **kwargs):
        fp.write('{"selected_model":')
        raise OSError('Cannot write selection')

    monkeypatch.setattr(json, 'dump', fail_write)
    with pytest.raises(OSError, match='Cannot write selection'):
        models.run_models(config)
    assert {path: path.read_bytes() for path in paths if path.exists()} == before
