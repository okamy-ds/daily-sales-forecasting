import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from src.features_baselines import (
    BASELINE_COLUMNS, TREND_FEATURES, CALENDAR_FEATURES, LAG_FEATURES,
    build_features, build_windows, add_splits, build_baselines,
    run_features_baselines, validate_results,
)


@pytest.fixture
def calendar():
    return {
        'start_date': '2023-01-01', 'end_date': '2024-12-31',
        'train_end': '2023-12-31', 'val_months': ['2024-01', '2024-02', '2024-03'],
        'test_start': '2024-04-01',
    }


@pytest.fixture
def daily():
    # Контрольный искусственный ряд, не связанный с генератором команды.
    dates = pd.date_range('2023-01-01', '2024-12-31')
    values = np.arange(1, len(dates) + 1, dtype=float) * 10
    values[3] = 0
    return pd.DataFrame({'date': dates, 'daily_sales': values,
                         'receipt_count': 1, 'avg_check': values, 'is_closed': 0})


def prepare(daily, calendar):
    features = build_features(daily, calendar)
    windows = build_windows(features, calendar)
    features = add_splits(features, windows)
    return features, build_baselines(features, windows), windows


def test_features_and_zero_day(daily, calendar):
    f, b, w = prepare(daily, calendar)
    assert len(f) == 724
    assert f.iloc[0]['date'] == pd.Timestamp('2023-01-08')
    assert f.iloc[0]['day_index'] == 7
    assert f.iloc[0]['lag_1'] == 70
    assert f.iloc[0]['lag_7'] == 10
    assert f.iloc[0]['rolling_mean_7'] == pytest.approx(240 / 7)
    assert f.iloc[0]['day_of_week'] == 6
    assert f.iloc[0]['dow_6'] == 1
    assert f[['dow_' + str(i) for i in range(7)]].sum(axis=1).eq(1).all()
    assert not {'receipt_count', 'avg_check', 'is_closed'}.intersection(f.columns)
    assert set(f.columns) == set(LAG_FEATURES + ['date', 'daily_sales', 'day_of_week', 'dow_0', 'split'])
    assert [len(TREND_FEATURES), len(CALENDAR_FEATURES), len(LAG_FEATURES)] == [1, 7, 10]
    validate_results(daily, f, b, w)


def test_windows_and_same_dates(daily, calendar):
    f, b, w = prepare(daily, calendar)
    assert f['split'].value_counts().to_dict() == {'train': 358, 'val': 91, 'test': 275}
    assert len(b) == 366
    assert b['date'].is_unique
    assert list(w['train_end'].dt.strftime('%Y-%m-%d')) == [
        '2023-12-31', '2024-01-31', '2024-02-29', '2024-03-31']
    assert list(w['eval_start'].dt.strftime('%Y-%m-%d')) == [
        '2024-01-01', '2024-02-01', '2024-03-01', '2024-04-01']
    assert (w['train_end'] < w['eval_start']).all()
    assert [len(b[b['date'].between(r.eval_start, r.eval_end)]) for r in w.itertuples()] == [31, 29, 31, 275]
    assert b[BASELINE_COLUMNS].notna().all().all()


def test_baselines(daily, calendar):
    f, b, w = prepare(daily, calendar)
    for r in w.itertuples():
        subset = b[b['date'].between(r.eval_start, r.eval_end)]
        training = daily[daily['date'].between(r.train_start, r.train_end)]
        assert subset['pred_mean'].nunique() == 1
        assert subset['pred_mean'].iloc[0] == pytest.approx(training['daily_sales'].mean())
    # На втором дне теста известен фактический первый день теста.
    april2 = b.loc[b['date'] == '2024-04-02'].iloc[0]
    assert april2['pred_lag_1'] == daily.loc[daily['date'] == '2024-04-01', 'daily_sales'].iloc[0]
    assert b.loc[b['split'] == 'test', 'pred_mean'].nunique() == 1


@pytest.mark.parametrize('cutoff', ['2024-01-01', '2024-02-15', '2024-04-01', '2024-08-10'])
def test_no_future_leakage(daily, calendar, cutoff):
    f1, b1, _ = prepare(daily, calendar)
    changed = daily.copy()
    changed.loc[changed['date'] >= cutoff, 'daily_sales'] += 1000000
    f2, b2, _ = prepare(changed, calendar)
    # Изменение целевой даты и будущего не влияет на признаки и прогнозы до неё включительно.
    cols = ['date'] + LAG_FEATURES
    assert_frame_equal(f1.loc[f1['date'] <= cutoff, cols], f2.loc[f2['date'] <= cutoff, cols])
    cols = ['date'] + BASELINE_COLUMNS
    assert_frame_equal(b1.loc[b1['date'] <= cutoff, cols], b2.loc[b2['date'] <= cutoff, cols])


def test_invalid_calendar(daily, calendar):
    with pytest.raises(ValueError, match='полный календарь'):
        build_features(daily.drop(index=10), calendar)
    with pytest.raises(ValueError, match='полный календарь'):
        build_features(pd.concat([daily, daily.iloc[[10]]]), calendar)
    broken = dict(calendar, val_months=['2024-01', '2024-03'])
    with pytest.raises(ValueError, match='Месяцы'):
        build_windows(build_features(daily, calendar), broken)


@pytest.mark.parametrize('bad', [np.nan, np.inf, -1])
def test_invalid_sales(daily, calendar, bad):
    daily.loc[10, 'daily_sales'] = bad
    with pytest.raises(ValueError, match='продажи'):
        build_features(daily, calendar)


def test_csv_and_reproducibility(daily, calendar, tmp_path):
    daily.to_csv(tmp_path / 'daily_sales.csv', index=False)
    config = {'paths': {'processed_dir': str(tmp_path)}, 'calendar': calendar}
    f, b = run_features_baselines(config)
    names = ['features.csv', 'baselines.csv', 'feature_windows.csv']
    first = [(tmp_path / name).read_bytes() for name in names]
    run_features_baselines(config)
    assert first == [(tmp_path / name).read_bytes() for name in names]
    assert list(pd.read_csv(tmp_path / 'baselines.csv').columns) == ['date', 'split', 'y_true'] + BASELINE_COLUMNS
    assert pd.read_csv(tmp_path / 'features.csv')['date'].iloc[0] == '2023-01-08'
    assert len(f) == 724 and len(b) == 366
