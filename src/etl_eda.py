import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


def run_etl_eda(config: dict) -> pd.DataFrame:
    mode = config['mode']
    dir_key = 'sample_dir' if mode == 'sample' else 'raw_dir'
    base_dir = Path(config['paths'][dir_key])
    processed_dir = Path(config['paths']['processed_dir'])
    figures_dir = Path(config['paths']['figures_dir'])
    
    processed_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    print("Чтение сырых данных...")
    products = pd.read_csv(base_dir / 'products.csv')
    receipts = pd.read_csv(base_dir / 'receipts.csv')
    items = pd.read_csv(base_dir / 'receipt_items.csv')
    closures = pd.read_csv(base_dir / 'closures.csv')

    items_with_price = items.merge(
        products[['product_id', 'unit_price', 'category']], 
        on='product_id', 
        how='left'
    )
    items_with_price['revenue'] = items_with_price['quantity'] * items_with_price['unit_price']
    
    items_with_date = items_with_price.merge(receipts, on='receipt_id', how='left')

    print("Агрегация по дням...")
    daily_agg = items_with_date.groupby('purchase_date').agg(
        daily_sales=('revenue', 'sum'),
        receipt_count=('receipt_id', 'nunique')
    ).reset_index()

    start_date = pd.to_datetime(config['calendar']['start_date'])
    end_date = pd.to_datetime(config['calendar']['end_date'])
    full_calendar = pd.DataFrame({'date': pd.date_range(start=start_date, end=end_date)})
    full_calendar['date'] = full_calendar['date'].dt.strftime('%Y-%m-%d')

    daily_sales = full_calendar.merge(
        daily_agg, 
        left_on='date', 
        right_on='purchase_date', 
        how='left'
    )
    daily_sales = daily_sales.drop(columns=['purchase_date'])

    daily_sales['daily_sales'] = daily_sales['daily_sales'].fillna(0.0)
    daily_sales['receipt_count'] = daily_sales['receipt_count'].fillna(0).astype(int)

    daily_sales['avg_check'] = np.where(
        daily_sales['receipt_count'] > 0, 
        daily_sales['daily_sales'] / daily_sales['receipt_count'], 
        np.nan
    )

    daily_sales = daily_sales.merge(closures, on='date', how='left')
    
    assert daily_sales['is_closed'].notna().all(), "В closures.csv не хватает дат из календаря!"

    daily_sales.loc[daily_sales['is_closed'] == 1, 'daily_sales'] = 0.0
    daily_sales.loc[daily_sales['is_closed'] == 1, 'receipt_count'] = 0
    daily_sales.loc[daily_sales['is_closed'] == 1, 'avg_check'] = np.nan
    
    daily_sales = daily_sales[['date', 'daily_sales', 'receipt_count', 'avg_check']]

    out_path = processed_dir / 'daily_sales.csv'
    daily_sales.to_csv(out_path, index=False)
    print(f"Сохранено: {out_path}")

    print("Генерация аналитики...")
    
    train_end = config['calendar']['train_end']
    eda_df = daily_sales[daily_sales['date'] <= train_end].copy()
    eda_df['date_dt'] = pd.to_datetime(eda_df['date'])
    eda_df['day_of_week'] = eda_df['date_dt'].dt.day_name()

    cat_sales = items_with_date.groupby('category')['revenue'].sum().reset_index()
    cat_sales.to_csv(processed_dir / 'category_sales.csv', index=False)

    weekly_df = daily_sales.copy()
    weekly_df['date_dt'] = pd.to_datetime(weekly_df['date'])
    weekly_df['week'] = weekly_df['date_dt'].dt.to_period('W').astype(str)
    
    weekly = weekly_df.groupby('week').agg(
        weekly_sales=('daily_sales', 'sum'),
        weekly_receipts=('receipt_count', 'sum')
    ).reset_index()
    weekly.to_csv(processed_dir / 'weekly_sales.csv', index=False)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=eda_df, x='date_dt', y='daily_sales', ax=ax)
    ax.set_title('Дневная выручка (2023)')
    plt.xticks(rotation=45)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
    fig.savefig(figures_dir / 'daily_sales_plot.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=eda_df, x='date_dt', y='receipt_count', color='orange', ax=ax)
    ax.set_title('Количество чеков (2023)')
    plt.xticks(rotation=45)
    fig.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
    fig.savefig(figures_dir / 'receipt_count_plot.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    sns.barplot(data=eda_df, x='day_of_week', y='daily_sales', order=days_order, estimator=sum, errorbar=None, ax=ax)
    ax.set_title('Суммарная выручка по дням недели (2023)')
    fig.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
    fig.savefig(figures_dir / 'sales_by_day_of_week.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=cat_sales, x='category', y='revenue', ax=ax)
    ax.set_title('Выручка по категориям')
    fig.subplots_adjust(left=0.1, right=0.95, top=0.9, bottom=0.2)
    fig.savefig(figures_dir / 'category_sales_plot.png')
    plt.close(fig)

    total_sales_2023 = eda_df['daily_sales'].sum()
    total_receipts_2023 = eda_df['receipt_count'].sum()
    avg_check_2023 = total_sales_2023 / total_receipts_2023
    print(f"Средний чек за обучающий период (2023): {avg_check_2023:.2f} руб.")

    print("Готово! ETL и EDA завершены.")
    
    return daily_sales