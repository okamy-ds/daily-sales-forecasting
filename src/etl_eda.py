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
    daily_sales.loc[daily_sales['is_closed'] == 1, 'daily_sales'] = 0.0
    daily_sales.loc[daily_sales['is_closed'] == 1, 'receipt_count'] = 0
    daily_sales.loc[daily_sales['is_closed'] == 1, 'avg_check'] = np.nan
    
    daily_sales = daily_sales[['date', 'daily_sales', 'receipt_count', 'avg_check']]

    out_path = processed_dir / 'daily_sales.csv'
    daily_sales.to_csv(out_path, index=False)
    print(f"Сохранено: {out_path}")

    print("Генерация аналитики...")
    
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

    plt.figure(figsize=(12, 5))
   
    sns.lineplot(data=weekly_df, x='date_dt', y='daily_sales')
    plt.title('Дневная выручка')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(figures_dir / 'daily_sales_plot.png')
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.barplot(data=cat_sales, x='category', y='revenue')
    plt.title('Выручка по категориям')
    plt.tight_layout()
    plt.savefig(figures_dir / 'category_sales_plot.png')
    plt.close()

    print("Готово! ETL и EDA завершены.")
    
    return daily_sales