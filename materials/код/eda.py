import pandas as pd
import numpy as np

pd.set_option('display.width', 200)
pd.set_option('display.max_columns', 40)

train = pd.read_csv('/home/lexeler/test-next-stage/train_2.csv')
print('=== SHAPE ===')
print(train.shape)
print()

print('=== COLUMNS / DTYPES ===')
print(train.dtypes)
print()

print('=== MISSING VALUES ===')
print(train.isna().sum())
print()

print('=== YEAR-MONTH COVERAGE (counts) ===')
print(train.groupby(['Год', 'Месяц']).size())
print()

print('=== ROWS PER STORE distribution ===')
rps = train.groupby('new_id').size()
print(rps.describe())
print('value_counts:')
print(rps.value_counts().sort_index())
print()

# stores that have 2025-1 and 2025-2
has = train.groupby('new_id').apply(
    lambda g: pd.Series({
        'has_2025_1': ((g['Год'] == 2025) & (g['Месяц'] == 1)).any(),
        'has_2025_2': ((g['Год'] == 2025) & (g['Месяц'] == 2)).any(),
        'has_2024_3': ((g['Год'] == 2024) & (g['Месяц'] == 3)).any(),
        'has_2023_3': ((g['Год'] == 2023) & (g['Месяц'] == 3)).any(),
        'n_months': len(g),
    }), include_groups=False)
print('=== STORE COVERAGE FLAGS ===')
print('stores total:', len(has))
print('has 2025-01:', has['has_2025_1'].sum())
print('has 2025-02:', has['has_2025_2'].sum())
print('has 2024-03:', has['has_2024_3'].sum())
print('has 2023-03:', has['has_2023_3'].sum())
print()

print('=== RTO STATS ===')
print(train['РТО'].describe())
print('negative or zero RTO:', (train['РТО'] <= 0).sum())
print()

print('=== CATEGORICAL UNIQUE COUNTS ===')
for c in ['Дата открытия, категориальный', 'Торговая площадь, категориальный',
          'Населенный пункт', 'Регион', 'Флаг алкогольной лицензии']:
    print(f'{c}: {train[c].nunique()} unique')
print()
print('Дата открытия values:', train['Дата открытия, категориальный'].unique())
print('Торговая площадь values:', train['Торговая площадь, категориальный'].unique())
print()

# numeric feature ranges
print('=== NUMERIC FEATURE SUMMARY ===')
num_cols = ['Среднее количество промо товаров в чеке', 'Среднее количество товаров в чеке',
            'Среднее количество отмен', 'Рабочие часы в день', 'Численность населения',
            'Количество домохозяйств', 'Трафик пеший, в час', 'Трафик авто, в час',
            'Количество касс']
print(train[num_cols].describe().T)
