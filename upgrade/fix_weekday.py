"""Normalize the exported Weekday to Monday=0, Sunday=6 without changing source CSV."""
from pathlib import Path

root = Path(__file__).resolve().parent / 'input'
src = root / 'dataset_verified.csv'
dst = root / 'dataset_weekday_fixed.csv'
tmp = dst.with_suffix('.tmp')
# Same pandas CSV serialization used by the original successful correction.
import pandas as pd

def main():
    df = pd.read_csv(src, dtype=str, keep_default_na=False)
    correct = pd.to_datetime(df['PickupDate'], errors='raise').dt.dayofweek.astype(str)
    print('Total rows:', len(df))
    print('Incorrect Weekday:', int((df['Weekday'] != correct).sum()))
    print(pd.crosstab(df['Weekday'], correct))
    df['Weekday'] = correct
    df.to_csv(tmp, index=False)
    tmp.replace(dst)
    print('Saved:', dst)

if __name__ == '__main__':
    main()
