"""Read-only SQL Server export using Windows integrated authentication."""
import argparse
from pathlib import Path
import pandas as pd
import pyodbc

ROOT=Path(__file__).resolve().parent
QUERY='''SELECT f.TripKey, d.FullDate AS PickupDate,
 f.TripDistance AS trip_distance, f.PULocationID, f.DOLocationID,
 d.[Hour], d.[Weekday], d.PeakHour, f.RatecodeID, f.passenger_count,
 f.FareAmount + f.SurchargeAmount AS fare_without_tip
 FROM dbo.Fact_Trip f JOIN dbo.Dim_DateTime d ON f.PickupDateKey=d.DateKey
 WHERE d.FullDate >= ? AND d.FullDate < ? ORDER BY f.TripKey'''

def main():
    p=argparse.ArgumentParser(); p.add_argument('--server',required=True); p.add_argument('--database',required=True)
    p.add_argument('--driver',default='ODBC Driver 18 for SQL Server'); p.add_argument('--trust-local-cert',action='store_true')
    a=p.parse_args(); out=ROOT/'input'; out.mkdir(exist_ok=True)
    if any(';' in x or '{' in x or '}' in x for x in (a.server,a.database,a.driver)): raise ValueError('Invalid connection argument')
    cs=f'DRIVER={{{a.driver}}};SERVER={a.server};DATABASE={a.database};Trusted_Connection=yes;Encrypt=yes;TrustServerCertificate={"yes" if a.trust_local_cert else "no"};'
    dest=out/'dataset_verified.csv'; tmp=out/'dataset_verified.tmp'; total=0
    with pyodbc.connect(cs,timeout=15) as conn:
        cur=conn.cursor(); cur.execute(QUERY,'2026-08-01','2026-09-01'); cols=[c[0] for c in cur.description]
        import csv
        with tmp.open('w',newline='',encoding='utf-8') as f:
            w=csv.writer(f); w.writerow(cols)
            while True:
                rows=cur.fetchmany(50000)
                if not rows: break
                w.writerows(rows); total+=len(rows); print('Exported:',total,flush=True)
        cur.execute('SELECT LocationID, Borough, Zone FROM dbo.Dim_Location ORDER BY LocationID')
        zones=pd.DataFrame.from_records([tuple(r) for r in cur.fetchall()],columns=['LocationID','Borough','Zone'])
        zones.to_csv(out/'dim_location.csv',index=False,encoding='utf-8-sig')
    if total==0: raise ValueError('No rows exported; check database and dates')
    tmp.replace(dest); print(dest, total)
if __name__=='__main__': main()
