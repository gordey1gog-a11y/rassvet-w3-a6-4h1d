from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib
import study_features as sf
def bars(path):
    b=pd.read_parquet(path)
    assert b.index.is_unique and b.index.max()<=1763164799999
    b.index=pd.to_datetime(b.index+1,unit='ms',utc=True)
    return b
def build(path,leaders):
    b=bars(path)
    sym=path.stem.split('_')[1]
    output=Path('features')
    output.mkdir(exist_ok=True)
    for tf in ['4h','1d']:
        t=sf.closed_bars(b,tf,'1h')
        f=sf.feature_frame(t,tf,context=leaders)
        # Match double-underscore family tokens, leaving unrelated names alone.
        for c in f:
            if '__CVD__' in c and 'segment_base' in c:
                delta=2*t.taker_buy_volume-t.volume
                f[c]=delta.groupby(t.index.to_series().diff().ne(pd.Timedelta(tf)).cumsum()).transform(lambda v:v.rolling(14).sum())
            if 'SWING_LOW_LINE' in c:f[c]=np.nan
        f=f.replace([np.inf,-np.inf],np.nan)
        f.index=f.index.as_unit('ms').asi8-1
        t.index=f.index
        t.index.name=f.index.name='close_time'
        t.to_parquet(output/f'BARS_{sym}_{tf}.parquet')
        f.to_parquet(output/f'FEATURES_{sym}_{tf}.parquet')
        rows=[]
        for year,g in f.groupby(pd.to_datetime(f.index,unit='ms',utc=True).year):
            for family,cols in pd.Series(f.columns,index=f.columns).groupby(lambda c:c.split('__')[1]):
                d=g[cols.index]
                valid=d.notna().any(axis=1)
                k=int(valid.sum())
                share=d.notna().to_numpy().mean()
                rows.append(dict(coin=sym,tf=tf,family=family,year=year,rows_available=k,share_non_null=share,first_ts=d.index[valid][0] if k else None,last_ts=d.index[valid][-1] if k else None,status='EMPTY' if not k else 'OK' if share==1 else 'PARTIAL'))
        pd.DataFrame(rows).to_csv(output/f'coverage_{sym}_{tf}.csv',index=False)
        print(sym,tf,len(f),len(f.columns),flush=True)
if __name__=='__main__':
    paths=sorted(Path('hours').rglob('HOUR_*.parquet'))
    if not paths:raise ValueError('No verified hourly artifact')
    leaders={s.lower():bars(next(p for p in paths if p.stem=='HOUR_'+s+'USDT')).close for s in ['BTC','ETH']}
    for p in paths[int(sys.argv[1])::2]:build(p,leaders)

