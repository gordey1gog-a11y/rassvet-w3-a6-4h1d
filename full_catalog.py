from pathlib import Path
import pandas as pd,numpy as np,sys,json
import study_features as sf
from catalog_job import build
def frame(sym,root):
    get=lambda name:next(root.rglob(name+'_'+sym+'.parquet'))
    b=pd.read_parquet(get('HOUR_FULL'))
    stamp=b.index
    assert b.index.max()<=1763164799999
    for series,name in [('markPriceKlines','mark_price'),('indexPriceKlines','index_price')]:
        p=list(root.rglob(series+'_'+sym+'.parquet'))
        if p:
            a=pd.read_parquet(p[0]).set_index('close_time')
            assert a.index.is_unique and a.index.max()<=1763164799999
            b[name]=a.close.reindex(stamp)
    rate=pd.read_parquet(get('SETTLEMENT')).set_index('ts').sort_index()
    if not rate.empty:
        assert rate.index.is_unique and rate.index.max()<=1763164799999
        b['funding_rate']=rate.rate.reindex(stamp,method='ffill',tolerance=8*3600000+60000)
        b['funding_change']=rate.rate.diff().where(rate.interval_hours.eq(rate.interval_hours.shift())).reindex(stamp,method='ffill',tolerance=8*3600000+60000)
    return b
if __name__=='__main__':
    root=Path('inputs')
    out=Path('ready_hours');out.mkdir(exist_ok=True)
    symbols=sorted(p.stem[len('HOUR_FULL_'):] for p in root.rglob('HOUR_FULL_*.parquet'))
    assert len(symbols)==25
    leaders={}
    for s in ['BTC','ETH']:
        b=frame(s+'USDT',root)
        b.index=pd.to_datetime(b.index+1,unit='ms',utc=True)
        leaders[s.lower()]=b.close
    for sym in symbols[int(sys.argv[1])::2]:
        b=frame(sym,root);p=out/f'HOUR_{sym}.parquet';b.to_parquet(p)
        build(p,leaders)

