"""Outcome labels only. No inputs, rules, selected configurations or scores are estimated here."""
from pathlib import Path
import numpy as np,pandas as pd,sys,json
from label_kernel import kernel
TFS={'4h':14400000,'1d':86400000}
OUT=Path('labels')
def get(root,layer,sym):
    return next(Path(root).rglob(layer+'_'+sym+'.parquet'))
def compute(sym,tf):
    t=pd.read_parquet(next(Path('catalogue').rglob(f'BARS_{sym}_{tf}.parquet')))
    stamps=t.index.to_numpy(dtype='int64')
    assert t.index.is_unique and t.index.is_monotonic_increasing and t.index.max()<=1763164799999
    f=pd.read_parquet(get('inputs','SETTLEMENT',sym)).reset_index(drop=True)
    assert f.ts.is_unique and f.ts.is_monotonic_increasing and f.ts.max()<=1763164799999
    marks=pd.read_parquet(get('inputs','SETTLEMENT_MARK',sym))
    f['mark']=f.ts.map(marks.set_index('ts').mark_minute_open)
    for p in ['november.csv','november_added.csv']:
        a=pd.read_csv(p)
        if 'markPrice' in a.columns:
            a=a[(a.symbol==sym)&(a.status=='OK')].set_index('fundingTime')
            assert a.empty or (a.index.is_unique and a.index.max()<=1763164799999)
            f['mark']=f.ts.map(a.markPrice).where(lambda x:x>0).combine_first(f.mark)
    f['hours']=f.interval_hours.ffill().fillna(8.)
    f['covered_from']=f.ts-(f.hours*3600000).astype('int64')-60000
    f[['ts','rate','mark','hours','covered_from']].to_parquet(OUT/f'NATIVE_CARRY_{sym}.parquet',index=False)
    stamps_f=f.ts.to_numpy(dtype='int64');rate=f.rate.to_numpy(dtype=float);mark=f.mark.to_numpy(dtype=float);hrs=f.hours.to_numpy(dtype=float)*3600000
    d=pd.to_datetime(stamps,unit='ms',utc=True)
    week=d.strftime('%G-%V')
    prev=t.groupby(week).agg({'high':'max','low':'min'}).shift()
    wh=week.map(prev.high).to_numpy();wl=week.map(prev.low).to_numpy()
    a=[t[c].to_numpy(dtype=float) for c in ('open','high','low','close')]
    flow=(2*t.taker_buy_volume-t.volume).to_numpy(dtype=float)
    raw=np.zeros(len(t),dtype=np.int8);data={}
    for side in (-1,1):
        signal=np.full(len(t),side,dtype=np.int8)
        for thesis in ['bar','sweep','break']:
            structure=(a[2] if side>0 else a[1]) if thesis=='bar' else (wl if side>0 else wh) if thesis=='sweep' else (wh if side>0 else wl)
            grid=[(1,g,0,'E1_'+str(g)) for g in [25,40,60]]
            if thesis=='bar':
                grid += [(3,0,0,'E3')]+[(4,n,0,'E4_'+str(n)) for n in (1,4,16,64)]+[(5,x,n,f'BE_{x}_{n}') for x in (16,20,30,50,100) for n in (30,50,100,200)]
            for mode,param,trigger,name in grid:
                v=kernel(*a,flow,stamps,signal,raw,structure,stamps_f,rate,mark,hrs,TFS[tf],mode,param,trigger)
                k=f'{thesis}|{side}|{name}'
                data[k]=v[:,4].copy()
                if name.startswith('E4_'):
                    data['gross|'+k]=v[:,2].copy()
                    data['funding|'+k]=v[:,3].copy()
    pd.DataFrame(data,index=t.index).to_parquet(OUT/f'OUTCOME_LABELS_{sym}_{tf}.parquet',compression='zstd')
    print(sym,tf,len(t),len(data),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    coins=sorted(p.stem.removeprefix('HOUR_FULL_') for p in Path('inputs').rglob('HOUR_FULL_*.parquet'))
    assert len(coins)==25
    for s in coins[int(sys.argv[1])::2]:
        for tf in ('4h','1d'):compute(s,tf)
