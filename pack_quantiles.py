"""Numeric representation and training-period feature quantiles. No returns are fitted or scored."""
from pathlib import Path
import numpy as np,pandas as pd,sys,hashlib,json,warnings
OUT=Path('quantiles')
def work(sym,tf):
    src=next(Path('catalogue').rglob(f'FEATURES_{sym}_{tf}.parquet'))
    f=pd.read_parquet(src)
    repair=pd.read_parquet(next(Path('fingerprints').rglob(f'SWING_REPAIR_{sym}_{tf}.parquet')))
    assert f.index.equals(repair.index)
    f[repair.columns]=repair
    f=f.astype('float32');f.to_parquet(OUT/f'FEATURES_{sym}_{tf}.parquet',compression='zstd')
    target=pd.read_parquet(next(Path('labels').rglob(f'OUTCOME_LABELS_{sym}_{tf}.parquet')),columns=['bar|1|E4_1'])
    assert f.index.equals(target.index) and f.index.max()<=1763164799999
    ts=f.index.to_numpy(dtype='int64')
    step=14400000 if tf=='4h' else 86400000
    dt=pd.to_datetime(ts,unit='ms',utc=True).tz_localize(None);q=dt.to_period('Q')
    finite=target.iloc[:,0].notna().to_numpy()
    finite&=~(np.r_[np.diff(ts)!=step,True]|np.r_[np.diff(ts)[1:]!=step,True,True])
    X=f.to_numpy(dtype=np.float32);days=86400000//step
    calendar=ts//step;train_start=(calendar[0]//days)*days
    bound=[];aud={}
    for quarter in q.unique():
        cutoff=quarter.start_time
        if cutoff<dt[0]+pd.DateOffset(years=1):continue
        pos=np.flatnonzero((q<quarter)&((dt+pd.Timedelta(milliseconds=step+1))<cutoff)&finite)
        if len(pos)<50:continue
        end_slot=(cutoff.value//1000000)//step
        full=np.zeros(end_slot-train_start,dtype=bool);full[calendar[pos]-train_start]=True
        ok=np.ones(len(pos),dtype=bool)
        for seed in range(1,21):
            rng=np.random.default_rng(seed+int(quarter.ordinal)*1009+sum(map(ord,sym)))
            delay=days*int(rng.integers(1,max(2,len(full)//days)))
            ok&=full[(calendar[pos]-train_start-delay)%len(full)]
        pos=pos[ok]
        if len(pos)<50:continue
        key=str(quarter)
        aud[key]={'n':len(pos),'training_rows_sha256':hashlib.sha256(ts[pos].astype('<i8').tobytes()).hexdigest()}
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            arr=np.nanquantile(X[pos],np.arange(.1,1,.1),axis=0)
        b=pd.DataFrame(arr,columns=f.columns);b.index=pd.MultiIndex.from_product([[key],range(1,10)],names=['quarter','decile']);bound.append(b)
    if bound:pd.concat(bound).to_parquet(OUT/f'BOUNDS_{sym}_{tf}.parquet',compression='zstd')
    (OUT/f'BOUND_AUDIT_{sym}_{tf}.json').write_text(json.dumps(aud))
    print(sym,tf,len(f),len(aud),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    symbols=sorted(p.stem.removeprefix('FEATURES_').removesuffix('_4h') for p in Path('catalogue').rglob('FEATURES_*_4h.parquet'))
    assert len(symbols)==25
    for s in symbols[int(sys.argv[1])::2]:
        for tf in ('4h','1d'):work(s,tf)
