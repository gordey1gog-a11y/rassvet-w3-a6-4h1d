from pathlib import Path
import numpy as np,pandas as pd,sys,zlib
import study_features as sf
from market import manifest,read_archive,SEAL
def reconstruct(sym):
    paths={tf:next(Path('catalogue').rglob(f'FEATURES_{sym}_{tf}.parquet')) for tf in ['4h','1d']}
    full={k:pd.read_parquet(p) for k,p in paths.items()}
    picks={k:int(f.index[np.random.default_rng(zlib.crc32((sym+k).encode())+20261203).integers(len(f))]) for k,f in full.items()}
    refhour=pd.read_parquet(next(Path('hours').rglob(f'HOUR_{sym}.parquet')))
    first=int(refhour.index.min())-3599999;last=max(picks.values())
    samples={k:[] for k in picks}
    datestr=pd.Timestamp(last,unit='ms',tz='UTC').strftime('%Y-%m-%d')
    for period,key in manifest(sym,'klines').items():
        if period>datestr:continue
        if period<'2025-11' and len(period)>7:continue  # match frozen original monthly-only catalogue
        a,sha=read_archive(key,'klines')
        a=a[a.open_time>=first]
        for tf,cut in picks.items():
            b=a.loc[a.close_time<=cut]
            if b.empty:continue
            g=b.groupby(b.open_time//3600000*3600000+3599999)
            h=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','quote_volume':'sum','trades':'sum','taker_buy_volume':'sum','taker_buy_quote':'sum'})
            h['minute_quote']=g.quote_volume.last()
            h['minute_flow']=2*g.taker_buy_quote.last()-h.minute_quote
            samples[tf].append(h.loc[g.size()==60])
    evidence=[]
    for tf,cut in picks.items():
        h=pd.concat(samples[tf]).sort_index()
        assert h.index.max()==cut and cut<=SEAL
        h.index=pd.to_datetime(h.index+1,unit='ms',utc=True)
        t=sf.closed_bars(h,tf,'1h')
        ctx={}
        for leader in ['BTC','ETH']:
            b=pd.read_parquet(next(Path('hours').rglob('HOUR_'+leader+'USDT.parquet')))
            b=b.loc[b.index<=cut].copy()
            b.index=pd.to_datetime(b.index+1,unit='ms',utc=True)
            ctx[leader.lower()]=b.close
        raw=sf.feature_frame(t,tf,context=ctx,sample_index=t.index[-1:])
        for col in raw:
            if '__CVD__' in col and 'segment_base' in col:
                delta=2*t.taker_buy_volume-t.volume
                raw[col]=delta.groupby(t.index.to_series().diff().ne(pd.Timedelta(tf)).cumsum()).transform(lambda v:v.rolling(14).sum()).iloc[-1]
            if 'SWING_LOW_LINE' in col:raw[col]=np.nan
        for c in raw:
            ref=full[tf].loc[cut,c];actual=raw[c].iloc[-1]
            same=(pd.isna(ref) and pd.isna(actual)) or ref==actual
            evidence.append((sym,tf,cut,c,ref,actual,same))
    pd.DataFrame(evidence,columns='coin tf close_time feature expected actual exact'.split()).to_parquet('audit/'+sym+'.parquet',index=False)
    print(sym,sum(not e[-1] for e in evidence),'mismatch',flush=True)
if __name__=='__main__':
    Path('audit').mkdir(exist_ok=True)
    symbols=sorted(p.stem[5:] for p in Path('hours').rglob('HOUR_*.parquet'))
    for s in symbols[int(sys.argv[1])::2]:reconstruct(s)

