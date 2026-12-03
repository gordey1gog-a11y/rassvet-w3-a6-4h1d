from pathlib import Path
import numpy as np,pandas as pd,sys,zlib,json
import study_features as sf
from market import manifest,read_archive,SEAL
from full_catalog import frame
from factors import shared_factors
def probe(sym,leaders):
    root=Path('inputs')
    full={k:pd.read_parquet(next(Path('catalogue').rglob(f'FEATURES_{sym}_{k}.parquet'))) for k in ['4h','1d']}
    picks={k:int(f.index[np.random.default_rng(zlib.crc32((sym+k).encode())+20261203).integers(len(f))]) for k,f in full.items()}
    last=max(picks.values())
    samples={k:[] for k in picks};minute={k:[] for k in picks}
    datestr=pd.Timestamp(last,unit='ms',tz='UTC').strftime('%Y-%m-%d')
    for period,key in manifest(sym,'klines').items():
        if period>datestr:continue
        a,sha=read_archive(key,'klines')
        for tf,cut in picks.items():
            b=a.loc[a.close_time<=cut]
            if b.empty:continue
            g=b.groupby(b.open_time//3600000*3600000+3599999)
            h=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','quote_volume':'sum','trades':'sum','taker_buy_volume':'sum','taker_buy_quote':'sum'})
            h['minute_quote']=g.quote_volume.last();h['minute_flow']=2*g.taker_buy_quote.last()-h.minute_quote
            samples[tf].append(h.loc[g.size()==60])
            recent=b.loc[b.close_time>=cut-3*86400000]
            if len(recent):minute[tf].append(recent)
    native=frame(sym,root)
    refminute=pd.read_parquet(next(root.rglob(f'MINUTE_CONTEXT_{sym}.parquet')))
    settlements=pd.read_parquet(next(root.rglob(f'SETTLEMENT_{sym}.parquet')))
    evidence=[]
    for tf,cut in picks.items():
        h=pd.concat(samples[tf]).sort_index()
        assert h.index.max()==cut and cut<=SEAL
        b=native.loc[:cut]
        for c in b.columns.difference(h.columns):h[c]=b[c].reindex(h.index)
        h.index=pd.to_datetime(h.index+1,unit='ms',utc=True)
        t=sf.closed_bars(h,tf,'1h')
        ctx={k:v.loc[:h.index[-1]] for k,v in leaders.items()}
        for mode,idx in [('all_prefix',None),('sampled_prefix',t.index[-1:])]:
            raw=sf.feature_frame(t,tf,context=ctx,sample_index=idx)
            actual=raw.iloc[-1].astype(float)
            for c in actual.index:
                if '__CVD__' in c and 'segment_base' in c:
                    delta=2*t.taker_buy_volume-t.volume
                    actual[c]=delta.groupby(t.index.to_series().diff().ne(pd.Timedelta(tf)).cumsum()).transform(lambda v:v.rolling(14).sum()).iloc[-1]
                if 'SWING_LOW_LINE' in c:actual[c]=np.nan
            for c in actual.index:
                x=full[tf].loc[cut,c];y=actual[c]
                evidence.append((sym,tf,cut,mode,c,x,y,bool((pd.isna(x) and pd.isna(y)) or x==y)))
        m=pd.concat(minute[tf]);m.index=pd.to_datetime(m.close_time,unit='ms',utc=True)
        rs=settlements[settlements.ts<=cut].rate
        a=shared_factors(m,settlements=rs).iloc[-1]
        for c in a.index:
            x=refminute.loc[cut,c];y=a[c]
            evidence.append((sym,tf,cut,'canonical_3d_prefix',c,x,y,bool((pd.isna(x) and pd.isna(y)) or x==y)))
    table=pd.DataFrame(evidence,columns='coin tf close_time mode feature expected actual exact'.split())
    table.to_parquet('audit/'+sym+'.parquet',index=False)
    bad=table.loc[~table.exact]
    bad.to_csv('audit/'+sym+'_mismatch.csv',index=False)
    print(sym,table.groupby('mode').exact.agg(['count','sum']).to_dict(),list(bad.feature.unique()),flush=True)
if __name__=='__main__':
    root=Path('inputs');Path('audit').mkdir(exist_ok=True)
    symbols=sorted(p.stem[len('HOUR_FULL_'):] for p in root.rglob('HOUR_FULL_*.parquet'))
    leaders={}
    for s in ['BTC','ETH']:
        b=frame(s+'USDT',root);b.index=pd.to_datetime(b.index+1,unit='ms',utc=True);leaders[s.lower()]=b.close
    for s in symbols[int(sys.argv[1])::2]:probe(s,leaders)

