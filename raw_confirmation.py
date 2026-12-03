from pathlib import Path
import numpy as np,pandas as pd,sys,zlib,json
import study_features as sf
from confirmed_line import repair
from market import manifest,read_archive,SEAL
from h2_events import swings
OUT=Path('enhanced')
def work(sym):
    core={}
    cuts={}
    for tf in ['4h','1d']:
        repairfile=next(Path('fingerprints').rglob(f'SWING_REPAIR_{sym}_{tf}.parquet'))
        r=pd.read_parquet(repairfile);core[tf]=r
        cuts[tf]=int(r.index[np.random.default_rng(zlib.crc32((sym+tf).encode())+20261203).integers(len(r))])
    hours=[];five=[];minutes={tf:[] for tf in cuts}
    for _,key in manifest(sym,'klines').items():
        a,_=read_archive(key,'klines')
        assert len(a) and a.close_time.max()<=SEAL and a.open_time.is_unique and a.open_time.is_monotonic_increasing
        g=a.groupby((a.close_time//300000+1)*300000)
        d=g.agg(close=('close','last'),volume=('volume','sum'),taker_buy_volume=('taker_buy_volume','sum'))
        five.append(d.loc[(g.size()==5)&(d.index<=SEAL)])
        u=a.groupby(a.open_time//3600000*3600000+3599999)
        h=u.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','quote_volume':'sum','trades':'sum','taker_buy_volume':'sum','taker_buy_quote':'sum'})
        hours.append(h.loc[u.size()==60])
        for tf,t in cuts.items():
            m=a.loc[a.close_time.between(t-3*86400000,t)]
            if len(m):minutes[tf].append(m)
    table=pd.concat(five).sort_index();table.index.name='close_time'
    assert table.index.is_unique and table.index.max()<=SEAL
    table.to_parquet(OUT/f'OI_5M_BASE_{sym}.parquet',compression='zstd')
    h=pd.concat(hours).sort_index();assert h.index.is_unique and h.index.max()<=SEAL
    refminute=pd.read_parquet(next(Path('inputs').rglob(f'MINUTE_CONTEXT_{sym}.parquet')))
    evidence=[]
    for tf,cut in cuts.items():
        pref=h.loc[:cut].copy();pref.index=pd.to_datetime(pref.index+1,unit='ms',utc=True)
        b=sf.closed_bars(pref,tf,'1h')
        # The ATR input is recomputed from truncated raw candles, with native gap resets.
        frames=[]
        for _,g in b.groupby(b.index.to_series().diff().ne(pd.Timedelta(tf)).cumsum()):
            prev=g.close.shift()
            tr=pd.concat([g.high-g.low,(g.high-prev).abs(),(g.low-prev).abs()],axis=1).max(axis=1)
            atr=sf._smooth(tr,14,wilder=True)
            frames.append(atr)
        atr=pd.concat(frames)
        b.index=b.index.as_unit('ms').asi8-1
        restored=core[tf]
        fmt=pd.DataFrame(index=b.index,columns=restored.columns)
        fmt[f'F_{tf}__ATR__n14']=atr.to_numpy()
        out,_=repair(b,fmt,tf)
        for col in restored.columns:
            x=restored.loc[cut,col];y=out.iloc[-1][col]
            evidence.append((sym,tf,cut,col,x,y))
        m=pd.concat(minutes[tf]).set_index('close_time')
        for field,v in [('turnover',m.quote_volume),('taker',2*m.taker_buy_quote-m.quote_volume)]:
            hist=v.rolling(1440,min_periods=1440);z=(v-hist.mean().shift(1))/hist.std().shift(1).replace(0,np.nan)
            for tag,s in [('last_minute',z),('hour_peak',z.rolling(60,min_periods=60).max()),('hour_min',z.rolling(60,min_periods=60).min())]:
                col=f'H6__{tag}_{field}_z'
                evidence.append((sym,tf,cut,col,refminute.loc[cut,col],s.iloc[-1]))
        allh=h.copy();allh.index=pd.to_datetime(allh.index+1,unit='ms',utc=True)
        t=sf.closed_bars(allh,tf,'1h');t.index=t.index.as_unit('ms').asi8-1
        obs=[];resolution=[]
        for _,g in t.groupby(t.index.to_series().diff().ne(pd.Timedelta(tf).value//1000000).cumsum()):
            times=g.index.to_numpy(dtype='int64')
            for th in [.003,.006,.01,.02,.04,.08]:
                a,e,d,y,k,speed,vol=swings(g.close.to_numpy(float),g.volume.to_numpy(float),times,th)
                keep=k>0
                for loc,end,side,rev,kind,rate,flow in zip(a[keep],e[keep],d[keep],y[keep],k[keep],speed[keep],vol[keep]):
                    typ='onset' if kind==1 else 'bounce'
                    obs.append((sym,tf,times[loc],int(round(th*10000)),typ,side,rate,flow))
                    resolution.append((sym,tf,times[loc],int(round(th*10000)),typ,times[end] if end>=0 else None,(1-int(rev)) if end>=0 else None))
        pd.DataFrame(obs,columns='coin tf signal_ts threshold_bp event_type side speed_ratio volume_ratio'.split()).to_parquet(OUT/f'H2_INPUT_{sym}_{tf}.parquet',index=False)
        pd.DataFrame(resolution,columns='coin tf signal_ts threshold_bp event_type resolution_ts continuation'.split()).to_parquet(OUT/f'H2_TARGET_{sym}_{tf}.parquet',index=False)
    d=pd.DataFrame(evidence,columns='coin tf ts feature expected actual'.split())
    na=d.expected.isna()&d.actual.isna()
    d['exact64']=na|(d.expected==d.actual);d['exact32']=na|(d.expected.astype('float32')==d.actual.astype('float32'))
    d.to_csv(OUT/f'RAW_STRUCTURAL_QA_{sym}.csv',index=False)
    print(sym,len(d),int(d.exact32.sum()),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    symbols=sorted(p.stem.removeprefix('HOUR_FULL_') for p in Path('inputs').rglob('HOUR_FULL_*.parquet'))
    assert len(symbols)==25
    for s in symbols[int(sys.argv[1])::2]:work(s)
