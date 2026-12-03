"""Compute minute-derived context in date-ordered bounded archive batches."""
from pathlib import Path
import numpy as np,pandas as pd,sys
from market import manifest,read_archive,SEAL
from factors import shared_factors
OUT=Path('context')
def build(sym):
    OUT.mkdir(exist_ok=True)
    records=[];rates=[];hours=[];full=[];tails=pd.DataFrame()
    for period,key in manifest(sym,'fundingRate').items():
        df,sha=read_archive(key,'fundingRate')
        rates.append(df)
        records.append((sym,'fundingRate',period,key,sha,len(df),df.ts.min(),df.ts.max()))
    d=pd.concat([pd.read_csv(x) for x in ['november.csv','november_added.csv']],ignore_index=True)
    d=d[(d.symbol==sym)&(d.status=='OK')].rename(columns={'fundingTime':'ts','fundingRate':'rate'})
    rates.append(d[['ts','rate']])
    rates=pd.concat(rates).sort_values('ts')
    assert rates.empty or (rates.ts.is_unique and rates.ts.max()<=SEAL)
    rates.index=pd.to_datetime(rates.ts,unit='ms',utc=True)
    rates.to_parquet(OUT/f'SETTLEMENT_{sym}.parquet')
    for period,key in manifest(sym,'klines').items():
        a,sha=read_archive(key,'klines')
        assert a.open_time.is_unique and a.open_time.is_monotonic_increasing and a.open_time.mod(60000).eq(0).all()
        records.append((sym,'klines',period,key,sha,len(a),a.close_time.min(),a.close_time.max()))
        g=a.groupby(a.open_time//3600000*3600000+3599999)
        b=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','quote_volume':'sum','trades':'sum','taker_buy_volume':'sum','taker_buy_quote':'sum'})
        b['minute_quote']=g.quote_volume.last()
        b['minute_flow']=2*g.taker_buy_quote.last()-b.minute_quote
        full.append(b[g.size()==60])
        a.index=pd.to_datetime(a.close_time,unit='ms',utc=True)
        a=pd.concat([tails,a]) if len(tails) else a
        f=shared_factors(a,settlements=rates.rate)
        prices=a.close
        quote=a.quote_volume
        flow=2*a.taker_buy_quote-quote
        for key_name,v in [('turnover',quote),('taker',flow)]:
            hist=v.rolling(1440,min_periods=1440)
            z=(v-hist.mean().shift(1))/hist.std().shift(1).replace(0,np.nan)
            f['H6__last_minute_'+key_name+'_z']=z
            f['H6__hour_peak_'+key_name+'_z']=z.rolling(60,min_periods=60).max()
            f['H6__hour_min_'+key_name+'_z']=z.rolling(60,min_periods=60).min()
        end=(a.close_time%3600000==3599999)
        if len(tails):end&=a.close_time>tails.close_time.max()
        f=f.loc[end].copy()
        f.index=a.loc[end,'close_time'].to_numpy()
        hours.append(f)
        tails=a.iloc[-2880:].copy()
    if full:
        b=pd.concat(full).sort_index()
        assert b.index.is_unique and b.index.max()<=SEAL
        b.index.name='close_time'
        b.to_parquet(OUT/f'HOUR_FULL_{sym}.parquet')
    if hours:
        h=pd.concat(hours)
        assert h.index.is_unique and h.index.max()<=SEAL
        h.index.name='close_time'
        h.to_parquet(OUT/f'MINUTE_CONTEXT_{sym}.parquet')
    # Preserve timestamp and digest provenance for all accepted archive bodies.
    for layer in ['markPriceKlines','indexPriceKlines']:
        summary=[];marks=[]
        for period,key in manifest(sym,layer).items():
            a,sha=read_archive(key,layer)
            records.append((sym,layer,period,key,sha,len(a),a.close_time.min(),a.close_time.max()))
            summary.append(a.loc[a.close_time.mod(3600000)==3599999,['close_time','close']])
            if layer=='markPriceKlines' and len(rates):
                stamp=rates.ts[(rates.ts>=a.open_time.min())&(rates.ts<=a.close_time.max())]
                px=a.set_index('open_time').open.reindex(stamp//60000*60000).to_numpy()
                marks.append(pd.DataFrame({'ts':stamp.to_numpy(),'mark_minute_open':px}))
        if summary:pd.concat(summary).to_parquet(OUT/f'{layer}_{sym}.parquet',index=False)
        if marks:pd.concat(marks).to_parquet(OUT/f'SETTLEMENT_MARK_{sym}.parquet',index=False)
    pd.DataFrame(records,columns='coin layer period key sha256 rows first_ts last_ts'.split()).to_csv(OUT/f'archive_{sym}.csv',index=False)
    print(sym,len(records),flush=True)
if __name__=='__main__':
    for s in sys.argv[2].split(',')[int(sys.argv[1])::2]:build(s)


