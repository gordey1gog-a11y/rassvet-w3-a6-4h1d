from pathlib import Path
import numpy as np,pandas as pd,json
from fingerprint_report_cloud import summarize
root=Path('fingerprints')
summarize()
parts=[];turns=[]
for p in root.glob('freq_*.parquet'):
    d=pd.read_parquet(p)
    d=d[(d.anchor=='pivot')&(d.scale=='bp')&(d.threshold==400)]
    part=d.groupby(['coin','tf','feature'])[['turn_abnormal','turn_observed','control_abnormal','control_observed']].sum().reset_index()
    parts.append(part)
for p in root.glob('TURN_*.parquet'):
    d=pd.read_parquet(p);d['year']=pd.to_datetime(d.pivot_ts,unit='ms',utc=True).dt.year
    turns.append(d)
turns=pd.concat(turns,ignore_index=True);turns.to_parquet('TURNS_A6_4H1D.parquet',index=False)
cols=['coin','tf','year','scale','threshold']
turns.groupby(cols+['hour_utc']).size().rename('n').reset_index().to_csv('TURN_HOURS.csv',index=False)
rows=[]
for k,d in turns.groupby(cols):
    tf=k[1]
    bp=next(Path('catalogue').rglob(f'BARS_{k[0]}_{tf}.parquet'))
    if (k[0],tf) not in globals().setdefault('bar_cache',{}):
        t=pd.read_parquet(bp,columns=[])
        bar_cache[k[0],tf]=pd.Series(pd.to_datetime(t.index,unit='ms',utc=True).year).value_counts()
    days=bar_cache[k[0],tf][k[2]]*(4 if tf=='4h' else 24)/24
    row=dict(zip(cols,k))
    row.update(completed_legs=len(d),observed_days=days,legs_per_observed_day=len(d)/days,leg_bp_p10=d.leg_bp.quantile(.1),leg_bp_median=d.leg_bp.median(),leg_bp_p90=d.leg_bp.quantile(.9),duration_bars_p10=d.duration_bars.quantile(.1),duration_bars_median=d.duration_bars.median(),duration_bars_p90=d.duration_bars.quantile(.9),pullback_bp_median=d.max_pullback_bp.median(),median_confirmation_delay_hours=((d.confirmation_ts-d.pivot_ts)/3600000).median())
    rows.append(row)
pd.DataFrame(rows).to_csv('TURN_STATISTICS.csv',index=False)
market=[]
for tf,g in turns[(turns.scale=='bp')&(turns.threshold==400)].groupby('tf'):
    market.append(dict(tf=tf,n=len(g),p10_bp=g.leg_bp.quantile(.1),median_bp=g.leg_bp.median(),p90_bp=g.leg_bp.quantile(.9),median_bars=g.duration_bars.median(),median_pullback_bp=g.max_pullback_bp.median()))
pd.DataFrame(market).to_csv('MARKET_SUMMARY.csv',index=False)
d=pd.concat(parts,ignore_index=True)
d['denominated']=(d.turn_observed>0)&(d.control_observed>0)
d['coin_advantage']=(d.turn_abnormal/d.turn_observed)>(d.control_abnormal/d.control_observed)
keys=['tf','feature']
z=d.groupby(keys)[['turn_abnormal','turn_observed','control_abnormal','control_observed']].sum()
z['covered_coins']=d.groupby(keys).denominated.sum()
z['higher_frequency_coins']=(d.coin_advantage&d.denominated).groupby([d.tf,d.feature]).sum()
z['turn_rate']=z.turn_abnormal/z.turn_observed
z['control_rate']=z.control_abnormal/z.control_observed
z['difference_pp']=100*(z.turn_rate-z.control_rate)
z.reset_index().to_csv('POOLED_PRETURN_FREQUENCY.csv',index=False)
print('Rows',len(turns),'compared features',len(z),flush=True)
