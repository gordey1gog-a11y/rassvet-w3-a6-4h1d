from pathlib import Path
import numpy as np,pandas as pd,sys
from v2minute_exact import compute
from market import manifest,read_archive,SEAL
OUT=Path('comparison')
FAMILIES=['AMIHUD','STRUCT_ROUND','STRUCT_SESSION','TIME_MACRO_WINDOW','TIME_SESSION','TIME_TO_FUNDING','VOLUME_PROFILE','VWAP_BANDS']
def compare(sym):
    canonical=pd.read_parquet(next(Path('inputs').rglob(f'MINUTE_CONTEXT_{sym}.parquet')))
    tails=pd.DataFrame();slices=[]
    for _,key in manifest(sym,'klines').items():
        a,_=read_archive(key,'klines')
        assert a.open_time.is_unique and a.open_time.is_monotonic_increasing and a.close_time.max()<=SEAL
        end=a.close_time.mod(14400000)==14399999
        select=a.loc[end,'close_time'].to_numpy()
        if len(tails):a=pd.concat([tails,a],ignore_index=True)
        a=a.reset_index(drop=True)
        if len(select):
            known=a.close_time.isin(select)
            f=pd.DataFrame({name:compute(name,a).loc[known].to_numpy() for name in FAMILIES},index=a.loc[known,'close_time'].to_numpy())
            slices.append(f)
        tails=a.iloc[-2880:].copy()
    f=pd.concat(slices).sort_index();f.columns=['V2CHECK__'+c for c in f];f.index.name='close_time'
    assert f.index.is_unique and f.index.max()<=SEAL
    for tf,step in [('4h',14400000),('1d',86400000)]:
        k=f[f.index%step==step-1].copy()
        real=canonical.loc[canonical.index.isin(k.index)].copy()
        k=k.reindex(real.index)
        k.to_parquet(OUT/f'V2_MINUTE_{sym}_{tf}.parquet')
        rows=[]
        for year,g in k.groupby(pd.to_datetime(k.index,unit='ms',utc=True).year):
            for name,col in [('TIME_SESSION','TIME_SESSION__utc_8h_segment'),('TIME_TO_FUNDING','TIME_TO_FUNDING__nominal_8h_clock_min')]:
                x=real.loc[g.index,col];y=g['V2CHECK__'+name];ok=x.notna()&y.notna()
                rows.append((sym,tf,year,name,int(ok.sum()),int((x[ok].astype('float32')==y[ok].astype('float32')).sum())))
        pd.DataFrame(rows,columns='coin tf year family paired exact32'.split()).to_csv(OUT/f'V2_CLOCK_{sym}_{tf}.csv',index=False)
    print(sym,len(f),flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    symbols=sorted(p.stem.removeprefix('HOUR_FULL_') for p in Path('inputs').rglob('HOUR_FULL_*.parquet'))
    assert len(symbols)==25
    for sym in symbols[int(sys.argv[1])::2]:compare(sym)
