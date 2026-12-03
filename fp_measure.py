from pathlib import Path
import numpy as np,pandas as pd,json
HOME=Path.cwd()
SEAL=1763164799999
import numpy as np, os,hashlib
from collections import defaultdict
WIN=(1,3,10,30)
def describe(sym,tf):
    target=HOME/'fingerprints'
    target.mkdir(exist_ok=True)
    p=target/f'RECEIPT_{sym}_{tf}.json'
    if p.exists():return
    f=pd.read_parquet(HOME/f'FEATURES_{sym}_{tf}.parquet')
    ext=HOME/f'AUX_{sym}_{tf}.parquet'
    if ext.exists():f=f.join(pd.read_parquet(ext),rsuffix='_aux')
    f=f.loc[:,f.notna().any()].replace([np.inf,-np.inf],np.nan)
    f=f.select_dtypes(include='number')
    t=pd.read_parquet(HOME/f'TURN_{sym}_{tf}.parquet')
    times=f.index.to_numpy()
    idx=pd.to_datetime(times,unit='ms',utc=True)
    assert times[-1]<=SEAL and f.index.is_unique
    tfms=(4 if tf=='4h' else 24)*3600000
    segment=np.cumsum(np.r_[True,np.diff(times)!=tfms])
    z=np.full(f.shape,np.nan,dtype=np.float32)
    for k in range(0,f.shape[1],64):
        block=f.iloc[:,k:k+64].astype('float64')
        block.index=idx
        for sg in np.unique(segment):
            pos=np.flatnonzero(segment==sg)
            a=block.iloc[pos]
            roll=a.rolling('30D',closed='left',min_periods=2)
            v=((a-roll.mean()) / roll.std().replace(0,np.nan)).replace([np.inf,-np.inf],np.nan)
            z[pos,k:k+v.shape[1]]=v.to_numpy(dtype=np.float32)
    # Store past flags by bar once. The event index addresses both pivots and confirmation bars.
    names=list(f.columns)
    (target/f'columns_{sym}_{tf}.json').write_text(json.dumps(names))
    anchor=t.copy()
    anchor['pivot_row']=np.searchsorted(times,t.pivot_ts)
    anchor['confirmation_row']=np.searchsorted(times,t.confirmation_ts)
    assert (times[anchor.pivot_row]==t.pivot_ts).all() and (times[anchor.confirmation_row]==t.confirmation_ts).all()
    rng=np.random.default_rng(20261203)
    months=idx.strftime('%Y-%m').to_numpy()
    anchor['leg_size_class']=pd.cut(t.leg_bp,[0,100,400,1000,3000,np.inf],labels=['0-100','100-400','400-1000','1000-3000','3000+'],include_lowest=True)
    for mode in ('pivot','confirmation'):
        loc=anchor[mode+'_row'].to_numpy()
        controls=np.full((len(t),5),-1,dtype='int32')
        for _,grp in anchor.groupby(['scale','threshold']):
            ids=grp.index.to_numpy()
            forbidden=loc[ids]
            for month in np.unique(months[forbidden]):
                which=ids[months[loc[ids]]==month]
                pool=np.setdiff1d(np.flatnonzero(months==month),forbidden)
                if len(pool):controls[which]=rng.choice(pool,size=(len(which),5),replace=True)
        for j in range(5):anchor[f'{mode}_control_{j+1}']=controls[:,j]
    anchor.to_parquet(target/f'events_{sym}_{tf}.parquet',index=False)
    summary=[]
    for n in WIN:
        above=np.zeros(f.shape,dtype=bool);below=np.zeros_like(above);observed=np.zeros_like(above)
        for lag in range(1,n+1):
            valid=(segment[lag:]==segment[:-lag])[:,None]
            old=z[:-lag]
            above[lag:]|=(old>=2)&valid
            below[lag:]|=(old<=-2)&valid
            observed[lag:]|=np.isfinite(old)&valid
        # Feature j is given by little-endian bit j in all masks. Missing values have a clear observed bit.
        enc={'decision_ts':times}
        for label,flags in [('high',above),('low',below),('observed',observed)]:
            packed=np.packbits(flags,axis=1,bitorder='little')
            enc[label]=[row.tobytes() for row in packed]
        pd.DataFrame(enc).to_parquet(target/f'mask_{sym}_{tf}_{n}.parquet',index=False)
        if n!=30:continue
        flags=above|below
        for mode in ['pivot','confirmation']:
            for (scale,thr,cls),grp in anchor.groupby(['scale','threshold','leg_size_class'],observed=True):
                pos=grp[mode+'_row'].to_numpy()
                ctl=grp[[f'{mode}_control_{j}' for j in range(1,6)]].to_numpy().ravel()
                ctl=ctl[ctl>=0]
                if not len(ctl):continue
                # Multiplicities preserve matched controls without expanding a large boolean tensor.
                def counts(ix):
                    rows,w=np.unique(ix,return_counts=True)
                    return np.einsum('i,ij->j',w,flags[rows],dtype='int64'),np.einsum('i,ij->j',w,observed[rows],dtype='int64')
                e,en=counts(pos);c,cn=counts(ctl)
                summary.append(pd.DataFrame(dict(coin=sym,tf=tf,anchor=mode,scale=scale,threshold=thr,leg_class=str(cls),feature=names,turn_abnormal=e.astype(int),turn_observed=en.astype(int),control_abnormal=c.astype(int),control_observed=cn.astype(int))))
    if summary:pd.concat(summary).to_parquet(target/f'freq_{sym}_{tf}.parquet',index=False)
    p.write_text(json.dumps(dict(coin=sym,tf=tf,turns=len(t),columns=len(names),seed=20261203)))
    print('fingerprints',sym,tf,len(t),len(names),flush=True)

