import pandas as pd
import numpy as np
from numba import njit
TFS={'4h':14400000,'1d':86400000}
@njit(cache=True)
def kernel(op,hi,lo,cl,flow,times,entries,opposite,thesis,stamp,rates,marks,coverage,step,mode,parameter,trigger):
    n=len(op)
    out=np.full((n,12),np.nan)
    weighted=rates*marks
    cash=np.zeros(len(stamp)+1)
    unknown=np.zeros(len(stamp)+1,dtype=np.int64)
    gaps=np.zeros(len(stamp)+1,dtype=np.int64)
    for h in range(len(stamp)):
        cash[h+1]=cash[h]+(weighted[h] if np.isfinite(weighted[h]) else 0.)
        unknown[h+1]=unknown[h]+int(not np.isfinite(weighted[h]))
        gaps[h+1]=gaps[h]+int(h>0 and stamp[h]-stamp[h-1]>coverage[h]+60000)
    for i in range(n-1):
        d=entries[i];j=i+1
        if d==0 or times[j]-times[i]!=step:continue
        start=times[i]+1
        if len(stamp)==0 or start<stamp[0]-coverage[0]:continue
        left=np.searchsorted(stamp,start,'right')
        entry=op[j];peak=worst=0.;stop=np.nan
        for k in range(j,n):
            if k>j and times[k]-times[k-1]!=step:break
            opened=times[k]-step+1
            base=opened;end=times[k];price=np.nan;reason=0
            fav=(hi[k]/entry-1)*10000 if d==1 else (1-lo[k]/entry)*10000
            adv=(lo[k]/entry-1)*10000 if d==1 else (1-hi[k]/entry)*10000
            if np.isfinite(stop) and (lo[k]<=stop if d==1 else hi[k]>=stop):
                price=min(op[k],stop) if d==1 else max(op[k],stop)
                if d*(op[k]-stop)<=0:end=opened
                worst=min(worst,d*(price/entry-1)*10000);reason=1
            else:
                peak=max(peak,fav);worst=min(worst,adv)
                if times[k]==1763164799999:
                    price=cl[k];base=end;reason=2
                else:
                    cond=False
                    if mode==4:cond=k-j+1>=parameter
                    elif mode==2:cond=opposite[k]==-d
                    elif mode==3 or mode==5:
                        cond=flow[k]*d<0 and (k==0 or flow[k-1]*d>=0)
                        if mode==5 and peak>=trigger:stop=entry*(1+d*parameter/10000)
                    elif mode==1:
                        cond=np.isfinite(thesis[i]) and (cl[k]-thesis[i])*d<0
                        if peak>0:stop=entry*(1+d*peak*(1-parameter/100)/10000)
                    if cond:
                        if k+1>=n or times[k+1]-times[k]!=step:break
                        price=op[k+1];end=times[k]+1;base=end;reason=3
            if reason==0:continue
            if end>stamp[-1]+coverage[-1]:break
            # A missing settlement can affect any holding interval crossing the gap.
            right=np.searchsorted(stamp,end,'right')
            look=min(right+1,len(stamp))
            if look>left and gaps[look]>gaps[left]:
                invalid=False
                for m in range(left,look):
                    if m and stamp[m]-stamp[m-1]>coverage[m]+60000 and start<stamp[m] and end>stamp[m-1]:invalid=True
                if invalid:break
            if unknown[right]!=unknown[left]:break
            first=np.searchsorted(stamp,base,'right')
            funding=-d*(cash[first]-cash[left])*10000/entry
            best=funding
            # OHLC bounds stop timing. Retain the trade under worst feasible carry.
            for h in range(first+1,right+1):
                alt=-d*(cash[h]-cash[left])*10000/entry
                funding=min(funding,alt);best=max(best,alt)
            gross=d*(price/entry-1)*10000
            out[i]=np.array([end,price,gross,funding,gross-16+funding,peak,worst,reason,base,best,k,j],dtype=np.float64)
            break
    return out
def execute(t,arr,opp,thesis,ex,tf,carry):
    parts=ex.split('_')
    mode=5 if parts[0]=='BE' else int(parts[0][1:])
    param=int(parts[1]) if len(parts)>1 else 0
    trig=int(parts[2]) if len(parts)>2 else 0
    xs=[t[c].to_numpy(dtype=np.float64) for c in ['open','high','low','close']]
    ts=t.index.to_numpy(dtype=np.int64)
    f=kernel(*xs,(2*t.taker_buy_volume-t.volume).to_numpy(dtype='float64'),ts,arr,opp,thesis,carry.ts.to_numpy(dtype='int64'),carry.rate.to_numpy(dtype='float64'),carry.mark.to_numpy(dtype='float64'),carry.hours.ffill().fillna(8).to_numpy(dtype='float64')*3600000,TFS[tf],mode,param,trig)
    good=np.isfinite(f[:,0]);i=np.flatnonzero(good);v=f[good]
    return pd.DataFrame(dict(signal_ts=ts[i],entry_ts=ts[i]+1,exit_ts=v[:,0].astype('int64'),side=arr[i],entry_px=xs[0][i+1],exit_px=v[:,1],gross_bp=v[:,2],fees_bp=16.,funding_bp=v[:,3],net_bp=v[:,4],mfe_bp=v[:,5],mae_bp=v[:,6],exit_reason=np.array(['','stop','seal_clipped',ex])[v[:,7].astype(int)],exit_earliest_ts=v[:,8].astype('int64'),best_case_funding_bp=v[:,9],fold=pd.to_datetime(ts[i],unit='ms').to_period('Q').astype(str)))

