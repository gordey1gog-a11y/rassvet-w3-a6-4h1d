from pathlib import Path
import numpy as np,pandas as pd,json
HOME=Path.cwd()
SEAL=1763164799999
def turns(sym,tf):
    t=pd.read_parquet(HOME/f'BARS_{sym}_{tf}.parquet')
    dt=(4 if tf=='4h' else 24)*3600000
    events=[]
    for _,g in t.groupby(t.index.to_series().diff().ne(dt).cumsum()):
        cl=g.close.to_numpy()
        if len(cl)<3:continue
        prev=g.close.shift()
        atr=pd.concat([g.high-g.low,(g.high-prev).abs(),(g.low-prev).abs()],axis=1).max(axis=1).rolling(14).mean().to_numpy()
        for name,value in [('bp',j) for j in (30,60,100,200,400)]+[('atr',j) for j in (1,2,3,5)]:
            # Close-path ZigZag avoids assuming which intrabar extreme occurred first.
            trend=0
            extreme=0
            lo=hi=0
            piv=[]
            for i,px in enumerate(cl):
                width=cl[extreme]*value/10000 if name=='bp' else atr[extreme]*value
                if trend==0:
                    if px<=cl[lo]:lo=i
                    if px>=cl[hi]:hi=i
                    wl=cl[lo]*value/10000 if name=='bp' else atr[lo]*value
                    wh=cl[hi]*value/10000 if name=='bp' else atr[hi]*value
                    if px-cl[lo]>=wl and px>cl[lo]:piv.append((lo,i,1));trend=1;extreme=i
                    elif cl[hi]-px>=wh and px<cl[hi]:piv.append((hi,i,-1));trend=-1;extreme=i
                    elif name=='atr' and i==13:lo=hi=i
                elif trend*(px-cl[extreme])>=0:extreme=i
                elif trend*(cl[extreme]-px)>=width:
                    trend=-trend
                    piv.append((extreme,i,trend))
                    extreme=i
            for (p,c,d),(e,_,_) in zip(piv,piv[1:]):
                path=cl[p:e+1]
                adverse=(1-path/np.maximum.accumulate(path)) if d==1 else path/np.minimum.accumulate(path)-1
                events.append((sym,tf,name,value,int(g.index[p]),int(g.index[c]),int(g.index[e]),d,10000*abs(path[-1]/path[0]-1),e-p,10000*max(adverse),pd.Timestamp(g.index[p],unit='ms',tz='UTC').hour))
    cols='coin tf scale threshold pivot_ts confirmation_ts next_pivot_ts direction leg_bp duration_bars max_pullback_bp hour_utc'.split()
    return pd.DataFrame(events,columns=cols)

