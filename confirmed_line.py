"""Support projected from the last two lows that had confirmed by the decision close."""
import numpy as np
import pandas as pd

def projected(cl,width,absolute):
    out=np.full(len(cl),np.nan)
    if not len(cl):return out
    direction=0
    hi=lo=ext=0
    last=previous=-1
    for i,px in enumerate(cl):
        if not np.isfinite(width[i]) or width[i]<=0:
            hi=lo=ext=i
            continue
        def dist(k):
            return width[k] if absolute else cl[k]*width[i]
        if direction==0:
            if px>cl[hi]:hi=i
            if px<cl[lo]:lo=i
            if px-cl[lo]>=dist(lo):
                last=lo
                direction=1
                ext=i
            elif cl[hi]-px>=dist(hi):
                direction=-1
                ext=i
        elif direction*(px-cl[ext])>0:
            ext=i
        elif direction*(cl[ext]-px)>=dist(ext):
            if direction<0:previous,last=last,ext
            ext=i
            direction=-direction
        if previous>=0 and last>previous:
            out[i]=cl[last]+(cl[last]-cl[previous])*(i-last)/(last-previous)
    return out

def repair(t,f,tf):
    cols=[c for c in f if '__SWING_LOW_LINE__' in c]
    atr=next(c for c in f if c.endswith('__ATR__n14'))
    step=14400000 if tf=='4h' else 86400000
    segments=t.index.to_series().diff().ne(step).cumsum()
    res=pd.DataFrame(index=t.index,columns=cols,dtype=float)
    tests=0
    for _,g in t.groupby(segments):
        cl=g.close.to_numpy()
        if not len(cl):continue
        for c in cols:
            tag=c.split('__')[-1]
            absolute=tag.startswith('atr')
            width=(f.loc[g.index,atr].to_numpy()*float(tag[3:]) if absolute else np.full(len(g),float(tag[3:])))
            values=projected(cl,width,absolute)
            res.loc[g.index,c]=values
            for pos in np.unique(np.linspace(0,len(g)-1,min(11,len(g))).astype(int)):
                v=projected(cl[:pos+1],width[:pos+1],absolute)[-1]
                assert (np.isnan(v) and np.isnan(values[pos])) or v==values[pos]
                tests+=1
    return res,tests

