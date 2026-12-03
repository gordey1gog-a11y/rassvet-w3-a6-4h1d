import numpy as np
from numba import njit
@njit(cache=True)
def swings(close,volume,times,cut):
    size=len(close)
    # At most one confirmation and one pullback observation per bar.
    starts=np.empty(2*size,np.int64); ends=np.full(2*size,-1,np.int64)
    dirs=np.empty(2*size,np.int8); outcomes=np.zeros(2*size,np.int8)
    kind=np.empty(2*size,np.int8); speed=np.full(2*size,np.nan); intensity=speed.copy()
    if size==0: return starts[:0],ends[:0],dirs[:0],outcomes[:0],kind[:0],speed[:0],intensity[:0]
    vol=np.empty(size+1); vol[0]=0
    for i in range(size): vol[i+1]=vol[i]+volume[i]
    n=0; pending=0; direction=0; lo=0; hi=0; extreme=0; origin=0; adverse=-1; bounced=False
    for i in range(1,size):
        c=close[i]
        if direction==0:
            if c>=close[lo]*(1+cut): direction=1; origin=lo
            elif c<=close[hi]*(1-cut): direction=-1; origin=hi
            else:
                if c<close[lo]: lo=i
                if c>close[hi]: hi=i
                continue
            extreme=i; starts[n]=i; dirs[n]=direction; kind[n]=0; n+=1
            continue
        extend=direction*(c-close[extreme])>0
        reverse=direction*(c/close[extreme]-1)<=-cut
        if extend or reverse:
            for j in range(pending,n):
                ends[j]=i; outcomes[j]=1 if reverse else 0
            pending=n
            if reverse:
                direction=-direction; origin=extreme
                starts[n]=i; dirs[n]=direction; kind[n]=0; n+=1
            extreme=i; adverse=-1; bounced=False
            continue
        if direction*(c-close[extreme])>=0: continue
        event_kind=-1
        if adverse<0:
            adverse=i; event_kind=1
        elif direction*(c-close[adverse])<0:
            adverse=i
        elif not bounced and direction*(c-close[adverse])>0:
            bounced=True; event_kind=2
        if event_kind<0: continue
        starts[n]=i; dirs[n]=direction; kind[n]=event_kind
        imp_duration=times[extreme]-times[origin]; pull_duration=times[adverse]-times[extreme]
        imp=abs(close[extreme]/close[origin]-1); pull=abs(close[adverse]/close[extreme]-1)
        if imp>0 and imp_duration>0 and pull_duration>0:
            speed[n]=(pull/pull_duration)/(imp/imp_duration)
            vi=(vol[extreme+1]-vol[origin+1])/(extreme-origin)
            vp=(vol[adverse+1]-vol[extreme+1])/(adverse-extreme)
            if vi>0: intensity[n]=vp/vi
        n+=1
    return starts[:n],ends[:n],dirs[:n],outcomes[:n],kind[:n],speed[:n],intensity[:n]


