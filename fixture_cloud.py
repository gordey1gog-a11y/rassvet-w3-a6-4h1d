from pathlib import Path
import pandas as pd,numpy as np,json
HOME=Path.cwd()

from fixture_kernel_cloud import execute
import numpy as np
def check():
    step=14400000;origin=1609459200000
    n=8;ts=origin+np.arange(1,n+1)*step-1
    t=pd.DataFrame({'open':100.,'high':100.5,'low':99.5,'close':100.,'volume':10.,'taker_buy_volume':6.},index=ts)
    sig=np.array([1,0,0,0,0,0,0,0],dtype=np.int8)
    f=pd.DataFrame({'ts':origin+np.arange(0,40,dtype='int64')*3600000,'rate':.001,'hours':1,'mark':100.})
    obs=execute(t,sig,sig,np.full(n,99.),'E4_1','4h',f)
    assert len(obs)==1
    r=obs.iloc[0];assert r.entry_ts==ts[0]+1 and r.exit_ts==ts[1]+1 and r.gross_bp==0 and abs(r.funding_bp+40)<1e-10 and abs(r.net_bp+56)<1e-10
    # Long pays positive funding, short receives it on the identical path.
    s=execute(t,-sig,-sig,np.full(n,101.),'E4_1','4h',f)
    assert len(s)==1 and abs(s.iloc[0].net_bp-24)<1e-10
    # Missing an expected settlement must make that exposure unscorable.
    hole=f[f.ts!=origin+6*3600000]
    assert execute(t,sig,sig,np.full(n,99.),'E4_1','4h',hole).empty
    # A same-bar high can only move the stop on the following bar.
    b=t.copy()
    b.loc[ts[1],['high','low']]=[103,95]
    b.loc[ts[2],['open','high','low']]=[102.5,102.8,100.3]
    o=execute(b,sig,sig,np.full(n,90.),'E1_25','4h',f)
    assert len(o)==1 and o.iloc[0].exit_reason=='stop' and abs(o.iloc[0].exit_px-102.25)<1e-10
    assert o.iloc[0].exit_earliest_ts==ts[1]+1 and o.iloc[0].exit_ts==ts[2]
    assert o.iloc[0].funding_bp<=o.iloc[0].best_case_funding_bp
    # Entry after a hole is forbidden. When the signal crosses the UTC quarter
    # boundary the fold is the quarter of observation.
    b=t.drop(ts[1]);assert execute(b,sig[:-1],sig[:-1],np.ones(n-1),'E4_1','4h',f).empty
    (HOME/'EXECUTION_FIXTURES.json').write_text(json.dumps({'next_open':True,'fee_bp':16,'long_funding_bp':r.funding_bp,'short_net_bp':s.iloc[0].net_bp,'missing_hourly_settlement_excluded':True,'stop_next_bar_px':o.iloc[0].exit_px,'ambiguous_stop_retained':True,'entry_gap_excluded':True}))
if __name__=='__main__':check()

