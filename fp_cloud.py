from pathlib import Path
import numpy as np
import pandas as pd
import json
import sys
import os
from fp_turns import turns
from fp_measure import describe

root=Path.cwd()
symbols=sorted(p.name.removeprefix('BARS_').removesuffix('_4h.parquet') for p in (root/'catalogue').rglob('BARS_*_4h.parquet'))
assert len(symbols)==25
for sym in symbols[int(sys.argv[1])::2]:
    for tf in ('4h','1d'):
        for prefix in ('BARS','FEATURES'):
            name=f'{prefix}_{sym}_{tf}.parquet'
            p=next((root/'catalogue').rglob(name))
            os.link(p,root/name)
        t=pd.read_parquet(root/f'BARS_{sym}_{tf}.parquet')
        assert t.index.is_unique and t.index.max()<=1763164799999
        ev=turns(sym,tf)
        ev.to_parquet(root/f'TURN_{sym}_{tf}.parquet',index=False)
        describe(sym,tf)
        (root/f'TURN_{sym}_{tf}.parquet').rename(root/'fingerprints'/f'TURN_{sym}_{tf}.parquet')

