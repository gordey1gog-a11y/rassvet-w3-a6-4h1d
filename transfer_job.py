from pathlib import Path
import sys,os
from context_full import build as context
from catalog_job import build as catalogue,bars
if __name__=='__main__':
    leaders={s.lower():bars(next(Path('hours').rglob(f'HOUR_{s}USDT.parquet'))).close for s in ['BTC','ETH']}
    names='HYPE PUMP SPX EIGEN BIO AGT MYX H DOOD JELLYJELLY BLESS COAI UAI JCT'.split()
    Path('young_hours').mkdir(exist_ok=True)
    for name in names[int(sys.argv[1])::2]:
        sym=name+'USDT'
        context(sym)
        src=Path('context')/f'HOUR_FULL_{sym}.parquet'
        if src.exists():
            dst=Path('young_hours')/f'HOUR_{sym}.parquet'
            os.link(src,dst)
            catalogue(dst,leaders)

