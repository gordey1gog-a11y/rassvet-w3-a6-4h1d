"""Build hourly research bars from checksum-verified Binance public archives."""
import os,sys,zipfile,hashlib,time,tempfile,requests,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,pandas as pd
ORIGIN='https://data.binance.vision/'
BUCKET='https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
SEAL=1763164799999
def keys(prefix):
    marker=''
    while True:
        params={'prefix':prefix}
        if marker:params['marker']=marker
        r=requests.get(BUCKET,params=params,timeout=60)
        r.raise_for_status()
        root=ET.fromstring(r.content)
        names=[e.text for e in root.findall('.//{*}Key')]
        yield from [x for x in names if x.endswith('.zip')]
        if root.findtext('{*}IsTruncated')!='true':break
        marker=names[-1]
def periods(symbol):
    prefix='data/futures/um/'
    monthly=keys(f'{prefix}monthly/klines/{symbol}/1m/')
    yield from sorted(x for x in monthly if x[-11:-4]<='2025-10')
    daily=keys(f'{prefix}daily/klines/{symbol}/1m/{symbol}-1m-2025-11-')
    yield from sorted(x for x in daily if '2025-11-01'<=x[-14:-4]<='2025-11-14')
def reduce_zip(key):
    url=ORIGIN+key
    receipt=requests.get(url+'.CHECKSUM',timeout=40)
    receipt.raise_for_status()
    expected=receipt.text.split()[0].lower()
    with tempfile.TemporaryFile() as f,requests.get(url,stream=True,timeout=90) as r:
        r.raise_for_status()
        h=hashlib.sha256()
        for block in r.iter_content(2**20):f.write(block);h.update(block)
        assert h.hexdigest()==expected
        f.seek(0)
        out=[]
        with zipfile.ZipFile(f) as z,z.open(z.namelist()[0]) as member:
            names='open_time open high low close volume close_time quote_volume trades taker_buy_volume taker_buy_quote ignore'.split()
            for a in pd.read_csv(member,names=names,chunksize=60000):
                a=a[a.open_time.astype(str).str.isnumeric()].apply(pd.to_numeric)
                assert a.close_time.max()<=SEAL and (a.close_time==a.open_time+59999).all()
                assert a.open_time.is_unique and a.open_time.is_monotonic_increasing and a.open_time.mod(60000).eq(0).all()
                g=a.groupby(a.open_time//3600000*3600000+3599999)
                b=g.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','quote_volume':'sum','trades':'sum','taker_buy_volume':'sum','taker_buy_quote':'sum'})
                b['minute_quote']=g.quote_volume.last()
                b['minute_flow']=2*g.taker_buy_quote.last()-b.minute_quote
                out.append(b[g.size()==60])
        return pd.concat(out)
def build(sym):
    series=[]
    for key in periods(sym):
        for attempt in range(5):
            try:series.append(reduce_zip(key));break
            except requests.RequestException:
                if attempt==4:raise
                time.sleep(2**attempt)
    if not series:raise ValueError(sym+' empty')
    b=pd.concat(series).sort_index()
    assert b.index.is_unique and b.index.max()<=SEAL
    b.index.name='close_time'
    b.to_parquet('out/HOUR_'+sym+'.parquet')
    print(sym,len(b),flush=True)
if __name__=='__main__':
    Path('out').mkdir(exist_ok=True)
    for symbol in sys.argv[2].split(',')[int(sys.argv[1])::2]:build(symbol)

