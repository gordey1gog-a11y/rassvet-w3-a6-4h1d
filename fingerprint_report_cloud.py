from pathlib import Path
import pandas as pd,json
HOME=Path.cwd()
def roster():return sorted(p.name.removeprefix("columns_").removesuffix("_4h.json") for p in (HOME/"fingerprints").glob("columns_*_4h.json"))
import numpy as np,pyarrow as pa,pyarrow.parquet as pq,os
def summarize():
    folder=HOME/'fingerprints'
    output=HOME/'REVERSAL_EXPLAINER_A6_4H1D.parquet';temp=output.with_suffix('.tmp')
    writer=None;totals=[];counts=[]
    try:
        for s in roster():
            for tf in ['4h','1d']:
                if not (folder/f'RECEIPT_{s}_{tf}.json').exists():continue
                names=json.loads((folder/f'columns_{s}_{tf}.json').read_text())
                ev=pd.read_parquet(folder/f'events_{s}_{tf}.parquet')
                mask=pd.read_parquet(folder/f'mask_{s}_{tf}_30.parquet')
                for which,ip in [('pivot','pivot_row'),('confirmation','confirmation_row')]:
                    for col in ['high','low','observed']:
                        ev[f'{which}_previous_30_{col}_bits']=mask[col].to_numpy()[ev[ip]]
                pivot=(np.frombuffer(b''.join(mask.high.tolist()),dtype='uint8')|np.frombuffer(b''.join(mask.low.tolist()),dtype='uint8')).reshape(len(mask),-1)
                flags=np.unpackbits(pivot,axis=1,bitorder='little')[:,:len(names)]
                ranks=pd.read_parquet(folder/f'freq_{s}_{tf}.parquet')
                ranks=ranks[(ranks.anchor=='pivot')&(ranks.scale=='bp')&(ranks.threshold==400)].copy()
                ranks['turn_frequency']=ranks.turn_abnormal/ranks.turn_observed.replace(0,np.nan)
                ranks['control_frequency']=ranks.control_abnormal/ranks.control_observed.replace(0,np.nan)
                ranks['difference_pp']=100*(ranks.turn_frequency-ranks.control_frequency)
                totals.append(ranks)
                summary=ranks.groupby('feature')[['turn_abnormal','turn_observed','control_abnormal','control_observed']].sum()
                diff=summary.turn_abnormal/summary.turn_observed-summary.control_abnormal/summary.control_observed
                ordered=[names.index(f) for f in diff.dropna().sort_values(ascending=False).index]
                small=np.array(ordered[:25],dtype=int)
                visible=flags[ev.pivot_row.to_numpy()[:,None],small[None,:]] if len(small) else np.empty((len(ev),0))
                ev['frequent_pre_pivot_abnormalities']=[' | '.join(names[small[i]] for i in np.flatnonzero(row)[:5]) for row in visible]
                ev['feature_dictionary']=f'fingerprints/columns_{s}_{tf}.json'
                ev['leg_size_class']=ev.leg_size_class.astype(str)
                table=pa.Table.from_pandas(ev,preserve_index=False)
                if writer is None:writer=pq.ParquetWriter(temp,table.schema)
                writer.write_table(table)
                counts.append((s,tf,len(ev)))
    finally:
        if writer:writer.close()
    if not counts:return
    os.replace(temp,output)
    freq=pd.concat(totals,ignore_index=True)
    freq.to_parquet(HOME/'REVERSAL_FREQUENCIES.parquet',index=False)
    lines=['# What preceded the turns','',f'Coverage: {len(counts)} coin/timeframe panels and {sum(n for _,_,n in counts):,} completed hindsight legs across nine thresholds. Observations across thresholds may describe the same price move. Every event has an actual-pivot and a tradable-confirmation timestamp. The abnormality window ends one bar before its anchor. Controls are ordinary bars from the same coin and month, sampled with replacement; an unavailable control has row index -1.','', 'The following rates use the fixed 400 bp threshold and available feature values. They are descriptive comparisons.']
    for tf in ('4h','1d'):
        f=freq[freq.tf==tf].groupby('feature')[['turn_abnormal','turn_observed','control_abnormal','control_observed']].sum()
        if f.empty:continue
        f=f[(f.turn_observed>=np.sqrt(f.turn_observed.max()))&(f.control_observed>0)].copy()
        f['a']=f.turn_abnormal/f.turn_observed;f['b']=f.control_abnormal/f.control_observed
        f['diff']=f.a-f.b
        for feat,row in f.nlargest(3,'diff').iterrows():
            lines.append(f'- {tf}: {feat} crossed |z| ≥ 2 during the previous 30 bars in {int(row.turn_abnormal):,}/{int(row.turn_observed):,} turns ({row.a:.1%}) and {int(row.control_abnormal):,}/{int(row.control_observed):,} matched control observations ({row.b:.1%}).')
    lines+=['','The bitmaps enumerate every measured abnormality using little-endian bit order and the named feature dictionary. Sparse data preserve a separate observation bitmap. The pooled 400 bp table is in REVERSAL_FREQUENCIES.parquet. Other thresholds and both anchors are retained in each per-coin freq file. The top five strings per row are drawn from the 25 most frequent excesses in that coin/timeframe. The bitmaps are authoritative.']
    (HOME/'REVERSAL_EXPLAINER_A6_4H1D.md').write_text('\n'.join(lines),encoding='utf-8')
if __name__=='__main__':summarize()

