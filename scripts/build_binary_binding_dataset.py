"""Build version-1 binary binder/non-binder records from original source labels."""
import csv,gzip,hashlib,json
from collections import defaultdict,Counter
from pathlib import Path
R=Path(__file__).resolve().parent;D=R/'data';RAW=D/'raw_sources_v1';ARC=D/'processed_archive_v1'
OUT=D/'processed_archive_v1/binary_binding_v1';OUT.mkdir(parents=True,exist_ok=True)
AA=set('ACDEFGHIKLMNPQRSTVWY')
records={};conflicts=Counter();unmapped=Counter()
def put(source,target,split,h,l,label,raw_label,round_name=''):
 if h.startswith('EISEVQL'):h=h[3:]
 key=(source,round_name,h,l)
 if set(h+l)-AA:return
 row=dict(source=source,target=target,split=split,vh=h,vl=l,label=int(label),raw_label=raw_label,sort_round=round_name)
 if key in records and records[key]['label']!=int(label):
  conflicts[source]+=1;records[key]['label']=-1
 else:records[key]=row
# Chain templates recovered from source sequence records used in the previous preprocessing.
scaffold={}
# Reconstruct all 4D5 raw CDR combinations from a full paired 4D5 reference scaffold.
with open(ARC/'abbibench_4d5/4d5_her2_benchmarking_data_trimmed.csv') as f:
 benchmark=list(csv.DictReader(f))
base=benchmark[0]
base_h,base_l=base['heavy_chain_seq'],base['light_chain_seq']
if base_h.startswith('EISEVQL'):base_h=base_h[3:]
base_h=base_h[:base_h.index('WGQGTLVTVSS')+11];base_l=base_l[:base_l.index('FGQGTKVEIK')+10]
for r in benchmark:
 h,l=r['heavy_chain_seq'],r['light_chain_seq']
 if h.startswith('EISEVQL'):h=h[3:]
 h=h[:h.index('WGQGTLVTVSS')+11];l=l[:l.index('FGQGTKVEIK')+10]
 signature=h[98:107]+l[89:97]
 rebuilt_h=base_h[:98]+signature[:9]+base_h[107:]
 rebuilt_l=base_l[:89]+signature[9:]+base_l[97:]
 if (rebuilt_h,rebuilt_l)!=(h,l):raise ValueError('4D5 benchmark sequences do not share the expected CDR-only scaffold')
scaffold['4D5']=dict(reference=(base_h,base_l))
with open(ARC/'counterselection_v1/paired_labels.csv') as f:
 for r in csv.DictReader(f):
  h,l=r['vh'],r['vl']
  if 'minot_5A12' in r['source']:scaffold.setdefault('5A12',{})[h[51:60]+l[27:35]]=(h,l)
# Minot 4D5 filenames carry raw population and round labels. High and Low are binding classes.
for p in sorted((RAW/'minot2024_4d5/4d5').glob('*.csv')):
 name=p.stem;round_name='initial' if 'initial' in name else 'fourth';population='high' if '_high_' in name else 'low' if '_low_' in name else 'negative'
 with open(p) as f:
  for r in csv.DictReader(f):
   sig=r['AASeq'];h0,l0=scaffold['4D5']['reference']
   if len(sig)==17 and not set(sig)-AA:
    pair=(h0[:98]+sig[:9]+h0[107:],l0[:89]+sig[9:]+l0[97:])
    put('Minot-4D5','HER2','',*pair,int(population!='negative'),population,round_name)
   else:unmapped['Minot-4D5']+=1
# Minot 5A12 AgClass is a two-bin VEGF sorting label.
p=RAW/'minot2024_5a12_vegf/5A12_vegf_full_data.csv'
with open(p) as f:
 for r in csv.DictReader(f):
  pair=scaffold['5A12'].get(r['AASeq'])
  if pair:put('Minot-5A12','VEGF','',*pair,int(r['AgClass']),r['AgClass'],r['LD'])
  else:unmapped['Minot-5A12']+=1
# Mason trastuzumab H3 labels, restored to full paired VH/VL using the parent scaffold.
cfg=json.loads((R.parent/'MCP/evaluate/targets/her2_herceptin.json').read_text())
for population,label in [('AgPos',1),('AgNeg',0)]:
 p=RAW/f'mason2021_trastuzumab/mHER_H3_{population}.csv'
 with open(p) as f:
  for r in csv.DictReader(f):
   h=cfg['parent_heavy_chain'].replace(cfg['parent_cdr_h3'],'SR'+r['AASeq']+'Y')
   put('Mason-2021','HER2','',h,cfg['light_chain'],label,population)
# Mehta has high/mid/low ordinal sort classes, but no explicit non-binding
# class. Keep it for pairwise ranking; do not invent a binary non-binder label.
# Assign deterministic sequence-grouped splits for datasets without author splits.
for row in records.values():
 if row['split']:continue
 digest=hashlib.sha256((row['vh']+'|'+row['vl']).encode()).hexdigest()
 bucket=int(digest[:8],16)%100
 row['split']='train' if bucket<80 else 'validation' if bucket<90 else 'test'
# Drop conflicting sequences, retain conflict counts in audit.
rows=[r for r in records.values() if r['label'] in (0,1)]
fields=['source','target','split','vh','vl','label','raw_label','sort_round']
with gzip.open(OUT/'binary_binding.csv.gz','wt',newline='',compresslevel=3) as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
counts=Counter((r['source'],r['target'],r['split'],r['label']) for r in rows)
with open(OUT/'counts.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['source','target','split','label','records'])
 for k,n in sorted(counts.items()):w.writerow([*k,n])
audit=dict(version='v1_binary_binding',label_definition='1=source assay binder/positive class; 0=source assay non-binder/negative class. No ordinal low/mid class is relabeled as non-binding without an explicit negative class.',records_written=len(rows),conflicting_records=dict(conflicts),unmapped_signature_rows=dict(unmapped),excluded_sources={'Mehta-2024':{'reason':'high/mid/low ordinal sort classes do not provide an explicit non-binding class; retained in pairwise v2','raw_records':sum(sum(1 for _ in csv.DictReader(open(RAW/f'mehta2024_trastuzumab/{s}.csv'))) for s in ('train','val','test'))}},split='sequence-pair SHA256 80/10/10 for sources without author splits',sources={})
for (s,t,sp,l),n in counts.items():audit['sources'].setdefault(s,{'target':t,'records':0,'positive':0,'negative':0,'splits':{}});audit['sources'][s]['records']+=n;audit['sources'][s]['positive' if l else 'negative']+=n;audit['sources'][s]['splits'][sp]=audit['sources'][s]['splits'].get(sp,0)+n
(OUT/'audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
