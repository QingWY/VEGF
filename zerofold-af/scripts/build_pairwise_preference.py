"""Build within-source, within-assay pairwise antibody preference examples."""
import csv, gzip, random, hashlib
from collections import defaultdict
from pathlib import Path
R=Path(__file__).resolve().parent
D=R/'data'; RAW=D/'raw_sources_v1'; ARC=D/'processed_archive_v1'
OUT=D/'processed_archive_v1/pairwise_preference_v1'; OUT.mkdir(exist_ok=True)
random.seed(20261130)
AA='ACDEFGHIKLMNPQRSTVWY'; groups=defaultdict(lambda:defaultdict(dict))
def add(ds,target,bin_,h,l,source):
 key=(h,l)
 groups[ds,target,source][bin_][key]=None
# Previously curated chain reconstruction used only as a scaffold map for raw 17-aa CDR records.
for r in csv.DictReader(open(ARC/'counterselection_v1/paired_labels.csv')):
 h,l=r['vh'],r['vl'];src=r['source']
 if 'minot_4D5' in src:
  sig=h[98:107]+l[89:97]
  # restore per-round source bins below via sequence lookup
  groups['4D5-map','HER2','map'][sig]=(h,l)
 elif 'minot_5A12' in src:
  sig=h[51:60]+l[27:35];groups['5A12-map','VEGF','map'][sig]=(h,l)
# Source-specific raw classes, preserving sort round.
for f in sorted((RAW/'minot2024_4d5/4d5').glob('*.csv')):
 stem=f.stem;round_= 'initial' if 'initial' in stem else 'fourth';tier='high' if '_high_' in stem else 'low' if '_low_' in stem else 'negative'
 for r in csv.DictReader(open(f)):
  pair=groups['4D5-map','HER2','map'].get(r['AASeq'])
  if pair:add(f'4D5-{round_}','HER2',{'high':2,'low':1,'negative':0}[tier],*pair,f'Minot 4D5 {round_} sort')
# 5A12 sort-derived labels are binary enrichment bins, separated from other sources.
for r in csv.DictReader(open(RAW/'minot2024_5a12_vegf/5A12_vegf_full_data.csv')):
 if r['LD']=='0':continue
 pair=groups['5A12-map','VEGF','map'].get(r['AASeq'])
 if pair:add('5A12-final-sort','VEGF',int(r['AgClass']),*pair,'Minot AgClass')
# Mason H3 binary sorting data, reconstructed on the fixed trastuzumab scaffold.
# Skip if the project-local target template is unavailable rather than fabricate chains.
import json
cfg=json.load(open(R/'../MCP/evaluate/targets/her2_herceptin.json'))
for label,file in [(1,'mHER_H3_AgPos.csv'),(0,'mHER_H3_AgNeg.csv')]:
 for r in csv.DictReader(open(RAW/'mason2021_trastuzumab'/file)):
  h=cfg['parent_heavy_chain'].replace(cfg['parent_cdr_h3'],'SR'+r['AASeq']+'Y');l=cfg['light_chain']
  add('Mason-HER2','HER2',label,h,l,'Mason 2021 assay')
# Mehta ordinal H3 classes, retain source split as a hard comparison boundary.
for split in ('train',):
 for r in csv.DictReader(open(RAW/f'mehta2024_trastuzumab/{split}.csv')):
  if r['class'] not in ('low','mid','high'):continue
  h=cfg['parent_heavy_chain'].replace(cfg['parent_cdr_h3'],'SR'+r['seq']+'Y')
  add(f'Mehta-{split}','HER2',{'low':0,'mid':1,'high':2}[r['class']],h,cfg['light_chain'],'Mehta class')
# G6.31 DMS fitness provides an independent continuous ranking pool.
g6 = list(csv.DictReader(open(RAW/'koenig2017mutational_kd_g6.csv')))
fitness = sorted(float(r['fitness']) for r in g6)
for r in g6:
 h,l=r['heavy'],r['light']
 if len(h)!=120 or len(l)!=108 or l[-1]!='R':continue
 l=l[:-1];v=float(r['fitness'])
 rank=sum(x < v for x in fitness)/len(fitness)
 tier=min(3,int(rank*4))
 add('G6.31-DMS','VEGF',tier,h,l,'Koenig DMS fitness quartile')
# Coverage-first sampling within each source, label contrast, and sequence split.

fields=['dataset','target','source','split','sequence_1_heavy','sequence_1_light','sequence_2_heavy','sequence_2_light','preference','bin_1','bin_2']
out=OUT/'pairs.csv.gz';counts=[]
with gzip.open(out,'wt',newline='',compresslevel=3) as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for (ds,target,source),bins in groups.items():
  if ds.endswith('-map'):continue
  levels=sorted(bins)
  for split,lower,upper,degree in [('train',0,80,8),('validation',80,90,8),('test',90,100,8)]:
   def assigned(seqpair):
    key=hashlib.sha256((seqpair[0]+'|'+seqpair[1]).encode()).hexdigest()
    bucket=int(key[:8],16)%100
    return lower<=bucket<upper
   splitbins={level:[seq for seq in bins[level] if assigned(seq)] for level in levels}
   n=0
   for i,a in enumerate(levels):
    for b in levels[i+1:]:
     left=splitbins[a];right=splitbins[b]
     if not left or not right:continue
     small,large=(left,right) if len(left)<=len(right) else (right,left)
     seen=set();take=0
     for turn in range(degree):
      random.shuffle(small);random.shuffle(large)
      offset=random.randrange(len(large))
      for i,x0 in enumerate(small):
       y0=large[(offset+i+turn*len(small))%len(large)]
       key=(x0,y0)
       if key in seen:continue
       seen.add(key);take+=1
       x,y=(x0,y0) if len(left)<=len(right) else (y0,x0)
       if random.random()<.5:x,y=y,x;aa,bb=b,a
       else:aa,bb=a,b
       w.writerow(dict(dataset=ds,target=target,source=source,split=split,sequence_1_heavy=x[0],sequence_1_light=x[1],sequence_2_heavy=y[0],sequence_2_light=y[1],preference=int(bb>aa),bin_1=aa,bin_2=bb));n+=1
   counts.append((ds,target,split,len(levels),sum(map(len,splitbins.values())),n))
with open(OUT/'counts.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['dataset','target','split','ordinal_bins','unique_labeled_sequences','sampled_pairs']);w.writerows(counts)
print(out,counts)
