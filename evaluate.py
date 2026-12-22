"""Development-only selection followed by one fixed final topical-agreement test."""
import os
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('VECLIB_MAXIMUM_THREADS','1')
from pathlib import Path
import argparse,ast,json,re,time,hashlib
import numpy as np,pandas as pd,joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from threadpoolctl import threadpool_limits
from recommender import prepare_data,build_index,recommend,fingerprint
from partitions import make_split as partition_data,development_labels
ROOT=Path(__file__).resolve().parent
ap=argparse.ArgumentParser();ap.add_argument('--stage',choices=['development','test'],required=True);ap.add_argument('--data',type=Path,default=Path('/private/tmp/cv-project-evidence/info.csv'));args=ap.parse_args()
OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
df=prepare_data(pd.read_csv(args.data));n=len(df)

def labels_for(indices):
 return [set(ast.literal_eval(df.Subject_Fields.iloc[int(i)])) if df.Subject_Fields.iloc[int(i)].startswith('[') else set() for i in indices]

def make_split():
 old=Path('/Users/me/ChatGPT Setup/career/academic-paper-benchmark/results/query_indices.npy')
 old_queries=set(np.load(old).tolist())
 split=partition_data(df,old_queries)
 split['dataset_sha256']=hashlib.sha256(args.data.read_bytes()).hexdigest()
 (OUT/'split.json').write_text(json.dumps(split,indent=2))
 return split


split=json.loads((OUT/'split.json').read_text()) if (OUT/'split.json').exists() else make_split()
if 'test_group_members' not in split:
 previous=split; split=make_split()
 assert all(previous[k]==split[k] for k in ['train','development','test'])
assert split['dataset_sha256']==hashlib.sha256(args.data.read_bytes()).hexdigest()
train=np.array(split['train']);dev=np.array(split['development']);test=np.array(split['test'])

def stats(x):
 a=np.array(x)*1000;return {'calls':len(a),'median_ms':float(np.median(a)),'p95_ms':float(np.percentile(a,95))}

def score_queries(model,queries,weights):
 truths=development_labels(df,split)
 values={float(w):[] for w in weights};top_predictions=[]
 for start in range(0,len(queries),25):
  batch=queries[start:start+25]
  lexical=linear_kernel(model.text_matrix[batch],model.text_matrix)
  for j,q0 in enumerate(batch):
   q=int(q0);topic=int(np.argmax(model.topic_scores[q])) if model.topic_scores.shape[1] else None
   if topic is not None:top_predictions.append(model.classes[topic] in truths[q])
   for w in weights:
    scores=lexical[j].copy()
    if w and topic is not None:scores+=float(w)*model.candidate_topics[:,topic]
    scores[q]=-np.inf
    ids=np.argsort(-scores,kind='stable')[:5]
    hits=sum(bool(truths[q]&truths[int(i)]) for i in ids)
    values[float(w)].append(hits/5)
 return values,float(np.mean(top_predictions)) if top_predictions else None

if args.stage=='development':
 assert not(OUT/'test_results.json').exists(),'Final test already consumed; do not tune after viewing it.'
 experiments=[];best=None;best_score=-1
 with threadpool_limits(limits=1):
  for C in [0.5,2.0]:
   t=time.perf_counter();model=build_index(df,train,C=C,topic_weight=0.5,title_weight=3,keyword_weight=2)
   print('Model fit',C,round(time.perf_counter()-t,2),'seconds',flush=True)
   values,top1=score_queries(model,dev,[0,.1,.25,.5,1.0,2.0])
   for w,v in values.items():
    score=float(np.mean(v));row={'C':C,'topic_weight':w,'subject_match_at_5_pct':score*100,'predicted_top_subject_match_pct':top1*100}
    experiments.append(row);print(json.dumps(row),flush=True)
    if score>best_score:
     best_score=score;best=(C,w)
  C,w=best
  frozen=build_index(df,train,C=C,topic_weight=w,title_weight=3,keyword_weight=2)
 joblib.dump(frozen,OUT/'selected_model.joblib',compress=3)
 selected={'parameters':frozen.config,'development_subject_match_at_5_pct':best_score*100,'experiments':experiments,'model_sha256':hashlib.sha256((OUT/'selected_model.joblib').read_bytes()).hexdigest(),'code_sha256':hashlib.sha256((ROOT/'recommender.py').read_bytes()).hexdigest(),'dataset_sha256':split['dataset_sha256'],'train_count':len(train),'dev_count':len(dev),'test_count':len(test),'test_evaluated':False,'split_sha256':hashlib.sha256((OUT/'split.json').read_bytes()).hexdigest(),'evaluation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'splitter_sha256':hashlib.sha256((ROOT/'partitions.py').read_bytes()).hexdigest(),'training_candidates_use_observed_subjects':True,'heldout_candidate_subjects_predicted_from_text':True,'metric':'Top-5 shared subject fraction; identical definition and candidate pool to original benchmark; not human relevance accuracy.'}
 (OUT/'selected_config.json').write_text(json.dumps(selected,indent=2))
 print('Selected development configuration:',json.dumps(selected['parameters']),best_score*100,flush=True)
else:
 assert not(OUT/'test_results.json').exists(),'One final evaluation per frozen model; do not retune on this test.'
 selected=json.loads((OUT/'selected_config.json').read_text())
 assert selected['dataset_sha256']==split['dataset_sha256']
 assert selected['split_sha256']==hashlib.sha256((OUT/'split.json').read_bytes()).hexdigest()
 assert selected['code_sha256']==hashlib.sha256((ROOT/'recommender.py').read_bytes()).hexdigest()
 assert selected['model_sha256']==hashlib.sha256((OUT/'selected_model.joblib').read_bytes()).hexdigest()
 assert selected['evaluation_sha256']==hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
 assert selected['splitter_sha256']==hashlib.sha256((ROOT/'partitions.py').read_bytes()).hexdigest()
 model=joblib.load(OUT/'selected_model.joblib')
 assert set(model.train_indices)==set(train)
 assert not(set(train)&set(test)); assert not(set(train)&set(dev))
 # Final labels are consumed below, only after configuration and code hashes freeze.
 truths=labels_for(np.arange(n))
 raw=pd.read_csv(args.data).fillna('')
 original_text=raw.Title+' '+raw.Abstract+' '+raw.Keywords
 assert len(raw)==len(df) and (original_text.str.len()>10).all()
 base=TfidfVectorizer(stop_words='english',min_df=2).fit_transform(original_text)
 title=TfidfVectorizer(stop_words='english',min_df=2).fit_transform(raw.Title)
 rows=[];times=[]
 with threadpool_limits(limits=1):
  for start in range(0,len(test),25):
   batch=test[start:start+25];bs=linear_kernel(base[batch],base);ts=linear_kernel(title[batch],title)
   for j,q0 in enumerate(batch):
    q=int(q0);t=time.perf_counter();out=recommend(model,q);times.append(time.perf_counter()-t)
    ids=out.index.tolist();bids=np.argsort(-bs[j],kind='stable')[1:6].tolist();tids=np.argsort(-ts[j],kind='stable')[1:6].tolist()
    hit=lambda candidates:sum(i!=q and bool(truths[q]&truths[i]) for i in candidates)
    rows.append({'query_index':q,'query_title':df.Title.iloc[q],'query_subjects':sorted(truths[q]),'improved_indices':ids,'original_indices':bids,'title_only_indices':tids,'improved_hits':hit(ids),'original_hits':hit(bids),'title_only_hits':hit(tids),'seconds':times[-1]})
   if (start+25)%250==0:print('Final queries',start+25,flush=True)
 a=np.array([r['improved_hits']/5 for r in rows]);b=np.array([r['original_hits']/5 for r in rows]);c=np.array([r['title_only_hits']/5 for r in rows])
 rng=np.random.default_rng(20261032);boots=[];deltas=[]
 for _ in range(3000):
  k=rng.integers(0,len(a),len(a));boots.append(a[k].mean()*100);deltas.append((a[k]-b[k]).mean()*100)
 result={'seed':split['seed'],'queries':len(test),'candidates':n,'metric':selected['metric'],'selected_parameters':selected['parameters'],'development_score_pct':selected['development_subject_match_at_5_pct'],'improved_subject_match_at_5_pct':float(a.mean()*100),'original_subject_match_at_5_pct':float(b.mean()*100),'title_only_subject_match_at_5_pct':float(c.mean()*100),'gain_percentage_points':float((a.mean()-b.mean())*100),'relative_gain_pct':float((a.mean()/b.mean()-1)*100),'improved_95pct_ci':np.percentile(boots,[2.5,97.5]).tolist(),'paired_gain_95pct_ci':np.percentile(deltas,[2.5,97.5]).tolist(),'at_least_one_subject_match_pct':float((a>0).mean()*100),'recommendation_timing_including_on_demand_scores':stats(times),'all_queries_return_five':all(len(r['improved_indices'])==5 for r in rows),'self_recommendations':sum(r['query_index'] in r['improved_indices'] for r in rows),'passed_80_target':bool(a.mean()>=.8),'model_sha256':selected['model_sha256'],'code_sha256':selected['code_sha256'],'dataset_sha256':selected['dataset_sha256'],'train_count':len(train),'heldout_count':len(dev)+len(test),'supervision':'Training candidate subject metadata used. Query topics are text predictions; no development/test subject metadata enters fitting or ranking. This is a supervised system, unlike the original unsupervised model.','final_test_used_for_tuning':False,'timing_scope':'Core on-demand sparse score calculation plus ranking; excludes screen rendering, network and model fitting.'}
 (OUT/'test_recommendations.jsonl').write_text('\n'.join(json.dumps(r) for r in rows)+'\n')
 (OUT/'test_results.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2),flush=True)
