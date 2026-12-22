"""Group-aware partitions that isolate final query labels from development."""
import hashlib,re
import numpy as np
from recommender import _subjects

def make_split(df,old_queries,*,dev_count=500,test_count=1000,seed=20261031):
    n=len(df);parent=list(range(n))
    def find(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):parent[find(a)]=find(b)
    for col in ['Title','full_text']:
        seen={}
        for i,text in enumerate(df[col]):
            normalized=re.sub(r'\W+','',text.casefold())
            if not normalized:continue
            key=hashlib.sha256(normalized.encode()).hexdigest()
            if key in seen:union(i,seen[key])
            else:seen[key]=i
    groups=np.array([find(i) for i in range(n)])
    old_groups={int(groups[q]) for q in old_queries}
    eligible=[i for i in range(n) if _subjects(df.Subject_Fields.iloc[i]) and int(groups[i]) not in old_groups]
    selected=[];used=set()
    for q0 in np.random.default_rng(seed).permutation(eligible):
        q=int(q0);g=int(groups[q])
        if g not in used:selected.append(q);used.add(g)
        if len(selected)==dev_count+test_count:break
    if len(selected)<dev_count+test_count:raise ValueError('Insufficient distinct labeled groups for the requested split')
    dev=selected[:dev_count];test=selected[dev_count:]
    dg={int(groups[q]) for q in dev};tg={int(groups[q]) for q in test}
    train=[i for i in range(n) if int(groups[i]) not in dg|tg]
    return {'seed':seed,'train':train,'development':dev,'test':test,
            'development_group_members':[i for i in range(n) if int(groups[i]) in dg],
            'test_group_members':[i for i in range(n) if int(groups[i]) in tg],
            'excluded_duplicate_group_members':n-len(train)-len(selected),
            'previous_queries_excluded':True}

def development_labels(df,split):
    withheld=set(split['test_group_members'])
    return [set() if i in withheld else set(_subjects(value)) for i,value in enumerate(df.Subject_Fields)]
