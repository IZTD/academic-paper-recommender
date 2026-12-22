"""Sparse text retrieval with supervised subject-aware reranking.

Only train_indices grant access to category labels. A query's subject is always
predicted from its text, including when the query has metadata in the input CSV.
"""
from dataclasses import dataclass
import ast
import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.svm import LinearSVC

VERSION='subject-aware-v1'

def prepare_data(data):
    if 'Title' not in data.columns:
        raise ValueError('CSV must contain a Title column')
    df=data.copy().reset_index(drop=True)
    df=df.rename(columns={a:b for a,b in [('Publication Name','Publication_name'),('Author_Count','Author_count')] if a in df and b not in df})
    for col in ['Title','Abstract','Keywords','Publication_name','Authors','Link','Subject_Fields','Date']:
        if col not in df:df[col]=''
        df[col]=df[col].fillna('').astype(str)
    for col in ['Title','Abstract','Keywords']:
        df[col]=df[col].replace({'No Abstract':'','Unknown Title':'','-':''})
    df['full_text']=(df.Title+' '+df.Abstract+' '+df.Keywords).str.strip()
    for col in ['Year','Author_count']:
        if col in df:df[col]=pd.to_numeric(df[col],errors='coerce').fillna(0).astype(int)
    return df

def fingerprint(data,config):
    payload=pd.util.hash_pandas_object(data,index=True).values.tobytes()
    return hashlib.sha256(VERSION.encode()+payload+json.dumps(config,sort_keys=True).encode()).hexdigest()

def _subjects(value):
    try:
        items=ast.literal_eval(value)
        return sorted(set(str(s).strip() for s in items if str(s).strip())) if isinstance(items,(list,tuple,set)) else []
    except (ValueError,SyntaxError,TypeError):return []

@dataclass
class SearchIndex:
    data:pd.DataFrame
    vectorizer:object
    text_matrix:object
    classifier:object
    topic_scores:np.ndarray
    candidate_topics:np.ndarray
    classes:list
    train_indices:np.ndarray
    config:dict

def build_index(data,train_indices,*,C=1.0,topic_weight=0.5,title_weight=3,keyword_weight=2):
    df=prepare_data(data)
    train=np.asarray(train_indices,dtype=int)
    if len(df)==0 or train.ndim!=1 or len(train)==0 or len(set(train.tolist()))!=len(train) or np.any(train<0) or np.any(train>=len(df)):
        raise ValueError('Training indices must be distinct valid row indices in a nonempty corpus')
    texts=(df.Title+' ')*int(title_weight)+df.Abstract+' '+(df.Keywords+' ')*int(keyword_weight)
    vectorizer=TfidfVectorizer(stop_words='english',strip_accents='unicode',ngram_range=(1,2),min_df=1 if len(train)<100 else 2,max_features=180000,sublinear_tf=True,dtype=np.float64)
    vectorizer.fit(texts.iloc[train])
    X=vectorizer.transform(texts).tocsr()
    train_subjects=[_subjects(df.Subject_Fields.iloc[int(i)]) for i in train]
    labeled=np.array([bool(s) for s in train_subjects])
    mlb=MultiLabelBinarizer()
    Y=mlb.fit_transform([s for s in train_subjects if s])
    classes=list(mlb.classes_)
    classifier=None
    topics=np.zeros((len(df),0),dtype=np.float64)
    profiles=topics.copy()
    if len(classes)>1 and labeled.sum()>1:
        classifier=OneVsRestClassifier(LinearSVC(C=C,dual='auto',max_iter=3000,random_state=20261031),n_jobs=1)
        classifier.fit(X[train[labeled]],Y)
        topics=np.asarray(classifier.decision_function(X))
        if topics.ndim==1:topics=topics[:,None]
        profiles=expit(topics)
        # Only labeled TRAINING candidates receive observed categories.
        # Held-out and unlabeled candidates retain predictions from text.
        profiles[train[labeled]]=Y
    config=dict(C=C,topic_weight=topic_weight,title_weight=title_weight,keyword_weight=keyword_weight,version=VERSION)
    return SearchIndex(df,vectorizer,X,classifier,topics,profiles,classes,train,config)

def recommend(index,query_index,*,keyword=None,limit=5,topic_weight=None):
    if not isinstance(query_index,(int,np.integer)) or query_index<0 or query_index>=len(index.data):
        raise IndexError('Query index is outside the corpus')
    if limit<1:raise ValueError('limit must be positive')
    scores=(index.text_matrix[int(query_index)]@index.text_matrix.T).toarray().ravel()
    weight=index.config['topic_weight'] if topic_weight is None else float(topic_weight)
    if index.topic_scores.shape[1] and weight:
        predicted_topic=int(np.argmax(index.topic_scores[int(query_index)]))
        scores+=weight*index.candidate_topics[:,predicted_topic]
    eligible=np.ones(len(scores),dtype=bool)
    eligible[int(query_index)]=False
    if keyword and keyword!='No Filter':
        eligible&=index.data.Keywords.str.contains(keyword,case=False,regex=False,na=False).to_numpy()
    ids=np.flatnonzero(eligible)
    order=np.lexsort((ids,-scores[ids]))[:limit]
    selected=ids[order]
    result=index.data.iloc[selected].copy()
    result['recommendation_score']=scores[selected]
    return result
