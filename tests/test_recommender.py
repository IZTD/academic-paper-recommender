import importlib.util
import unittest
from pathlib import Path
import pandas as pd
import numpy as np
SPEC=importlib.util.find_spec('recommender')
if SPEC:
 from recommender import prepare_data,build_index,recommend,fingerprint

class RecommenderTests(unittest.TestCase):
 def setUp(self):
  self.assertIsNotNone(SPEC,'New recommender engine must exist')
  self.data=pd.DataFrame({
   'Title':['solar cell materials','battery storage','photovoltaic power','renewable electricity','gene protein cells','dna genome sequencing','protein biology','genetics mutations','solar cells query','genome biology query'],
   'Abstract':['solar photovoltaic renewable energy']*4+['gene dna protein biology']*4+['solar photovoltaic energy','dna gene genome'],
   'Keywords':['solar [cell]','battery','photovoltaic','solar','gene','genome','protein','genetics','solar','genome'],
   'Subject_Fields':["['Energy']"]*4+["['Genetics']"]*4+["['Energy']","['Genetics']"],
   'Publication Name':['Journal']*10,'Author_Count':[2]*10})
 def build(self,data=None):return build_index(prepare_data(self.data if data is None else data),np.arange(8),C=1.0,topic_weight=0.5,title_weight=2,keyword_weight=2)
 def test_preparation_normalizes_metadata_and_rejects_missing_titles(self):
  d=prepare_data(self.data)
  self.assertIn('Publication_name',d.columns);self.assertIn('Author_count',d.columns)
  self.assertNotIn('Subject_Fields',d.full_text.iloc[0])
  with self.assertRaises(ValueError):prepare_data(self.data.drop(columns='Title'))
 def test_heldout_subject_labels_do_not_change_scores(self):
  model=self.build(); altered=self.data.copy();altered.loc[8:,'Subject_Fields']="['Wrong']"
  other=self.build(altered)
  a=recommend(model,8,limit=5);b=recommend(other,8,limit=5)
  self.assertEqual(a.index.tolist(),b.index.tolist())
  np.testing.assert_allclose(a.recommendation_score,b.recommendation_score,rtol=0,atol=1e-12)
 def test_invalid_train_indices_are_rejected(self):
  with self.assertRaises(ValueError):build_index(prepare_data(self.data),[0,0,1])
  with self.assertRaises(ValueError):build_index(prepare_data(self.data),[99])
 def test_query_is_excluded_even_with_identical_text(self):
  data=self.data.copy();data.loc[8,['Title','Abstract','Keywords']]=data.loc[0,['Title','Abstract','Keywords']].values
  model=self.build(data);out=recommend(model,8,limit=5)
  self.assertNotIn(8,out.index);self.assertEqual(len(out),5);self.assertEqual(len(set(out.index)),5)
 def test_keyword_is_literal_and_filters_before_top_k(self):
  model=self.build();out=recommend(model,8,keyword='[cell]',limit=5)
  self.assertEqual(out.index.tolist(),[0])
  self.assertEqual(len(recommend(model,8,keyword='missing',limit=5)),0)
 def test_unlabeled_training_data_has_lexical_fallback(self):
  data=self.data.copy();data.Subject_Fields='[]';model=self.build(data)
  out=recommend(model,8,limit=5)
  self.assertEqual(len(out),5);self.assertNotIn(8,out.index)
 def test_index_stays_sparse_and_data_changes_invalidate_fingerprint(self):
  from scipy.sparse import issparse
  model=self.build();self.assertTrue(issparse(model.text_matrix))
  a=fingerprint(self.data,{'C':1});changed=self.data.copy();changed.loc[0,'Title']='new title'
  self.assertNotEqual(a,fingerprint(changed,{'C':1}))
  self.assertNotEqual(a,fingerprint(self.data,{'C':2}))
 def test_empty_corpus_and_invalid_query_are_explicit(self):
  with self.assertRaises(ValueError):build_index(prepare_data(self.data.iloc[:0]),[])
  model=self.build()
  with self.assertRaises(IndexError):recommend(model,99)
if __name__=='__main__':unittest.main()
