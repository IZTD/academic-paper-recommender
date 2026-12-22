import importlib.util,unittest
import pandas as pd
SPEC=importlib.util.find_spec('partitions')
if SPEC:from partitions import make_split,development_labels
class PartitionTests(unittest.TestCase):
 def setUp(self):
  self.assertIsNotNone(SPEC,'Duplicate-group-aware split utility must exist')
  self.df=pd.DataFrame({'Title':['A paper','A-paper','B paper','Old paper','No-label paper'],'full_text':['a content','a content','b content','old content','no label content'],'Subject_Fields':["['A']","['A']","['B']","['Old']",'[]']})
 def test_final_duplicate_siblings_are_never_development_judgments(self):
  split=make_split(self.df,{3},dev_count=1,test_count=1,seed=2)
  self.assertEqual(split['development'],[2]);self.assertEqual(split['test'],[0])
  self.assertEqual(split['test_group_members'],[0,1]);self.assertEqual(split['train'],[3,4])
  labels=development_labels(self.df,split)
  self.assertEqual(labels[0],set());self.assertEqual(labels[1],set());self.assertEqual(labels[2],{'B'})
 def test_splits_are_deterministic_and_previous_query_groups_excluded(self):
  a=make_split(self.df,{3},dev_count=1,test_count=1,seed=2)
  b=make_split(self.df,{3},dev_count=1,test_count=1,seed=2)
  self.assertEqual(a,b)
  self.assertNotIn(3,a['development']+a['test'])
if __name__=='__main__':unittest.main()
