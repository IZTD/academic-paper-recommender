import unittest,ast,tempfile,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib,streamlit as st
from recommender import build_index
class AppCacheTests(unittest.TestCase):
 def test_changing_selected_config_invalidates_cached_index(self):
  path=Path(__file__).resolve().parents[1]/'app.py'
  tree=ast.parse(path.read_text())
  names={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
  self.assertIn('model_artifact_signature',names,'Cache needs a selected-model artifact signature')
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);(root/'results').mkdir()
   env=dict(st=st,ROOT=root,build_index=build_index,np=np,pd=pd,joblib=joblib,json=json,hashlib=hashlib)
   nodes=[names['model_artifact_signature'],names['train_model']]
   exec(compile(ast.fix_missing_locations(ast.Module(body=nodes,type_ignores=[])),str(path),'exec'),env)
   df=pd.DataFrame({'Title':['solar power','renewable energy','gene protein','dna genome'],'Abstract':['solar energy','solar power','dna gene','gene protein'],'Subject_Fields':["['Energy']","['Energy']","['Biology']","['Biology']"]})
   config=root/'results'/'selected_config.json'
   config.write_text(json.dumps({'parameters':{'C':.5},'dataset_sha256':'none'}))
   sig1=env['model_artifact_signature'](root)
   a,_=env['train_model'](df,'dataset','engine',sig1)
   config.write_text(json.dumps({'parameters':{'C':3.0},'dataset_sha256':'none'}))
   sig2=env['model_artifact_signature'](root)
   b,_=env['train_model'](df,'dataset','engine',sig2)
   self.assertNotEqual(sig1,sig2);self.assertEqual(a.config['C'],.5);self.assertEqual(b.config['C'],3.0)
   env['train_model'].clear()
if __name__=='__main__':unittest.main()
