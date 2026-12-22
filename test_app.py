"""Full-corpus integration test of the improved, deployed ranking code."""
from pathlib import Path
import os,json
ROOT=Path(__file__).resolve().parent
os.environ.setdefault('RECOMMENDER_DATA',str(ROOT/'info.csv'))
from streamlit.testing.v1 import AppTest
import pandas as pd
checks=[]
def check(at,label):
 assert not list(at.exception),[(x.message) for x in at.exception]
 assert not list(at.error),[x.value for x in at.error]
 checks.append(label)
at=AppTest.from_file(str(ROOT/'app.py'),default_timeout=120).run()
check(at,'Full-corpus app startup')
next(b for b in at.sidebar.button if b.label=='Show Recommendations').click().run()
check(at,'Recommendation button returns results')
assert len([x.value for x in at.markdown if x.value.startswith('### ')])==6
checks.append('Five recommendation headings rendered')
at.sidebar.radio[0].set_value('Data Insights & Stats').run()
check(at,'Analytics page')
assert any(x.label=='Total Papers' and x.value=='36,163' for x in at.metric)
assert any(x.label=='Avg. Authors per Paper' for x in at.metric)
checks.append('Correct full-paper total and restored author-count metric')
at.sidebar.radio[0].set_value('Raw Data Explorer').run()
check(at,'Data explorer page')
assert len(at.dataframe[0].value)==36163
checks.append('All 36163 rows exposed')
year=int(next(v for v in at.selectbox[0].options if v!='All'))
at.selectbox[0].select(year).run()
check(at,'Year filter')
expected=int((pd.read_csv(os.environ['RECOMMENDER_DATA']).Year==year).sum())
assert expected>0 and len(at.dataframe[0].value)==expected
assert (at.dataframe[0].value.Year==year).all()
checks.append('Filtered row count matches actual CSV')
(ROOT/'results'/'app_tests.json').write_text(json.dumps({'passed':len(checks),'checks':checks,'scope':'Full 36163-paper dataset with selected frozen model, Streamlit AppTest'},indent=2))
print(json.dumps(checks,indent=2))
