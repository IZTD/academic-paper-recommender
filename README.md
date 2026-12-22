# Academic Paper Recommender Improved

This is a local, runnable upgrade of the supplied Python/Streamlit project. The dataset and development-selected model are included. The original project is preserved separately.

Run on this Mac:

```bash
"/Users/me/ChatGPT Setup/career/academic-paper-recommender-improved/run.sh"
```

The script uses the bundled Python and temporary dependencies already installed for this task, if present. For a portable installation, use Python 3.12, create a virtual environment inside this folder, and install the included dependency lock:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -m streamlit run app.py
```

The default data is `info.csv` beside the app. Set `RECOMMENDER_DATA` to use another CSV. Model fitting on a replacement CSV uses that CSV's available training metadata; the reported benchmark only applies to the supplied frozen dataset/model. Load only trusted, locally generated joblib models; integrity hashes here provide version consistency, not protection from an attacker who can replace both a model and its configuration.

Run tests from this folder:

```bash
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python test_app.py
```

`test_app.py` uses the included info.csv by default; override `RECOMMENDER_DATA` if needed. `Benchmark Results.md` explains the 81.32% category-agreement result and its limits. `docs/app-changes.diff` shows application edits. `recommender.py` contains the model changes. The saved final results are immutable test evidence; do not tune against them. To conduct a new model study, reserve a genuinely new test set and create a separate experiment directory rather than deleting the current final results.
