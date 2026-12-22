# Academic Paper Recommender Improved

This is a Python/Streamlit academic paper recommender.

The dataset (`info.csv`) and development-selected model (`selected_model.joblib`) are not yet available here. A release is being prepared. To run with these assets, place `info.csv` in the project root and `selected_model.joblib` in `results/`.

For a portable installation, use Python 3.12, create a virtual environment inside this folder, and install the included dependency lock:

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
