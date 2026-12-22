#!/bin/sh
set -eu
cd "$(dirname "$0")"
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python -m streamlit run app.py "$@"
fi
task_python='/Users/me/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3'
if [ -x "$task_python" ] && [ -d /private/tmp/cv-benchmark-deps ]; then
    PYTHONPATH="/private/tmp/cv-benchmark-deps${PYTHONPATH:+:$PYTHONPATH}" exec "$task_python" -m streamlit run app.py "$@"
fi
exec python3 -m streamlit run app.py "$@"
