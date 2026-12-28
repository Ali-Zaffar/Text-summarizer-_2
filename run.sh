#!/bin/sh
cd "$(dirname "$0")"
[ -d venv ] || python3 -m venv venv
if [ ! -f venv/ready.txt ]; then
  venv/bin/pip install -r requirements.txt && venv/bin/python setup_offline.py && touch venv/ready.txt || exit 1
fi
(sleep 8; (xdg-open http://127.0.0.1:5000 || open http://127.0.0.1:5000) >/dev/null 2>&1) &
venv/bin/python app.py
