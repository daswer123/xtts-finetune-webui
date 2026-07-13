@echo off

python -m venv venv
call venv/scripts/activate

pip install --only-binary :all: torch==2.11.0 torchaudio==2.11.0

python xtts_demo.py