@echo off
REM Agent Demanding Planner - start the local web app (Windows).
REM First time: creates a virtual environment. Every time: makes sure every package (incl. sqlalchemy) is installed.
cd /d "%~dp0"
if not exist .venv (
  python -m venv .venv
)
call .venv\Scripts\activate.bat
pip install -q -r requirements.txt
pip install -q -e .
agent-demanding-planner db-check
agent-demanding-planner app --workspace app_workspace
pause
