#!/usr/bin/env bash
# Agent Demanding Planner - start the local web app (Mac/Linux).
# First time: creates a virtual environment. Every time: makes sure every package (incl. sqlalchemy) is installed.
cd "$(dirname "$0")"
[ -d .venv ] || python3 -m venv .venv
. .venv/bin/activate
pip install -q -r requirements.txt && pip install -q -e .
agent-demanding-planner db-check
agent-demanding-planner app --workspace app_workspace
