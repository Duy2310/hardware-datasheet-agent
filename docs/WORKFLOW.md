# Workflow checklist (laptop and PC2 "Henry")

Run these steps in order, in PowerShell, from `C:\Users\duyng\hardware-datasheet-agent`.
Both machines must give the same answers, so do not skip a check.

1. Start from a clean, current main:
   ```powershell
   git checkout main
   git pull
   git status
   ```
   `git status` may list untracked `page3.txt`, `pages4-5.txt`, `ne555.pdf`, `local-archive\`. Never delete or commit them.
2. Activate the environment: `.\.venv\Scripts\Activate.ps1`
3. Run the preflight check on every machine, with Ollama running (it checks git, Ollama version, the `llama3.2` digest and the PDF size against `evals\reference_env.json`):
   ```powershell
   python -m datasheet_agent.preflight
   ```
   Any `WARNING:` line means this machine differs from the reference (wrong branch/commit, modified files, other Ollama version, other model digest, wrong `ne555.pdf`). It does not stop anything, so fix the difference before trusting a comparison. For a wrong PDF, copy the laptop's copy (2211121 bytes) from the Google Drive folder `hardware-datasheet-backup`. If you change Ollama or the model on purpose, update `evals\reference_env.json` in a PR.
   `evaluate.py` runs the same check at the start and saves it under `preflight` in the results file.
4. Pull the other machine's newest results only to read them; compare results only if both `preflight` blocks match.
5. Run the tests: `python -m pytest -q`
6. Run ONE eval at a time. Never start a second eval (on this or the other machine) while one is running against the same Ollama.
7. Compare results only from the same machine. Keep original result files; label rescored ones in `evals\results\rescored\`.
8. Work on a branch, open a PR, never push to main. Commit only when you stop for the session.
