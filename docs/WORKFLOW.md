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
3. Check Ollama and the model (write both down; they must match across machines):
   ```powershell
   ollama --version
   ollama list
   ```
   Compare the `llama3.2` ID/digest in `ollama list` with the other machine.
4. Check the datasheet is the right file (must be 2211121 bytes):
   ```powershell
   (Get-Item datasheets\ne555.pdf).Length
   ```
   If not, copy the laptop's copy from the Google Drive folder `hardware-datasheet-backup`. An older PDF gives wrong pages.
5. Run the tests: `python -m pytest -q`
6. Run ONE eval at a time. Never start a second eval (on this or the other machine) while one is running against the same Ollama.
7. Compare results only from the same machine. Keep original result files; label rescored ones in `evals\results\rescored\`.
8. Work on a branch, open a PR, never push to main. Commit only when you stop for the session.
