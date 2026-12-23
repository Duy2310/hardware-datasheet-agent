"""Show what this machine looks like before an eval, and warn when it drifts.

Run from the repository folder, with Ollama running:

    python -m datasheet_agent.preflight

It prints the git branch and commit, whether tracked files are modified (untracked
files and evals/results are ignored), the Ollama version, the model digest and the
datasheet size, and compares them with evals/reference_env.json. A difference is a
warning, never an error: the exit code is 0 either way. evaluate.py runs the same
check and saves the same fields in the results file, so drift shows up there too.

The Ollama version and model digest come from Ollama's HTTP API (the same numbers
`ollama --version` and `ollama list` show; `ollama list` shortens the digest to 12
characters, and a reference digest may be shortened the same way).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

from .local import DEFAULT_OLLAMA_URL, normalize_url

DEFAULT_MODEL = "llama3.2"

DEFAULT_REFERENCE = Path("evals/reference_env.json")
DEFAULT_PDF = Path("datasheets/ne555.pdf")
_RESULTS = "evals/results"


def _git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def git_facts() -> dict:
    try:
        branch = _git("rev-parse", "--abbrev-ref", "HEAD")
        commit = _git("rev-parse", "HEAD")
        status = _git("status", "--porcelain", "--untracked-files=no").splitlines()
    except (OSError, subprocess.CalledProcessError):
        return {"branch": "unknown", "commit": "unknown", "tracked_changes": []}
    changed = [l for l in status if not l[3:].replace("\\", "/").startswith(_RESULTS)]
    return {"branch": branch, "commit": commit, "tracked_changes": changed}


def _get_json(url: str):
    with urllib.request.urlopen(url, timeout=3) as r:
        return json.load(r)


def ollama_facts(base_url: str, model: str) -> dict:
    facts = {"ollama_version": "unknown", "model": model, "model_digest": "unknown"}
    try:
        facts["ollama_version"] = _get_json(f"{base_url}/api/version").get("version") or "unknown"
    except (OSError, ValueError):
        pass
    try:
        models = _get_json(f"{base_url}/api/tags").get("models", [])
        entry = next((m for m in models if m.get("name") in {model, f"{model}:latest"}), {})
        facts["model_digest"] = entry.get("digest", "unknown")
    except (OSError, ValueError):
        pass
    return facts


def pdf_facts(pdf: Path) -> dict:
    size = pdf.stat().st_size if pdf.is_file() else None
    return {"datasheet": pdf.name, "datasheet_bytes": size}


def collect(pdf: Path = DEFAULT_PDF, model: str = DEFAULT_MODEL,
            ollama_url: str | None = None) -> dict:
    base = normalize_url(ollama_url or os.environ.get("OLLAMA_HOST") or DEFAULT_OLLAMA_URL)
    return {**git_facts(), **ollama_facts(base, model), **pdf_facts(pdf)}


def load_reference(path: Path = DEFAULT_REFERENCE) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def warnings_for(facts: dict, reference: dict | None) -> list[str]:
    """Differences from the reference, as sentences. Empty when nothing drifted."""
    out: list[str] = []
    if facts["tracked_changes"]:
        out.append(f"{len(facts['tracked_changes'])} tracked file(s) modified; results won't match the commit.")
    if reference is None:
        return out + [f"No readable reference file ({DEFAULT_REFERENCE}); nothing to compare with."]
    want = reference.get("ollama_version")
    if want and facts["ollama_version"] != want:
        out.append(f"Ollama version is {facts['ollama_version']}, reference is {want}.")
    digest, want = facts["model_digest"], reference.get("model_digest")
    if want and (digest == "unknown" or not digest.startswith(want)):
        out.append(f"Model {facts['model']} digest is {digest[:12]}, reference is {want[:12]}.")
    want = reference.get("datasheet_bytes")
    if want and facts["datasheet"] == reference.get("datasheet"):
        if facts["datasheet_bytes"] is None:
            out.append(f"{facts['datasheet']} not found; reference size is {want} bytes.")
        elif facts["datasheet_bytes"] != want:
            out.append(f"{facts['datasheet']} is {facts['datasheet_bytes']} bytes, reference is {want}.")
    return out


def check(pdf: Path = DEFAULT_PDF, model: str = DEFAULT_MODEL, ollama_url: str | None = None,
          reference_path: Path = DEFAULT_REFERENCE) -> dict:
    """Facts plus warnings, ready to save in a results file."""
    facts = collect(pdf, model, ollama_url)
    return {**facts, "reference_file": str(reference_path).replace("\\", "/"),
            "warnings": warnings_for(facts, load_reference(reference_path))}


def report_lines(pre: dict) -> list[str]:
    dirty = f", {len(pre['tracked_changes'])} tracked file(s) modified" if pre["tracked_changes"] else ", clean"
    size = pre["datasheet_bytes"] if pre["datasheet_bytes"] is not None else "missing"
    lines = [
        f"Git:      {pre['branch']} @ {pre['commit'][:7]}{dirty}",
        f"Ollama:   {pre['ollama_version']}",
        f"Model:    {pre['model']} digest {pre['model_digest'][:12]}",
        f"Datasheet: {pre['datasheet']} {size} bytes",
    ]
    if pre["warnings"]:
        lines += [f"WARNING: {w}" for w in pre["warnings"]]
        lines.append("Warnings don't stop anything, but results from this setup may not match other machines.")
    else:
        lines.append("OK: matches the reference.")
    return lines


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m datasheet_agent.preflight",
                                description="Show git, Ollama, model and datasheet state; warn on drift.")
    p.add_argument("-m", "--model", default=DEFAULT_MODEL)
    p.add_argument("--pdf", type=Path, default=DEFAULT_PDF)
    p.add_argument("--ollama-url")
    p.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    args = p.parse_args(argv)
    print("\n".join(report_lines(check(args.pdf, args.model, args.ollama_url, args.reference))))
    return 0


if __name__ == "__main__":
    sys.exit(main())
