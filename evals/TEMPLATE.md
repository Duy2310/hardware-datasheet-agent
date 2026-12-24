# Adding a datasheet to the eval

1. Put the PDF in `datasheets/` (e.g. `datasheets/lm358.pdf`).
2. Copy `evals/ne555.json` to `evals/<part>.json` and change:
   - `name`, `datasheet` (path to the PDF), `description`
   - the questions. Write the answer key by hand from the PDF.
3. Every set needs **at least one `"kind": "unknown"` question**: something the datasheet does not say
   (price, radiation tolerance, ...). Its `absent` words must NOT appear anywhere in the PDF, and
   `forbid` patterns catch a made-up answer. The suite loader refuses a set without one.
4. `pin` / `value` questions need `page` (1-based) and `anchors`: exact text from that page, so the run
   can tell you if your PDF is the wrong revision. Pin questions must name the part and package.
5. Add the file to `question_sets` in `evals/suite.json`.

Run (one run at a time, Ollama running):

    python -m datasheet_agent.evaluate --suite evals/suite.json --model llama3.2

Each datasheet gets its normal results file (rescoring works on it as before) plus one
`..._suite-<name>_<model>.json` with per-datasheet and combined totals.
