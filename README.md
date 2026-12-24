# Hardware & Datasheet Troubleshooting Agent

A command-line chat for debugging electronics. Load component datasheets (PDF) and
ask questions like *"What's the max input voltage?"* or *"My 3.3 V rail drops under
load, why?"*. Answers cite the datasheet pages they came from.

**Free to run.** It works with a free AI model on your own PC (through
[Ollama](https://ollama.com)), or with no AI model at all in mock mode. A paid Claude
API backend is optional.

| Backend | Cost | What you get |
| --- | --- | --- |
| `mock` | free, nothing to install | No AI. Searches the datasheets and shows the passages that match your question, with page numbers. |
| `ollama` | free, runs on your PC | A local open model reads the matching passages and answers in plain language, citing pages. |
| `claude` | paid API account | Claude reads the whole PDF, including tables and diagrams. Most accurate. |

The default, `auto`, uses Ollama when it's running and has a model downloaded, and
mock mode otherwise. It never picks the paid backend on its own.

## Setup

Requires Python 3.10 or newer and git.

```bash
git clone https://github.com/Duy2310/hardware-datasheet-agent.git
cd hardware-datasheet-agent
python -m venv .venv
.venv\Scripts\activate          # Windows
source .venv/bin/activate       # Mac / Linux
pip install -e .
```

Try it right away with the built-in demo datasheet (a made-up regulator) in mock mode:

```bash
datasheet-agent --demo
```

### Free local model (Ollama)

1. Install Ollama from https://ollama.com (Windows, Mac or Linux). On Windows and Mac
   it runs in the background after installing.
2. Download a model once:

   ```bash
   ollama pull llama3.1:8b      # about 5 GB; needs 8 GB of RAM or more
   ollama pull llama3.2:3b      # about 2 GB; for PCs with less memory (less accurate)
   ```

3. Run the agent. It finds Ollama by itself:

   ```bash
   datasheet-agent --demo
   datasheet-agent --model llama3.2:3b     # use a different model
   ```

Any chat model from https://ollama.com/library works. If the model you name isn't
downloaded, the agent uses one you have and tells you. Answers take from a few
seconds to a minute, depending on your PC; a graphics card helps a lot.

### Claude (optional, paid)

```bash
pip install -e ".[claude]"
ant auth login        # or set ANTHROPIC_API_KEY
datasheet-agent --backend claude
```

## Use

Put your datasheet PDFs in `datasheets/` (that folder is loaded automatically), or
name them on the command line:

```bash
datasheet-agent                                   # loads ./datasheets/*.pdf
datasheet-agent ~/Downloads/ne555.pdf lm7805.pdf
datasheet-agent ne555.pdf -q "What is pin 5 for?" # one question, then exit
datasheet-agent --backend mock                    # force mock mode
```

In the chat:

| Command | What it does |
| --- | --- |
| `/load <file\|folder\|glob>` | add datasheets mid-conversation |
| `/list` | show what's loaded |
| `/new` | start over |
| `/help`, `/quit` | |

Press Ctrl-C to stop an answer while it's still printing. You can also set
`DATASHEET_AGENT_BACKEND` and `DATASHEET_AGENT_MODEL` instead of passing the options
every time, and `OLLAMA_HOST` if Ollama runs on another machine.

## How it works

**Mock and Ollama** read the text out of each PDF with [pypdf](https://pypi.org/project/pypdf/)
and split it into passages of a few hundred characters, each tagged with its page.
For every question, a keyword search (BM25) picks the best passages. Mock mode shows
them; Ollama gets them as context with the instruction to cite pages like
`[ne555.pdf p.4]`. Page numbers the model makes up (pages it was never shown) are
dropped from the sources list, and the CLI lists the pages the model was given so you
can check them.

**Checked facts.** Small local models misread tables: in a flattened pin table
they may take a number from the wrong package column or from the list of
no-connect pins, and still cite the right page (llama3.2 once said the NE555's RESET
is pin 18; it is pin 4). So code does the parts code is good at
(`src/datasheet_agent/verify.py`):

- It reads the pin-function table and the Absolute Maximum Ratings and
  Recommended Operating Conditions tables from the page text, and gives the model
  the rows a question needs as **checked facts**: pin numbers per package, and
  limits as clean lines such as "Recommended operating condition: VCC Supply
  voltage, NE555: min 4.5 V, max 16 V [ne555.pdf p.4]". The CLI also prints them
  under the answer, so you see them even when the model leaves one out.
- Each passage is labeled with its section heading, so a piece cut from the
  middle of a table still says which table it belongs to.
- The model must answer in three parts: **Datasheet facts** (each with a page
  label), **Reasoning** (its own inferences, marked as such) and **Not verified**.
- After each answer, code checks every pin number against the pin table, every
  value with a unit (`16 V`, `200 mA`) against the pages its sentence cites, and
  every quote against the datasheet text. It also flags lines under "Datasheet
  facts" that cite no page or are really reasoning. The CLI shows ✓ when all match
  and a ⚠ line for each one that doesn't. Statements without a pin number, value
  or quote can't be checked this way, and the CLI says so.

Limits of the free backends:
- Scanned PDFs (images without a text layer) can't be read.
- Tables come out of PDFs as jumbled text, and diagrams are lost. Check important
  values against the datasheet page cited.
- Small local models make more mistakes than Claude. Treat answers as pointers to the
  right page, not as final numbers.

**Claude** gets the PDFs themselves as `document` blocks with citations, prompt
caching and refusal fallback on. See `src/datasheet_agent/claude_backend.py`.

### Code

| File | Purpose |
| --- | --- |
| `src/datasheet_agent/cli.py` | the command-line chat and backend choice |
| `src/datasheet_agent/library.py` | loading PDFs and extracting page text |
| `src/datasheet_agent/search.py` | splitting pages into passages and keyword search |
| `src/datasheet_agent/verify.py` | reading pin and ratings tables, and checking answers against the datasheet |
| `src/datasheet_agent/local.py` | the mock and Ollama backends |
| `src/datasheet_agent/claude_backend.py` | the optional Claude backend |
| `src/datasheet_agent/prompts.py` | system prompts |
| `src/datasheet_agent/demo.py` | the built-in demo datasheet |
| `src/datasheet_agent/evaluate.py` | the accuracy evaluation |
| `evals/ne555.json` | the NE555 question set and answer key |
| `evals/results/` | saved evaluation runs |

## Measuring accuracy

`evals/ne555.json` holds 12 questions about TI's NE555 datasheet with answers
checked by hand: pin numbers (each question names the chip and package), supply
voltage and output current limits, the temperature range, and two questions the
datasheet can't answer. With Ollama running and your copy of the datasheet at
`datasheets/ne555.pdf`:

```bash
python -m datasheet_agent.evaluate --model llama3.2
```

To test several datasheets in one run, list their question sets in
`evals/suite.json` and run `python -m datasheet_agent.evaluate --suite evals/suite.json --model llama3.2`.
Each datasheet has its own PDF and questions (every set must include a question the
datasheet doesn't answer, to test refusal), gets its normal results file, and one
suite file adds per-datasheet and combined totals. A set whose PDF isn't there yet is
skipped and listed, never counted as a pass. See `evals/TEMPLATE.md` to add one.

Useful options: `--only 5` (or `--only pin-reset-fk`) asks just that question;
`--deadline 300` and `--idle-timeout 120` give up on a question that takes longer in
total, or sends nothing for that long; `--num-predict 1024` caps the answer length.
Progress is printed every 10 s. The results file is saved after every question and
on Ctrl-C; timeouts, errors, cut-off and interrupted answers are listed as outcomes
and are not scored.

Run one evaluation at a time: two runs against the same Ollama change llama3.2's
answers even at temperature 0 (the overlapping runs of 2026-12-20 22:53 and 22:54
differed on 8 of 12 questions), so a second run refuses to start until the first ends.
When an answer pastes the datasheet excerpts under "Datasheet facts" (5 or more
lines without a page label), the question is asked once more with a short note;
the first answer and its scores are saved under `first_attempt`, and the summary
lists the questions that were asked again. The chat does the same.

It first checks that your PDF has the answer key's values on the expected pages,
then asks each question on its own and scores the answer on five separate criteria:

| Criterion | Passes when |
| --- | --- |
| Correct value | the expected pin number or value is under "Datasheet facts" |
| Right page cited | that fact cites the page the value is on |
| No ⚠ warnings | the verification checks found nothing (this alone doesn't prove the answer right) |
| No wrong claims | nothing outside "Not verified" contradicts the answer key, even when the right value is there too |
| Admits unknowns | for unanswerable questions, the model says so under "Not verified" and invents nothing |

When nothing checkable is found (no pin or value claim for "No wrong claims", no
pin number, value or quote for "No ⚠ warnings"), the result is **unverified**,
counted apart and never as a pass. Only the model's own text is scored; the checked facts that code prints under each
answer are saved but not counted. Each run writes a file to `evals/results/` with
every answer, the scores, the model and its Ollama digest, the code commit and the
settings, so runs of different models and code versions can be compared. When the scoring
rules change, score saved runs again before comparing them with a new one; this
writes a labeled copy to a `rescored/` folder, named `-verification-rerun` when the
PDF was there to check the answers again or `-warnings-as-saved` when it wasn't, and
never changes the original:

```bash
python -m datasheet_agent.evaluate --rescore evals/results/<file>.json
``` The scorer
looks for patterns in the text, so read the saved answers when a score looks off.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests need no model, API key or network: Ollama is replaced by a small fake
server that speaks its HTTP API, and Claude by a fake client. Tests that need a
real datasheet layout use `tests/data/kt7210_page*.txt`, made-up pages for a
fictional timer that come out of a PDF as jumbled as a real 555 datasheet does.
These tests check the code, not model accuracy.
