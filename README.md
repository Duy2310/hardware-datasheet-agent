# Hardware & Datasheet Troubleshooting Agent

A command-line chat for debugging electronics. Load component datasheets (PDF) and
ask questions like *"What's the max input voltage of the LM7805?"* or *"My NE555
output is stuck high, what should I check?"*. Answers come from Claude (Opus 5.5),
which reads the PDFs directly, including tables and diagrams. Each answer cites the
datasheet pages it used.

```
you› What's the dropout voltage, and does it change with load current?

The LM7805 needs about 2 V of headroom: dropout is typically 2.0 V at 1 A [1].
It drops at lighter loads ... [2]

Sources:
  [1] lm7805.pdf, p. 6
  [2] lm7805.pdf, pp. 12-13
```

## Setup

Requires Python 3.10 or newer.

```bash
git clone <this repo> && cd hardware-datasheet-agent
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e .
```

Sign in to the Claude API (a [Claude Console](https://platform.claude.com) account,
separate from a claude.ai subscription):

```bash
ant auth login        # or: export ANTHROPIC_API_KEY=sk-ant-...
```

## Use

Put your datasheet PDFs in `datasheets/` (that folder is loaded automatically), or
name them on the command line:

```bash
datasheet-agent                                   # loads ./datasheets/*.pdf
datasheet-agent ~/Downloads/ne555.pdf lm7805.pdf
datasheet-agent ne555.pdf -q "What is pin 5 for?" # one question, then exit
datasheet-agent --effort medium                   # faster and cheaper answers
```

In the chat:

| Command | What it does |
| --- | --- |
| `/load <file\|folder\|glob>` | add datasheets mid-conversation |
| `/list` | show what's loaded |
| `/new` | start over |
| `/help`, `/quit` | |

Press Ctrl-C to stop an answer while it's still printing.

## How it works

- Each PDF is sent once, as a `document` block with **citations** turned on, so
  answers point to page numbers. Later turns send only the new question; the PDFs
  stay in the conversation history.
- **Prompt caching** is on, so follow-up questions about the same datasheets cost
  about a tenth of the first one for the PDF part.
- Answers stream as they're written, with adaptive thinking at `high` effort by
  default (`--effort low|medium|high|xhigh|max`).
- **Refusal fallback** is on (`fallbacks: "default"`). If a safety classifier
  declines a question, for example one about a part's power stage misread as
  something harmful, the API retries it on a fallback model, and the CLI says
  which model answered.
- A request can carry about 32 MB, so the loaded PDFs are capped at 22 MB in
  total (base64 makes them larger on the wire) and 600 pages. For bigger manuals,
  split out the chapters you need.

The code is in `src/datasheet_agent/`: `library.py` loads the PDFs, `session.py`
handles the conversation and API calls, `prompts.py` holds the system prompt, and
`cli.py` is the command-line interface.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

The tests use a fake client, so they need no API key and cost nothing.

## Costs

Each question is billed by the Claude API: about $4 per million input tokens and
$20 per million output tokens on Opus 5.5. A datasheet page is roughly 1,500 to
3,000 tokens, so the first question about a 30-page datasheet costs around $0.20
to $0.40. Follow-up questions are much cheaper while the cache is warm (5 minutes).
