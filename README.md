# agent-runtime

A from-scratch agent runtime, built to learn the hard parts of AI engineering the
way they actually get asked about in interviews: how an agent *loop* works, how
state is persisted and resumed, how failures are retried and dead-lettered, and
how the whole thing is observed.

This is a **learning capstone**, not a product. Each stage is built by hand first,
then (optionally) compared against a framework. The goal is to be able to say "I
built durable, resumable, observable agent execution" and actually mean it.

## Why build it this way

The senior AI-platform job descriptions are ~80% distributed-systems engineering
with a thin LLM layer on top. The vocabulary that shows up over and over:

- agent loop / orchestration
- durable execution, state checkpointing, resume-after-crash
- retries with backoff + jitter, dead-letter queues, idempotency
- structured logging + tracing

This repo builds each of those by hand, one stage at a time.

## Roadmap

| Stage | What you build | Concept it teaches |
|------|----------------|--------------------|
| **1** ✅ | Raw agent loop (`agent.py`) | The loop frameworks hide: call model → run tools → feed results back → repeat |
| 2 | Checkpoint loop state to SQLite | Durable/resumable execution |
| 3 | Retry + backoff + dead-letter for tool calls | Resilience patterns |
| 4 | Structured logging + a trace per run | Observability |
| 5 | Eval harness (does it actually succeed across N cases?) | The thing real AI teams screen for |

Stage 1 is here. The rest get added as you go.

## Stage 1 — the raw loop

`agent.py` is a hand-written agentic loop. No `langgraph`, no `crewai`, no
SDK tool-runner. Just: build the request, read `stop_reason`, execute any
`tool_use` blocks yourself, append the results, loop. Read the comments top to
bottom — they explain *why* each step exists, because that "why" is what a
framework hides from you.

Tools included (all local, all safe):

- `calculator` — evaluate an arithmetic expression (no side effects)
- `save_note` / `read_note` — write/read a text file in `./notes/` (a tool *with*
  side effects, which matters later when we add idempotency and retries)

### Run it

```bash
cd agent-runtime
python -m venv .venv
.venv\Scripts\activate         # Windows PowerShell:  .venv\Scripts\Activate.ps1
pip install -r requirements.txt

# set your key (get one at https://console.anthropic.com/ )
set ANTHROPIC_API_KEY=sk-ant-...        # PowerShell:  $env:ANTHROPIC_API_KEY="sk-ant-..."

python agent.py "What is 23457 * 1.085? Save the answer as a note called tax."
python agent.py "Read my note called tax and tell me what it says."
```

## Things to try once it runs (these are the lessons)

1. Add a new tool (e.g. `list_notes`) and watch the model start using it with no
   other code changes — that's the power of the tool schema.
2. Make `calculator` raise an exception and see how the loop surfaces it back to
   the model via `is_error`. Then ask: what *should* happen on a flaky tool?
   (That question is Stage 3.)
3. Kill the process mid-run. Notice you lose everything. (That's Stage 2.)
