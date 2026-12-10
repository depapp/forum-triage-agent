# forum-triage-agent

A small agent that reads unanswered questions on the Katalon community forum, looks for similar solved topics, and writes a draft reply to `./drafts`. It is read-only. Nothing is ever posted to the forum.

It runs on local open-weight models through Ollama (`qwen2.5:3b`, `llama3.2:3b`) with Pydantic AI, and every run is traced with Sentry Agent Tracing: model calls, tool calls, token usage and Conversations.

Built for the DEV x Sentry Agent Tracing Challenge. The git history is the debugging story, one commit per version (v1 to v7).

![demo](shots/demo.gif)

## Run it

```sh
ollama pull qwen2.5:3b
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cp .env.example .env   # add your Sentry DSN
set -a; . ./.env; set +a
.venv/bin/python agent.py --model qwen2.5:3b
```

`./run_batch.sh v7 4` runs both models four times and tags the traces with release `v7`.

## What the traces showed

| version | change | what Sentry showed next |
|---|---|---|
| v1 | naive tools, raw forum JSON | 59.62 kB tool result, context truncated, model summarised JSON metadata |
| v2 | slim topic list | one chat span of 11.84 min, runs stop after one tool |
| v3 | result budget, ordering guards, `NoDraftSaved` error | broken tool calls: `keywords` / `q` instead of `query` |
| v4 | accept renamed arguments | qwen calls `save_draft` in the same turn as `search_forum` |
| v5 | offer each tool only at its step | qwen claims "I drafted a reply" before drafting |
| v6 | move the plan out of the system prompt | regression, llama stops calling tools |
| v7 | plan back in the prompt, state-aware retry hint | qwen 4/4 clean runs, llama 3/4 |

Screenshots of each trace are in `shots/`.
