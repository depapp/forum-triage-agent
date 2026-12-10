---
title: I hired two 3B models as forum interns. Sentry was their performance review.
published: true
tags: devchallenge, sentrychallenge, ai, python
cover_image: https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/cover.png
---

*This is a submission for the [Sentry Agent Tracing Challenge](https://dev.to/challenges/sentry-2026-12-02)*

## What I Built

I answer questions on the Katalon community forum in my spare time. The hard part is not writing the answer. It is finding the question nobody has replied to yet, and then digging up the old solved thread that already answers it.

That sounded like a job for an intern. I do not have an intern. I have a laptop CPU and two 3B models.

So I built a tiny agent with four tools:

1. `list_latest_topics`: get recent questions with zero replies
2. `get_topic`: read one of them
3. `search_forum`: look for similar topics that already have an accepted solution
4. `save_draft`: write a short reply to a local file

It is read-only. It never posts anything. It writes a draft, I read it, I decide.

The whole thing runs for free on my machine: `qwen2.5:3b` and `llama3.2:3b` through Ollama, CPU only, with Pydantic AI as the harness. Open weights, open source, zero API keys.

Four tools, one job. How hard can it be?

Version 1 saved zero drafts. It also raised zero errors. It just sat there, burned CPU, and reported success, like an intern who spends the day rearranging the desk.

Seven versions later it works. This post is the story of those seven versions, told by the traces.

## Demo

The whole story in 72 seconds, from the first run to the Sentry alert:

{% embed https://youtu.be/9yUCFlfl5Ys %}

And one full run of the final version, then the draft it wrote:

![Terminal recording of the agent calling four tools and saving a draft](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/demo.gif)

## Code

{% github depapp/forum-triage-agent %}

One commit per version, v1 to v7, so you can diff every fix in this post.

## How I Traced My Agent with Sentry

The setup is the Sentry Python SDK with the Pydantic AI integration. This is all of it:

```python
sentry_sdk.init(
    dsn=os.getenv("SENTRY_DSN"),
    traces_sample_rate=1.0,
    release=os.getenv("AGENT_VERSION", "v7"),
    data_collection={"gen_ai": {"inputs": True, "outputs": True}},
    integrations=[PydanticAIIntegration()],
)
sentry_sdk.ai.set_conversation_id(f"triage-{uuid.uuid4().hex[:12]}")
sentry_sdk.set_user({"username": "depapp"})
```

Three small choices paid off later:

- **`release` is the agent version.** Every fix got a new release (v1, v2, ...), so I could group latency and tokens by version instead of guessing which run belonged to which code.
- **Inputs and outputs are recorded.** Every `gen_ai.chat` span shows the exact messages the model received and the exact tool call it sent back. Almost every bug below was found by reading those two tabs.
- **A run without a draft is an error.** The agent can finish "successfully" having done nothing, so I raise my own `NoDraftSaved` exception and send it with `capture_exception`. I added this one late. You will see why.

Each run shows up in Sentry as one `invoke_agent` span, with a `gen_ai.chat` span per model call (model name, tokens in and out) and a `gen_ai.execute_tool` span per tool call (arguments and result size).

![Sentry Agents overview with agent runs and tool calls](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/11-agents-overview.png)

## What the Traces Showed

### 1. How the agent performs

The scoreboard, all read from Sentry spans grouped by release:

| version | runs | avg run time | tokens per run | drafts saved | failed runs |
|---|---|---|---|---|---|
| v1 | 6 | 52.8 s | 2.7K | 0 | 0 |
| v2 | 4 | 5.8 min | 1.5K | 1 | 0 |
| v3 | 8 | 23.7 s | 6.1K | 4 | 4 |
| v4 | 6 | 20.7 s | 4.7K | 6 | 0 |
| v7 | 25 | 32.0 s | 4.6K | 23 | 2 |

**Cost: $0 on every row.** The models are local, so Sentry has no price to multiply by. On this setup the real bill is wall time on a CPU, and tokens are what drive it, so tokens are what I watched.

Now look at the v1 row again. Zero drafts, zero failures. A perfect record of doing nothing. That row is the reason this post exists.

### 2. What went wrong, and 3. how I fixed it

#### Bug 1: the agent that ate 59.62 kB of avatars (v1)

The first trace I opened had three AI spans. The tool span in the middle was the interesting one.

![v1 trace: list_latest_topics returned 59.62 kB](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/02-v1-tool-span-59kb.png)

`list_latest_topics` returned 59.62 kB. Sentry flags it as 267% larger than average. I was handing a 3B model the raw forum JSON: users, avatars, flair, badges, everything.

The next chat span shows what that did. Ollama's default context is 4096 tokens, so the model got about 2K tokens of that blob and the rest was cut off. The Input tab shows what actually arrived: a list of user avatars.

![v1 second chat span: 2.16 minutes, the tool message is forum user metadata](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/03-v1-second-chat-truncated.png)

The model then spent 2.16 minutes writing 866 tokens that carefully describe the JSON fields of a topic that already had 17 posts. Then it stopped, proud of itself. No topic read, no search, no draft.

![v1 transcript: the model summarises JSON metadata](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/04-v1-transcript.png)

**Fix (v2):** return only `topic_id` and `title` for unanswered topics, at most 8 rows. The same tool result went from 59.62 kB to 609 B.

#### Bug 2: 849 tokens, 11.84 minutes (v2)

v2 used fewer tokens and got much, much slower. The trace showed where the time went.

![v2 trace: a chat span with 849 tokens took 11.84 minutes](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/06-v2-ten-minute-hang.png)

One chat span. 772 tokens in, 77 out, 11.84 minutes. Sentry marks it 2984% slower than average, which is a polite way to put it. With 849 tokens the prompt could not be the reason. The time was going to Ollama itself: two models taking turns on one CPU-only machine, with no timeout and no output limit from my side.

**Fix (v3):** a 240 second request timeout and a 400 token output cap. I also added a budget of 1800 characters for every tool result, guards that reject tools called out of order, and the `NoDraftSaved` error, because v1 and v2 had both "passed" while doing nothing.

Average run time went from 5.8 minutes to 23.7 seconds.

#### Bug 3: I said "keywords", so llama sent `keywords` (v3)

With `NoDraftSaved` in place, the dashboard finally turned red. Half of the v3 runs failed, and every one of them was `llama3.2:3b`.

![v3 trace: llama calls search_forum with "keywords" instead of "query"](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/07-v3-llama-broken-tool-call.png)

The Output tab of the chat span has the answer. The model called `search_forum` with `{"keywords": "Katalon licenses team assignment"}`. My tool takes `query`. In other runs it sent `q`, and for `save_draft` it sent `message`, `text` or `draft` instead of `reply`.

Notice what is missing from that trace: there is no `search_forum` tool span at all. Validation rejected the call before my code ran, the model retried with the same wrong name three times, and the run died. Each retry resent the whole conversation, which is why v3 has the highest tokens per run on the scoreboard: 6.1K, most of it wasted.

And the funny part: my system prompt said "search_forum with 2 to 4 keywords". The model read the word in the prompt and used it as the argument name. Honestly, fair.

**Fix (v4):** the tools accept the renamed argument and use the text the model clearly meant. Every v4 run saved a draft.

![v4 trace: llama passes "q" and "draft", the tools accept it, run completes in 15.27 s](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/09-v4-llama-clean-run.png)

#### Bug 4: answering before reading (v4)

v4 had no failed runs. The trace list still showed one error on every single `qwen2.5:3b` run.

![v4 trace: qwen calls save_draft in the same turn as search_forum](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/10-v4-qwen-guard-retry.png)

qwen sent `search_forum` and `save_draft` in the same turn. It wrote the reply before it had seen a single search result. We have all met this person on a forum.

My ordering guard rejected the draft, so nothing bad was saved, but every qwen run paid for one extra model call of about 8 seconds and 1.6K tokens.

**Fix (v5):** the model is only offered the tool for the step it is on. `save_draft` does not exist for it until a search has finished.

#### Bug 5: "I drafted a reply" (it had not), and a fix that made things worse (v5, v6)

![v5 transcript: qwen says it drafted a reply before calling save_draft](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/15-v5-qwen-claims-done-early.png)

With the tool taken away, qwen simply announced it was done. Twice. My prompt ended with "then answer with one sentence naming the topic you drafted a reply for", and the model skipped the work and went straight to the sentence.

My first fix (v6) was to move the plan out of the system prompt and feed the model one step at a time. Sentry showed the regression within minutes: llama stopped calling tools, asked "which topic would you like to tackle first?" to an empty room, and failed 2 of 3 runs. I reverted that part.

**Fix (v7):** keep the plan in the prompt, delete the closing sentence, and make the retry message say what the next step is instead of a generic "call the next tool".

Result for qwen, v4 to v7: every v4 run hit the guard. In v7, 14 of 15 runs are exactly five model calls and four tool calls with no errors, and a clean run costs about 4.5K tokens instead of 5.8K.

![v7 trace: qwen, five model calls, four tool calls, no errors](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/14-v7-qwen-clean-run.png)

### The performance reviews

Every review needs paperwork. These are the final (v7) numbers for each intern, 25 runs in total, all read from Sentry spans.

| | `qwen2.5:3b` | `llama3.2:3b` |
|---|---|---|
| Runs | 15 | 10 |
| Drafts saved | 14 | 9 |
| Runs done in the minimum 5 model calls | 14 | 6 |
| Median run time | 26.3 s | 22.6 s |
| Tokens per run | 4.8K | 4.5K |
| Tokens in a clean run | about 4.4K | about 3.3K |
| Worst run | 7 calls, 8.9K tokens, no draft | 9 calls, 9.4K tokens, draft saved |

**qwen2.5:3b: meets expectations.** Follows the process almost every time. Uses more tokens than its colleague to do the same job. Its one failure was a 62 second argument with a tool about links, which was my fault. Recommended for the role.

**llama3.2:3b: needs improvement.** Fastest and cheapest intern in the office when it follows the plan. In 4 of 10 runs it preferred to write about calling a tool over calling it, and had to be reminded what the next step was. Shows up, gets there in the end, keeps the retry logic employed.

### What is still wrong

I would rather show this than hide it.

- **`llama3.2:3b` is still flaky.** In v7 it finished 9 of 10 runs, but only 6 of them in the clean five model calls. The worst one needed 9 calls and 9.4K tokens because it kept describing tool calls in text instead of making them.
- **A clean trace is not a good answer.** Reading the `save_draft` inputs in Sentry, I found replies with links to forum threads that do not exist. The search tool returns no URLs, so every link was invented.
- **My first fix for that caused qwen's only failed v7 run.** I made `save_draft` reject any reply with a link. qwen resent the same links until it ran out of retries: 7 model calls, 8.9K tokens, no draft. It is the most expensive failure on the board. The tool now quietly strips links instead of arguing with a 3B model.
- **Some drafts are vague.** That is a model size problem, and it is why a human still reads every draft.

## Traces and Screenshots

All of the screenshots above are from my Sentry project. Here is the trace list across versions. The v1 and v2 runs are at the bottom: minutes long, one or two tool calls, no errors reported. Above them are the v3 runs, where failures finally show up in red.

![Sentry trace list showing duration, errors, LLM calls, tool calls and tokens per run](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/08-v4-traces-table.png)

## Closing the loop: a dashboard and an alert

Reading traces one at a time found the bugs. To keep them fixed I built two things in Sentry.

**A dashboard.** Three span queries: agent runs by release and outcome, model calls and tokens by release and model, and tool calls by status. This is where the tables in this post come from, and it is how I check that a new version did not quietly get slower or hungrier.

![Custom Sentry dashboard: runs, tokens and tool calls grouped by release and model](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/17-dashboard.png)

**An alert.** The whole post is about a run that finishes without a draft, so that is now a rule: when an issue with exception type `NoDraftSaved` is created or comes back after being resolved, Sentry notifies me. I resolved the two old `NoDraftSaved` issues before the last 12 runs. All 12 saved a draft, so the alert has stayed quiet. That is the kind of quiet I trust, unlike the v1 kind.

![Sentry alert that fires on the NoDraftSaved exception type](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/18-alert-no-draft.png)

## Bonus

**Conversations.** Every run sets a conversation ID, so each triage run is one row in the Conversations view with its tools, message count and errors.

![Sentry Conversations list](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/13-conversations.png)

The transcript view was the fastest way to understand a bad run. This is one of the worst successful v7 runs: llama writes "get_topic 195388" as plain text, gets the state-aware hint, and then makes the real call. Three times in a row.

![Conversation transcript: llama describes tool calls in text and is corrected each time](https://raw.githubusercontent.com/depapp/forum-triage-agent/main/shots/16-conversation-detail.png)

**Broken tool calls.** `keywords`, `q`, `message`, `text` and `draft` instead of `query` and `reply`. All found in the Output tab of chat spans. None of them were visible in my terminal.

**Wasted tokens.** A 59.62 kB tool result that the model could not even fit. Retries that resent the full history for the same broken call. One extra model call on every qwen run for a draft written too early. One 8.9K token argument about links.

## The one thing I am keeping

My agent's worst version was the one with no errors.

Until I told Sentry what "done" means for this agent, the dashboard was green and the drafts folder was empty. Traces did not just show me slow spans. They showed me that my definition of success was wrong.

If you build agents: decide what "done" looks like, raise an error when it does not happen, and then go read the Input tab. It is humbling in there.
