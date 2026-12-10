"""Forum triage agent: finds unanswered Katalon forum questions and drafts replies.

Read-only against the forum. Drafts are written to ./drafts, nothing is posted.
"""
import argparse
import asyncio
import html
import json
import os
import pathlib
import re
import uuid
from dataclasses import dataclass, field

import httpx
import sentry_sdk
import sentry_sdk.ai
from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.settings import ModelSettings
from sentry_sdk.integrations.pydantic_ai import PydanticAIIntegration

FORUM = "https://forum.katalon.com"
DRAFTS = pathlib.Path(__file__).parent / "drafts"
HEADERS = {"User-Agent": "forum-triage-agent (read-only)"}
# Ollama's default context window is 4096 tokens. Every tool result must fit
# next to the system prompt and the earlier turns, so each one gets a budget.
TOOL_RESULT_BUDGET = 1800  # characters, roughly 450 tokens

SYSTEM_PROMPT = (
    "You triage the Katalon community forum on your own, nobody will answer questions. "
    "Work in strict order, one tool call per turn:\n"
    "1) list_latest_topics\n"
    "2) get_topic for ONE topic from that list\n"
    "3) search_forum with 2 to 4 keywords from the question\n"
    "4) save_draft with a short, practical reply based only on what the tools returned\n"
    "Never describe a tool call in text. Call the tool."
)


def next_step(state: "RunState") -> str:
    """What to tell a model that answered in text before the draft was saved."""
    if not state.listed:
        return "Next step: call list_latest_topics."
    if not state.read:
        return "Next step: call get_topic for ONE topic_id from the list."
    if not state.searched:
        return "Next step: call search_forum with 2 to 4 keywords from the question."
    if not state.saved:
        return (
            "Next step: call save_draft with a 3 to 6 sentence reply to the question, "
            "using only facts from the search results. If they do not answer it, "
            "ask the poster for the missing details instead of guessing."
        )
    return "The draft is saved. Answer with one sentence naming the topic."


class NoDraftSaved(Exception):
    """The run ended without a saved draft."""


@dataclass
class RunState:
    listed: set[int] = field(default_factory=set)
    read: set[int] = field(default_factory=set)
    searched: bool = False
    saved: str | None = None


def text_of(cooked: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", cooked))).strip()


def longest_text(args: dict) -> str | None:
    """Small models rename arguments (q, text, message). Take the text they meant."""
    texts = [v for v in args.values() if isinstance(v, str) and not v.isdigit()]
    return max(texts, key=len) if texts else None


def fit(payload) -> str:
    out = json.dumps(payload, ensure_ascii=False)
    print(f"  tool result: {len(out)} chars")
    return out if len(out) <= TOOL_RESULT_BUDGET else out[:TOOL_RESULT_BUDGET] + "...[cut]"


def only_when(ready):
    """Offer a tool to the model only once the run has reached its step."""

    async def prepare(ctx: RunContext[RunState], tool_def):
        return tool_def if ready(ctx.deps) else None

    return prepare


def build_agent(model_name: str) -> Agent[RunState, str]:
    model = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(
            base_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/v1"),
            api_key="ollama",
        ),
    )
    agent = Agent(
        model,
        name="Forum Triage Agent",
        deps_type=RunState,
        system_prompt=SYSTEM_PROMPT,
        retries=3,
        model_settings=ModelSettings(
            parallel_tool_calls=False, temperature=0.2, max_tokens=400, timeout=240
        ),
    )

    @agent.tool(prepare=only_when(lambda s: not s.listed))
    async def list_latest_topics(ctx: RunContext[RunState]) -> str:
        """List recent forum questions that nobody has replied to yet."""
        print("-> list_latest_topics", str("")[:90])
        async with httpx.AsyncClient(headers=HEADERS, timeout=30) as c:
            r = await c.get(f"{FORUM}/latest.json", params={"order": "created"})
            r.raise_for_status()
        rows = [
            {"topic_id": t["id"], "title": t["title"]}
            for t in r.json()["topic_list"]["topics"]
            if t["posts_count"] == 1 and not t.get("pinned") and not t.get("closed")
        ][:8]
        ctx.deps.listed = {row["topic_id"] for row in rows}
        return fit(rows)

    @agent.tool(prepare=only_when(lambda s: s.listed and not s.read))
    async def get_topic(ctx: RunContext[RunState], topic_id: int) -> str:
        """Read the question text of a topic returned by list_latest_topics."""
        print("-> get_topic", str(topic_id)[:90])
        if topic_id not in ctx.deps.listed:
            raise ModelRetry(
                f"{topic_id} is not in the list. Use a topic_id from list_latest_topics: "
                f"{sorted(ctx.deps.listed) or 'call list_latest_topics first'}"
            )
        async with httpx.AsyncClient(headers=HEADERS, timeout=30) as c:
            r = await c.get(f"{FORUM}/t/{topic_id}.json")
            r.raise_for_status()
        data = r.json()
        ctx.deps.read.add(topic_id)
        return fit(
            {
                "topic_id": topic_id,
                "title": data["title"],
                "question": text_of(data["post_stream"]["posts"][0]["cooked"])[:1400],
            }
        )

    @agent.tool(prepare=only_when(lambda s: s.read and not s.saved))
    async def search_forum(
        ctx: RunContext[RunState],
        query: str | None = None,
        **other: str,
    ) -> str:
        """Search the forum for similar topics that already have an accepted solution."""
        print("-> search_forum", str(query or other)[:90])
        query = query or longest_text(other)
        if not query:
            raise ModelRetry('Pass the keywords as {"query": "..."}.')
        if not ctx.deps.read:
            raise ModelRetry("Read the question with get_topic before searching.")
        async with httpx.AsyncClient(headers=HEADERS, timeout=30) as c:
            r = await c.get(f"{FORUM}/search.json", params={"q": f"{query} status:solved"})
            r.raise_for_status()
        data = r.json()
        titles = {t["id"]: t["title"] for t in data.get("topics", [])}
        hits = [
            {"title": titles.get(p["topic_id"], ""), "excerpt": text_of(p.get("blurb", ""))[:300]}
            for p in data.get("posts", [])[:4]
        ]
        ctx.deps.searched = True
        return fit(hits or [{"note": "no solved topics matched, try fewer keywords"}])

    @agent.tool(prepare=only_when(lambda s: s.searched and not s.saved))
    def save_draft(
        ctx: RunContext[RunState],
        reply: str | None = None,
        topic_id: int | None = None,
        **other: str,
    ) -> str:
        """Save a draft reply for the topic you read. Nothing is posted to the forum."""
        print("-> save_draft", str((reply or other))[:90])
        reply = reply or longest_text(other)
        if not reply:
            raise ModelRetry('Pass the reply text as {"reply": "..."}.')
        if topic_id is None and len(ctx.deps.read) == 1:
            topic_id = next(iter(ctx.deps.read))
        if topic_id not in ctx.deps.read:
            raise ModelRetry(
                f"You have not read topic {topic_id}. Topics read so far: "
                f"{sorted(ctx.deps.read) or 'none, call get_topic first'}"
            )
        if not ctx.deps.searched:
            raise ModelRetry("Call search_forum before drafting.")
        # The tools return no URLs, so any link in the reply is invented. Drop them.
        reply = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", reply)
        reply = re.sub(r"\(?https?://\S+", "", reply)
        if len(reply.strip()) < 80:
            raise ModelRetry("The reply is too short to help. Write 3 to 6 sentences.")
        DRAFTS.mkdir(exist_ok=True)
        path = DRAFTS / f"{topic_id}.md"
        path.write_text(reply.strip() + "\n")
        ctx.deps.saved = path.name
        return f"saved {path.name}. Done. Reply with the topic title and stop."

    @agent.output_validator
    def must_have_draft(ctx: RunContext[RunState], output: str) -> str:
        if ctx.deps.saved is None:
            raise ModelRetry(f"No draft is saved yet. {next_step(ctx.deps)}")
        return output

    return agent


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.getenv("MODEL", "qwen2.5:3b"))
    p.add_argument("--prompt", default="Triage the forum now.")
    args = p.parse_args()

    sentry_sdk.init(
        dsn=os.getenv("SENTRY_DSN"),
        traces_sample_rate=1.0,
        environment=os.getenv("SENTRY_ENVIRONMENT", "dev"),
        release=os.getenv("AGENT_VERSION", "v7"),
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[PydanticAIIntegration()],
    )
    sentry_sdk.ai.set_conversation_id(f"triage-{uuid.uuid4().hex[:12]}")
    sentry_sdk.set_user({"username": "depapp"})
    sentry_sdk.set_tag("agent.model", args.model)

    agent = build_agent(args.model)
    state = RunState()
    try:
        result = await agent.run(args.prompt, deps=state)
        print(json.dumps(result.usage.__dict__, default=str))
    except Exception as exc:
        sentry_sdk.capture_exception(exc)
        print(f"run failed: {type(exc).__name__}: {exc}")
    finally:
        # A run that "succeeds" without a draft is still a failure. Say so in Sentry.
        if state.saved is None:
            sentry_sdk.capture_exception(NoDraftSaved(f"{args.model} finished without a draft"))
        print("draft:", state.saved)
        sentry_sdk.flush(10)


if __name__ == "__main__":
    asyncio.run(main())
