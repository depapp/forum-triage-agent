"""Forum triage agent: finds unanswered Katalon forum questions and drafts replies.

Read-only against the forum. Drafts are written to ./drafts, nothing is posted.
"""
import argparse
import asyncio
import json
import os
import pathlib
import uuid

import httpx
import sentry_sdk
import sentry_sdk.ai
from pydantic_ai import Agent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider
from sentry_sdk.integrations.pydantic_ai import PydanticAIIntegration

FORUM = "https://forum.katalon.com"
DRAFTS = pathlib.Path(__file__).parent / "drafts"
HEADERS = {"User-Agent": "forum-triage-agent (read-only)"}

SYSTEM_PROMPT = (
    "You triage the Katalon community forum. "
    "1) Call list_latest_topics to see recent topics. "
    "2) Pick ONE technical question that has no replies yet. "
    "3) Call get_topic to read it. "
    "4) Call search_forum to find similar solved topics. "
    "5) Call save_draft with a short, practical reply. "
    "Finish with one sentence saying which topic you drafted a reply for."
)


def build_agent(model_name: str) -> Agent:
    model = OpenAIChatModel(
        model_name,
        provider=OpenAIProvider(
            base_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/v1"),
            api_key="ollama",
        ),
    )
    agent = Agent(model, name="Forum Triage Agent", system_prompt=SYSTEM_PROMPT)

    @agent.tool_plain
    async def list_latest_topics() -> str:
        """List the most recent topics on the forum."""
        async with httpx.AsyncClient(headers=HEADERS, timeout=30) as c:
            r = await c.get(f"{FORUM}/latest.json", params={"order": "created"})
            r.raise_for_status()
            topics = r.json()["topic_list"]["topics"]
            rows = [
                {"id": t["id"], "title": t["title"], "replies": t["posts_count"] - 1,
                 "solved": t.get("has_accepted_answer", False)}
                for t in topics
                if not t.get("pinned") and not t.get("closed")
            ]
            return json.dumps(rows[:15])

    @agent.tool_plain
    async def get_topic(topic_id: int) -> str:
        """Read a topic and its posts."""
        async with httpx.AsyncClient(headers=HEADERS, timeout=30) as c:
            r = await c.get(f"{FORUM}/t/{topic_id}.json")
            r.raise_for_status()
            return r.text

    @agent.tool_plain
    async def search_forum(query: str) -> str:
        """Search the forum for similar topics that already have a solution."""
        async with httpx.AsyncClient(headers=HEADERS, timeout=30) as c:
            r = await c.get(f"{FORUM}/search.json", params={"q": f"{query} status:solved"})
            r.raise_for_status()
            return r.text

    @agent.tool_plain
    def save_draft(topic_id: int, reply: str) -> str:
        """Save a draft reply for a topic. Nothing is posted to the forum."""
        DRAFTS.mkdir(exist_ok=True)
        path = DRAFTS / f"{topic_id}.md"
        path.write_text(reply)
        return f"saved {path.name} ({len(reply)} chars)"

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
        release=os.getenv("AGENT_VERSION", "v1"),
        data_collection={"gen_ai": {"inputs": True, "outputs": True}},
        integrations=[PydanticAIIntegration()],
    )
    sentry_sdk.ai.set_conversation_id(f"triage-{uuid.uuid4().hex[:12]}")
    sentry_sdk.set_user({"username": "depapp"})

    agent = build_agent(args.model)
    try:
        result = await agent.run(args.prompt)
        print(result.output)
        print(json.dumps(result.usage.__dict__, default=str))
    finally:
        sentry_sdk.flush(10)


if __name__ == "__main__":
    asyncio.run(main())
