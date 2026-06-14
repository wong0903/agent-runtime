"""
Stage 1: the raw agent loop, by hand.

This file is the whole point of the capstone's first week. A framework like
LangGraph or the SDK's tool-runner would collapse everything below into one call.
Build it yourself once and you'll understand exactly what those abstractions are
doing — and, crucially, when NOT to use them.

The agent loop, in one sentence:
    Send the conversation to the model. If it asks to use tools, run them, append
    the results, and send the whole conversation again. Repeat until it stops
    asking for tools.

That's it. Everything else (durability, retries, tracing) is built ON TOP of this
loop in later stages.
"""

import os
import sys

import anthropic

from tools import IMPLEMENTATIONS, TOOL_SCHEMAS

MODEL = "claude-opus-4-8"

# A safety rail so a misbehaving loop can't spin forever calling tools. Real
# runtimes generalise this into a token/step "budget" — another JD bullet.
MAX_STEPS = 10

SYSTEM_PROMPT = (
    "You are a small assistant with a few local tools. "
    "Use the calculator for any arithmetic, and the note tools to store and recall text. "
    "When you've answered the user's request, stop."
)


def run_tool(name: str, tool_input: dict) -> tuple[str, bool]:
    """Execute one tool the model asked for.

    Returns (result_text, is_error). We translate exceptions into an error STRING
    rather than letting them crash the process — that way the model gets to see
    the failure and adapt, exactly like a person would after a command errored.
    """
    impl = IMPLEMENTATIONS.get(name)
    if impl is None:
        # The model hallucinated a tool that doesn't exist. Tell it so.
        return f"Unknown tool: {name}", True
    try:
        return impl(**tool_input), False
    except Exception as exc:  # noqa: BLE001 — we deliberately surface ALL failures to the model
        return f"{type(exc).__name__}: {exc}", True


def run(user_request: str) -> str:
    client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment

    # The API is STATELESS: it remembers nothing between calls. WE own the
    # conversation. Every loop iteration sends the entire history back. This list
    # growing turn by turn is the agent's "state" — and noticing that it lives
    # only in memory right now is the motivation for Stage 2 (checkpointing).
    messages = [{"role": "user", "content": user_request}]

    for step in range(1, MAX_STEPS + 1):
        response = client.messages.create(
            model=MODEL,
            max_tokens=4096,
            system=SYSTEM_PROMPT,
            tools=TOOL_SCHEMAS,
            messages=messages,
        )

        # --- Why did the model stop? -------------------------------------- #
        # `stop_reason` is the steering wheel of the whole loop.
        #   end_turn  -> it's done; return the answer.
        #   tool_use  -> it wants us to run one or more tools, then continue.
        #   refusal   -> it declined for safety; content may be empty, so we must
        #                check this BEFORE trying to read response.content.
        if response.stop_reason == "refusal":
            return "[The model refused this request for safety reasons.]"

        # Print any text the model produced this turn (its "thinking out loud").
        for block in response.content:
            if block.type == "text":
                print(f"\n[model] {block.text}")

        if response.stop_reason != "tool_use":
            # No tools requested -> the model is finished. Pull out the final text.
            final = " ".join(b.text for b in response.content if b.type == "text")
            return final.strip()

        # --- The model asked for tools. Run them and feed results back. ---- #
        # Step 1: append the model's turn (including its tool_use blocks) to the
        # history VERBATIM. The API requires every tool_use to be answered by a
        # matching tool_result on the next turn, so we must keep these blocks.
        messages.append({"role": "assistant", "content": response.content})

        # Step 2: execute each requested tool and collect a tool_result for each.
        tool_results = []
        for block in response.content:
            if block.type != "tool_use":
                continue
            print(f"[tool ] {block.name}({block.input})")
            result_text, is_error = run_tool(block.name, block.input)
            print(f"[result] {result_text}")
            tool_results.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.id,  # MUST match the tool_use block's id
                    "content": result_text,
                    "is_error": is_error,
                }
            )

        # Step 3: send all tool results back as a single user turn, then loop.
        messages.append({"role": "user", "content": tool_results})

    return f"[Stopped after {MAX_STEPS} steps without finishing — possible loop.]"


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first (see .env.example).")

    request = " ".join(sys.argv[1:]) or "What is 19 * 23, and save the answer as a note called demo?"
    print(f"[user ] {request}")
    answer = run(request)
    print(f"\n[final] {answer}")


if __name__ == "__main__":
    main()
