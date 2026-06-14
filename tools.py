"""
The tool layer.

An "agent" is just an LLM that can ask your code to do things. Each tool is two
parts that must stay in sync:

  1. A SCHEMA (name + description + JSON Schema for inputs) that we send to the
     model. The model reads ONLY this — the description is how it decides when to
     call the tool, so write it like documentation for the model.

  2. An IMPLEMENTATION (a plain Python function) that your harness runs when the
     model asks for that tool. The model never runs your code; it only emits a
     request, and you decide whether/how to honour it.

Keeping the schema and the implementation together in one file is a deliberate
habit: drift between "what the model thinks the tool does" and "what it actually
does" is one of the most common agent bugs.
"""

import ast
import operator
from pathlib import Path

# Notes live in a dedicated directory so a buggy/hostile path can't escape it.
NOTES_DIR = Path(__file__).parent / "notes"


# --------------------------------------------------------------------------- #
# Tool 1: calculator  (pure function, no side effects)
# --------------------------------------------------------------------------- #

# We do NOT use eval() — eval on model-provided text is a remote-code-execution
# hole. Instead we walk a parsed AST and only allow arithmetic nodes. This is a
# tiny taste of "the model's output is untrusted input", which is a real part of
# the security bullet on those job descriptions.
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression like '23457 * 1.085'."""
    tree = ast.parse(expression, mode="eval")
    return str(_safe_eval(tree.body))


# --------------------------------------------------------------------------- #
# Tool 2 + 3: save_note / read_note  (side effects — matters for Stage 3)
# --------------------------------------------------------------------------- #

def _note_path(name: str) -> Path:
    # Strip the name down to a safe filename. Never trust the model to stay in
    # the directory you intended.
    safe = "".join(c for c in name if c.isalnum() or c in ("-", "_")).strip()
    if not safe:
        raise ValueError("invalid note name")
    return NOTES_DIR / f"{safe}.txt"


def save_note(name: str, content: str) -> str:
    """Write a note to disk. This is a tool WITH side effects: running it twice
    is not the same as running it once unless we design for that (idempotency —
    a Stage 3 topic)."""
    NOTES_DIR.mkdir(exist_ok=True)
    path = _note_path(name)
    path.write_text(content, encoding="utf-8")
    return f"Saved note '{name}' ({len(content)} chars)."


def read_note(name: str) -> str:
    """Read a previously saved note."""
    path = _note_path(name)
    if not path.exists():
        # We RETURN an error string rather than raising. The loop turns this into
        # a tool_result with is_error=True so the model can recover (e.g. tell the
        # user the note doesn't exist) instead of the whole run crashing.
        raise FileNotFoundError(f"No note named '{name}'.")
    return path.read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# The registry: schemas (sent to the model) + implementations (run by us)
# --------------------------------------------------------------------------- #

# This is what gets passed to the API as `tools=`. The model sees these and only
# these. Adding a new tool here — schema + a matching entry in IMPLEMENTATIONS —
# is the ONLY change needed for the agent to start using it.
TOOL_SCHEMAS = [
    {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression (+, -, *, /, **, %). "
        "Use this for any math instead of computing it yourself.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression, e.g. '23457 * 1.085'.",
                }
            },
            "required": ["expression"],
        },
    },
    {
        "name": "save_note",
        "description": "Save a short text note to disk under a given name so it can be read back later.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "A short identifier for the note."},
                "content": {"type": "string", "description": "The text to store."},
            },
            "required": ["name", "content"],
        },
    },
    {
        "name": "read_note",
        "description": "Read back a note previously saved with save_note, by its name.",
        "input_schema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "The name the note was saved under."},
            },
            "required": ["name"],
        },
    },
]

# Maps a tool name to the function that implements it. The loop looks the tool up
# here when the model asks for it.
IMPLEMENTATIONS = {
    "calculator": calculator,
    "save_note": save_note,
    "read_note": read_note,
}
