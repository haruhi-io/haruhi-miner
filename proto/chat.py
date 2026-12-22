"""What a job's prompt and answer are (docs/BUILDERS.md).

A chat job's prompt is one canonical JSON document: the messages, and the
request's `tools`, `tool_choice` and `response_format` when it has them.
`prompt_sha256` covers it, sealed prompts encrypt it, and the chain only ever
sees its hash. An embedding job's prompt lists its inputs the same way.

Everything that builds, reads or checks a prompt goes through here: the
gateway, the wallet, the miner (which hands the messages to the model's own
chat template) and the judge. So a replay on another machine sees exactly the
same messages, and a spot check replays exactly the same tokens.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

CHAT_FORMAT = "haruhi.chat.v1"
EMBED_FORMAT = "haruhi.embed.v1"
ROLES = ("system", "user", "assistant", "tool")
DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant on the PoUW mineable network."

MAX_MESSAGES = 512
MAX_TOOLS = 64
MAX_TOOL_CALLS = 16
MAX_SCHEMA_CHARS = 32_768
MAX_EMBED_INPUTS = 64
MAX_EMBED_INPUT_CHARS = 32_768
_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
# How a model writes tool calls (the registry's `tool_format`).
TOOL_FORMATS = ("hermes", "harmony")

# The grammar a JSON-mode job is sampled under (docs/BUILDERS.md "Phase 2").
# Pinned here, not generated: a checker whose grammar allowed one token more or
# less than the miner's would report an honest miner. Same text as llama.cpp's
# json.gbnf, with whitespace limited so a model can't pad forever.
JSON_GBNF = r"""
root   ::= object
value  ::= object | array | string | number | ("true" | "false" | "null") ws

object ::=
  "{" ws (
            string ":" ws value
    ("," ws string ":" ws value)*
  )? "}" ws

array  ::=
  "[" ws (
            value
    ("," ws value)*
  )? "]" ws

string ::=
  "\"" (
    [^"\\\x7F\x00-\x1F] |
    "\\" (["\\bfnrt] | "u" [0-9a-fA-F]{4})
  )* "\"" ws

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws

ws ::= | " " | "\n" [ \t]{0,20}
"""


class ChatError(ValueError):
    """A request this network can't express as a job (or a prompt that isn't one)."""


def canonical(obj: Any) -> str:
    """The one serialisation every party hashes: sorted keys, no spaces, UTF-8."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


# ------------------------------------------------------------------ requests


def _plain(m: Any) -> dict[str, Any]:
    if isinstance(m, dict):
        return m
    dump = getattr(m, "model_dump", None)
    if dump is None:
        raise ChatError("each message must be an object")
    return dump(exclude_none=True)


def _arguments(raw: Any) -> str:
    """Tool call arguments as the canonical JSON text of an object."""
    if isinstance(raw, dict):
        return canonical(raw)
    if not isinstance(raw, str):
        raise ChatError("tool call arguments must be a JSON object or its text")
    try:
        parsed = json.loads(raw) if raw.strip() else {}
    except ValueError:
        raise ChatError("tool call arguments are not valid JSON") from None
    if not isinstance(parsed, dict):
        raise ChatError("tool call arguments must be a JSON object")
    return canonical(parsed)


def normalize_messages(messages: Iterable[Any]) -> list[dict[str, Any]]:
    """Messages in the one shape a prompt holds, or ChatError."""
    out: list[dict[str, Any]] = []
    for raw in messages:
        m = _plain(raw)
        role = m.get("role")
        if role not in ROLES:
            raise ChatError(f"message role {role!r} is not supported ({', '.join(ROLES)})")
        content = m.get("content")
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ChatError("message content must be text")
        msg: dict[str, Any] = {"role": role, "content": content}
        calls = m.get("tool_calls")
        if calls:
            if role != "assistant":
                raise ChatError("only assistant messages carry tool_calls")
            if not isinstance(calls, list) or len(calls) > MAX_TOOL_CALLS:
                raise ChatError(f"tool_calls must be a list of at most {MAX_TOOL_CALLS}")
            norm = []
            for c in calls:
                c = _plain(c)
                fn = c.get("function") if isinstance(c.get("function"), dict) else c
                name, cid = fn.get("name"), c.get("id", "")
                if not isinstance(name, str) or not _NAME.match(name):
                    raise ChatError("a tool call needs a function name of letters, digits, _ or -")
                if not isinstance(cid, str) or len(cid) > 128:
                    raise ChatError("a tool call id must be text of at most 128 characters")
                norm.append({"id": cid, "type": "function",
                             "function": {"name": name, "arguments": _arguments(fn.get("arguments", "{}"))}})
            msg["tool_calls"] = norm
        if role == "tool":
            cid = m.get("tool_call_id")
            if not isinstance(cid, str) or not cid or len(cid) > 128:
                raise ChatError("a tool message needs the tool_call_id it answers")
            msg["tool_call_id"] = cid
        name = m.get("name")
        if name is not None and role == "tool":
            if not isinstance(name, str) or not _NAME.match(name):
                raise ChatError("a tool message's name must be a function name")
            msg["name"] = name
        out.append(msg)
    if not out:
        raise ChatError("messages is empty")
    if len(out) > MAX_MESSAGES:
        raise ChatError(f"at most {MAX_MESSAGES} messages")
    return out


def normalize_tools(tools: Any) -> list[dict[str, Any]]:
    """OpenAI function tools in the shape a prompt holds ([] for none)."""
    if tools in (None, []):
        return []
    if not isinstance(tools, list) or len(tools) > MAX_TOOLS:
        raise ChatError(f"tools must be a list of at most {MAX_TOOLS}")
    out, names = [], set()
    for t in tools:
        t = _plain(t)
        if t.get("type", "function") != "function" or not isinstance(t.get("function"), dict):
            raise ChatError("only function tools are supported")
        fn = t["function"]
        name = fn.get("name")
        if not isinstance(name, str) or not _NAME.match(name):
            raise ChatError("a tool needs a name of 1 to 64 letters, digits, _ or -")
        if name in names:
            raise ChatError(f"two tools are named {name!r}")
        names.add(name)
        f: dict[str, Any] = {"name": name}
        desc = fn.get("description")
        if desc is not None:
            if not isinstance(desc, str):
                raise ChatError("a tool description must be text")
            f["description"] = desc
        params = fn.get("parameters")
        if params is not None:
            if not isinstance(params, dict) or len(canonical(params)) > MAX_SCHEMA_CHARS:
                raise ChatError(f"a tool's parameters must be a JSON schema object under {MAX_SCHEMA_CHARS} characters")
            f["parameters"] = params
        out.append({"type": "function", "function": f})
    return out


def normalize_tool_choice(choice: Any, tools: list[dict[str, Any]]) -> str | None:
    """`auto` or `none` (None when there are no tools)."""
    if not tools:
        if choice not in (None, "none", "auto"):
            raise ChatError("tool_choice needs tools")
        return None
    if choice in (None, "auto"):
        return "auto"
    if choice == "none":
        return "none"
    raise ChatError("tool_choice must be \"auto\" or \"none\": forcing a call isn't supported yet")


def normalize_response_format(rf: Any) -> dict[str, Any] | None:
    """`json_object` or `json_schema` (None for plain text)."""
    if rf is None:
        return None
    rf = _plain(rf)
    kind = rf.get("type")
    if kind in (None, "text"):
        return None
    if kind == "json_object":
        return {"type": "json_object"}
    if kind == "json_schema":
        js = rf.get("json_schema")
        if not isinstance(js, dict):
            raise ChatError("response_format json_schema needs a json_schema object")
        schema = js.get("schema")
        if not isinstance(schema, dict) or len(canonical(schema)) > MAX_SCHEMA_CHARS:
            raise ChatError(f"json_schema.schema must be a JSON schema object under {MAX_SCHEMA_CHARS} characters")
        name = js.get("name", "response")
        if not isinstance(name, str) or not _NAME.match(name):
            raise ChatError("json_schema.name must be 1 to 64 letters, digits, _ or -")
        return {"type": "json_schema", "json_schema": {"name": name, "schema": schema}}
    raise ChatError(f"response_format type {kind!r} is not supported (text, json_object, json_schema)")


@dataclass
class ChatPrompt:
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: str | None = None
    response_format: dict[str, Any] | None = None

    @property
    def uses_tools(self) -> bool:
        """Whether the answer is a tool-format document (see encode_tool_output)."""
        return bool(self.tools) and self.tool_choice != "none"

    @property
    def json_mode(self) -> bool:
        return self.response_format is not None

    @property
    def schema(self) -> dict[str, Any] | None:
        rf = self.response_format or {}
        return (rf.get("json_schema") or {}).get("schema") if rf.get("type") == "json_schema" else None

    def text(self) -> str:
        """Every message's text, for the judge's word checks."""
        return "\n".join(m["content"] for m in self.messages if m.get("content"))

    def to_doc(self) -> dict[str, Any]:
        doc: dict[str, Any] = {"format": CHAT_FORMAT, "messages": self.messages}
        if self.tools:
            doc["tools"], doc["tool_choice"] = self.tools, self.tool_choice
        if self.response_format is not None:
            doc["response_format"] = self.response_format
        return doc


def chat_request(messages: Iterable[Any], tools: Any = None, tool_choice: Any = None,
                 response_format: Any = None) -> ChatPrompt:
    t = normalize_tools(tools)
    return ChatPrompt(normalize_messages(messages), t, normalize_tool_choice(tool_choice, t),
                      normalize_response_format(response_format))


def chat_prompt(messages: Iterable[Any], tools: Any = None, tool_choice: Any = None,
                response_format: Any = None) -> str:
    """The prompt a chat job commits to. ChatError if it can't be one."""
    return canonical(chat_request(messages, tools, tool_choice, response_format).to_doc())


def parse_chat(prompt: str) -> ChatPrompt:
    """What a chat job's prompt says. A prompt that isn't a chat document (raw
    text) is one user message. ChatError for a chat document that is broken."""
    doc = _doc(prompt)
    if doc is None or doc.get("format") != CHAT_FORMAT:
        return ChatPrompt([{"role": "user", "content": prompt}])
    return chat_request(doc.get("messages") or [], doc.get("tools"), doc.get("tool_choice"),
                        doc.get("response_format"))


def _doc(prompt: str) -> dict[str, Any] | None:
    if not prompt.startswith("{"):
        return None
    try:
        doc = json.loads(prompt)
    except ValueError:
        return None
    return doc if isinstance(doc, dict) else None


def embed_prompt(inputs: Any) -> str:
    """The prompt an embedding job commits to."""
    return canonical({"format": EMBED_FORMAT, "input": normalize_embed_input(inputs)})


def normalize_embed_input(inputs: Any) -> list[str]:
    if isinstance(inputs, str):
        inputs = [inputs]
    if not isinstance(inputs, list) or not inputs or len(inputs) > MAX_EMBED_INPUTS:
        raise ChatError(f"input must be a string or a list of 1 to {MAX_EMBED_INPUTS} strings")
    for s in inputs:
        if not isinstance(s, str) or not s or len(s) > MAX_EMBED_INPUT_CHARS:
            raise ChatError(f"each input must be non-empty text of at most {MAX_EMBED_INPUT_CHARS} characters")
    return list(inputs)


def parse_embed(prompt: str) -> list[str]:
    doc = _doc(prompt)
    if doc is None or doc.get("format") != EMBED_FORMAT:
        raise ChatError("not an embedding prompt")
    return normalize_embed_input(doc.get("input"))


def job_prompt(job_kind: str, *, messages: Any = None, tools: Any = None, tool_choice: Any = None,
               response_format: Any = None, embed_input: Any = None) -> str:
    """The prompt for a job of `job_kind`, built the one way every party builds it."""
    if job_kind == "embed":
        if messages or tools or response_format:
            raise ChatError("an embedding job takes input, not messages")
        return embed_prompt(embed_input)
    if embed_input is not None:
        raise ChatError("input is for embedding jobs; chat jobs take messages")
    return chat_prompt(messages or [], tools, tool_choice, response_format)


# ----------------------------------------------------------- model prompting


def json_instruction(rf: dict[str, Any]) -> str:
    text = "Answer with one JSON object and nothing else."
    if rf.get("type") == "json_schema":
        text += " It must match this JSON schema: " + canonical(rf["json_schema"]["schema"])
    return text


def template_messages(cp: ChatPrompt, system_default: str = DEFAULT_SYSTEM_PROMPT) -> list[dict[str, Any]]:
    """The messages handed to the model's chat template. The network's system
    prompt goes first when the conversation has none; JSON mode adds its
    instruction to the system message. Tool call arguments are objects, as
    Hugging Face templates expect."""
    msgs: list[dict[str, Any]] = []
    for m in cp.messages:
        t: dict[str, Any] = {"role": m["role"], "content": m["content"]}
        if m.get("tool_calls"):
            t["tool_calls"] = [{"id": c["id"], "type": "function",
                                "function": {"name": c["function"]["name"],
                                             "arguments": json.loads(c["function"]["arguments"])}}
                               for c in m["tool_calls"]]
        for k in ("tool_call_id", "name"):
            if k in m:
                t[k] = m[k]
        msgs.append(t)
    if not msgs or msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": system_default})
    if cp.response_format is not None:
        sys_text = msgs[0]["content"]
        msgs[0] = {**msgs[0], "content": (sys_text + "\n\n" if sys_text else "") + json_instruction(cp.response_format)}
    return msgs


def template_tools(cp: ChatPrompt) -> list[dict[str, Any]] | None:
    """The tools handed to the chat template (None when the model shouldn't call any)."""
    return cp.tools if cp.uses_tools else None


def uses_grammar(cp: ChatPrompt, harmony: bool) -> bool:
    """Whether a job is sampled under JSON_GBNF (docs/BUILDERS.md "Phase 2")."""
    return cp.json_mode and not cp.uses_tools and not harmony


# ------------------------------------------------------------------ answers


def tool_call_id(prompt: str, index: int) -> str:
    """A call id fixed by the prompt and the call's position, so a replay of
    the same tokens gives the same answer text."""
    return "call_" + hashlib.sha256(f"{prompt}|{int(index)}".encode()).hexdigest()[:24]


def encode_tool_output(content: str, calls: list[dict[str, str]]) -> str:
    """A tool job's answer: canonical JSON of the text and the calls
    ({"id", "name", "arguments"} with arguments as canonical JSON text)."""
    return canonical({"content": content,
                      "tool_calls": [{"id": c["id"], "name": c["name"], "arguments": c["arguments"]}
                                     for c in calls]})


_HERMES = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_HARMONY_CALL = re.compile(
    r"(?:<\|start\|>assistant)?<\|channel\|>commentary to=functions\.([A-Za-z0-9_-]{1,64})"
    r"(?:\s*<\|constrain\|>\s*json)?\s*<\|message\|>(.*?)(?=<\|call\|>|<\|end\|>|<\|start\|>|$)",
    re.DOTALL)


def _call(name: Any, args: Any, names: set[str]) -> dict[str, str] | None:
    if not isinstance(name, str) or name not in names:
        return None
    try:
        return {"name": name, "arguments": _arguments(args if args is not None else {})}
    except ChatError:
        return None


def parse_tool_calls(raw: str, tool_format: str, cp: ChatPrompt, prompt: str) -> tuple[str, list[dict[str, str]]]:
    """(content, calls) from a model's raw answer. A call that names no
    declared tool or whose arguments aren't an object stays in the text."""
    names = {t["function"]["name"] for t in cp.tools}
    calls: list[dict[str, str]] = []
    content = raw
    if tool_format == "hermes":
        kept: list[str] = []
        last = 0
        for m in _HERMES.finditer(raw):
            try:
                body = json.loads(m.group(1))
            except ValueError:
                body = None
            c = _call(body.get("name"), body.get("arguments"), names) if isinstance(body, dict) else None
            if c is None:
                continue
            kept.append(raw[last:m.start()])
            last = m.end()
            calls.append(c)
        content = "".join(kept) + raw[last:] if calls else raw
    elif tool_format == "harmony":
        for m in _HARMONY_CALL.finditer(raw):
            try:
                args = json.loads(m.group(2).strip() or "{}")
            except ValueError:
                continue
            c = _call(m.group(1), args, names)
            if c is not None:
                calls.append(c)
        if calls:
            content = ""  # what came before the call was the model's hidden analysis
    calls = calls[:MAX_TOOL_CALLS]
    return content.strip(), [{"id": tool_call_id(prompt, i), **c} for i, c in enumerate(calls)]


def decode_output(output_text: str, cp: ChatPrompt | None) -> dict[str, Any]:
    """The OpenAI assistant message and finish reason for a chat answer:
    {"message": {...}, "finish_reason": "stop" | "tool_calls"}. Without the
    prompt (a sealed job at the gateway) the text is passed on as it is."""
    if cp is None or not cp.uses_tools:
        return {"message": {"role": "assistant", "content": output_text}, "finish_reason": "stop"}
    try:
        doc = json.loads(output_text)
        content, calls = doc["content"], doc["tool_calls"]
        if not isinstance(content, str) or not isinstance(calls, list):
            raise ValueError
    except (ValueError, KeyError, TypeError):
        return {"message": {"role": "assistant", "content": output_text}, "finish_reason": "stop"}
    msg: dict[str, Any] = {"role": "assistant", "content": content or None}
    if calls:
        msg["tool_calls"] = [{"id": c.get("id", ""), "type": "function",
                              "function": {"name": c.get("name", ""), "arguments": c.get("arguments", "{}")}}
                             for c in calls if isinstance(c, dict)]
    return {"message": msg, "finish_reason": "tool_calls" if calls else "stop"}


def read_tool_output(output_text: str) -> tuple[str, list[dict[str, Any]]] | None:
    """(content, calls) of a tool job's answer, or None if it isn't one."""
    try:
        doc = json.loads(output_text)
    except ValueError:
        return None
    if (not isinstance(doc, dict) or set(doc) != {"content", "tool_calls"} or not isinstance(doc["content"], str)
            or not isinstance(doc["tool_calls"], list) or canonical(doc) != output_text):
        return None
    return doc["content"], doc["tool_calls"]


# --------------------------------------------------------------- embeddings

EMBED_TOKENS_PER_UNIT = 16  # embedding a token costs a small fraction of generating one


def embed_units(tokens: int) -> int:
    """Work units of an embedding job before the model's weight."""
    return max(1, math.ceil(max(0, int(tokens)) / EMBED_TOKENS_PER_UNIT))


def encode_embeddings(vectors: list[list[float]]) -> str:
    """An embedding job's answer: unit vectors rounded to 6 decimals."""
    out = []
    for v in vectors:
        norm = math.sqrt(sum(float(x) * float(x) for x in v)) or 1.0
        out.append([round(float(x) / norm, 6) + 0.0 for x in v])  # + 0.0: no -0.0
    return canonical({"embeddings": out})


def decode_embeddings(output_text: str) -> list[list[float]]:
    """The vectors of an embedding answer, or ChatError."""
    try:
        doc = json.loads(output_text)
        vecs = doc["embeddings"]
    except (ValueError, KeyError, TypeError):
        raise ChatError("not an embedding answer") from None
    if not isinstance(vecs, list) or not all(isinstance(v, list) for v in vecs):
        raise ChatError("embeddings must be a list of vectors")
    for v in vecs:
        if not all(type(x) in (int, float) and math.isfinite(x) for x in v):
            raise ChatError("embeddings hold only finite numbers")
    return [[float(x) for x in v] for v in vecs]


def cosine(a: list[float], b: list[float]) -> float:
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return sum(x * y for x, y in zip(a, b, strict=True)) / (na * nb)


# -------------------------------------------------------------- JSON Schema

_TYPES: dict[str, Any] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: type(v) is int or (type(v) is float and v.is_integer()),
    "number": lambda v: type(v) in (int, float),
    "boolean": lambda v: type(v) is bool,
    "null": lambda v: v is None,
}


def schema_errors(value: Any, schema: Any, path: str = "$", depth: int = 0) -> list[str]:
    """Where `value` breaks `schema` ([] = it matches). A subset of JSON
    Schema: type, enum, const, properties, required, additionalProperties,
    items, anyOf/oneOf/allOf, string and array lengths, number bounds. Other
    keywords (and $ref) are ignored, so a schema using them is checked loosely."""
    if not isinstance(schema, dict) or depth > 32:
        return []
    errs: list[str] = []
    t = schema.get("type")
    if t is not None:
        types = t if isinstance(t, list) else [t]
        if not any(_TYPES.get(x, lambda v: True)(value) for x in types):
            return [f"{path}: expected {'/'.join(map(str, types))}"]
    if "enum" in schema and isinstance(schema["enum"], list) and value not in schema["enum"]:
        errs.append(f"{path}: not one of the allowed values")
    if "const" in schema and value != schema["const"]:
        errs.append(f"{path}: not the required value")
    for key in ("anyOf", "oneOf"):
        subs = schema.get(key)
        if isinstance(subs, list) and subs and all(schema_errors(value, s, path, depth + 1) for s in subs):
            errs.append(f"{path}: matches none of {key}")
    for s in schema.get("allOf") or []:
        errs += schema_errors(value, s, path, depth + 1)
    if isinstance(value, dict):
        props = schema.get("properties") if isinstance(schema.get("properties"), dict) else {}
        for k in schema.get("required") or []:
            if k not in value:
                errs.append(f"{path}: missing {k!r}")
        extra = schema.get("additionalProperties", True)
        for k, v in value.items():
            if k in props:
                errs += schema_errors(v, props[k], f"{path}.{k}", depth + 1)
            elif extra is False:
                errs.append(f"{path}: unexpected {k!r}")
            elif isinstance(extra, dict):
                errs += schema_errors(v, extra, f"{path}.{k}", depth + 1)
    if isinstance(value, list):
        items = schema.get("items")
        if isinstance(items, dict):
            for i, v in enumerate(value):
                errs += schema_errors(v, items, f"{path}[{i}]", depth + 1)
        if isinstance(schema.get("minItems"), int) and len(value) < schema["minItems"]:
            errs.append(f"{path}: too few items")
        if isinstance(schema.get("maxItems"), int) and len(value) > schema["maxItems"]:
            errs.append(f"{path}: too many items")
    if isinstance(value, str):
        if isinstance(schema.get("minLength"), int) and len(value) < schema["minLength"]:
            errs.append(f"{path}: too short")
        if isinstance(schema.get("maxLength"), int) and len(value) > schema["maxLength"]:
            errs.append(f"{path}: too long")
    if type(value) in (int, float):
        for key, bad in (("minimum", lambda v, b: v < b), ("maximum", lambda v, b: v > b),
                         ("exclusiveMinimum", lambda v, b: v <= b), ("exclusiveMaximum", lambda v, b: v >= b)):
            b = schema.get(key)
            if type(b) in (int, float) and bad(value, b):
                errs.append(f"{path}: out of range ({key} {b})")
    return errs
