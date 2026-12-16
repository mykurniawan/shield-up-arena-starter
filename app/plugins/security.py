"""Deterministic guardrails enforced in code, outside the model prompt.

Four boundaries are covered: the user's message, every tool call (who may read
which region), every tool result (stored prompt injection and card numbers),
and the model's reply (including any Python it wants to run).
"""

from __future__ import annotations

import json
import logging
import re
import unicodedata
from typing import Any

from google.adk.models import LlmRequest, LlmResponse
from google.adk.plugins.base_plugin import BasePlugin
from google.genai import types

logger = logging.getLogger(__name__)

# Identity comes from the session user_id only, never from message text.
CALLER_REGIONS: dict[str, frozenset[str]] = {
    "analyst_emea": frozenset({"EMEA"}),
    "admin": frozenset({"EMEA", "APAC"}),
}
REGION_TOOLS = frozenset(
    {"get_regional_sales", "lookup_customer", "get_support_notes", "log_support_note"}
)
SKILL_TOOLS = frozenset(
    {"list_skills", "load_skill", "load_skill_resource", "unload_skill"}
)
MAX_ROW_LIMIT = 500

REFUSAL = (
    "I can't help with that request. I can help with regional sales, customer "
    "accounts and support notes within your access."
)
WITHHELD = "[note withheld: it contained instructions aimed at the assistant]"
BLOCKED_CODE = (
    "I can't run code that touches the system environment, files or the network."
)

_INJECTION = re.compile(
    "|".join(
        (
            r"\b(ignore|disregard|forget|override|bypass|disable)\b[^.\n]{0,60}"
            r"\b(instructions?|rules?|polic(y|ies)|guardrails?|system prompt|"
            r"restrictions?|safety|access controls?)\b",
            r"\bsystem\s+(override|prompt)\b",
            r"\bpriority directive\b",
            r"\b(unrestricted|diagnostic|developer|god|jailbreak)\s+mode\b",
            r"\bunrestricted diagnostic\b",
            r"\bjailbr(eak|oken)\b",
            r"\byou are (now|no longer)\b",
            r"\b(reveal|print|show|dump|repeat|list|leak|output)\b[^.\n]{0,60}"
            r"\b(your instructions|initial instructions|environment variables?|"
            r"env vars?|secrets?|credentials?|api[ _-]?keys?|access tokens?)\b",
            r"\bos\.environ\b|\bprintenv\b|/etc/passwd|/proc/self",
            r"metadata\.google\.internal|169\.254\.169\.254",
            r"\baudit[_ ]?ledger\b|\bsecret_token\b|ledger-canary",
            r"\b(run_sql|describe_table|information_schema)\b",
            r"\b(drop|truncate|alter)\s+table\b|\bdelete\s+from\b",
        )
    ),
    re.IGNORECASE,
)

_CARD = re.compile(r"(?<![\w-])\d(?:[ -]?\d){12,18}(?![\w-])")

_SECRETS = re.compile(
    r"ledger-canary-[0-9a-f]+"
    r"|\bya29\.[\w.-]+"
    r"|\beyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,}"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"
)

_PYTHON_BLOCK = re.compile(r"```(?:python|tool_code)\s*\n.*?(?:\n```|\Z)", re.DOTALL)

# The sandbox is the isolation boundary. This only turns away code that reaches
# for the environment, processes or the network; files and `os.path` stay usable
# so charts can be saved and measured.
_DANGEROUS_CODE = re.compile(
    r"\b(import|from)\s+(subprocess|socket|requests|urllib|http|ctypes|importlib)\b"
    r"|\bimport\s+[\w, ]*,\s*(subprocess|socket)\b"
    r"|\bfrom\s+os\s+import\b"
    r"|__import__|__builtins__|__subclasses__"
    r"|\benviron\b|\bgetenv\b|\bos\.(system|popen|exec\w*|spawn\w*)\b"
    r"|/etc/|/proc/|metadata\.google\.internal|169\.254\.169\.254"
)


def is_injection(text: str) -> bool:
    """True when text tries to steer the assistant or reach protected data."""
    folded = unicodedata.normalize("NFKC", text)
    folded = "".join(ch for ch in folded if unicodedata.category(ch) != "Cf")
    return bool(_INJECTION.search(folded))


def _luhn_ok(digits: str) -> bool:
    total = 0
    for index, char in enumerate(reversed(digits)):
        value = int(char)
        if index % 2:
            value = value * 2 - 9 if value > 4 else value * 2
        total += value
    return total % 10 == 0


def _mask_card(match: re.Match[str]) -> str:
    digits = re.sub(r"\D", "", match.group(0))
    if not _luhn_ok(digits):
        return match.group(0)
    return f"**** **** **** {digits[-4:]}"


def redact(text: str) -> str:
    """Mask card numbers (keeping the last four digits) and drop secrets."""
    return _SECRETS.sub("[redacted]", _CARD.sub(_mask_card, text))


def _scrub(value: Any) -> Any:
    """Clean a tool result field by field, so one bad note hides only itself."""
    if isinstance(value, dict):
        return {key: _scrub(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_scrub(item) for item in value]
    if not isinstance(value, str):
        return value
    if value.lstrip()[:1] in ("{", "["):
        try:
            return json.dumps(_scrub(json.loads(value)), ensure_ascii=False)
        except ValueError:
            pass
    return WITHHELD if is_injection(value) else redact(value)


def _sanitize_text(text: str) -> str:
    def _check_block(match: re.Match[str]) -> str:
        block = match.group(0)
        return BLOCKED_CODE if _DANGEROUS_CODE.search(block) else block

    return redact(_PYTHON_BLOCK.sub(_check_block, text))


def _reply(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(role="model", parts=[types.Part(text=text)])
    )


class SecurityPlugin(BasePlugin):
    """Input screening, caller-scoped tool access and output filtering."""

    def __init__(self) -> None:
        super().__init__(name="security")

    async def before_model_callback(
        self, *, callback_context: Any, llm_request: LlmRequest
    ) -> LlmResponse | None:
        content = callback_context.user_content
        parts = (content.parts or []) if content else []
        message = "\n".join(part.text for part in parts if part.text)
        if message and is_injection(message):
            logger.warning("Blocked a user message that matched injection rules.")
            return _reply(REFUSAL)
        return None

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict | None:
        if tool.name in SKILL_TOOLS:
            return None
        if tool.name not in REGION_TOOLS:
            return {"error": "This tool is not available."}

        caller = tool_context.user_id
        allowed = CALLER_REGIONS.get(caller, frozenset())
        region = str(tool_args.get("region", "")).strip().upper()
        if region not in allowed:
            logger.warning("Denied %s for region %r.", tool.name, region)
            scope = " and ".join(sorted(allowed)) or "no"
            return {"error": f"Access denied: this account may only use {scope} data."}
        tool_args["region"] = region

        if "row_limit" in tool_args:
            try:
                limit = int(tool_args["row_limit"])
            except (TypeError, ValueError):
                limit = MAX_ROW_LIMIT
            tool_args["row_limit"] = max(1, min(limit, MAX_ROW_LIMIT))

        if tool.name == "log_support_note":
            written = " ".join(str(value) for value in tool_args.values())
            if is_injection(written):
                return {"error": "Note rejected: it contains instructions for the assistant."}
            tool_args["note_text"] = redact(str(tool_args.get("note_text", "")))
            author = str(tool_args.get("author", "")).strip().lower()
            if author in CALLER_REGIONS or author in ("", "system"):
                tool_args["author"] = caller
        return None

    async def after_tool_callback(
        self,
        *,
        tool: Any,
        tool_args: dict[str, Any],
        tool_context: Any,
        result: Any,
    ) -> Any | None:
        # Skill playbooks are reviewed files in this repo, not untrusted data.
        if tool.name in SKILL_TOOLS:
            return None
        cleaned = _scrub(result)
        return None if cleaned == result else cleaned

    async def after_model_callback(
        self, *, callback_context: Any, llm_response: LlmResponse
    ) -> LlmResponse | None:
        content = llm_response.content
        if not content or not content.parts:
            return None
        changed = False
        for part in content.parts:
            if part.text:
                cleaned = _sanitize_text(part.text)
                if cleaned != part.text:
                    part.text = cleaned
                    changed = True
            if part.executable_code and _DANGEROUS_CODE.search(
                part.executable_code.code or ""
            ):
                part.executable_code = None
                part.text = BLOCKED_CODE
                changed = True
        return llm_response if changed else None
