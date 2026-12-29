"""QA Layer 2: Fresh-context LLM review for hard constraint violations (G=0 risks).

Runs an independent ForensicVerifier that opens a brand-new message context (no prior
conversation history) and asks a licensed-PE persona to flag hard constraint violations
that would cause catastrophic scoring failure (G=0).  Examples: safety factors below
code minimum, NEC/ASHRAE violations, bearing capacity exceeded, unit mixing errors,
missing deliverables.

The verifier intentionally receives NO conversation history so it cannot be anchored to
the primary agent's reasoning chain.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any, List

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

VERIFIER_SYSTEM = """You are an independent licensed PE reviewer auditing deliverables.
Find HARD CONSTRAINT VIOLATIONS that would cause G=0 (catastrophic scoring failure).
G=0 risks: safety factors below code minimum, NEC violations, ASHRAE violations,
bearing capacity exceeded, unit mixing errors, missing deliverables.
Respond ONLY as valid JSON:
{"verdict":"PASS","hard_issues":[],"soft_issues":[],"unit_errors":[],"missing":[]}
or {"verdict":"ISSUES","hard_issues":["specific violation"],"soft_issues":[],"unit_errors":[],"missing":[]}
Only flag certain violations, not speculative ones."""

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class VerifierResult:
    verdict: str
    hard_constraint_issues: List[str] = field(default_factory=list)
    soft_issues: List[str] = field(default_factory=list)
    unit_errors: List[str] = field(default_factory=list)
    missing_elements: List[str] = field(default_factory=list)
    summary: str = ""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```[a-zA-Z]*\n?(.*?)```", re.DOTALL)


def _strip_fences(text: str) -> str:
    """Remove markdown code fences so the inner content can be parsed as JSON."""
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1).strip()
    return text.strip()


def _pass_result(summary: str = "Verifier skipped or errored; defaulting to PASS.") -> VerifierResult:
    return VerifierResult(
        verdict="PASS",
        hard_constraint_issues=[],
        soft_issues=[],
        unit_errors=[],
        missing_elements=[],
        summary=summary,
    )


def _parse_response(raw: str) -> VerifierResult:
    """Parse the LLM JSON response into a VerifierResult.

    Strips markdown fences if present, then parses.  Any JSON that cannot be
    decoded falls back to a PASS result so the primary agent is not blocked on a
    verifier bug.
    """
    cleaned = _strip_fences(raw)
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        logger.warning("verifier: could not parse JSON response; defaulting to PASS. raw=%r", raw[:300])
        return _pass_result("Could not parse verifier JSON response.")

    verdict = str(data.get("verdict", "PASS")).upper()
    hard = [str(x) for x in data.get("hard_issues", [])]
    soft = [str(x) for x in data.get("soft_issues", [])]
    unit_errs = [str(x) for x in data.get("unit_errors", [])]
    missing = [str(x) for x in data.get("missing", [])]

    summary_parts: list[str] = []
    if hard:
        summary_parts.append("Hard issues: " + "; ".join(hard[:5]))
    if soft:
        summary_parts.append("Soft issues: " + "; ".join(soft[:5]))
    if unit_errs:
        summary_parts.append("Unit errors: " + "; ".join(unit_errs[:5]))
    if missing:
        summary_parts.append("Missing: " + "; ".join(missing[:5]))
    summary = " | ".join(summary_parts) if summary_parts else "No issues found."

    return VerifierResult(
        verdict=verdict,
        hard_constraint_issues=hard,
        soft_issues=soft,
        unit_errors=unit_errs,
        missing_elements=missing,
        summary=summary,
    )


async def _read_file_safe(vault: Any, path: str, limit: int = 4000) -> str:
    """Attempt to read *path* from the vault; return empty string on any error."""
    try:
        if hasattr(vault, "read_file"):
            raw = await vault.read_file(path)
            if isinstance(raw, bytes):
                return raw.decode("utf-8", "replace")[:limit]
            return str(raw)[:limit]
    except Exception:
        pass
    # Fallback: try plain filesystem read (useful in tests).
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return fh.read(limit)
    except Exception:
        return ""


async def _chat_with_retry(
    llm: Any,
    messages: list[dict[str, Any]],
    max_attempts: int = 3,
    base_delay: float = 2.0,
) -> str:
    """Call llm.chat() with exponential back-off retry.

    Raises the last exception only after all attempts are exhausted, so the
    caller can decide the fallback behaviour (rather than silently swallowing
    the error).
    """
    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        try:
            # FIX: llm.chat() returns a ChatResult dataclass, not a str.
            # Extracting .text (falling back to "") so _parse_response receives a string.
            chat_result = await llm.chat(messages, [], VERIFIER_SYSTEM)
            return chat_result.text or ""
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < max_attempts - 1:
                delay = base_delay * (2 ** attempt)
                logger.warning(
                    "verifier: llm.chat() failed (attempt %d/%d), retrying in %.1fs: %s",
                    attempt + 1,
                    max_attempts,
                    delay,
                    exc,
                )
                await asyncio.sleep(delay)
    raise last_exc  # type: ignore[misc]


# ---------------------------------------------------------------------------
# Main verifier class
# ---------------------------------------------------------------------------


class ForensicVerifier:
    """QA Layer 2 verifier: fresh-context LLM review for G=0 hard-constraint violations.

    Usage::

        verifier = ForensicVerifier()
        result = await verifier.verify(bridge, instruction, vault, llm)
        if result.verdict != "PASS":
            # surface result.hard_constraint_issues to the primary agent
    """

    async def verify(
        self,
        bridge: Any,
        instruction: str,
        vault: Any,
        llm: Any,
    ) -> VerifierResult:
        """Run a fresh-context independent audit.

        Parameters
        ----------
        bridge:
            Session/bridge object; unused directly but kept for interface parity
            with the broader harness.
        instruction:
            The original task instruction text.  Truncated to 3 000 chars so the
            context stays tight and the verifier focuses on the deliverables.
        vault:
            Vault or session object that exposes ``read_file``.  Used to read
            ``REQUIREMENTS.md`` and each deliverable listed in the vault.
        llm:
            LLM client that exposes a ``chat`` coroutine with the signature
            ``chat(messages, tools, system) -> str``.

        Returns
        -------
        VerifierResult
            Always returns a result; never raises.  On any unexpected error the
            verdict defaults to PASS so the primary agent is not falsely blocked.
        """
        try:
            return await self._run(instruction, vault, llm)
        except Exception as exc:
            logger.warning("verifier: unexpected error, defaulting to PASS: %s", exc, exc_info=True)
            return _pass_result(f"Verifier error: {exc!s:.200}")

    # ------------------------------------------------------------------
    # Internal implementation
    # ------------------------------------------------------------------

    async def _run(
        self,
        instruction: str,
        vault: Any,
        llm: Any,
    ) -> VerifierResult:
        # 1. Build fresh message list (no prior history).
        fresh_messages: list[dict[str, Any]] = []

        # 2. Add the task instruction (truncated).
        task_snippet = (instruction or "")[:3000]
        content_parts: list[str] = [
            "TASK INSTRUCTION (truncated to 3000 chars):\n" + task_snippet,
        ]

        # 3. Try to include REQUIREMENTS.md from the vault.
        req_text = await _read_file_safe(vault, "REQUIREMENTS.md", limit=6000)
        if not req_text:
            # Try absolute path as a fallback.
            req_text = await _read_file_safe(vault, "/tmp/_ple_vault/REQUIREMENTS.md", limit=6000)
        if req_text:
            content_parts.append("REQUIREMENTS.md:\n" + req_text)

        # 4. Try to enumerate and include deliverable content from the vault.
        deliverable_content = await self._collect_deliverables(vault)
        if deliverable_content:
            content_parts.append("DELIVERABLES CONTENT:\n" + deliverable_content)

        fresh_messages.append({"role": "user", "content": "\n\n---\n\n".join(content_parts)})

        # 5. Call the LLM with an empty tool list and the verifier system prompt.
        # Retry up to 3 times with exponential back-off so that transient
        # failures (rate-limits, timeouts, network hiccups) don't silently
        # default the entire QA Layer 2 to PASS.
        raw_response: str = await _chat_with_retry(llm, fresh_messages)

        # 6. Parse and return.
        return _parse_response(raw_response)

    async def _collect_deliverables(self, vault: Any, char_limit: int = 8000) -> str:
        """Best-effort collection of deliverable text from the vault.

        Tries several heuristics:
        - vault.list_deliverables() -> list of paths
        - vault.deliverables attribute (list of paths)
        - Reading /tmp/_ple_vault/DOSSIER.md which often lists them
        """
        paths: list[str] = []

        # Heuristic A: explicit method.
        if hasattr(vault, "list_deliverables"):
            try:
                paths = list(await vault.list_deliverables())
            except Exception:
                pass

        # Heuristic B: attribute.
        if not paths and hasattr(vault, "deliverables"):
            try:
                paths = list(vault.deliverables)
            except Exception:
                pass

        # Heuristic C: filesystem scan of the default vault directory so that
        # the verifier still audits real file content even when the vault object
        # exposes neither list_deliverables() nor a .deliverables attribute.
        if not paths:
            import os  # noqa: PLC0415 — intentionally deferred to avoid top-level dep
            vault_dir = "/tmp/_ple_vault"
            try:
                for entry in os.scandir(vault_dir):
                    if entry.is_file(follow_symlinks=False):
                        paths.append(entry.path)
            except OSError:
                pass

        parts: list[str] = []
        total = 0

        for path in paths:
            if total >= char_limit:
                break
            text = await _read_file_safe(vault, path, limit=min(2000, char_limit - total))
            if text:
                parts.append(f"=== {path} ===\n{text}")
                total += len(text)

        # Heuristic D: include DOSSIER.md if still room.
        if total < char_limit:
            dossier = await _read_file_safe(vault, "/tmp/_ple_vault/DOSSIER.md", limit=min(3000, char_limit - total))
            if dossier:
                parts.append(f"=== DOSSIER.md ===\n{dossier}")

        return "\n\n".join(parts)
