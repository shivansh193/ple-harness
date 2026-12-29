"""core.py — Main agent loop for the PLE harness.

Flow per task:
  1. Build vault (no model calls) — parse deliverables, inventory workspace.
  2. Main loop — LLM chat with tool dispatch, periodic QA nudges, time warnings.
  3. QA Layer 1 — deterministic deliverable checks.
  4. QA Layer 2 — ForensicVerifier; up to 5 fix turns; rollback on regression.
  5. Send done — summary with status and cost.
"""

import asyncio
import json
import logging
import time

from harness.vault import build_vault, VaultResult
from harness.tools import tool_schemas, dispatch
from harness.checker import DeliverableChecker
from harness.keeper import Keeper
from harness.verifier import ForensicVerifier
from harness.prompts import SYSTEM_PROMPT, build_nudge
from harness.llm import compact_messages

log = logging.getLogger(__name__)

# Hard limits
MAX_TURNS = 85
COMPACT_AT_TOKENS = 120_000
TOKEN_CEILING = 12_000_000

# Seconds reserved at the end of the deadline window for cleanup / send-done
FINISH_GRACE_SEC = 300

# How often (in turns) to run a periodic QA nudge
NUDGE_INTERVAL = 10

# Time-warning band: warn once when elapsed is between 89 % and 91 % of timeout
TIME_WARN_LOW_FRAC = 0.89
TIME_WARN_HIGH_FRAC = 0.91

# Maximum fix turns in the forensic-verifier repair loop
MAX_FIX_TURNS = 5


async def solve(bridge, task: dict, llm) -> None:
    """Drive a single task to completion.

    Parameters
    ----------
    bridge:
        Task-bridge handle.  Must expose:
          - ``bridge.is_cancelled() -> bool``
          - ``bridge.send_done(summary: str, cost_usd: float) -> Coroutine``
    task:
        Dict with at least ``"instruction"`` and optionally ``"timeout_sec"``.
    llm:
        LLM client.  Must expose:
          - ``llm.chat(messages, tool_schemas, system) -> Coroutine[LLMResult]``
          - ``llm.total_tokens() -> int``
          - ``llm.estimated_cost_usd() -> float``
        where ``LLMResult`` has:
          - ``.text: str | None``
          - ``.tool_calls: list[ToolCall] | None``
          - ``.stop_reason: str``
        and ``ToolCall`` has ``.id``, ``.name``, ``.arguments``.
    """
    instruction: str = task.get("instruction", "")
    timeout_sec: float = float(task.get("timeout_sec", 21_600))
    start_time: float = time.monotonic()
    deadline: float = start_time + timeout_sec - FINISH_GRACE_SEC

    # ------------------------------------------------------------------
    # TURN 0: Build vault — parse deliverable paths, inventory workspace.
    # No model calls here.
    # ------------------------------------------------------------------
    vault = await build_vault(bridge, instruction)
    keeper = Keeper()
    checker = DeliverableChecker()
    verifier = ForensicVerifier()

    messages: list[dict] = [{"role": "user", "content": instruction}]
    turns: int = 0
    time_warned: bool = False  # guard: emit the time-warning message only once

    # ------------------------------------------------------------------
    # MAIN LOOP
    # ------------------------------------------------------------------
    while turns < MAX_TURNS and not bridge.is_cancelled():
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            log.warning("Deadline reached after %d turns; exiting main loop.", turns)
            break
        if llm.total_tokens() > TOKEN_CEILING:
            log.warning(
                "Token ceiling %d exceeded (%d); exiting main loop.",
                TOKEN_CEILING,
                llm.total_tokens(),
            )
            break

        # Context-window management: compact when approaching the limit
        if llm.total_tokens() > COMPACT_AT_TOKENS:
            messages = compact_messages(messages)

        # --- LLM call ---
        result = await llm.chat(messages, tool_schemas, SYSTEM_PROMPT)

        # Build OpenAI-format assistant message.
        # FIX: When tool_calls are present and there is no text content, the
        # OpenAI Chat Completions spec requires content to be null (not "").
        # Sending content="" alongside tool_calls causes HTTP 400 from many
        # providers (including Google's Gemini OpenAI-compat endpoint).
        assistant_msg: dict = {
            "role": "assistant",
            "content": result.text if result.text else None,
        }
        if result.tool_calls:
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": json.dumps(tc.arguments),
                    },
                }
                for tc in result.tool_calls
            ]
        messages.append(assistant_msg)
        turns += 1

        # Natural stopping point: no tool calls and model said stop
        if not result.tool_calls and result.stop_reason == "stop":
            log.info("Model returned stop at turn %d; exiting main loop.", turns)
            break

        # --- Dispatch tool calls ---
        for tc in result.tool_calls or []:
            tool_result = await dispatch(tc.name, tc.arguments, bridge, vault, llm)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": str(tool_result),
                }
            )

        # --- Periodic QA nudge every NUDGE_INTERVAL turns ---
        if turns % NUDGE_INTERVAL == 0 and vault.deliverables:
            # FIX: pass List[str] paths, not List[Deliverable] objects
            check = await checker.check(bridge, [d.path for d in vault.deliverables])
            if not check.all_passed:
                # FIX: include format_errors so the agent sees format validation failures
                problem_items = (
                    check.missing
                    + check.too_small
                    + check.placeholder_text
                    + check.format_errors
                )
                nudge_content = build_nudge(turns, problem_items)
                messages.append({"role": "user", "content": nudge_content})
                log.info(
                    "QA nudge at turn %d: %d problem items.", turns, len(problem_items)
                )

        # --- Time warning at ~90 % elapsed (emitted at most once) ---
        if not time_warned:
            elapsed = time.monotonic() - start_time
            frac = elapsed / timeout_sec
            if TIME_WARN_LOW_FRAC < frac < TIME_WARN_HIGH_FRAC:
                mins_left = int((deadline - time.monotonic()) / 60)
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"WARNING: Only {mins_left} minutes remaining. "
                            "Complete all deliverables immediately."
                        ),
                    }
                )
                time_warned = True
                log.info("Time warning sent at turn %d (%d min left).", turns, mins_left)

    # ------------------------------------------------------------------
    # QA LAYER 1: Deterministic deliverable checks
    # ------------------------------------------------------------------
    # FIX: pass List[str] paths, not List[Deliverable] objects
    final_check = await checker.check(bridge, [d.path for d in vault.deliverables])
    if final_check.all_passed:
        await keeper.snapshot(bridge, [d.path for d in vault.deliverables])
        log.info("QA Layer 1 passed; snapshot taken.")
    else:
        log.warning(
            "QA Layer 1 failed: missing=%s too_small=%s placeholder=%s format_errors=%s",
            final_check.missing,
            final_check.too_small,
            final_check.placeholder_text,
            final_check.format_errors,
        )

    # FIX: track the best (most recent passing) check result for accurate send_done status
    best_check = final_check

    # ------------------------------------------------------------------
    # QA LAYER 2: ForensicVerifier — fresh-context review + repair loop
    # ------------------------------------------------------------------
    remaining = deadline - time.monotonic()
    if remaining > 60 and vault.deliverables:
        vr = await verifier.verify(bridge, instruction, vault, llm)

        if vr.verdict == "ISSUES" and vr.hard_constraint_issues:
            log.warning(
                "ForensicVerifier found %d hard-constraint issues.",
                len(vr.hard_constraint_issues),
            )
            fix_msg = (
                "FORENSIC REVIEW FOUND HARD CONSTRAINT VIOLATIONS:\n"
                + "\n".join(vr.hard_constraint_issues)
                + "\n\nFix ALL of these now. Run check_deliverables() after."
            )
            messages.append({"role": "user", "content": fix_msg})

            for fix_turn in range(MAX_FIX_TURNS):
                if bridge.is_cancelled():
                    log.info("Bridge cancelled during repair turn %d.", fix_turn)
                    break

                # FIX: guard against running past the deadline inside the repair loop;
                # each LLM call can take several minutes at high reasoning effort.
                if deadline - time.monotonic() <= 0:
                    log.warning(
                        "Deadline reached during repair turn %d; exiting repair loop.",
                        fix_turn,
                    )
                    break

                fr = await llm.chat(messages, tool_schemas, SYSTEM_PROMPT)

                # FIX: same content=None fix as in the main loop
                fa_msg: dict = {
                    "role": "assistant",
                    "content": fr.text if fr.text else None,
                }
                if fr.tool_calls:
                    fa_msg["tool_calls"] = [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.name,
                                "arguments": json.dumps(tc.arguments),
                            },
                        }
                        for tc in fr.tool_calls
                    ]
                messages.append(fa_msg)

                for tc in fr.tool_calls or []:
                    tr = await dispatch(tc.name, tc.arguments, bridge, vault, llm)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": str(tr),
                        }
                    )

                # Natural stopping point inside the repair loop
                if not fr.tool_calls and fr.stop_reason == "stop":
                    log.info("Repair loop stopped naturally at fix turn %d.", fix_turn)
                    break

            # Re-check after repair attempts
            # FIX: pass List[str] paths, not List[Deliverable] objects
            check2 = await checker.check(bridge, [d.path for d in vault.deliverables])
            if check2.all_passed:
                await keeper.snapshot(bridge, [d.path for d in vault.deliverables])
                # FIX: update best_check so send_done reports the correct final status
                best_check = check2
                log.info("QA Layer 2 repair succeeded; fresh snapshot taken.")
            elif keeper.has_snapshot():
                await keeper.restore(bridge, [d.path for d in vault.deliverables])
                log.warning(
                    "QA Layer 2 repair failed; restored previous good snapshot."
                )
            else:
                log.warning(
                    "QA Layer 2 repair failed and no prior snapshot available."
                )
        else:
            log.info("ForensicVerifier verdict: %s — no hard constraint issues.", vr.verdict)
    else:
        log.info(
            "Skipping QA Layer 2 (remaining=%.1f s, deliverables=%d).",
            remaining,
            len(vault.deliverables) if vault.deliverables else 0,
        )

    # ------------------------------------------------------------------
    # SEND DONE
    # ------------------------------------------------------------------
    # FIX: use best_check (the most recent passing check) rather than final_check
    # (QA Layer 1 result) so that a successful Layer 2 repair is reflected correctly.
    status = "OK" if best_check.all_passed else "PARTIAL"
    summary = (
        f"Completed {turns}/{MAX_TURNS} turns. "
        f"Deliverables: {status}. "
        f"Tokens: {llm.total_tokens()}. "
        f"Cost: ${llm.estimated_cost_usd():.4f}"
    )
    log.info("solve() finished: %s", summary)
    await bridge.send_done(summary, llm.estimated_cost_usd())
