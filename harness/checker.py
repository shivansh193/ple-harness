from __future__ import annotations

import logging
import re
import shlex
from dataclasses import dataclass, field
from typing import Any, List

logger = logging.getLogger(__name__)

PLACEHOLDER_PATTERNS = ["PENDING", "TODO", "[fill", "[TBD", "[tbd", "[FILL", "PLACEHOLDER", "XXX"]
MIN_BYTES = 50


@dataclass
class CheckResult:
    all_passed: bool
    missing: List[str]
    too_small: List[str]
    format_errors: List[str]
    placeholder_text: List[str]
    summary: str


class DeliverableChecker:
    async def check(self, bridge: Any, deliverables: List[str]) -> CheckResult:
        missing: List[str] = []
        too_small: List[str] = []
        format_errors: List[str] = []
        placeholder_text: List[str] = []

        for path in deliverables:
            quoted_path = shlex.quote(path)

            # 1. Check existence and size
            # Use python3 for cross-platform stat (macOS 'stat -c' is GNU-only)
            try:
                stat_res = await bridge.exec(
                    f"python3 -c \"import os; print(os.path.getsize({path!r}))\" 2>/dev/null || echo __MISSING__",
                    15,
                )
                stat_out = (stat_res.get("output") or "").strip()
            except Exception as exc:
                logger.warning("bridge.exec failed for stat on %s: %s", path, exc)
                missing.append(path)
                continue

            if stat_out == "__MISSING__" or not stat_out:
                missing.append(path)
                continue

            try:
                size = int(stat_out)
            except ValueError:
                missing.append(path)
                continue

            if size < MIN_BYTES:
                too_small.append(f"{path} ({size} bytes < {MIN_BYTES})")
                continue

            # 2. Placeholder text check for text-based formats
            ext = path.rsplit(".", 1)[-1].lower() if "." in path else ""
            text_exts = {"txt", "md", "csv", "json", "xml", "html", "htm", "yaml", "yml", "py", "js", "ts", "rst"}
            if ext in text_exts:
                # Use re.escape so characters like '[' in pattern strings don't
                # produce unterminated bracket expressions in grep -E.
                patterns = "|".join(re.escape(p) for p in PLACEHOLDER_PATTERNS)
                try:
                    grep_res = await bridge.exec(
                        f"grep -Ei {shlex.quote(patterns)} {quoted_path} | head -5 2>/dev/null || true",
                        15,
                    )
                    grep_out = (grep_res.get("output") or "").strip()
                    if grep_out:
                        placeholder_text.append(f"{path}: {grep_out[:200]}")
                except Exception as exc:
                    logger.warning("bridge.exec failed for placeholder grep on %s: %s", path, exc)

            # 3. Format validation by extension
            if ext == "json":
                try:
                    fmt_res = await bridge.exec(
                        f"python3 -c \"import json; json.load(open({path!r})); print('OK')\" 2>&1",
                        20,
                    )
                    fmt_out = (fmt_res.get("output") or "").strip()
                    if not fmt_out.endswith("OK"):
                        format_errors.append(f"{path} (json): {fmt_out[:300]}")
                except Exception as exc:
                    logger.warning("bridge.exec failed for json validation on %s: %s", path, exc)
                    format_errors.append(f"{path} (json): checker error: {exc}")

            elif ext == "xlsx":
                try:
                    fmt_res = await bridge.exec(
                        f"python3 -c \"import openpyxl; openpyxl.load_workbook({path!r}); print('OK')\" 2>&1",
                        30,
                    )
                    fmt_out = (fmt_res.get("output") or "").strip()
                    if not fmt_out.endswith("OK"):
                        format_errors.append(f"{path} (xlsx): {fmt_out[:300]}")
                except Exception as exc:
                    logger.warning("bridge.exec failed for xlsx validation on %s: %s", path, exc)
                    format_errors.append(f"{path} (xlsx): checker error: {exc}")

            elif ext == "zip":
                try:
                    fmt_res = await bridge.exec(
                        f"python3 -c \"import zipfile; z=zipfile.ZipFile({path!r}); r=z.testzip(); print('BAD:'+str(r) if r else 'OK')\" 2>&1",
                        30,
                    )
                    fmt_out = (fmt_res.get("output") or "").strip()
                    if not fmt_out.endswith("OK"):
                        format_errors.append(f"{path} (zip): {fmt_out[:300]}")
                except Exception as exc:
                    logger.warning("bridge.exec failed for zip validation on %s: %s", path, exc)
                    format_errors.append(f"{path} (zip): checker error: {exc}")

            elif ext == "pdf":
                try:
                    hdr_res = await bridge.exec(
                        f"head -c 4 {quoted_path} | cat -v 2>&1",
                        10,
                    )
                    hdr_out = (hdr_res.get("output") or "").strip()
                    if not hdr_out.startswith("%PDF"):
                        format_errors.append(f"{path} (pdf): missing %PDF header, got: {hdr_out[:60]!r}")
                except Exception as exc:
                    logger.warning("bridge.exec failed for pdf header check on %s: %s", path, exc)
                    format_errors.append(f"{path} (pdf): checker error: {exc}")

        all_passed = not (missing or too_small or format_errors or placeholder_text)

        if all_passed:
            summary = "ALL DELIVERABLES OK"
        else:
            parts: List[str] = []
            if missing:
                parts.append("MISSING: " + ", ".join(missing))
            if too_small:
                parts.append("TOO_SMALL: " + ", ".join(too_small))
            if format_errors:
                parts.append("FORMAT_ERRORS: " + " | ".join(format_errors))
            if placeholder_text:
                parts.append("PLACEHOLDERS: " + " | ".join(placeholder_text))
            summary = " | ".join(parts)

        return CheckResult(
            all_passed=all_passed,
            missing=missing,
            too_small=too_small,
            format_errors=format_errors,
            placeholder_text=placeholder_text,
            summary=summary,
        )

    async def check_str(self, bridge: Any, deliverables: List[str]) -> str:
        result = await self.check(bridge, deliverables)
        return result.summary
