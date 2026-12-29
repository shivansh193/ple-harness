"""Turn-0 Project Vault: file indexing, deliverable extraction, placeholder writing, and BM25 search."""

from __future__ import annotations

import asyncio
import base64
import os
import re
import sys
import textwrap
import zipfile
from dataclasses import dataclass, field
from io import BytesIO
from typing import Any, Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Deliverable:
    path: str
    fmt: str
    description: str


@dataclass
class VaultResult:
    indexed_files: Dict[str, str]
    deliverables: List[Deliverable]
    requirements_md: str
    file_list: List[str]


# ---------------------------------------------------------------------------
# Format detection
# ---------------------------------------------------------------------------

_EXT_FMT: Dict[str, str] = {
    ".json": "json",
    ".csv": "csv",
    ".txt": "txt",
    ".md": "md",
    ".pdf": "pdf",
    ".xlsx": "xlsx",
    ".xls": "xlsx",
    ".zip": "zip",
    ".ifc": "ifc",
    ".docx": "docx",
    ".doc": "docx",
    ".py": "py",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".xml": "xml",
    ".html": "html",
    ".htm": "html",
    ".tsv": "csv",
    ".geojson": "json",
    ".ndjson": "json",
}


def _fmt_from_path(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    return _EXT_FMT.get(ext, "txt")


# ---------------------------------------------------------------------------
# Deliverable extraction
# ---------------------------------------------------------------------------

# Extension alternation used across all three regexes
_EXT_ALT = r"(?:json|csv|txt|md|pdf|xlsx|xls|zip|ifc|docx|doc|py|yaml|yml|toml|xml|html|htm|tsv|geojson|ndjson)"

# Match /workspace/... paths that may contain spaces, parentheses, or brackets.
# Pattern: /workspace/ + optional sub-dirs + filename stem (no slash/newline/whitespace
# as the first character) + extension.
# Note: [^\n/]*? allows spaces *inside* the stem, so "my output.csv" is captured.
_WORKSPACE_PATH_RE = re.compile(
    r"/workspace/(?:[^\n/]+/)*[^\n./\s][^\n/]*?\." + _EXT_ALT,
    re.I,
)

# Match backtick-quoted paths starting with /workspace/ or ./
# Backtick is excluded from the stem char-classes so the closing ` is never consumed.
_BACKTICK_PATH_RE = re.compile(
    r"`((?:/workspace/|\./)(?:[^\n/`]+/)*[^\n./`\s][^\n/`]*?\." + _EXT_ALT + r")`",
    re.I,
)

# Match deliverable filenames after action verbs, allowing arbitrary filler words
# (prepositions, articles, etc.) between the verb and the filename.
# Examples that now match:
#   "Save the results to output.xlsx"
#   "Write the data to results.csv"
#   "Generate a report saved as report.pdf"
#
# The filename group has three alternatives (tried left-to-right):
#   Alt 1: explicit /workspace/... absolute path (spaces allowed in stem)
#   Alt 2: explicit ./ relative path (spaces allowed in stem)
#   Alt 3: bare filename beginning with \w (no spaces, but parens/brackets OK)
#
# Requiring the stem to start with a non-space character prevents the filler
# text from being consumed into the filename group.
_SUBMIT_RE = re.compile(
    r"(?:submit|provide|output|produce|generate|write|create|export|save|deliver)\b"
    r"[^\n]{0,120}?"  # non-greedy filler (prepositions, articles, etc.)
    r"[`'\"]?"        # optional opening quote/backtick
    r"("
    # Alt 1: /workspace/ absolute path — stem may contain spaces
    r"/workspace/(?:[^\n/`'\"]+/)*[^\n./`'\"\s][^\n/`'\"]*?\." + _EXT_ALT
    + r"|"
    # Alt 2: ./ relative path — stem may contain spaces
    + r"\./(?:[^\n/`'\"]+/)*[^\n./`'\"\s][^\n/`'\"]*?\." + _EXT_ALT
    + r"|"
    # Alt 3: bare filename starting with word char — no spaces allowed
    + r"\w[\w.()\[\]-]*?\." + _EXT_ALT
    + r")"
    r"[`'\"]?",
    re.I,
)


def extract_deliverables(instruction: str, file_list: List[str]) -> List[Deliverable]:
    """
    Scan the instruction text for explicit output file references.
    Returns a deduplicated list of Deliverable objects.
    """
    seen: set = set()
    deliverables: List[Deliverable] = []

    def _add(path: str, desc: str = "") -> None:
        # Normalise: strip ./ prefix before adding workspace prefix so that
        # ./result.csv and /workspace/result.csv resolve to the same canonical path.
        if path.startswith("./"):
            path = path[2:]
        if not path.startswith("/"):
            path = "/workspace/" + path
        # Resolve embedded ./ segments (e.g. /workspace/./result.csv)
        path = os.path.normpath(path)
        if path in seen:
            return
        seen.add(path)
        deliverables.append(Deliverable(path=path, fmt=_fmt_from_path(path), description=desc))

    # 1. Explicit /workspace/... paths
    for m in _WORKSPACE_PATH_RE.finditer(instruction):
        _add(m.group(0))

    # 2. Backtick-quoted paths
    for m in _BACKTICK_PATH_RE.finditer(instruction):
        _add(m.group(1))

    # 3. "submit X.ext", "provide X.ext", "save the results to X.ext", etc.
    for m in _SUBMIT_RE.finditer(instruction):
        candidate = m.group(1)
        if "/" not in candidate:
            candidate = "/workspace/" + candidate
        _add(candidate, desc=m.group(0))

    return deliverables


# ---------------------------------------------------------------------------
# Minimal placeholder byte generators
# ---------------------------------------------------------------------------

def _minimal_pdf_bytes() -> bytes:
    """Return a minimal valid single-page PDF as bytes."""
    body = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n"
    )
    xref_offset = len(body)
    xref = (
        b"xref\n"
        b"0 4\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
    )
    trailer = (
        b"trailer\n<< /Size 4 /Root 1 0 R >>\n"
        + b"startxref\n"
        + str(xref_offset).encode()
        + b"\n%%EOF\n"
    )
    return body + xref + trailer


def _minimal_xlsx_bytes() -> bytes:
    """Return a minimal valid XLSX file as bytes (uses only stdlib zipfile)."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
            '</Types>')
        zf.writestr("_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
            '</Relationships>')
        zf.writestr("xl/_rels/workbook.xml.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
            '</Relationships>')
        zf.writestr("xl/workbook.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'
            ' xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
            '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets>'
            '</workbook>')
        zf.writestr("xl/worksheets/sheet1.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
            '<sheetData/></worksheet>')
    return buf.getvalue()


def _minimal_docx_bytes() -> bytes:
    """Return a minimal valid DOCX file as bytes."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
            '</Types>')
        zf.writestr("_rels/.rels",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '</Relationships>')
        zf.writestr("word/document.xml",
            '<?xml version="1.0" encoding="UTF-8"?>'
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
            '<w:body><w:p><w:r><w:t>PENDING</w:t></w:r></w:p></w:body>'
            '</w:document>')
    return buf.getvalue()


def _minimal_zip_bytes() -> bytes:
    """Return a minimal valid empty ZIP file as bytes."""
    buf = BytesIO()
    with zipfile.ZipFile(buf, "w") as _zf:
        pass
    return buf.getvalue()


_MINIMAL_IFC = textwrap.dedent("""\
    ISO-10303-21;
    HEADER;
    FILE_DESCRIPTION(('ViewDefinition [CoordinationView]'),'2;1');
    FILE_NAME('placeholder.ifc','2000-01-01T00:00:00',(''),(''),'','','');
    FILE_SCHEMA(('IFC2X3'));
    ENDSEC;
    DATA;
    ENDSEC;
    END-ISO-10303-21;
""")


def _placeholder_content(fmt: str) -> Optional[bytes]:
    """Return placeholder bytes for a given format, or None for text formats."""
    if fmt == "pdf":
        return _minimal_pdf_bytes()
    if fmt == "xlsx":
        return _minimal_xlsx_bytes()
    if fmt == "docx":
        return _minimal_docx_bytes()
    if fmt == "zip":
        return _minimal_zip_bytes()
    return None  # text-based


def _placeholder_text(fmt: str) -> str:
    """Return placeholder text for text-based formats."""
    if fmt == "json":
        return "{}"
    if fmt in ("csv", "tsv"):
        return "col_a,col_b\n"
    if fmt == "ifc":
        return _MINIMAL_IFC
    # txt, md, py, yaml, toml, xml, html, etc.
    return "PENDING\n"


# ---------------------------------------------------------------------------
# Placeholder writing via bridge
# ---------------------------------------------------------------------------

async def _run_bash(bridge: Any, cmd: str) -> str:
    """Execute a bash command via the bridge and return stdout as a string."""
    # Probe for the bridge interface in priority order:
    # 1. bridge.exec(cmd) — taskbridge.Session interface (primary)
    # 2. bridge.bash(cmd)  — legacy / test-double interface
    # 3. bridge.run(cmd)   — legacy / test-double interface
    # 4. subprocess fallback (should not normally be used)
    if hasattr(bridge, "exec"):
        result = await bridge.exec(cmd)
        if isinstance(result, dict):
            return result.get("output") or ""
        return str(result)
    elif hasattr(bridge, "bash"):
        result = await bridge.bash(cmd)
    elif hasattr(bridge, "run"):
        result = await bridge.run(cmd)
    else:
        # Fallback: direct subprocess (should not normally be used)
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            stderr_text = stderr.decode(errors="replace").strip()
            if stderr_text:
                print(
                    f"[vault] _run_bash stderr (rc={proc.returncode}): {stderr_text}",
                    file=sys.stderr,
                )
        return stdout.decode(errors="replace")
    if isinstance(result, str):
        return result
    if hasattr(result, "stdout"):
        return result.stdout or ""
    return str(result)


async def write_placeholders(bridge: Any, deliverables: List[Deliverable]) -> None:
    """
    For each deliverable that does not already exist (or is 0 bytes),
    write a minimal valid placeholder so the submission is never completely empty.
    Logs a warning to stderr if any write operation fails.
    """
    for d in deliverables:
        path = d.path
        # Ensure parent directory exists; capture and check exit code
        parent = os.path.dirname(path)
        if parent:
            mkdir_out = await _run_bash(
                bridge,
                f"mkdir -p {parent!r} 2>&1; echo \"EXIT:$?\"",
            )
            if "EXIT:0" not in mkdir_out:
                print(
                    f"[vault] WARNING: mkdir -p {parent!r} may have failed: {mkdir_out!r}",
                    file=sys.stderr,
                )

        # Check if file already has content
        size_str = (
            await _run_bash(bridge, f"stat --printf=%s {path!r} 2>/dev/null")
        ).strip()
        try:
            existing_size = int(size_str)
        except (ValueError, TypeError):
            existing_size = 0

        if existing_size > 0:
            continue  # Already has content; skip

        binary_content = _placeholder_content(d.fmt)
        if binary_content is not None:
            # Write via python3 inline script using base64 to avoid binary/quoting issues
            encoded = base64.b64encode(binary_content).decode()
            script = (
                f"import base64, pathlib; "
                f"pathlib.Path({path!r}).write_bytes(base64.b64decode({encoded!r}))"
            )
            write_out = await _run_bash(
                bridge,
                f"python3 -c {script!r} 2>&1; echo \"EXIT:$?\"",
            )
            if "EXIT:0" not in write_out:
                print(
                    f"[vault] WARNING: placeholder write failed for {path!r}: {write_out!r}",
                    file=sys.stderr,
                )
        else:
            text_content = _placeholder_text(d.fmt)
            # Write text via python3 to handle encoding correctly
            script = (
                f"import pathlib; "
                f"pathlib.Path({path!r}).write_text({text_content!r}, encoding='utf-8')"
            )
            write_out = await _run_bash(
                bridge,
                f"python3 -c {script!r} 2>&1; echo \"EXIT:$?\"",
            )
            if "EXIT:0" not in write_out:
                print(
                    f"[vault] WARNING: placeholder write failed for {path!r}: {write_out!r}",
                    file=sys.stderr,
                )


# ---------------------------------------------------------------------------
# Requirements formatting
# ---------------------------------------------------------------------------

def format_requirements(deliverables: List[Deliverable], instruction: str) -> str:
    """Format a REQUIREMENTS.md document summarising deliverables and the task."""
    lines = [
        "# REQUIREMENTS",
        "",
        "## Task Instruction",
        "",
        instruction.strip(),
        "",
        "## Expected Deliverables",
        "",
    ]
    if deliverables:
        for i, d in enumerate(deliverables, 1):
            lines.append(f"{i}. `{d.path}` (format: **{d.fmt}**)")
            if d.description:
                lines.append(f"   - {d.description}")
    else:
        lines.append("_No explicit deliverable paths detected in the instruction._")

    lines += [
        "",
        "---",
        f"_Generated by vault.py at turn-0._",
        "",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# BM25 search
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> List[str]:
    return re.findall(r"\w+", text.lower())


def bm25_search(
    query: str,
    vault: VaultResult,
    top_k: int = 5,
) -> List[Tuple[str, str]]:
    """
    BM25Okapi search over indexed_files.
    Falls back to a simple TF-IDF-like scoring if rank_bm25 is unavailable.
    Returns a list of (path, snippet) tuples, ranked by relevance.
    """
    if not vault.indexed_files:
        return []

    paths = list(vault.indexed_files.keys())
    corpus_texts = [vault.indexed_files[p] for p in paths]
    tokenized_corpus = [_tokenize(t) for t in corpus_texts]
    query_tokens = _tokenize(query)

    if not query_tokens:
        return []

    try:
        from rank_bm25 import BM25Okapi  # type: ignore

        bm25 = BM25Okapi(tokenized_corpus)
        scores = bm25.get_scores(query_tokens)
    except ImportError:
        # Fallback: simple term-frequency scoring
        import math

        N = len(tokenized_corpus)
        # Document frequency
        df: Dict[str, int] = {}
        for tokens in tokenized_corpus:
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1

        scores_list = []
        for tokens in tokenized_corpus:
            tf: Dict[str, int] = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            score = 0.0
            for qt in query_tokens:
                if qt in tf:
                    idf = math.log((N + 1) / (df.get(qt, 0) + 1)) + 1
                    score += tf[qt] * idf
            scores_list.append(score)
        scores = scores_list

    # Rank
    ranked = sorted(
        range(len(paths)), key=lambda i: scores[i], reverse=True
    )[:top_k]

    results: List[Tuple[str, str]] = []
    for idx in ranked:
        if scores[idx] <= 0:
            break
        path = paths[idx]
        text = corpus_texts[idx]
        # Build a brief snippet: first 300 chars that mention any query token
        snippet = ""
        lower_text = text.lower()
        for qt in query_tokens:
            pos = lower_text.find(qt)
            if pos != -1:
                start = max(0, pos - 60)
                end = min(len(text), pos + 240)
                snippet = "..." + text[start:end].replace("\n", " ") + "..."
                break
        if not snippet:
            snippet = text[:300].replace("\n", " ")
        results.append((path, snippet))

    return results


# ---------------------------------------------------------------------------
# Binary file text extraction helpers
# ---------------------------------------------------------------------------

def _b64_exec_cmd(script: str) -> str:
    """
    Return a bash command that executes *script* (a Python source string) by
    base64-decoding it at runtime, completely avoiding shell quoting issues
    with binary data, special characters, or multi-line code.
    """
    encoded = base64.b64encode(script.encode()).decode()
    return (
        f"python3 -c "
        f"\"import base64; exec(base64.b64decode('{encoded}').decode())\" "
        f"2>/dev/null"
    )


async def _extract_xlsx_text(bridge: Any, path: str) -> str:
    """Extract searchable text from an XLSX file by parsing its XML internals."""
    script = textwrap.dedent(f"""
import zipfile, xml.etree.ElementTree as ET
path = {path!r}
try:
    ns = 'http://schemas.openxmlformats.org/spreadsheetml/2006/main'
    texts = []
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        # Shared strings table (maps index -> display string)
        shared: list = []
        if 'xl/sharedStrings.xml' in names:
            root = ET.fromstring(zf.read('xl/sharedStrings.xml'))
            for si in root:
                t = ''.join(e.text or '' for e in si.iter() if e.text)
                shared.append(t.strip())
        texts.extend(s for s in shared if s)
        # Individual cell values from each worksheet
        for name in names:
            if 'worksheets/sheet' in name and name.endswith('.xml'):
                root = ET.fromstring(zf.read(name))
                for c in root.iter(f'{{{ns}}}c'):
                    v = c.find(f'{{{ns}}}v')
                    if v is None or not v.text:
                        continue
                    if c.get('t', '') == 's':
                        # shared string reference
                        try:
                            texts.append(shared[int(v.text)])
                        except (IndexError, ValueError):
                            pass
                    else:
                        texts.append(v.text)
    print(' '.join(str(t) for t in texts[:5000]))
except Exception:
    pass
""").strip()
    result = await _run_bash(bridge, _b64_exec_cmd(script))
    return result.strip()


async def _extract_docx_text(bridge: Any, path: str) -> str:
    """Extract text from a DOCX file by parsing word/document.xml."""
    script = textwrap.dedent(f"""
import zipfile, xml.etree.ElementTree as ET
path = {path!r}
try:
    ns = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
    texts = []
    with zipfile.ZipFile(path) as zf:
        for name in zf.namelist():
            if name.endswith('.xml') and ('document' in name or 'header' in name or 'footer' in name):
                root = ET.fromstring(zf.read(name))
                for t in root.iter(f'{{{ns}}}t'):
                    if t.text and t.text.strip():
                        texts.append(t.text.strip())
    print(' '.join(texts[:5000]))
except Exception:
    pass
""").strip()
    result = await _run_bash(bridge, _b64_exec_cmd(script))
    return result.strip()


async def _extract_pdf_text(bridge: Any, path: str) -> str:
    """
    Extract text from a PDF file.  Tries pdftotext first (fast, accurate),
    then falls back to a regex-based extraction of PDF string literals.
    """
    # Attempt 1: pdftotext (may not be installed)
    result = await _run_bash(
        bridge,
        f"pdftotext {path!r} - 2>/dev/null | head -c 10000",
    )
    if result.strip():
        return result.strip()

    # Attempt 2: stdlib-only fallback — extract parenthesised string literals
    # from PDF stream objects.  Imperfect but gives BM25 something to work with.
    script = textwrap.dedent(f"""
import re
path = {path!r}
try:
    data = open(path, 'rb').read(500_000)
    streams = re.findall(rb'stream\\r?\\n(.*?)\\r?\\nendstream', data, re.DOTALL)
    texts = []
    for s in streams:
        decoded = s.decode('latin-1', errors='ignore')
        parts = re.findall(r'\\(([^){{}}\\\\]{{1,200}})\\)', decoded)
        texts.extend(p for p in parts if any(c.isalpha() for c in p))
    print(' '.join(texts[:3000]))
except Exception:
    pass
""").strip()
    result = await _run_bash(bridge, _b64_exec_cmd(script))
    return result.strip()


async def _extract_zip_listing(bridge: Any, path: str) -> str:
    """Return a newline-separated listing of files inside a ZIP archive."""
    script = textwrap.dedent(f"""
import zipfile
path = {path!r}
try:
    with zipfile.ZipFile(path) as zf:
        print('\\n'.join(zf.namelist()))
except Exception:
    pass
""").strip()
    result = await _run_bash(bridge, _b64_exec_cmd(script))
    return result.strip()


# ---------------------------------------------------------------------------
# File indexing helpers
# ---------------------------------------------------------------------------

_TEXT_EXTENSIONS = {
    ".txt", ".md", ".py", ".js", ".ts", ".json", ".yaml", ".yml",
    ".toml", ".csv", ".tsv", ".xml", ".html", ".htm", ".rst", ".cfg",
    ".ini", ".sh", ".bat", ".sql", ".r", ".c", ".cpp", ".h", ".go",
    ".rb", ".java", ".kt", ".swift", ".rs", ".scala", ".lua", ".pl",
    ".geojson", ".ndjson", ".ifc",
}

# Binary formats that benefit from text extraction for BM25 coverage
_BINARY_EXTRACTABLE = {
    ".xlsx": "_extract_xlsx_text",
    ".xls": "_extract_xlsx_text",
    ".docx": "_extract_docx_text",
    ".doc": "_extract_docx_text",
    ".pdf": "_extract_pdf_text",
    ".zip": "_extract_zip_listing",
}

_MAX_FILE_SIZE = 200 * 1024   # 200 KB for plain text
_MAX_BINARY_SIZE = 5 * 1024 * 1024  # 5 MB for binary extraction


async def _index_files(bridge: Any, file_list: List[str]) -> Dict[str, str]:
    """
    Read text files smaller than 200 KB into a dict keyed by path.
    Also extracts searchable text from binary deliverable formats (xlsx, pdf,
    docx, zip) so BM25 search has coverage over those common PLE deliverables.
    """
    indexed: Dict[str, str] = {}
    for path in file_list:
        ext = os.path.splitext(path)[1].lower()

        if ext in _TEXT_EXTENSIONS:
            # Plain-text path: enforce 200 KB size limit
            size_str = (
                await _run_bash(bridge, f"stat --printf=%s {path!r} 2>/dev/null")
            ).strip()
            try:
                size = int(size_str)
            except (ValueError, TypeError):
                continue
            if size > _MAX_FILE_SIZE:
                continue
            content = await _run_bash(bridge, f"cat {path!r} 2>/dev/null")
            if content is not None:
                indexed[path] = content

        elif ext in _BINARY_EXTRACTABLE:
            # Binary format: check size, then extract text
            size_str = (
                await _run_bash(bridge, f"stat --printf=%s {path!r} 2>/dev/null")
            ).strip()
            try:
                size = int(size_str)
            except (ValueError, TypeError):
                continue
            if size > _MAX_BINARY_SIZE:
                continue

            extractor_name = _BINARY_EXTRACTABLE[ext]
            extractor = {
                "_extract_xlsx_text": _extract_xlsx_text,
                "_extract_docx_text": _extract_docx_text,
                "_extract_pdf_text": _extract_pdf_text,
                "_extract_zip_listing": _extract_zip_listing,
            }[extractor_name]

            content = await extractor(bridge, path)
            if content:
                indexed[path] = content

    return indexed


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

async def build_vault(bridge: Any, instruction: str) -> VaultResult:
    """
    Turn-0 vault construction:
      1. List all workspace files via `find /workspace`.
      2. Read text files < 200 KB into indexed_files; extract searchable text
         from binary files (xlsx, pdf, docx, zip) for BM25 coverage.
      3. Extract deliverables from the instruction and file list.
      4. Write placeholder files IMMEDIATELY for every deliverable.
      5. Write REQUIREMENTS.md to /workspace.
      6. Return a VaultResult.
    """
    # 1. List all workspace files
    raw_listing = await _run_bash(
        bridge,
        "find /workspace -type f 2>/dev/null | sort",
    )
    file_list: List[str] = [
        line.strip()
        for line in raw_listing.splitlines()
        if line.strip()
    ]

    # 2. Index text files (and extract text from binary deliverable formats)
    indexed_files = await _index_files(bridge, file_list)

    # 3. Extract deliverables
    deliverables = extract_deliverables(instruction, file_list)

    # 4. Write placeholders immediately
    await write_placeholders(bridge, deliverables)

    # 5. Write REQUIREMENTS.md
    requirements_md = format_requirements(deliverables, instruction)
    req_path = "/workspace/REQUIREMENTS.md"
    script = (
        f"import pathlib; "
        f"pathlib.Path({req_path!r}).write_text({requirements_md!r}, encoding='utf-8')"
    )
    write_out = await _run_bash(
        bridge,
        f"python3 -c {script!r} 2>&1; echo \"EXIT:$?\"",
    )
    if "EXIT:0" not in write_out:
        print(
            f"[vault] WARNING: failed to write REQUIREMENTS.md: {write_out!r}",
            file=sys.stderr,
        )

    # Update file_list to include newly written files
    if req_path not in file_list:
        file_list.append(req_path)
    for d in deliverables:
        if d.path not in file_list:
            file_list.append(d.path)

    return VaultResult(
        indexed_files=indexed_files,
        deliverables=deliverables,
        requirements_md=requirements_md,
        file_list=file_list,
    )
