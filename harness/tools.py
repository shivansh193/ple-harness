"""OpenAI-format tool schemas and dispatch router for the PLE harness."""

from __future__ import annotations

import dataclasses
import json
import os
import re
import textwrap
import time
from typing import Any, List, Tuple

from .vault import bm25_search as _vault_bm25_search, VaultResult
from .checker import DeliverableChecker


# ---------------------------------------------------------------------------
# Tool schema helpers
# ---------------------------------------------------------------------------

def _tool(name: str, description: str, required: list[str], **properties: Any) -> dict[str, Any]:
    """Build a single OpenAI function-tool definition."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


# ---------------------------------------------------------------------------
# Tool schemas
# ---------------------------------------------------------------------------

tool_schemas: list[dict[str, Any]] = [
    _tool(
        "bash",
        (
            "Run a bash command in the task container and return its exit code and output. "
            "Each call starts a new shell in the working directory: only files persist between calls."
        ),
        ["command"],
        command={"type": "string", "description": "The shell command to execute."},
        timeout_sec={
            "type": "integer",
            "description": "Stop the command after this many seconds (default 120).",
        },
    ),
    _tool(
        "read_file",
        "Read a text file from the task container.",
        ["path"],
        path={"type": "string", "description": "Absolute or relative path to the file."},
    ),
    _tool(
        "write_file",
        (
            "Create or overwrite a file in the task container; parent directories are created. "
            "Use append=true to add to the end of an existing file."
        ),
        ["path", "content"],
        path={"type": "string", "description": "Destination path for the file."},
        content={"type": "string", "description": "Text content to write."},
        append={
            "type": "boolean",
            "description": "Add to the end of the file instead of overwriting (default false).",
        },
    ),
    _tool(
        "list_files",
        "List files inside a directory recursively, up to 200 results, sorted.",
        ["directory"],
        directory={"type": "string", "description": "Directory path to list."},
    ),
    _tool(
        "vault_search",
        (
            "Search the Obsidian-style Project Vault by #tags, status, wikilink connections, "
            "keywords/regex, document ID/filename, or override edges."
        ),
        [],
        query={"type": "string", "description": "Keyword or regex query."},
        tags={"type": "array", "items": {"type": "string"}, "description": "Filter by these #tags."},
        tag={"type": "string", "description": "Single tag shorthand."},
        status={
            "type": "string",
            "enum": ["active", "superseded", "conflicted", "verified", ""],
            "description": "Filter by document status.",
        },
        links_to={"type": "string", "description": "Return docs that link to this document."},
        doc={"type": "string", "description": "Filter to a specific document ID or filename."},
        overrides_only={"type": "boolean", "description": "Return only override-edge documents."},
        limit={"type": "integer", "description": "Maximum number of results (default 20)."},
    ),
    _tool(
        "check_deliverables",
        "Run deterministic checks against the project deliverables and return a pass/fail report.",
        [],
    ),
    _tool(
        "view_image",
        (
            "Look at an image file (png, jpg, gif, webp, bmp, tif) or a page of a PDF. "
            "For PDFs the text layer is extracted; for raster images a description is returned."
        ),
        ["path"],
        path={"type": "string", "description": "Path to the image or PDF."},
        page={
            "type": "integer",
            "description": "PDF page number, 0-indexed (default 0).",
        },
        region={
            "type": "string",
            "description": (
                "Optional crop as fractions of width and height: 'x0,y0,x1,y1'. "
                "Example: '0.5,0,1,0.5' is the top-right quarter."
            ),
        },
    ),
    _tool(
        "write_docx",
        "Write a Word document (.docx) from Markdown or plain text content.",
        ["path", "content"],
        path={"type": "string", "description": "Destination .docx path."},
        content={"type": "string", "description": "Markdown or plain-text body of the document."},
        title={"type": "string", "description": "Optional document title (added as heading 1)."},
    ),
    _tool(
        "mcp_call",
        "Run one of the task's own MCP tools by name with a JSON arguments object.",
        ["tool", "arguments"],
        tool={"type": "string", "description": "MCP tool name to invoke."},
        arguments={"type": "object", "description": "Arguments to pass to the MCP tool."},
    ),
]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

async def _view_image(
    bridge: Any, path: str, page: int = 0, llm_client: Any = None
) -> str:
    """Extract text from a PDF page or describe an image file."""
    lower = path.lower()
    if lower.endswith(".pdf"):
        script = textwrap.dedent(f"""\
            import fitz
            doc = fitz.open({json.dumps(path)})
            p = doc[{page}]
            print(p.get_text()[:3000])
        """)
        cmd = f"python3 -c {json.dumps(script)}"
        result = await bridge.exec(cmd)
        content = _extract_text(result)
        return content[:3000] if content else f"(no text extracted from PDF page {page})"
    else:
        # Read the image as base64 so we have the raw bytes available.
        b64_cmd = f"base64 -w 0 {json.dumps(path)} 2>/dev/null"
        b64_result = await bridge.exec(b64_cmd)
        b64_data = _extract_text(b64_result).strip()

        # Determine MIME type from extension.
        ext = os.path.splitext(lower)[1].lstrip(".")
        mime_map = {
            "jpg": "image/jpeg", "jpeg": "image/jpeg",
            "png": "image/png", "gif": "image/gif",
            "webp": "image/webp", "bmp": "image/bmp",
            "tif": "image/tiff", "tiff": "image/tiff",
        }
        mime = mime_map.get(ext, "image/png")

        # Attempt a vision-model description when llm_client is available.
        if b64_data and llm_client is not None:
            data_uri = f"data:{mime};base64,{b64_data}"
            description = await _describe_image_via_llm(llm_client, data_uri)
            if description:
                return description

        # Fallback: use PIL for dimensions / colour space info plus OCR if tesseract is present.
        info_script = textwrap.dedent(f"""\
            import sys
            path = {json.dumps(path)}
            info = []
            try:
                from PIL import Image
                img = Image.open(path)
                info.append(f"Format: {{img.format}}")
                info.append(f"Size: {{img.size[0]}}x{{img.size[1]}} pixels")
                info.append(f"Mode: {{img.mode}}")
                if img.mode in ("RGB", "RGBA", "P"):
                    thumb = img.convert("RGB").resize((50, 50))
                    r_sum = g_sum = b_sum = count = 0
                    for r, g, b in thumb.getdata():
                        r_sum += r; g_sum += g; b_sum += b; count += 1
                    info.append(f"Avg colour (R,G,B): ({{r_sum//count}}, {{g_sum//count}}, {{b_sum//count}})")
            except Exception as e:
                info.append(f"PIL unavailable: {{e}}")
            # Try OCR for text content
            try:
                import pytesseract
                from PIL import Image as _Img
                text = pytesseract.image_to_string(_Img.open(path)).strip()
                if text:
                    info.append(f"Extracted text (OCR): {{text[:800]}}")
            except Exception:
                pass
            print("\\n".join(info))
        """)
        info_result = await bridge.exec(f"python3 -c {json.dumps(info_script)}")
        info_text = _extract_text(info_result).strip()

        if b64_data:
            # Include a data URI so a multimodal caller can inspect the raw image.
            header = f"Image: {path}\n{info_text}" if info_text else f"Image: {path}"
            data_line = f"\n[image/data-uri:{mime};base64 length={len(b64_data)}]"
            return header + data_line
        return f"Image: {path}\n{info_text}" if info_text else f"Image: {path} (could not read file)"


async def _describe_image_via_llm(llm_client: Any, data_uri: str) -> str:
    """
    Ask the llm_client to describe an image given as a data URI.
    Returns the description string, or "" on failure.
    """
    try:
        # OpenAI-compatible async chat completions (gpt-4o / vision)
        if hasattr(llm_client, "chat") and hasattr(llm_client.chat, "completions"):
            resp = await llm_client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": data_uri}},
                            {
                                "type": "text",
                                "text": (
                                    "Describe this image in detail, including its content, "
                                    "layout, any visible text, charts, or diagrams."
                                ),
                            },
                        ],
                    }
                ],
                max_tokens=800,
            )
            return resp.choices[0].message.content or ""
    except Exception:
        pass

    try:
        # Anthropic-compatible async messages API
        if hasattr(llm_client, "messages") and hasattr(llm_client.messages, "create"):
            resp = await llm_client.messages.create(
                model="claude-3-5-sonnet-20241022",
                max_tokens=800,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {"type": "url", "url": data_uri},
                            },
                            {
                                "type": "text",
                                "text": (
                                    "Describe this image in detail, including its content, "
                                    "layout, any visible text, charts, or diagrams."
                                ),
                            },
                        ],
                    }
                ],
            )
            return resp.content[0].text if resp.content else ""
    except Exception:
        pass

    return ""


async def _write_docx(bridge: Any, path: str, content: str, title: str = "") -> str:
    """Generate a .docx from plain text / markdown using python-docx via bash."""
    # Escape the user content so it can be safely embedded in a python string literal.
    escaped_content = json.dumps(content)
    escaped_title = json.dumps(title)
    escaped_path = json.dumps(path)

    script = textwrap.dedent(f"""\
        from docx import Document
        import os, textwrap

        path = {escaped_path}
        title = {escaped_title}
        raw = {escaped_content}

        doc = Document()
        if title:
            doc.add_heading(title, level=1)
        for para in raw.splitlines():
            doc.add_paragraph(para)
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        doc.save(path)
        print(f"Written: {{path}}")
    """)

    # Use a unique temp path to avoid races between concurrent calls.
    tmp_script = f"/tmp/_ple_write_docx_{os.getpid()}_{int(time.time() * 1000)}.py"
    await bridge.write_file(tmp_script, script)
    result = await bridge.exec(f"python3 {json.dumps(tmp_script)}")
    # Clean up temp script; ignore errors.
    await bridge.exec(f"rm -f {json.dumps(tmp_script)}")
    output = _extract_text(result).strip()
    if not output:
        raise RuntimeError(f"write_docx produced no output for path {path!r}")
    return output


def _extract_text(result: Any) -> str:
    """Pull a plain string out of whatever bridge.exec / bridge.call_tool returns."""
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        # Try common keys
        for key in ("stdout", "output", "text", "content", "result"):
            if key in result and isinstance(result[key], str):
                return result[key]
        return json.dumps(result)
    return str(result)


# ---------------------------------------------------------------------------
# Vault search helpers
# ---------------------------------------------------------------------------

def _apply_vault_filters(
    indexed_files: dict,
    tags: list,
    status_filter: str,
    links_to: str,
    doc_filter: str,
    overrides_only: bool,
) -> dict:
    """
    Return a subset of indexed_files that passes all specified filters.
    Filters are ANDed together; unset filters (empty / False) are skipped.
    """
    files = dict(indexed_files)

    # Filter to a specific document by filename or path fragment.
    if doc_filter:
        doc_lower = doc_filter.lower()
        files = {p: c for p, c in files.items() if doc_lower in p.lower()}

    # Filter by #tags (each tag must appear as a hashtag in the document content).
    for tag in tags:
        # Normalise: strip a leading '#' the caller may have included.
        bare_tag = tag.lstrip("#")
        # Match '#tag' followed by a word boundary (space, punctuation, end).
        pattern = re.compile(r"#" + re.escape(bare_tag) + r"(?!\w)", re.I)
        files = {p: c for p, c in files.items() if pattern.search(c)}

    # Filter by status field (YAML front-matter or inline `status: value`).
    if status_filter:
        status_re = re.compile(
            r"(?:^|\n)\s*status\s*[:=]\s*" + re.escape(status_filter) + r"\s*(?:\n|$)",
            re.I,
        )
        files = {p: c for p, c in files.items() if status_re.search(c)}

    # Filter to documents that contain a wikilink to the given target.
    if links_to:
        link_target = links_to.strip("[]")
        link_re = re.compile(
            r"\[\[" + re.escape(link_target) + r"(?:\|[^\]]+)?\]\]", re.I
        )
        files = {p: c for p, c in files.items() if link_re.search(c)}

    # Filter to documents that contain override-edge markers.
    if overrides_only:
        override_re = re.compile(r"overrides?\s*:", re.I)
        files = {p: c for p, c in files.items() if override_re.search(c)}

    return files


def _vault_search_filtered(
    query: str,
    vault: Any,
    limit: int = 20,
    tags: list = (),
    status_filter: str = "",
    links_to: str = "",
    doc_filter: str = "",
    overrides_only: bool = False,
) -> List[Tuple[str, str]]:
    """
    Apply structural filters to vault.indexed_files, then run BM25 from vault.py.
    Returns a list of (path, snippet) tuples.
    """
    if vault is None or not hasattr(vault, "indexed_files"):
        return []

    filtered = _apply_vault_filters(
        vault.indexed_files,
        list(tags),
        status_filter,
        links_to,
        doc_filter,
        bool(overrides_only),
    )

    if not filtered:
        return []

    # Build a temporary VaultResult with only the filtered corpus.
    try:
        filtered_vault: Any = dataclasses.replace(vault, indexed_files=filtered)
    except Exception:
        # Fallback if dataclasses.replace is unavailable for this object.
        filtered_vault = vault

    if query:
        return _vault_bm25_search(query, filtered_vault, top_k=limit)
    else:
        # No text query: return all filtered files up to limit.
        results: List[Tuple[str, str]] = []
        for p, c in list(filtered.items())[:limit]:
            snippet = c[:300].replace("\n", " ")
            results.append((p, snippet))
        return results


def _format_vault_results(results: list) -> str:
    if not results:
        return "(no vault documents matched)"
    lines = []
    for i, item in enumerate(results, 1):
        if isinstance(item, tuple) and len(item) == 2:
            path, snippet = item
            lines.append(f"{i}. [{path}]\n   {snippet}")
        elif isinstance(item, dict):
            title = item.get("title") or item.get("id") or item.get("path") or f"doc-{i}"
            snippet = (item.get("text") or item.get("content") or "")[:200].replace("\n", " ")
            tag_list = item.get("tags") or []
            tag_str = " ".join(f"#{t}" for t in tag_list) if tag_list else ""
            prefix = f"{i}. [{title}]"
            if tag_str:
                prefix += f" {tag_str}"
            lines.append(f"{prefix}\n   {snippet}")
        else:
            lines.append(f"{i}. {item}")
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Main dispatch router
# ---------------------------------------------------------------------------

async def dispatch(
    tool_name: str,
    args: dict[str, Any],
    bridge: Any,
    vault: Any,
    llm_client: Any,
) -> str:
    """
    Route a tool call to the appropriate implementation and return a string result.

    Parameters
    ----------
    tool_name : str
        Name of the tool to invoke (must be one of the nine registered tools).
    args : dict
        Keyword arguments as parsed from the model's tool call.
    bridge : Any
        Task bridge object (taskbridge.Session) that exposes `exec(cmd, timeout_sec)`,
        `read_file(path)`, and `write_file(path, data, append)`.
    vault : Any
        Vault object used by vault_search.
    llm_client : Any
        LLM client used by view_image for visual description.

    Returns
    -------
    str
        Result string to pass back to the model as a tool result.
    """

    try:
        if tool_name == "bash":
            command = args.get("command", "")
            timeout_sec = args.get("timeout_sec", 120)
            # bridge.exec() is the Session-compatible interface (taskbridge.Session.exec)
            result = await bridge.exec(command, timeout_sec)
            return _extract_text(result)[:10000]

        elif tool_name == "read_file":
            path = args.get("path", "")
            # bridge.read_file() returns bytes; decode for the model
            data = await bridge.read_file(path)
            if isinstance(data, (bytes, bytearray)):
                return data.decode("utf-8", "replace")[:200000]
            return str(data)[:200000]

        elif tool_name == "write_file":
            path = args.get("path", "")
            content = args.get("content", "")
            append = args.get("append", False)
            # bridge.write_file() is the Session-compatible interface
            await bridge.write_file(path, content, append=append)
            return f"Written: {path}"

        elif tool_name == "list_files":
            directory = args.get("directory", ".")
            cmd = f"find {json.dumps(directory)} -type f | sort | head -200"
            result = await bridge.exec(cmd)
            return _extract_text(result)[:10000]

        elif tool_name == "vault_search":
            query = args.get("query", "")
            limit = int(args.get("limit", 20))

            # Collect tag filters (supports both 'tags' array and 'tag' shorthand).
            tags: list = list(args.get("tags") or [])
            tag_single = args.get("tag", "")
            if tag_single:
                tags.append(tag_single)

            status_filter = args.get("status", "") or ""
            links_to = args.get("links_to", "") or ""
            doc_filter = args.get("doc", "") or ""
            overrides_only = bool(args.get("overrides_only", False))

            results = _vault_search_filtered(
                query=query,
                vault=vault,
                limit=limit,
                tags=tags,
                status_filter=status_filter,
                links_to=links_to,
                doc_filter=doc_filter,
                overrides_only=overrides_only,
            )
            return _format_vault_results(results)

        elif tool_name == "check_deliverables":
            raw_deliverables = getattr(vault, "deliverables", None) or []
            # harness.checker.DeliverableChecker.check_str expects List[str] paths,
            # but vault.deliverables is List[Deliverable] dataclass objects.
            paths = [
                d.path if hasattr(d, "path") else str(d)
                for d in raw_deliverables
            ]
            checker = DeliverableChecker()
            return await checker.check_str(bridge, paths)

        elif tool_name == "view_image":
            path = args.get("path", "")
            page = int(args.get("page", 0))
            return await _view_image(bridge, path, page=page, llm_client=llm_client)

        elif tool_name == "write_docx":
            path = args.get("path", "")
            content = args.get("content", "")
            title = args.get("title", "")
            return await _write_docx(bridge, path, content, title=title)

        elif tool_name == "mcp_call":
            mcp_tool = args.get("tool", "")
            mcp_args = args.get("arguments", {})
            # MCPClient.call_tool(name, arguments) is the correct interface.
            # bridge.call_tool is available on MCPClient, not on Session;
            # guard with hasattr so the error is clear if the bridge lacks it.
            if hasattr(bridge, "call_tool"):
                result = await bridge.call_tool(mcp_tool, mcp_args)
                return _extract_text(result)[:10000]
            return f"[mcp_call] bridge does not support direct MCP tool calls; tool={mcp_tool!r}"

        else:
            return f"Unknown tool: {tool_name}"

    except Exception as exc:
        # Catch all errors so a single bad tool call cannot kill the agent loop.
        return f"[tool error] {tool_name} raised {type(exc).__name__}: {exc}"
