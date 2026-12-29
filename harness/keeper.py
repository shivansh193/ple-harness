"""Keeps the last deliverables that passed the checker, and catches rebuilds that lose content.

QA Layer 3: Snapshots deliverables after they pass QA. Restores if verifier fails.

Late rework can rebuild a deliverable smaller than an earlier version that already passed the
checker: a table losing most of its rows, a document losing sections. The checker can still
pass (it checks format, not coverage), and the grader then scores the poorer version.

So each time the checker passes, the deliverables are snapshotted by copying them to the
snapshot directory along with a manifest. If the verifier fails, the snapshot is restored.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import shlex
from typing import Any

logger = logging.getLogger(__name__)

MANIFEST_FILENAME = "_keeper_manifest.json"


class Keeper:
    """Snapshots deliverables after they pass QA; restores them if the verifier later fails."""

    def __init__(self, snapshot_dir: str = "/tmp/_ple_keeper") -> None:
        self.snapshot_dir = snapshot_dir
        self._has_snapshot = False
        self._manifest: dict[str, str] = {}  # flat_name -> original_path

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _flat_name(self, path: str) -> str:
        """Convert an absolute path to a flat filename safe for a single directory.

        Uses the SHA-256 hex digest of the path so that every distinct path maps
        to a unique, filesystem-safe name with no collisions — even when path
        components contain underscores or other characters that a simple
        slash-to-underscore replacement would conflate.
        """
        return hashlib.sha256(path.encode()).hexdigest()

    async def _bash(self, bridge: Any, command: str) -> dict[str, Any]:
        """Run a shell command via the bridge and return the result dict.

        Uses bridge.exec() which is the taskbridge.Session-compatible interface.
        The returned dict contains 'output' and 'exit_code' keys.
        """
        return await bridge.exec(command)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def snapshot(self, bridge: Any, deliverables: list[str]) -> None:
        """Copy every deliverable into the snapshot directory and write a manifest.

        Parameters
        ----------
        bridge:
            Tool bridge that exposes ``call_tool("bash", {...})``.
        deliverables:
            Absolute paths to the deliverable files to snapshot.
        """
        if not deliverables:
            logger.warning("keeper.snapshot: no deliverables supplied; skipping")
            return

        snap = shlex.quote(self.snapshot_dir)

        # Ensure the snapshot directory exists and is empty.
        await self._bash(bridge, f"rm -rf {snap} && mkdir -p {snap}")

        # Build the manifest and copy files.
        manifest: dict[str, str] = {}
        copy_errors: list[str] = []

        for path in deliverables:
            flat = self._flat_name(path)
            dest = os.path.join(self.snapshot_dir, flat)
            result = await self._bash(
                bridge,
                f"cp {shlex.quote(path)} {shlex.quote(dest)} 2>&1 && echo __OK__",
            )
            output = (result.get("output") or "").strip()
            if "__OK__" in output:
                manifest[flat] = path
            else:
                copy_errors.append(f"{path}: {output}")
                logger.warning("keeper.snapshot: failed to copy %s: %s", path, output)

        if not manifest:
            logger.error("keeper.snapshot: no files were copied successfully; aborting snapshot")
            return

        # Write the manifest to disk.  The JSON may contain any character (including
        # double-quotes, backslashes, newlines) so we base64-encode it before passing
        # it through the shell, which makes the value completely shell-safe.
        manifest_path = os.path.join(self.snapshot_dir, MANIFEST_FILENAME)
        manifest_json = json.dumps(manifest)
        manifest_b64 = base64.b64encode(manifest_json.encode()).decode()
        write_cmd = (
            f"echo {shlex.quote(manifest_b64)} | base64 -d > {shlex.quote(manifest_path)}"
        )
        result = await self._bash(bridge, write_cmd)
        exit_code = result.get("exit_code", result.get("returncode"))
        if exit_code not in (None, 0):
            logger.error(
                "keeper.snapshot: manifest write failed (exit %s): %s",
                exit_code,
                (result.get("output") or "")[:300],
            )
            return

        self._manifest = manifest
        self._has_snapshot = True

        if copy_errors:
            logger.warning(
                "keeper.snapshot: snapshot created but %d file(s) could not be copied: %s",
                len(copy_errors),
                "; ".join(copy_errors[:5]),
            )
        else:
            logger.info(
                "keeper.snapshot: snapshotted %d file(s) to %s",
                len(manifest),
                self.snapshot_dir,
            )

    async def restore(self, bridge: Any, deliverables: list[str]) -> bool:  # noqa: ARG002
        """Restore the snapshotted deliverables to their original paths.

        Parameters
        ----------
        bridge:
            Tool bridge that exposes ``call_tool("bash", {...})``.
        deliverables:
            Absolute paths that were originally snapshotted.  The argument is
            accepted for API symmetry but the authoritative mapping is taken
            from the stored manifest so that partial snapshots are handled
            correctly.

        Returns
        -------
        bool
            ``True`` if at least one file was restored successfully,
            ``False`` otherwise (including when no snapshot exists).
        """
        manifest_path = os.path.join(self.snapshot_dir, MANIFEST_FILENAME)

        # Before trusting the in-memory flag, probe the on-disk manifest so that
        # a process restart (which resets _has_snapshot to False) does not
        # permanently disable restore().  If the manifest file exists on disk we
        # proceed regardless of the in-memory flag; if it does not exist and the
        # flag is also False there is genuinely no snapshot to restore.
        if not self._has_snapshot:
            check_result = await self._bash(
                bridge,
                f"test -f {shlex.quote(manifest_path)} && echo __EXISTS__",
            )
            check_output = (check_result.get("output") or "").strip()
            if "__EXISTS__" not in check_output:
                logger.warning("keeper.restore: no snapshot available; nothing to restore")
                return False
            # On-disk manifest found after a process restart — continue.
            logger.info(
                "keeper.restore: on-disk manifest found after process restart; proceeding"
            )

        # Re-read the on-disk manifest so the state survives process restarts
        # (the in-memory ``self._manifest`` may already be populated, but we
        # prefer the canonical on-disk copy when it exists).
        read_result = await self._bash(
            bridge,
            f"cat {shlex.quote(manifest_path)} 2>&1",
        )
        output = (read_result.get("output") or "").strip()
        try:
            manifest: dict[str, str] = json.loads(output)
        except json.JSONDecodeError:
            logger.error(
                "keeper.restore: could not parse on-disk manifest (%s); "
                "falling back to in-memory manifest",
                output[:200],
            )
            manifest = self._manifest

        if not manifest:
            logger.error("keeper.restore: manifest is empty; cannot restore")
            return False

        restored_count = 0
        for flat, original_path in manifest.items():
            src = os.path.join(self.snapshot_dir, flat)
            # Ensure the target directory exists before copying.
            dest_dir = shlex.quote(os.path.dirname(original_path))
            cp_cmd = (
                f"mkdir -p {dest_dir} && "
                f"cp {shlex.quote(src)} {shlex.quote(original_path)} 2>&1 && echo __OK__"
            )
            result = await self._bash(bridge, cp_cmd)
            cp_output = (result.get("output") or "").strip()
            if "__OK__" in cp_output:
                restored_count += 1
                logger.info("keeper.restore: restored %s -> %s", src, original_path)
            else:
                logger.warning(
                    "keeper.restore: failed to restore %s -> %s: %s",
                    src,
                    original_path,
                    cp_output[:300],
                )

        success = restored_count > 0
        if success:
            logger.info(
                "keeper.restore: restored %d/%d file(s) from %s",
                restored_count,
                len(manifest),
                self.snapshot_dir,
            )
        else:
            logger.error(
                "keeper.restore: could not restore any files from %s",
                self.snapshot_dir,
            )
        return success

    def has_snapshot(self) -> bool:
        """Return ``True`` if a snapshot has been successfully taken this session."""
        return self._has_snapshot
