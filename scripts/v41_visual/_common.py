# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared helpers for the V4.1 visual validation scripts: reports, commands and labels."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

VERIFIED = "verified"
NOT_VERIFIED = "not verified"
BLOCKED = "blocked"
LABELS = (VERIFIED, NOT_VERIFIED, BLOCKED)


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run_cmd(cmd, timeout=30, cwd=None, env=None):
    """Run a command and return a truncated record. Never raises."""
    record = {"cmd": cmd if isinstance(cmd, str) else " ".join(cmd), "rc": None, "out": "", "err": ""}
    try:
        done = subprocess.run(
            cmd, cwd=cwd, env=env, timeout=timeout, capture_output=True, text=True, errors="replace",
            shell=isinstance(cmd, str),
        )
        record["rc"] = done.returncode
        record["out"] = done.stdout[-20000:]
        record["err"] = done.stderr[-4000:]
    except (OSError, subprocess.TimeoutExpired) as exc:
        record["err"] = f"{type(exc).__name__}: {exc}"
    return record


def which(name):
    return shutil.which(name)


def read_text(path, limit=4000):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError as exc:
        return f"<unreadable: {exc}>"


def git_info(path):
    """Return branch and commit for a checkout, or an explicit unknown marker."""
    info = {"path": str(path), "branch": None, "commit": None, "dirty": None}
    if not which("git"):
        info["error"] = "git not found"
        return info
    for key, args in (("branch", ["rev-parse", "--abbrev-ref", "HEAD"]), ("commit", ["rev-parse", "HEAD"])):
        rec = run_cmd(["git", "-C", str(path), *args], timeout=15)
        if rec["rc"] == 0:
            info[key] = rec["out"].strip()
    rec = run_cmd(["git", "-C", str(path), "status", "--porcelain"], timeout=30)
    if rec["rc"] == 0:
        info["dirty"] = bool(rec["out"].strip())
    return info


def check(check_id, ok, detail, *, blocked_reason=None):
    """Build one labelled check. `ok` None means blocked."""
    if ok is None:
        return {"id": check_id, "status": BLOCKED, "reason": blocked_reason or "not probed", "detail": detail}
    return {"id": check_id, "status": VERIFIED if ok else NOT_VERIFIED, "detail": detail}


def write_report(out_dir, name, data, markdown):
    """Write <name>.json and <name>.md side by side. Returns both paths."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"{name}.json"
    md_path = out / f"{name}.md"
    json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    md_path.write_text(markdown, encoding="utf-8")
    return json_path, md_path


def checks_table(checks):
    lines = ["| check | status | detail |", "| --- | --- | --- |"]
    for item in checks:
        detail = str(item.get("detail", "")).replace("|", "\\|").replace("\n", " ")
        if item["status"] == BLOCKED:
            detail = f"blocked: {item.get('reason')} -- {detail}"
        lines.append(f"| `{item['id']}` | {item['status']} | {detail} |")
    return "\n".join(lines)


def summary_counts(checks):
    counts = {label: 0 for label in LABELS}
    for item in checks:
        counts[item["status"]] += 1
    return counts


def env_subset(names):
    return {name: os.environ.get(name) for name in names}


def python_version():
    return sys.version.split()[0]


def fail_strict(checks, required):
    """Return the list of required check ids that are not verified."""
    bad = {item["id"] for item in checks if item["status"] != VERIFIED}
    return sorted(set(required) & bad)
