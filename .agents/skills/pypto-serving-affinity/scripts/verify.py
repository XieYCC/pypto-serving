# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check a single native CPU binding run in the server's Linux PID namespace."""

import argparse
import ast
import re
from pathlib import Path


def allowed(status):
    values = set()
    for item in status["Cpus_allowed_list"].split(","):
        parts = item.split("-")
        values.update(range(int(parts[0]), int(parts[-1]) + 1))
    return values


def check(log, replicas, chips, root=Path("/proc")):
    if any(s in log for s in ("CPU binding skipped", "CPU binding aborted", "Cannot restore CPU",
                              "CPU binding preview")):
        raise ValueError("failed or mixed run, inspect the server log")
    summaries = re.findall(r"CPU binding checked (\d+) threads, changed (\d+)", log)
    targets = re.findall(r"CPU binding apply pid/pool=(\[.*?\])", log)
    if replicas < 1 or chips < replicas or len(summaries) != replicas or len(targets) != replicas:
        raise ValueError("check replica counts and use one complete apply log")
    if any(int(changed) == 0 for _, changed in summaries):
        raise ValueError("unchanged worker group")
    used = set()
    seen = set()
    total = 0
    for line in targets:
        entries = ast.literal_eval(line)
        owner, host = entries[-1]
        count = 0
        for pid, pool in entries:
            if type(pid) is not int or pid <= 0 or pid in seen or not pool:
                raise ValueError(f"bad PID or pool for {pid}")
            seen.add(pid)
            role = "worker" if pid == owner else "sub" if pool == host else "chip"
            if role != "sub":
                if used.intersection(pool):
                    raise ValueError(f"overlapping pool for {pid}")
                used.update(pool)
            count += role == "chip"
            tasks = list((root / str(pid) / "task").iterdir())
            if not tasks:
                raise ValueError(f"no threads for {pid}")
            for task in tasks:
                fields = dict(row.split(":", 1) for row in (task / "status").read_text().splitlines())
                if pid != owner and int(fields["PPid"]) != owner:
                    raise ValueError(f"unexpected parent for {pid}")
                mask = allowed(fields)
                if not mask or not mask.issubset(pool):
                    raise ValueError(f"PID {pid} thread {task.name} has {sorted(mask)}, expected within {pool}")
            print(f"{role} pid={pid} threads={len(tasks)} pool={pool}")
        if not count:
            raise ValueError(f"no chip processes for {owner}")
        total += count
    if total != chips:
        raise ValueError(f"expected {chips} chips, found {total}")
    print(f"PASS replicas={replicas} chips={total} processes={len(seen)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--replicas", type=int, required=True)
    parser.add_argument("--chips", type=int, required=True)
    args = parser.parse_args()
    try:
        check(args.log.read_text(encoding="utf-8", errors="replace"), args.replicas, args.chips)
    except (OSError, ValueError, KeyError, SyntaxError, TypeError, IndexError) as exc:
        parser.exit(1, f"FAIL {exc}\n")
