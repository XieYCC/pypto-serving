# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build the self-contained 8-card intranet validation package under outputs/v41-visual-8card (no commits).

Contents: a patch of the tracked changes, a tarball of the files new on the branch, the validation scripts,
the generated synthetic images, the golden references, the runbooks, the stack pin list and a SHA-256
manifest. Both the patch and the tarball are relative to the branch base commit, so the package is the
fallback for machines that cannot fetch the branch from the owner's fork. ``outputs/`` is ignored by git,
so the package never becomes part of the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import now_iso  # noqa: E402

BASE_COMMIT = "6d2e45adffcdbab61e98aa13a6c3540df56c2e50"

PINS = """V4.1 A3 visual validation: stack pin list
========================================
serving fork           https://github.com/XieYCC/pypto-serving.git
serving branch         XieYCC/dsv4-a3-multimodal (base commit 6d2e45adffcdbab61e98aa13a6c3540df56c2e50)
                       code commit af6bcb3c52def488281ed3cf3eae7dae3595aed4, followed by the docs alignment commit
                       fetch the branch from the fork first; the patch and tarball here are the fallback
pypto-lib submodule   8a0d53c1b8850c899398463b9a9ce270cd278b7f
pypto (compiler)      315c7572a629f06c0c80b16e05ecb0d4c8689f28   (serving CI pin for the a2a3 job)
simpler (runtime)     dc6cb311634f473dba18876740da1187ebe5f7c3   (pypto 315c7572 runtime submodule)
pto-isa               0beeffddf404c17dc7ff26e88c3e90bee1e3413a   (runtime/pto_isa.pin)
PTOAS                 v0.80
  cp310 aarch64 wheel  ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl
                       sha256 cb67e0fbf1ad3f09d1c1cdc906b8ac08807a18dcf356b320abd522741acbfae2 (toolchain/versions.env)
  cp312 aarch64 wheel  ptoas-0.80-cp312-cp312-manylinux_2_34_aarch64.whl
                       sha256 dec7d646a9c07d22b1e6a3d455cb901eedf7ef17e2f93942360474a3cd41f617 (GitHub release asset digest)
  release              https://github.com/hw-native-sys/PTOAS/releases/tag/v0.80 (also on the PyPI mirrors)
CANN                   cannlab: 9.2.0 (driver 25.5.5, firmware V100R001C23SPC009B220); intranet host: 9.0.1 per the
                       existing offline_deploy_kit; build pypto/simpler on the target host against its CANN
Python                 3.10 for the CI ptoas venv (cp310 wheel); 3.12.9 verified on cannlab with the cp312 wheel
Torch                  torch 2.14.0+cpu / torch_npu 2.14.0+gitec69335 were used on cannlab; use the serving CI job's pins
Topology               16 logical NPUs: --tp 4 --dp 4 --ep 16 (tp 1 or 2 with dp 16 or 8 also accepted)
"""


def git(*args):
    done = subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, encoding="utf-8", errors="replace")
    return done.returncode, done.stdout


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", default=str(REPO / "outputs" / "v41-visual-8card"))
    opts = parser.parse_args()
    out = Path(opts.out_dir)
    stack = out / "stack"
    keep_stack = stack.is_dir()
    if keep_stack:
        stash = out.with_name(out.name + ".stack-keep")
        if stash.exists():
            shutil.rmtree(stash)
        shutil.move(str(stack), str(stash))
    if out.exists():
        shutil.rmtree(out)
    for sub in ("patch", "tarball", "scripts", "images", "docs", "stack"):
        (out / sub).mkdir(parents=True)
    if keep_stack:
        shutil.move(str(stash / "src"), str(stack / "src"))
        shutil.move(str(stash / "wheels"), str(stack / "wheels"))
        shutil.rmtree(stash)
    shutil.copy2(REPO / "scripts" / "v41_visual" / "stack" / "build_offline.sh", stack / "build_offline.sh")
    stack_sums = []
    for path in sorted(p for p in stack.rglob("*") if p.is_file() and p.name != "SHA256SUMS"):
        stack_sums.append(f"{sha256(path)}  {path.relative_to(stack).as_posix()}")
    (stack / "SHA256SUMS").write_text("\n".join(stack_sums) + "\n", encoding="utf-8")

    # Modified files only: added files travel in the tarball, so the patch never overlaps it.
    rc, patch = git("diff", "--binary", "--diff-filter=M", BASE_COMMIT)
    if rc != 0 or not patch.strip():
        raise SystemExit(f"git diff failed or produced no tracked changes against {BASE_COMMIT}")
    (out / "patch" / "0001-tracked-changes.patch").write_bytes(patch.encode("utf-8"))
    rc, status = git("status", "--porcelain", "--untracked-files=all")
    untracked = [line[3:].strip().strip('"') for line in status.splitlines() if line.startswith("??")]
    rc, added = git("diff", "--name-only", "--diff-filter=A", BASE_COMMIT, "HEAD")
    if rc != 0:
        raise SystemExit("git diff --name-only failed")
    skip = ("__pycache__/", ".omo/", "outputs/", ".pytest_cache/", ".venv/")
    new_files = [
        name for name in dict.fromkeys(added.splitlines() + untracked)
        if name and not any(s in name.replace("\\", "/") for s in skip) and not name.endswith(".pyc")
        and (REPO / name).is_file()
    ]
    with tarfile.open(out / "tarball" / "untracked-files.tar.gz", "w:gz") as tar:
        for name in new_files:
            tar.add(REPO / name, arcname=name)

    shutil.copytree(REPO / "scripts" / "v41_visual", out / "scripts" / "v41_visual",
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    subprocess.run([sys.executable, str(REPO / "scripts/v41_visual/gen_synthetic_images.py"),
                    "--out-dir", str(out / "images")], check=True, capture_output=True)
    for name in ("v41-visual-8card-validation.md", "v41-visual-prevalidation.md", "v41-visual-reference.md"):
        shutil.copy2(REPO / "docs" / "developer-guide" / name, out / "docs" / name)
    shutil.copy2(REPO / "docs" / "developer-guide" / "v41-visual-git-pins.md", out / "GIT_PINS.md")
    (out / "stack-pins.txt").write_text(PINS, encoding="utf-8")
    rc, head = git("rev-parse", "HEAD")
    rc, branch = git("rev-parse", "--abbrev-ref", "HEAD")
    info = {"built_at": now_iso(), "branch": branch.strip(), "head": head.strip(), "base": BASE_COMMIT,
            "tracked_patch_files": [l for l in subprocess.run(
                ["git", "diff", "--name-only", "--diff-filter=M", BASE_COMMIT], cwd=REPO, capture_output=True, text=True).stdout.split()],
            "new_files": new_files, "new_count": len(new_files)}
    (out / "package_info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    shutil.copy2(REPO / "scripts" / "v41_visual" / "package_README.md", out / "README.md")

    manifest = []
    for path in sorted(p for p in out.rglob("*") if p.is_file() and p.name != "MANIFEST.sha256"):
        manifest.append(f"{sha256(path)}  {path.relative_to(out).as_posix()}")
    (out / "MANIFEST.sha256").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(json.dumps({"out_dir": str(out), "files": len(manifest), "new_files": len(new_files),
                      "tracked_patch_files": len(info["tracked_patch_files"])}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
