# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Qualify one machine for V4.1 A3 visual validation. Writes JSON and Markdown; never modifies the host.

The same script runs on a CPU laptop (device checks become "blocked") and on an NPU host.
Use --strict on the intranet machine to fail fast when a required item is missing.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import json
import os
import platform
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import (  # noqa: E402
    check, checks_table, env_subset, fail_strict, git_info, now_iso, python_version, read_text, run_cmd,
    summary_counts, which, write_report,
)

REQUIRED_STRICT = [
    "python", "pillow.import", "torch", "torch_npu", "device.count", "device.alloc", "cann", "driver", "pypto",
    "simpler", "ptoas", "pypto-lib", "repo", "ram", "shm", "weights.a3", "weights.source",
]
PIP_PACKAGES = ("torch", "torch_npu", "numpy", "pillow", "safetensors", "transformers", "msgspec", "pytest",
                "ruff", "pypto", "simpler", "ptoas")
PATH_ENV = ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "PTOAS_ROOT", "PTO_ISA_ROOT", "PYPTO_LIB_ROOT",
            "PYPTO_CACHE", "PYPTO_CACHE_DIR", "PYPTO_PROG_BUILD_DIR", "TILE_FWK_DEVICE_ID",
            "SIMPLER_OP_EXECUTE_TIMEOUT_US", "SIMPLER_STREAM_SYNC_TIMEOUT_MS", "SIMPLER_SCHEDULER_TIMEOUT_MS",
            "ASCEND_PROCESS_LOG_PATH", "PYTHONPATH", "LD_LIBRARY_PATH", "TASK_DEVICE")


def _pkg_version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _module_file(name):
    try:
        module = importlib.import_module(name)
        return getattr(module, "__file__", None), getattr(module, "__version__", None)
    except Exception as exc:  # noqa: BLE001 - any import failure is a fact to report
        return None, f"{type(exc).__name__}: {exc}"[:200]


def _npu_smi():
    facts = {}
    if not which("npu-smi"):
        return {"available": False}
    facts["available"] = True
    facts["list"] = run_cmd(["npu-smi", "info", "-l"], timeout=30)
    facts["info"] = run_cmd(["npu-smi", "info"], timeout=30)
    facts["mapping"] = run_cmd(["npu-smi", "info", "-m"], timeout=30)
    facts["topo"] = run_cmd(["npu-smi", "info", "-t", "topo"], timeout=30)
    return facts


def _cann():
    home = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    candidates = []
    if home:
        candidates += [Path(home) / "version.cfg", Path(home) / "compiler" / "version.info"]
    candidates += [
        Path.home() / "Ascend" / "ascend-toolkit" / "latest" / "version.cfg",
        Path("/usr/local/Ascend/ascend-toolkit/latest/version.cfg"),
    ]
    for path in candidates:
        if path.is_file():
            return {"home": home, "version_file": str(path), "version": read_text(path, 600)}
    return {"home": home, "version_file": None, "version": None}


def _driver():
    for path in (Path("/usr/local/Ascend/driver/version.info"), Path.home() / "Ascend" / "driver" / "version.info"):
        if path.is_file():
            return {"version_file": str(path), "version": read_text(path, 600)}
    return {"version_file": None, "version": None}


def _torch_devices(probe_alloc):
    """Import torch_npu and list visible logical devices. Each step is independent."""
    out = {"import_error": None, "available": None, "count": None, "devices": [], "alloc": {}}
    try:
        import torch

        out["torch"] = torch.__version__
        try:
            import torch_npu  # noqa: F401

            out["torch_npu"] = getattr(torch_npu, "__version__", None)
        except Exception as exc:  # noqa: BLE001
            out["import_error"] = f"torch_npu: {type(exc).__name__}: {exc}"[:300]
            return out
        out["available"] = bool(torch.npu.is_available())
        out["count"] = int(torch.npu.device_count())
        for index in range(out["count"]):
            entry = {"index": index}
            try:
                props = torch.npu.get_device_properties(index)
                entry["name"] = getattr(props, "name", None) or getattr(props, "type", None)
                entry["total_memory_gb"] = round(getattr(props, "total_memory", 0) / 2**30, 2)
                entry["aicore_count"] = getattr(props, "aicore_count", None) or getattr(
                    props, "cube_core_num", None)
            except Exception as exc:  # noqa: BLE001
                entry["props_error"] = f"{type(exc).__name__}: {exc}"[:200]
            out["devices"].append(entry)
            if probe_alloc:
                try:
                    value = torch.full((1024,), float(index + 1), device=f"npu:{index}").sum().item()
                    out["alloc"][str(index)] = {"ok": abs(value - 1024 * (index + 1)) < 1e-3, "sum": value}
                except Exception as exc:  # noqa: BLE001
                    out["alloc"][str(index)] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    except Exception as exc:  # noqa: BLE001
        out["import_error"] = f"torch: {type(exc).__name__}: {exc}"[:300]
    return out


def _memory():
    facts = {"cpu_count": os.cpu_count()}
    try:
        with open("/proc/meminfo", encoding="utf-8") as handle:
            lines = {k: int(v.split()[0]) for k, v in (l.split(":", 1) for l in handle) if v.strip()}
        facts["mem_total_gb"] = round(lines.get("MemTotal", 0) / 2**20, 1)
        facts["mem_available_gb"] = round(lines.get("MemAvailable", 0) / 2**20, 1)
    except (OSError, ValueError):
        facts["mem_total_gb"] = None
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            value = Path(path).read_text(encoding="utf-8").strip()
            facts["cgroup_limit_gb"] = None if value == "max" else round(int(value) / 2**30, 1)
            facts["cgroup_file"] = path
            break
        except (OSError, ValueError):
            continue
    if hasattr(os, "statvfs"):
        try:
            shm = os.statvfs("/dev/shm")
            facts["shm_gb"] = round(shm.f_frsize * shm.f_blocks / 2**30, 2)
        except OSError:
            facts["shm_gb"] = None
    else:
        facts["shm_gb"] = None
        facts["shm_note"] = "os.statvfs unavailable on this platform"
    return facts


def _disk(paths):
    out = {}
    for raw in paths:
        path = Path(raw).resolve() if raw else Path.cwd()
        while not path.exists() and path.parent != path:
            path = path.parent
        try:
            if not hasattr(os, "statvfs"):
                usage = shutil.disk_usage(path)
                out[str(raw or ".")] = {"free_gb": round(usage.free / 2**30, 1), "resolved": str(path)}
                continue
            stat = os.statvfs(path)
            out[str(raw or ".")] = {"free_gb": round(stat.f_bavail * stat.f_frsize / 2**30, 1),
                                    "resolved": str(path)}
        except OSError as exc:
            out[str(raw or ".")] = {"error": str(exc)}
    return out


def _network():
    facts = {"pip_index": run_cmd([sys.executable, "-m", "pip", "config", "list"], timeout=30)}
    try:
        import urllib.request

        with urllib.request.urlopen("https://pypi.org/simple/", timeout=6) as response:
            facts["pypi_reachable"] = response.status == 200
    except Exception as exc:  # noqa: BLE001
        facts["pypi_reachable"] = False
        facts["pypi_error"] = f"{type(exc).__name__}: {exc}"[:200]
    return facts


def _index_counts(directory):
    """Count tensor families in a safetensors index without opening shards."""
    directory = Path(directory)
    index = next((directory / name for name in (
        "quant_model_weights.safetensors.index.json", "model.safetensors.index.json"
    ) if (directory / name).is_file()), None)
    if not directory.is_dir():
        return {"exists": False}
    if index is None:
        shards = sorted(directory.glob("*.safetensors"))
        return {"exists": True, "index": False, "single_or_shards": len(shards),
                "config_json": (directory / "config.json").is_file()}
    try:
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("missing or empty weight map")
        description = directory / "quant_model_description.json"
        model_quant_type = None
        if description.is_file():
            metadata = json.loads(description.read_text(encoding="utf-8"))
            if not isinstance(metadata, dict):
                raise ValueError("invalid quantization description")
            model_quant_type = metadata.get("model_quant_type")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"exists": True, "index": True, "index_name": index.name, "error": str(exc)}
    trunk_vl = sorted(int(k.split(".")[1]) for k in weight_map
                      if k.startswith("layers.") and k.endswith(".ffn.gate.bias_vl"))
    return {
        "exists": True, "index": True, "index_name": index.name, "tensors": len(weight_map),
        "model_quant_type": model_quant_type,
        "config_json": (directory / "config.json").is_file(),
        "trunk_bias_vl_layers": trunk_vl,
        "trunk_bias_vl_count": len(trunk_vl),
        "other_bias_vl": sorted(k for k in weight_map if k.endswith("bias_vl") and not k.startswith("layers.")),
        "vision_tensors": sum(1 for k in weight_map if k.startswith("vision.")),
        "aligner_tensors": sorted(k for k in weight_map if k.startswith("aligner.")),
        "image_bounds": sorted(k for k in weight_map if k in ("image_start", "image_newline", "image_end")),
        "shards": len(set(weight_map.values())),
        "shard_bytes": sum((directory / s).stat().st_size for s in set(weight_map.values())
                           if (directory / s).is_file()),
    }


def _task_submit():
    path = which("task-submit")
    if not path:
        return {"available": False}
    return {"available": True, "path": path, "help": run_cmd(["task-submit", "--help"], timeout=30)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--repo", default=str(Path(__file__).resolve().parents[2]))
    parser.add_argument("--pypto-lib", default=os.environ.get("PYPTO_LIB_ROOT"))
    parser.add_argument("--model-dir", help="A3 W8A8 checkpoint directory (optional)")
    parser.add_argument("--source-dir", help="Original Flash-1214 directory with vision weights (optional)")
    parser.add_argument("--expect-devices", type=int, help="Required logical NPU count, e.g. 2 or 16")
    parser.add_argument("--device-probe", action="store_true", help="Allocate a small tensor on each device")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when a required check is not verified")
    opts = parser.parse_args()

    facts = {"generated_at": now_iso(), "hostname": platform.node(), "platform": platform.platform(),
             "machine": platform.machine(), "python": python_version(), "executable": sys.executable}
    checks = []
    checks.append(check("python", True, f"{python_version()} at {sys.executable}"))
    pillow_file, pillow_version = _module_file("PIL")
    pillow_major = tuple(int(part) for part in str(pillow_version).split(".")[:1] if part.isdigit())
    checks.append(check("pillow.import", pillow_file is not None and pillow_major >= (10,),
                        f"PIL {pillow_version} at {pillow_file}"
                        if pillow_file else f"Pillow missing: {pillow_version} (pip install -e .[vision])"))

    packages = {name: _pkg_version(name) for name in PIP_PACKAGES}
    facts["pip_packages"] = packages
    facts["env"] = env_subset(PATH_ENV)
    facts["task_submit"] = _task_submit()
    facts["npu_smi"] = _npu_smi()
    facts["cann"] = _cann()
    facts["driver"] = _driver()
    facts["memory"] = _memory()
    facts["disk"] = _disk([opts.repo, opts.model_dir, opts.source_dir, os.environ.get("PYPTO_CACHE_DIR")])
    facts["network"] = _network()
    facts["repo"] = git_info(opts.repo)
    lib = opts.pypto_lib or str(Path(opts.repo) / "pypto-lib")
    facts["pypto_lib"] = {"path": lib, "exists": Path(lib).is_dir(), **(git_info(lib) if Path(lib).is_dir() else {})}

    modules = {}
    for name in ("torch", "torch_npu", "pypto", "simpler", "ptoas"):
        file, version = _module_file(name)
        modules[name] = {"file": file, "version": version}
    facts["modules"] = modules
    facts["torch_devices"] = _torch_devices(opts.device_probe)
    dev = facts["torch_devices"]

    checks.append(check("torch", modules["torch"]["file"] is not None, str(modules["torch"])))
    checks.append(check("torch_npu", modules["torch_npu"]["file"] is not None,
                        dev["import_error"] or str(modules["torch_npu"])))
    checks.append(check("device.count", dev["count"] is not None and dev["count"] > 0,
                        f"available={dev['available']} count={dev['count']} devices={dev['devices']}",
                        blocked_reason=dev["import_error"] or "torch_npu not importable"))
    if opts.expect_devices is not None and dev["count"] is not None:
        checks.append(check("device.count.expected", dev["count"] == opts.expect_devices,
                            f"expected {opts.expect_devices}, found {dev['count']}"))
    if opts.device_probe:
        checks.append(check("device.alloc", all(v.get("ok") for v in dev["alloc"].values()) and bool(dev["alloc"]),
                            str(dev["alloc"]), blocked_reason=None if dev["alloc"] else "no device"))
    else:
        checks.append(check("device.alloc", None, "skipped (pass --device-probe)", blocked_reason="not probed"))
    checks.append(check("cann", bool(facts["cann"]["version"]), str(facts["cann"]),
                        blocked_reason=None if facts["cann"]["version"] else "no CANN version file found"))
    checks.append(check("driver", bool(facts["driver"]["version"]), str(facts["driver"]),
                        blocked_reason=None if facts["driver"]["version"] else "no driver version file found"))
    for name in ("pypto", "simpler", "ptoas"):
        checks.append(check(name, modules[name]["file"] is not None, str(modules[name])))
    ptoas_bin = which("ptoas")
    if not ptoas_bin and os.environ.get("PTOAS_ROOT"):
        candidate = Path(os.environ["PTOAS_ROOT"]) / "bin" / "ptoas"
        ptoas_bin = str(candidate) if candidate.is_file() else None
    facts["ptoas_bin"] = ptoas_bin
    facts["ptoas_version"] = run_cmd([ptoas_bin, "--version"], timeout=30) if ptoas_bin else None
    checks.append(check("ptoas.bin", bool(ptoas_bin), ptoas_bin or "ptoas not on PATH"))
    checks.append(check("pypto-lib", Path(lib).is_dir() and (Path(lib) / "golden").is_dir(),
                        f"{lib} commit={facts['pypto_lib'].get('commit')}"))
    checks.append(check("repo", bool(facts["repo"]["commit"]), str(facts["repo"])))
    mem = facts["memory"]
    checks.append(check("ram", bool(mem.get("mem_total_gb")), str(mem)))
    checks.append(check("shm", mem.get("shm_gb") is not None and mem.get("shm_gb", 0) >= 1,
                        f"/dev/shm={mem.get('shm_gb')} GB (weight staging needs more than the 64 MB default)",
                        blocked_reason=None if mem.get("shm_gb") is not None else "no /dev/shm"))
    if opts.model_dir:
        model = _index_counts(opts.model_dir)
        facts["model_dir"] = {"path": opts.model_dir, **model}
        # With a separate visual source, bias_vl is checked there.
        a3_ok = (model.get("index_name") == "quant_model_weights.safetensors.index.json"
                 and model.get("model_quant_type") == "W8A8_DYNAMIC" and model.get("config_json")
                 and (bool(opts.source_dir) or model.get("trunk_bias_vl_count") == 40))
        checks.append(check("weights.a3", a3_ok,
                            f"{opts.model_dir}: {json.dumps(model, default=str)[:600]}"))
    if opts.source_dir:
        source = _index_counts(opts.source_dir)
        facts["source_dir"] = {"path": opts.source_dir, **source}
        checks.append(check("weights.source", bool(source.get("index")) and source.get("vision_tensors", 0) > 0
                            and source.get("aligner_tensors") and len(source.get("image_bounds", [])) == 3
                            and source.get("trunk_bias_vl_count") == 40,
                            f"{opts.source_dir}: {json.dumps(source, default=str)[:600]}"))

    counts = summary_counts(checks)
    facts["checks"] = checks
    facts["summary"] = counts
    md = [f"# Environment qualification -- {facts['hostname']}", "",
          f"Generated {facts['generated_at']} by `{Path(__file__).name}`.", "",
          checks_table(checks), "", "## Facts", "", "```json",
          json.dumps({k: v for k, v in facts.items() if k != "checks"}, indent=1, default=str), "```", ""]
    paths = write_report(opts.out_dir, "env_check", facts, "\n".join(md))
    print("\n".join(md[:8]))
    print(f"wrote {paths[0]}")
    missing = fail_strict(checks, REQUIRED_STRICT)
    if opts.strict and missing:
        print(f"STRICT FAIL: not verified: {missing}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
