# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run the V4.1 A3 visual validation steps and write one self-contained report (JSON and Markdown).

``--config`` points at a JSON file with paths (see ``validation.template.json``). Every step runs
the exact command printed in the runbook, keeps its full log under ``--out-dir``, and the report is
rewritten after each step so results survive an interruption. ``--mock`` exercises the CPU side and
the argument wiring of every command without a device; device-only commands are then recorded as
planned and labelled blocked.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
from _common import (  # noqa: E402
    BLOCKED, NOT_VERIFIED, VERIFIED, check, checks_table, git_info, now_iso, summary_counts, write_report,
)

SCRIPTS = HERE
EXAMPLE = "examples.v41_a3_visual_prefill"
TEXT_PROMPT = "The capital of France is"
DEFAULTS = {"tp": 4, "python": sys.executable, "serving_cli": "pypto-serving", "repo": str(REPO),
            "images_dir": str(REPO / "outputs" / "v41-visual-images"), "new_tokens": 8, "text_split": 7}


def run_cmd(cmd, cwd, log_path, timeout):
    """Run one command, keep its full output in log_path and return a record."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = {"cmd": shlex.join(str(c) for c in cmd), "cwd": str(cwd), "rc": None, "seconds": None,
              "log": str(log_path), "stdout_tail": "", "error": None}
    try:
        done = subprocess.run([str(c) for c in cmd], cwd=cwd, capture_output=True, text=True, errors="replace",
                              timeout=timeout, encoding="utf-8")
        record["rc"] = done.returncode
        record["stdout_tail"] = done.stdout[-4096:]
        output = done.stdout + ("\n--- stderr ---\n" + done.stderr if done.stderr else "")
    except subprocess.TimeoutExpired as exc:
        record["error"] = f"timeout after {timeout}s"
        output = (exc.stdout or b"").decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
    except OSError as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        output = ""
    record["seconds"] = round(time.perf_counter() - started, 2)
    log_path.write_text(f"$ cd {cwd}\n$ {record['cmd']}\n\n{output}\n", encoding="utf-8")
    if not record["stdout_tail"]:
        record["stdout_tail"] = output[-1500:]
    return record


def last_json(text):
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except ValueError:
                continue
    return None


def ok(record, extra=None):
    """Build a check from a command record: rc 0 and, optionally, extra boolean conditions."""
    detail = {"rc": record["rc"], "seconds": record["seconds"], "error": record["error"], **(extra or {})}
    good = record["rc"] == 0 and all(v is True for v in (extra or {}).values())
    return check(record["cmd"][:60], good, json.dumps(detail, default=str)[:400])


def planned(cmd, cwd):
    return {"cmd": shlex.join(str(c) for c in cmd), "cwd": str(cwd), "rc": None, "seconds": None, "log": None,
            "planned": True, "stdout_tail": ""}


class Steps:
    def __init__(self, cfg, out, mock):
        self.cfg, self.out, self.mock = cfg, Path(out).resolve(), mock
        self.py = cfg["python"]
        self.repo = Path(cfg["repo"])
        self.devices = cfg["devices"]
        self.n = 0

    def script(self, name):
        return [self.py, str(SCRIPTS / name)]

    def example(self, *extra):
        return [self.py, "-m", EXAMPLE, "--model", self.cfg["model_dir"], "--source", self.cfg["source_dir"],
                "--devices", self.devices, *extra]

    def log(self, step, name):
        self.n += 1
        return self.out / f"step{step}" / f"{self.n:02d}_{name}.log"

    def execute(self, step, name, cmd, cwd, timeout=3600, mock_cmd=None):
        """Run the device command, or in mock mode its CPU stand-in (and record the device command)."""
        if not self.mock:
            return [run_cmd(cmd, cwd, self.log(step, name), timeout)]
        records = [planned(cmd, cwd)]
        if mock_cmd is not None:
            records.append(run_cmd(mock_cmd, cwd, self.log(step, name + "_mock"), timeout))
        return records

    def step1(self):
        env = self.script("env_check.py") + ["--out-dir", str(self.out / "step1"), "--repo", str(self.repo),
                                              "--pypto-lib", str(self.repo / "pypto-lib"), "--device-probe"]
        if self.cfg.get("model_dir"):
            env += ["--model-dir", self.cfg["model_dir"]]
        if self.cfg.get("source_dir"):
            env += ["--source-dir", self.cfg["source_dir"]]
        device = env + ["--expect-devices", "16", "--strict"]
        mock = env + ["--out-dir", str(self.out / "step1")]
        records = self.execute(1, "env_check", device, self.repo, mock_cmd=mock)
        checks = [ok(records[-1])]
        if self.cfg.get("model_dir"):
            coverage = self.script("weight_coverage.py") + ["--model-dir", self.cfg["model_dir"],
                                                            "--out-dir", str(self.out / "step1" / "coverage")]
            if self.cfg.get("source_dir"):
                coverage += ["--source-dir", self.cfg["source_dir"]]
            cov_mock = self.script("weight_coverage.py") + ["--model-dir", str(make_fake_index(self.out / "step1" / "fake_index")),
                                                            "--out-dir", str(self.out / "step1" / "coverage")]
            records += self.execute(1, "weight_coverage", coverage, self.repo, mock_cmd=cov_mock)
            if not self.mock:
                checks.append(ok(records[-1]))
        return "环境与权重预检", records, checks

    def step2(self):
        cmd = [self.cfg["serving_cli"], "--model", self.cfg["model_dir"], "--platform", "a2a3",
               "--devices", self.devices, "--tp", str(self.cfg["tp"]), "--dp", str(16 // self.cfg["tp"]),
               "--ep", "16", "--max-model-len", "512", "--max-num-seqs", "4", "--max-num-batched-tokens", "4096",
               "--prompt", TEXT_PROMPT, "--generate-config", json.dumps({"max_new_tokens": self.cfg["new_tokens"]})]
        mock = self.script("text_logits_probe.py") + ["--model", self.cfg["model_dir"], "--devices", self.devices,
                                                      "--tp", str(self.cfg["tp"]), "--ids", self.text_ids(),
                                                      "--dry-run"]
        records = self.execute(2, "text_smoke", cmd, self.repo, mock_cmd=mock)
        return "纯文本冒烟", records, [ok(records[-1])]

    def text_ids(self):
        return str(self.out / "ids" / "text.json")

    def probe(self, out_name, repo):
        return self.script("text_logits_probe.py") + ["--repo", str(repo), "--model", self.cfg["model_dir"],
                                                      "--devices", self.devices, "--tp", str(self.cfg["tp"]),
                                                      "--ids", self.text_ids(), "--new-tokens", str(self.cfg["new_tokens"]),
                                                      "--out", str(self.out / "step3" / out_name)]

    def step3(self):
        base = self.cfg.get("base_repo")
        compare = self.script("compare_logits.py") + [str(self.out / "step3" / "base.pt"),
                                                      str(self.out / "step3" / "branch.pt")]
        if not base:
            return "纯文本零回归（对比基线 6d2e45ad）", [], [check("step3.base_repo", None, "base_repo not configured",
                                                                  blocked_reason="blocked: base_repo not configured")]
        base = Path(base).resolve()
        if not self.mock:
            info = git_info(base)
            if info["commit"] != "6d2e45adffcdbab61e98aa13a6c3540df56c2e50" or info["dirty"]:
                raise ValueError("base_repo must point to a clean 6d2e45ad checkout")
        records = self.execute(3, "probe_base", self.probe("base.pt", base), base)
        records += self.execute(3, "probe_branch", self.probe("branch.pt", self.repo), self.repo)
        records += self.execute(3, "compare", compare, self.repo,
                                mock_cmd=self.script("compare_logits.py") + self.mock_pair() if self.mock else None)
        checks = [ok(r) for r in records if not r.get("planned")]
        return "纯文本零回归（对比基线 6d2e45ad）", records, checks

    def mock_pair(self, differ=False, reference=False):
        import torch

        d = self.out / "mock_pairs" / ("reference" if reference else "different" if differ else "matching")
        d.mkdir(parents=True, exist_ok=True)
        torch.manual_seed(0)
        logits = torch.randn(1, 64)
        baseline = {"logits": logits, "greedy": [1, 2]}
        if reference:
            baseline["precision"] = "bf16-linears"
        torch.save(baseline, d / "a.pt")
        torch.save(logits + (5.0 if differ else 1e-5), d / "b.pt")
        return [str(d / "a.pt"), str(d / "b.pt")]

    def step4(self):
        common = ["--ids", self.text_ids(), "--new-tokens", str(self.cfg["new_tokens"])]
        single = self.example(*common, "--logits-out", str(self.out / "step4" / "single.pt"))
        split = self.example(*common, "--text-segment-tokens", str(self.cfg["text_split"]),
                             "--logits-out", str(self.out / "step4" / "split.pt"))
        compare = self.script("compare_logits.py") + [str(self.out / "step4" / "single.pt"),
                                                      str(self.out / "step4" / "split.pt")]
        mock = self.script("mock_dry_run.py") + ["--out-dir", str(self.out / "step4")]
        records = self.execute(4, "single_segment", single, self.repo, mock_cmd=mock)
        records += self.execute(4, "split_segments", split, self.repo)
        records += self.execute(4, "compare", compare, self.repo, mock_cmd=self.script("compare_logits.py") + self.mock_pair() if self.mock else None)
        checks = [ok(r) for r in records if not r.get("planned")]
        return "分段不变性（单段 vs 多段连续续算）", records, checks

    def image_case(self, step, name, images, extra=()):
        ids = str(self.out / "ids" / f"{name}.json")
        cmd = self.example("--ids", ids, "--new-tokens", str(self.cfg["new_tokens"]),
                           *[a for p in images for a in ("--image", str(Path(self.cfg["images_dir"]) / p))],
                           "--logits-out", str(self.out / f"step{step}" / f"{name}.pt"), *extra)
        return cmd, ids

    def step5(self):
        images = ["three_red_circles.png"]
        vl, _ = self.image_case(5, "bias_vl", images, ("--bias-mode", "vl"))
        text, _ = self.image_case(5, "bias_text", images, ("--bias-mode", "text"))
        compare = self.script("compare_logits.py") + [str(self.out / "step5" / "bias_vl.pt"),
                                                      str(self.out / "step5" / "bias_text.pt")]
        gate = self.script("gate_bias_probe.py") + ["--pypto-lib", str(self.repo / "pypto-lib"), "--device", "0",
                                                    "--out-dir", str(self.out / "step5" / "gate")]
        records = self.execute(5, "bias_vl", vl, self.repo)
        records += self.execute(5, "bias_text", text, self.repo)
        records += self.execute(5, "compare_expect_difference", compare, self.repo,
                                mock_cmd=self.script("compare_logits.py") + self.mock_pair(differ=True) if self.mock else None)
        records += self.execute(5, "gate_bias_probe", gate, self.repo, mock_cmd=mock_record(self, 5, "gate_mock"))
        checks = []
        for r in records:
            if r.get("planned"):
                continue
            if "compare_expect_difference" in (r["log"] or ""):
                checks.append(check("step5.bias_changes_logits", r["rc"] not in (0, None),
                                    "differing logits expected, rc=%s" % r["rc"]))
            else:
                checks.append(ok(r))
        return "bias_vl 绑定检查（vl 与 text 偏置的对比）", records, checks

    def step6(self):
        answers = self.cfg.get("answers") or {}
        records, checks = [], []
        cases = [(k, v) for k, v in answers.items() if v.get("images") and v.get("keywords")]
        for name, case in cases:
            cmd, ids = self.image_case(6, name, case["images"])
            records += self.execute(6, name, cmd, self.repo)
            last = records[-1]
            if not last.get("planned"):
                out = last_json(last["stdout_tail"]) or {}
                generated = out.get("output_ids")
                text = self.decode(generated) if generated else ""
                hit = any(k.lower() in text.lower() for k in case["keywords"])
                checks.append(check(f"step6.{name}", hit, f"keywords={case['keywords']} text={text[:120]!r}"))
        if not cases:
            checks.append(check("step6.cases", None, "no QA cases configured",
                                blocked_reason="blocked: expected answers not configured"))
        return "端到端合成图像问答（含追问）", records, checks

    def decode(self, ids):
        import tempfile

        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
            json.dump(ids, handle)
            path = handle.name
        cmd = self.script("make_ids.py") + ["--tokenizer", self.cfg["tokenizer_dir"], "--decode", path]
        try:
            done = subprocess.run(cmd, capture_output=True, text=True, timeout=120, encoding="utf-8")
            return (json.loads(done.stdout) or {}).get("text", "")
        except (OSError, ValueError, subprocess.SubprocessError):
            return ""

    def step7(self):
        reps = self.cfg.get("perf_reps", 3)
        text = self.example("--ids", self.text_ids(), "--new-tokens", str(self.cfg["new_tokens"]), "--measure-vision")
        if reps < 1 or self.cfg["new_tokens"] < 2:
            raise ValueError("Step 7 requires perf_reps >= 1 and new_tokens >= 2")
        image = self.example("--ids", str(self.out / "ids" / "three_red_circles.json"),
                             "--image", str(Path(self.cfg["images_dir"]) / "three_red_circles.png"),
                             "--new-tokens", str(self.cfg["new_tokens"]), "--measure-vision")
        records = []
        timings = {"text": [], "image": []}
        for label, cmd in (("text", text), ("image", image)):
            for i in range(reps):
                records += self.execute(7, f"perf_{label}_{i}", cmd, self.repo)
                last = records[-1]
                if not last.get("planned") and last["rc"] == 0:
                    row = last_json(last["stdout_tail"]) or {}
                    keys = ("prefill_seconds", "vision_seconds", "total_seconds")
                    if (all(isinstance(row.get(k), (int, float)) and math.isfinite(row[k])
                            and row[k] >= 0 for k in keys)
                            and row["total_seconds"] >= row["prefill_seconds"]
                            and (label == "text" or row["vision_seconds"] > 0)):
                        timings[label].append(row)
        summary = {}
        for label, runs in timings.items():
            if len(runs) == reps:
                summary[label] = {
                    "prefill_s": statistics.median(r["prefill_seconds"] for r in runs),
                    "vision_s": statistics.median(r.get("vision_seconds", 0) for r in runs),
                    "tpot_s": statistics.median((r["total_seconds"] - r["prefill_seconds"]) / max(self.cfg["new_tokens"] - 1, 1) for r in runs),
                }
        checks = [check("step7.timings", None if self.mock else len(summary) == 2, json.dumps(summary),
                        blocked_reason="mock mode: no timing measurements")]
        return "性能（TTFT 分解与 TPOT）", records, checks

    def step8(self):
        cases = {"two_images": ["pair_two_circles.png", "pair_four_circles.png"],
                 "image_middle": ["three_red_circles.png"], "max_resolution": ["max_resolution_corner_mark.png"],
                 "wide_banner": ["wide_banner.png"]}
        records, checks = [], []
        for name, images in cases.items():
            cmd, _ = self.image_case(8, name, images)
            records += self.execute(8, name, cmd, self.repo)
            last = records[-1]
            if not last.get("planned"):
                out = last_json(last["stdout_tail"]) or {}
                checks.append(check(f"step8.{name}", bool(out.get("output_ids")), last["stdout_tail"][-200:]))
        bad = self.out / "ids" / "bad_placeholders.json"
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_text(json.dumps([1, 2, 3]), encoding="utf-8")
        forced = self.example("--ids", str(bad), "--new-tokens", "4", "--image",
                              str(Path(self.cfg["images_dir"]) / "three_red_circles.png"))
        records += self.execute(8, "forced_failure", forced, self.repo,
                                mock_cmd=self.script("mock_dry_run.py") + ["--out-dir", str(self.out / "step8")])
        last = records[-1]
        if not self.mock:
            checks.append(check("step8.forced_failure_clean", last["rc"] not in (0, None),
                                f"rc={last['rc']} error={last['error']}"))
        return "健壮性（多图、图中、最高分辨率、强制失败）", records, checks

    def step9(self):
        ref = self.cfg.get("bf16_logits")
        if not ref:
            return "可选：与 BF16 参考的 logits 对比", [], [check("step9.bf16_reference", None, "bf16_logits not configured",
                                                                 blocked_reason="blocked: no BF16 reference logits")]
        if not self.mock and not Path(ref).is_file():
            raise FileNotFoundError(f"Missing bf16_logits: {ref}")
        flags = ["--atol", "0.02", "--rtol", "0.02", "--require-bf16-linears"]
        script = self.script("compare_logits.py")
        compare = script + [ref, str(self.out / "step6" / "three_red_circles.pt")] + flags
        mock = script + self.mock_pair(reference=True) + flags if self.mock else None
        records = self.execute(9, "compare_bf16", compare, self.repo, mock_cmd=mock)
        return "可选：与 BF16 参考的 logits 对比", records, [ok(records[-1])]

    TABLE = {1: step1, 2: step2, 3: step3, 4: step4, 5: step5, 6: step6, 7: step7, 8: step8, 9: step9}


def mock_record(steps, step, name):
    return steps.script("mock_dry_run.py") + ["--out-dir", str(steps.out / f"step{step}")]


def make_fake_index(directory):
    """Write an index made of one tensor per staging pattern so the coverage check has input in mock mode."""
    import weight_coverage

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    names = []
    for raw in weight_coverage.staging_patterns():
        name = re.sub(r"\{layer\}|\{expert\}|\{c1a_source\}|\{i\}", "0", raw)
        name = re.sub(r"\{[a-z0-9_]+\}", "x", name) + ("x" if raw.endswith(".") else "")
        names.append(name)
    names += [f"layers.{i}.ffn.gate.bias_vl" for i in range(40)]
    (directory / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {n: "shard.safetensors" for n in names}}), encoding="utf-8")
    return directory


def prepare_ids(cfg, out, mock=False):
    """Write the text-only ID file used by several steps (official tokenizer when configured)."""
    ids_dir = Path(out) / "ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    text = ids_dir / "text.json"
    if text.is_file():
        return text
    if cfg.get("ref") and cfg.get("tokenizer_dir"):
        cmd = [cfg["python"], str(SCRIPTS / "make_ids.py"), "--ref", cfg["ref"], "--tokenizer", cfg["tokenizer_dir"],
               "--question", TEXT_PROMPT, "--out", str(text)]
        run_cmd(cmd, cfg["repo"], ids_dir / "make_text_ids.log", 300)
    if not text.is_file():
        if not mock:
            raise ValueError("Missing ids/text.json: check ref, tokenizer_dir and make_text_ids.log")
        text.write_text(json.dumps(list(range(100, 116))), encoding="utf-8")
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--steps", default="all", help="Comma-separated step numbers, or all")
    parser.add_argument("--mock", action="store_true")
    opts = parser.parse_args()
    cfg = {**DEFAULTS, **json.loads(Path(opts.config).read_text(encoding="utf-8"))}
    if "devices" not in cfg:
        cfg["devices"] = ",".join(str(i) for i in range(16))
    if cfg.get("answers_path") and Path(cfg["answers_path"]).is_file():
        answers = json.loads(Path(cfg["answers_path"]).read_text(encoding="utf-8"))
        cfg["answers"] = {k: {"images": [f"{k}.png"], "keywords": q["keywords"]}
                          for k, qs in answers.get("single_image", {}).items() for q in qs[:1]}
        for comp in answers.get("comparisons", []):
            cfg["answers"][comp["name"]] = {"images": [f"{i}.png" for i in comp["images"]], "keywords": comp["keywords"]}
    steps = Steps(cfg, opts.out_dir, opts.mock)
    wanted = sorted(Steps.TABLE) if opts.steps == "all" else [int(s) for s in opts.steps.split(",")]
    if not opts.mock and set(wanted) & {4, 7} and cfg["tp"] != 4:
        parser.error("The visual example requires tp=4")
    if set(wanted) & {2, 3, 4, 7}:
        prepare_ids(cfg, steps.out, opts.mock)
    if not opts.mock and 7 in wanted and not (steps.out / "ids" / "three_red_circles.json").is_file():
        parser.error("Step 7 requires ids/three_red_circles.json under --out-dir")
    report = {"generated_at": now_iso(), "mode": "mock" if opts.mock else "device", "config": cfg,
              "repo": git_info(cfg["repo"]), "steps": []}
    failed = False
    for number in wanted:
        title, records, checks = Steps.TABLE[number](steps)
        if not checks:
            checks.append(check(f"step{number}.device_only", None, "mock mode: the device command was not executed",
                                blocked_reason="blocked: mock mode"))
        statuses = [c["status"] for c in checks]
        status = (VERIFIED if statuses and all(s == VERIFIED for s in statuses)
                  else BLOCKED if statuses and all(s == BLOCKED for s in statuses) else NOT_VERIFIED)
        failed |= status == NOT_VERIFIED
        report["steps"].append({"step": number, "title": title, "status": status, "records": records, "checks": checks})
        report["summary"] = summary_counts([c for s in report["steps"] for c in s["checks"]])
        md = [f"# V4.1 A3 视觉验证报告（{'mock 模式' if opts.mock else '设备模式'}）", "",
              f"生成时间 {report['generated_at']}，仓库 `{report['repo'].get('commit')}`"
              f"（分支 {report['repo'].get('branch')}）。每个步骤的完整日志位于 `{opts.out_dir}`。", "",
              "## 步骤总览", "", "| 步骤 | 名称 | 状态 | 检查数（通过/未通过/阻塞） |", "| --- | --- | --- | --- |"]
        for s in report["steps"]:
            counts = summary_counts(s["checks"])
            md.append(f"| {s['step']} | {s['title']} | **{s['status']}** | {counts[VERIFIED]}/{counts[NOT_VERIFIED]}/{counts[BLOCKED]} |")
        for s in report["steps"]:
            md += ["", f"## 步骤 {s['step']}：{s['title']} —— {s['status']}", "", checks_table(s["checks"]), "",
                   "执行的命令：", ""]
            for r in s["records"]:
                prefix = "（计划，mock 模式未执行）" if r.get("planned") else f"（rc={r['rc']}，{r['seconds']} s）"
                md.append(f"- `{r['cmd']}` {prefix}")
        md += ["", "## 全部记录", "", "```json", json.dumps(report, indent=1, ensure_ascii=False, default=str), "```", ""]
        paths = write_report(opts.out_dir, "report", report, "\n".join(md))
        print(f"step {number} {title}: {status} -> {paths[1]}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
