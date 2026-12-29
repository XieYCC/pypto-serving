# V4.1 A3 visual prefill: cannlab pre-validation record

> Labels used everywhere in this document: **verified** (observed directly this round, with the
> command or file that shows it), **not verified** (nothing observed either way), **blocked**
> (cannot be done on this machine, with the reason). The cannlab results alone do not establish device validation of the
> V4.1 language model: the A3 W8A8 graph needs 16 logical devices and cannlab has 2.

## 内网完整模型验证更新

根据 2026-12-29 内网 16 卡环境的最终反馈，完整模型使用 pypto `315c7572` 和 pypto-lib `644cba13`，
并在 V4.1 A3 的 `npu_runner.py` 中通过 `_bind_phase_args` 按 rank 顺序绑定 `engram_lookup` 张量数组。
分支提交 `42b82597` 包含子模块更新及独立实现的绑定逻辑，`9d375f5a` 同步了验证说明。

旧版 pypto-lib `8a0d53c1` 只在 cannlab 通过了 `gate.py` 和 `engram.py` 单算子校验，
搭配同一 pypto 运行完整模型时失败，具体报错未记录。原先要求保持旧版的限制已作废。

步骤 1 的 `env_check.py` 和 `weight_coverage.py` 均为 `rc=0`，无 missing。
步骤 2 纯文本冒烟、步骤 5 `bias_vl` 绑定、步骤 6 三组图像问答和步骤 8 的 `forced_failure` 均通过。
追问和步骤 8 的其他子项未报告。

步骤 3、4、7 待内网执行，按验证手册 1.2 节先跑这三项。步骤 9 未验证。
生成 BF16 线性层参考的方案需要单机 8 张 CUDA GPU，每卡约 256 GB 显存。目前没有这类机器，项目负责人于 2026-12-29 决定暂缓步骤 9。
目前判断图文正确性的依据是三组图像问答和纯文本冒烟，尚未与 BF16 参考做 logits 比对。
各步骤状态见 `v41-visual-8card-validation.md` 的“内网最终结果”。

## cannlab 单算子结论摘要（中文）

- cannlab Pod 为单卡双 die（1 张 `Ascend910`，2 个逻辑设备，每 die 约 61 GB HBM、20 个 AICore），
  CANN 9.2.0，驱动 25.5.5，容器内存上限约 70 GB。**V4.1 语言模型无法在该环境运行**（图固定要求
  TP4/DP4/EP16 共 16 个逻辑设备）。
- 已验证（verified）：按 CI 固定版本（pypto `315c7572`、simpler `dc6cb311`、PTOAS 0.80）构建的隔离栈可以
  导入；当时使用的 pypto-lib 的 `gate.py` 设备校验 7/7 用例 PASS、`engram.py` 校验全部 PASS；
  偏置探针证明 `bias` 与 `bias_vl` 的按次绑定真正到达设备，且设备输出与 CPU 参考一致；`hello_world`
  冒烟 PASS，`ASCEND_PROCESS_LOG_PATH` 收到日志文件。
- 关键发现（stack skew，已解决）：Pod 原有的 pypto/simpler 运行时由 pypto `9e28e61b` 构建，固定版本的
  `gate.py` 在其上于 JIT 特化阶段报错；换成固定版本栈后同一文件通过。内网完整模型版本见上文。
- 阻塞（blocked）：Pod 全部挂载点上只有 Qwen3-14B 权重，没有 DeepSeek V4/V4.1 权重、视觉塔或官方
  `inference/` 源码，权重预演只能在 16 卡内网机器上完成。

## 1. Scope

Workspace `dsv4-a3-multimodal`, branch `XieYCC/dsv4-a3-multimodal`, base commit `6d2e45ad`, pypto-lib
submodule `644cba13` for current validation. The following historical results refer to the earlier
cannlab checkout. Only `pypto-serving` was modified; `pypto-lib` and
`simpler` were only read and executed, never edited.

Access route: dev env jump host over SSH, then `remote_tool.sh exec --no-sync --command ...` with
`DEVENV_API_BASE=<dev-env-api-base>`. No Pod IP was ever used directly. The Pod was
powered on by `remote_tool.sh` (the first `exec` of the day took 2m28s including power-on and SSH readiness)
and shut down through `remote_tool.sh shutdown` at **00:00:38 CST on 2026-12-29** (`NPU_PHASE=Stopped`
in the tool cache). The final process sweep before that shutdown was waived by the coordinator: the
device checks had run in the foreground and returned exit code 0, and the sweep executed at 23:26 CST
the same day had already verified the procedure (zero processes of this work left, empty `npu-smi`
process table). The Pod is released; no job of this work is running.

## 2. Phase 1a: cannlab Pod facts

All rows are **verified** from `npu-smi`, `env_check.py` and shell probes unless labelled otherwise.

| Item | Observation |
| --- | --- |
| Pod / host | `<pod-id>`, aarch64, Linux 5.10.0-182.0.0.95.r2220_156.hce2 |
| NPU | NPU ID 4, name `Ascend910`, 2 chips (logic IDs 0 and 1, Phy-ID 8 and 9) plus one MCU; `torch.npu` reports `Ascend910_9362` for both |
| Logical devices visible | 2 (`torch.npu.device_count() == 2`; a 1024-element allocation succeeded on each) |
| HBM | `65536 / 65536 MB` per chip in `npu-smi info`; 61.27 GB and 61.28 GB via `torch.npu.get_device_properties` |
| AICore | 20 per die, 1650 MHz nominal. The triage table's 24-block kernels (Qwen3-14B) do not fit this die |
| Topology | `npu-smi info -t topo` answers "This device does not support querying topo." |
| Board | product `IT22HMDA_4_S`, PCI device ID `0xD803`, board ID `0x73`, slot 4 |
| Driver / firmware | driver `25.5.5` (`ascendhal_version=7.35.23`), firmware `V100R001C23SPC009B220` |
| CANN | `9.2.0` at `/home/developer/Ascend/cann-9.2.0` (build timestamp 20260903); `set_env.sh` present |
| Python | `/opt/buildtools/python-3.12.9` (3.12.9); `/usr/local/bin/python` is a symlink to it |
| Torch stack | `torch 2.14.0+cpu`, `torch_npu 2.14.0+gitec69335` (user site), numpy 2.2.6, pillow 13.0.0, safetensors 0.8.0, pytest 8.3.2 |
| Deploy stack (pre-existing) | source-built `pypto 0.1.0` and `simpler` in `<workspace-root>/pypto_serving_deploy/pypto_runtime`, built from `<workspace-root>/pypto` at `9e28e61b` (2026-11-08), runtime submodule `391b2fbc`, `pto_isa.pin` `f83d4b7e`; ptoas `0.72` (cp312) in `ptoas_venv`; env recipe `source <workspace-root>/pypto_serving_deploy/env_npu.sh` |
| Build toolchain | cmake 3.20.5, g++ 13.3.0, ccec (clang 15.0.5), git 2.43.0; `ninja` only inside `~/pypto_build_venv` or the deploy's `ninja_bin` stash |
| Pinned stack built this round | `~/v41-preval/pypto_runtime_315c`: pypto `315c7572a629f06c0c80b16e05ecb0d4c8689f28`, simpler `dc6cb311634f473dba18876740da1187ebe5f7c3`, pto-isa `0beeffdd…` (resolved by `ensure_pto_isa_root()`); `~/v41-preval/ptoas_venv_080`: ptoas 0.80 from the cp312 wheel |
| `task-submit` | **not present** on the Pod (`command not found`). Device jobs run directly in the Pod shell |
| CPU / RAM | 40 cores; 229 GB visible, container cgroup limit 70.3 GB |
| `/dev/shm` | 64 MB; the remount in `env_npu.sh` failed this time (`WARN: cannot enlarge /dev/shm`) |
| Disk | `/home` 196 GB (159 GB free), `<workspace-root>` 196 GB (115 GB free), `/mnt/dyn-3` 491 GB (465 GB free), `/mnt/dyn-1,2,4,5` empty |
| Network | `pypi.org`, `pypi.tuna.tsinghua.edu.cn`, `repo.huaweicloud.com`, `gitee.com` and `github.com` reachable (HTTP 200); `pip download` works; the GitHub release asset host is throttled to roughly 8 KB/s from the Pod |
| Weights | **No DeepSeek V4 / V4.1 weights** (W8A8 or BF16), no official vision tower or aligner tensors and no official `inference/` directory on any mount. A `find` over `/home` and `/mnt` (all file systems, caches and checkouts pruned) for safetensors files above 1 GB lists only the eight `Qwen3-14B` shards (`model_type: qwen3`) under `<workspace-root>/offline_deploy_kit/`; no `.gguf`, `.pt`, `.bin` or `.ckpt` above 1 GB exists |
| Existing checkouts | `<workspace-root>/pypto-serving` on branch `dsv4-a3-diag` at `b0bd07e5` with pypto-lib `b127ab43`; an older offline deploy kit (`offline_deploy_kit`, built for a CANN 9.0.1 / Python 3.11 intranet host) |
| Prior device results on this Pod | recorded in `<workspace-root>/pypto_serving_deploy/README.md`: DeepSeek V4-Flash golden cases 6/7 PASS on two dies; `decode_fwd` runs out of the 70 GB cgroup limit. **not verified** this round |

## 3. Phase 1b: what two logical devices allow without modifying pypto-lib or simpler

- **verified** (source reading): `pypto-lib/models/deepseek_v4_1_flash_w8a8/config.py:40-41` rejects any
  topology other than `tp in (1, 2, 4)`, `ep == 16`, `dp == 16 // tp`; `serving_config.py:41-48` and
  `weights.py:399-402,520-526` repeat the EP16 / 24-experts-per-rank rule. `scripts/v41_visual/mock_dry_run.py`
  confirms `configure()` accepts TP1/2/4 on 16 devices and rejects 8 devices for every TP.
- **verified**: the V4.1 W8A8 operator files each carry a single-device validation entry
  (`-p a2a3 -d <id> [--sim] [--report PATH]`): `gate.py`, `engram.py` (`--mode`, `--tokens`),
  `engram_device.py`, `expert_routed.py` and `prefill_fwd.py`. `gate.py` exposes the correction bias as a
  per-launch input (`make_gate_validation`, `l2_gate_prefill_panel`), which `scripts/v41_visual/gate_bias_probe.py`
  uses to bind `bias` and `bias_vl` to the same resident program.
- **blocked**: the full V4.1 A3 graph, HTTP visual serving and any language-model generation on
  cannlab (16 logical devices required).

## 4. Phase 1c: host-controlled pieces versus device-side contracts

| Piece | Owner | Evidence |
| --- | --- | --- |
| Same-modality contiguous segmentation (`A3VisualPrefill._segments`) | pypto-serving host code | CPU record-worker dry run: verified |
| Per-segment bias binding (`_image_bias` spliced into the `correction_bias` argument) | pypto-serving host code | CPU record-worker dry run: verified; operator-level device check (bias is a per-launch input): verified on die 0 |
| Engram header 1 (zero lookups) and pad history for image segments | pypto-serving host code writes the header; `restore_wave` in `engram.py:51-76` honours it | CPU record-worker dry run: verified; `engram.py` device validation: verified; header-1 semantics inside the full graph on device: not verified |
| KV hand-off to decode (absolute positions, state slots, page tables) | pypto-serving host code | CPU record-worker dry run: verified; device: blocked |
| Text split into fixed-size continuation launches (`text_segment_tokens`, debug switch) | pypto-serving host code | CPU: verified; device (segmentation invariance): runbook step 4, blocked here |
| One bias vector broadcast per layer and rank (no row mask) | pypto-lib `gate.py` | source reading; device behaviour with two bias vectors: verified on die 0 |
| Full causal continuation contract of the L3 prefill graph | pypto-lib `prefill_fwd.py:1096-1137` | source reading only |

## 5. Phase 2 results on cannlab

| Step | Status | Evidence |
| --- | --- | --- |
| P1 environment qualification script | **verified** | `env_check.py --expect-devices 2 --device-probe` on the Pod: python, torch, torch_npu, device count (2), per-device allocation, CANN, driver, pypto, simpler, `ptoas.bin`, pypto-lib and RAM `verified`; `shm` (64 MB) `not verified`. Remaining probe items finished this round: toolchain versions, mounts, network reachability, PTOAS release assets (cp310, cp311 and cp312 aarch64 wheels exist) |
| P2 smoke on the Pod's own runtime | **verified** | `python examples/beginner/hello_world.py -p a2a3 -d 0`: `[RUN] PASS (5.12s)`, exit code 0; `ASCEND_PROCESS_LOG_PATH` received 4 files (`run/plog`, `run/device-0`, `debug/plog`, `debug/device-0`) |
| P2 stack refresh to the CI pin | **verified** | `scripts/v41_visual/cannlab/pod_stack_build.sh` and `pod_pypto_install.sh`, detached with logs under `~/v41-preval/logs`: simpler at `dc6cb311` built in 69 s (`build_rc=0`, wheel `simpler-0.1.0-cp312-cp312-linux_aarch64.whl`, 43,886,494 bytes); pypto installed at 23:03 CST; import check `IMPORTS_OK` with `pypto.__file__` under `pypto_runtime_315c` and `_task_interface.__build_commit__ == dc6cb311…`; `ptoas 0.80` from the cp312 wheel whose SHA-256 `dec7d646…` equals the GitHub release asset digest. The cp310 wheel named by `toolchain/versions.env` (`cb67e0fb…`, confirmed equal to the GitHub asset digest through the API) was **not** obtained: the release host delivered 15.9 MB of 28.3 MB in 25 minutes |
| P2 pinned `gate.py` on the old runtime | **failed: stack skew (resolved)** | `ValueError: @pl.jit: missing inferred tensor metadata for parameter 'xg_buf' of '_gate_panel_from_fp32__4'` raised in `pypto/jit/specializer.py` after 8 s. Classified against `device-fault-triage.md` as stack skew before any model code was read |
| P5 pinned `gate.py` on the refreshed stack | **verified** | `python models/deepseek_v4_1_flash_w8a8/gate.py -p a2a3 -d 0 --report …`: `[RUN] PASS (4.98s)`, exit 0, 30 s including compile; cases `empty`, `single`, `tail`, `full`, `ties`, `negative-tail`, `prefill-panel-8col` all `passed: true`; `indices` exact and `weights` within `atol=1e-6, rtol=3e-5` of the Torch golden |
| P5 pinned `engram.py` on the refreshed stack | **verified** | `engram.py -p a2a3 -d 0 --mode all --tokens 33 --report …`: `[RUN] PASS (6.04s)`, exit 0, 28 s; cases `compact`, `dense`, `empty`, `rotation` and the wave modes all `passed: true`; `output` shape `(33, 4, 5120)` within `atol=0.003, rtol=0.03` |
| P5 `gate_bias_probe.py` against the CPU reference | **verified** | exit 0, 18 s. Device routes equal the pypto-lib golden (`ids_exact`, `weights_close`) and the pypto-serving `route` formula (`device_matches_serving_ids/weights: true`) for both bias vectors; `fraction_rows_differ = 1.0` (17 of 17 rows select different experts under `bias` versus `bias_vl`); inactive rows zero. Device logs: 12 files under `ASCEND_PROCESS_LOG_PATH` |
| P3 weight-staging dry run against the real checkpoint | **blocked** | no V4.1 weights exist on the Pod (section 2). It is the intranet pre-flight step `weight_coverage.py` (runbook step 1) |
| P4 CPU mock dry run of the 16-card entry | **verified** (CPU) | `scripts/v41_visual/mock_dry_run.py`: 11 checks verified (topology gate, five prompt layouts, text split per token, decode hand-off, failure cleanup, text-bias ablation) |
| P6 synthetic image set | **verified** (CPU) | `scripts/v41_visual/gen_synthetic_images.py`: 9 deterministic images (184, 392 and 994 image tokens), hand-written `expected_answers.json`, `--check` reproduces the pixel hashes |
| P7 golden references | **verified** (CPU) | `scripts/v41_visual/make_golden.py`: golden built from scaled synthetic weights; `--verify` reports all fields equal. The golden shows all 184 image rows changing experts under `bias_vl`, image Engram windows all pad, and the first text row after an image with its look-back blocked |

### 5.1 The stack-skew finding and its resolution

- The Pod's pre-existing runtime was built from pypto `9e28e61b` (2026-11-08). The serving CI job for
  `a2a3` (`.github/workflows/ci.yml`) pins pypto `315c7572a629f06c0c80b16e05ecb0d4c8689f28` (2026-12-23),
  whose `toolchain/versions.env` requires **PTOAS v0.80** (aarch64 cp310 wheel SHA-256
  `cb67e0fbf1ad3f09d1c1cdc906b8ac08807a18dcf356b320abd522741acbfae2`) and whose `runtime` submodule
  pins **simpler `dc6cb311634f473dba18876740da1187ebe5f7c3`** with `pto_isa.pin`
  `0beeffddf404c17dc7ff26e88c3e90bee1e3413a`.
- With the pinned stack installed into an isolated target (`pip install --no-build-isolation --no-deps
  --config-settings build.targets=build_package_a2a3 --target … <pypto>/runtime`, then the same for
  `<pypto>`), the identical `gate.py` passed. The CI build recipe is reproduced in the 8-card runbook.
- PTOAS v0.80 publishes cp310, cp311 **and cp312** aarch64 wheels (an earlier probe that listed only the
  first two was truncated). The Pod's interpreter is 3.12.9, so the cp312 wheel from the tuna PyPI mirror
  was used, validated against the GitHub release asset digest `dec7d646a9c07d22b1e6a3d455cb901eedf7ef17e2f93942360474a3cd41f617`.
  The cp310 artifact named by `versions.env` was not downloaded to completion; the native-binary
  comparison between the two wheels is therefore **not verified**.
- The same pin requirement applies to the 8-card intranet machine; see the pre-flight in
  `v41-visual-8card-validation.md`.

### 5.2 Pitfalls observed on cannlab

- `remote_tool.sh` syncs `<workspace-root>` from the CPU container with `rsync --delete`
  (`/usr/local/bin/remote_tool.sh:1126`). Every `exec` must carry `--no-sync`; a directory created under
  `<workspace-root>` during one `exec` was gone at the start of the next one (**verified**). Keep working
  files under the Pod home directory (`~/v41-preval`), which survived across `exec` calls and Pod power cycles.
- The user-level recipe `PYTHONPATH=$HOME/pyfix312` is for the CPU container's Python 3.12.3. With the
  Pod's Python 3.12.9 it shadows standard-library extension modules and `import torch` dies with
  SIGSEGV (exit 139, **verified**). Use `env_npu.sh` on the Pod.
- `LD_LIBRARY_PATH` must be **prepended** (`$HOME/pylib:$LD_LIBRARY_PATH`); replacing it drops CANN's
  `lib64` and `import torch` fails with `libhccl.so: cannot open shared object file`.
- `source env_npu.sh | tail` runs the script in a subshell and silently drops every export. Putting
  `ptoas_venv/bin` on `PATH` replaces the interpreter with the PTOAS venv's Python, which has no Torch.
- A detached job must be started as `nohup setsid bash job.sh > log 2>&1 < /dev/null &` on its own line;
  `cd X && nohup … &` leaves a subshell holding the ssh pipes and the `exec` never returns. `pkill -f`
  patterns must be anchored (`^bash /home/developer/…`), otherwise they match the `exec` shell's own
  command line and kill it.

## 6. CPU results on the Windows workstation

| Check | Result |
| --- | --- |
| Visual test subset from `v41-visual-reference.md` | **158 passed, 4 failed**; the four failures in `tests/unit/model/deepseek_v41_a3/test_a3_runner.py` are `ModuleNotFoundError: No module named 'pypto'` (same as the previous round, which had 156 passed; two tests were added for the bias-mode switch and the text-segment split) |
| Full `tests/unit` (`.venv`, `PYTHONUTF8=1`, `--continue-on-collection-errors`) at the end of this round | **1721 passed, 170 failed, 27 collection errors** (start of round: 1718 / 171 / 27). Every collection error is `pypto` or `simpler` missing; the failing files are the same set as at the start and fail for the missing modules or Windows-only causes (`os.O_NONBLOCK`, path separators, `WinError 2`) |
| Branch-introduced mock gap fixed | `tests/unit/pd/test_pd_worker_hooks.py` built a request-cache entry without the new `visual_payloads` field; the mock now carries `visual_payloads=()` and that test passes |
| New debug switches | `A3VisualPrefill(bias_mode="vl"|"text")` and `text_segment_tokens`, exposed as `--bias-mode`, `--text-segment-tokens`, `--logits-out` and `--measure-vision` in `examples/v41_a3_visual_prefill.py`; covered by the two new tests |
| Lint gate | `check_headers.py` (368 tracked files) and `ruff check --config ruff.toml .` pass; `check_english_only.py` reports no tracked files to check on this machine, so its `contains_non_english` was applied directly to the 44 changed or new text files: no non-English text in `examples/`, `pypto_serving/` or `scripts/*.py` except the Chinese report strings of `run_validation.py`; the Chinese documents are the two developer guides and the package README template |

Artifacts: `scripts/v41_visual/` (environment check, weight coverage, mock dry run, synthetic images,
golden builder, logits probe and comparison, prompt-ID helper, top-level runner with `--mock`, package
builder, `cannlab/` Pod-side scripts). `run_validation.py --mock` runs all nine steps on the CPU: steps
1 to 5 verified through CPU stand-ins, steps 6 to 9 blocked as device-only.

## 7. What remains not verified or blocked

- **blocked**: any language-model device validation of the V4.1 A3 visual prefill (16 logical devices).
  Runbook steps 2 to 9 cover it on the intranet machine.
- **blocked**: the weight-staging dry run against the real checkpoint (no V4.1 weights on cannlab).
- **not verified**: the cp310 PTOAS artifact download and the native-binary comparison with the cp312 wheel.
- **not verified**: header-1 Engram masking inside the full prefill graph on a device (only the
  `engram.py` operator validation and the host-side header writes were checked), mixed image/text
  batches on a device, the HTTP image path (entry disabled at `npu_executor.py:146`), and BF16 logit parity.

Re-running the Pod-side steps takes two commands from the repository root on Windows (every Pod call
inside them uses `exec --no-sync`):

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\v41_visual\cannlab\ship_to_devenv.ps1 -HostAlias '<dev-env-ssh-alias>' -WorkspaceRoot '<workspace-root>'
ssh '<dev-env-ssh-alias>' "export DEVENV_API_BASE='<dev-env-api-base>' V41_WORKSPACE='<workspace-root>'; bash '<workspace-root>/v41-preval/ship/resume_cannlab.sh' all"
```

Use the same absolute workspace path on both hosts. Set both variables on the dev env for each invocation.
Stages can be run singly (`resume_cannlab.sh env|smoke|stack|launch-checks|poll|cleanup|shutdown`). The
`env` stage of the driver ran end to end through `exec --no-sync` (13 s) and resolved `pypto`, `simpler`
and `ptoas.bin` to the pinned stack. The `cleanup` stage killed its own shell on its first run (the
process filter matched the stage script's own command line); the filter was corrected afterwards but
was **not re-run**, because Pod use had ended. The other stages reproduce the hand-launched commands
that produced the results above and are **not verified** end to end as a driver.

Rules that still apply when resuming: never connect to the Pod by IP, never edit `simpler`,
never run `decode_fwd`-class fixtures on the Pod (70 GB cgroup limit), do not retry the
throttled GitHub release host for PTOAS, and do not report any of these steps as language-model
device validation.
