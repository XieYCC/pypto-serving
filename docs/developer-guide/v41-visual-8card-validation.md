# V4.1 A3 视觉预填充：8 卡（16 逻辑 NPU）内网验证手册

本手册面向内网 8 卡 A3 机器（16 个逻辑 NPU），用于验证 V4.1 A3「图像 + 文本」预填充适配。
每一步都给出**确切命令、预期输出、通过判据、失败处理**，按成本从低到高排序；每步结束立即把结果目录拷出机器。
验证脚本使用三种标签：**verified**（有证据）/ **not verified**（未验证）/ **blocked**（无法执行，附原因）。

> 适用于分支 `XieYCC/dsv4-a3-multimodal`（基线 `6d2e45ad`，pypto-lib 子模块 `644cba13`）。
> 该分支已于 2026-12-29 推送到所有者 fork `https://github.com/XieYCC/pypto-serving.git`，
> 取回命令见 `GIT_PINS.md` (a) 节，需包含绑定修复 `42b82597`。

## 内网最终结果

根据 2026-12-29 内网 16 卡环境的最终反馈，完整模型使用 pypto `315c7572` 和 pypto-lib `644cba13`，
并在 V4.1 A3 的 `npu_runner.py` 中通过 `_bind_phase_args` 按 rank 顺序绑定 `engram_lookup` 张量数组。
分支提交 `42b82597` 包含子模块更新及独立实现的绑定逻辑，`9d375f5a` 同步了验证说明。

旧版 pypto-lib `8a0d53c1` 只在 cannlab 通过了 `gate.py` 和 `engram.py` 单算子校验，
搭配同一 pypto 运行完整模型时失败，具体报错未记录。原先要求保持旧版的限制已作废。

| 步骤 | 名称（`run_validation.py`） | 状态 | 结果与原因 |
| --- | --- | --- | --- |
| 1 | 环境与权重预检 | 通过 | `env_check.py` 和 `weight_coverage.py` 均为 `rc=0`，无 missing |
| 2 | 纯文本冒烟 | 通过 | `text_smoke` 通过 |
| 3 | 纯文本零回归（对比基线 6d2e45ad） | 待内网执行 | 比较基线与当前分支的 W8A8 输出 |
| 4 | 分段不变性（单段 vs 多段连续续算） | 待内网执行 | 比较当前分支单段与多段预填充的输出 |
| 5 | `bias_vl` 绑定检查（vl 与 text 偏置的对比） | 通过 | 内网确认 `bias_vl` 绑定通过 |
| 6 | 端到端合成图像问答（含追问） | 三组问答通过 | 追问结果未报告 |
| 7 | 性能（TTFT 分解与 TPOT） | 待内网执行 | 在 A3 上分别测量纯文本和单图请求 |
| 8 | 健壮性（多图、图中、最高分辨率、强制失败） | 强制失败通过 | `forced_failure` 通过。`two_images`、`image_middle`、`max_resolution`、`wide_banner` 未报告 |
| 9 | 可选：与 BF16 参考的 logits 对比 | 未验证 | 按当前方案，生成 BF16 线性层参考需要单机 8 张 CUDA GPU，每卡约 256 GB 显存。目前没有这类机器，项目负责人于 2026-12-29 决定暂缓 |

目前判断图文正确性的依据是三组图像问答和纯文本冒烟，尚未与 BF16 参考做 logits 比对。

## 0. 开始之前

### 0.1 包内容与安装

验证包目录 `v41-visual-8card/`（由 `python scripts/v41_visual/build_package.py` 生成，路径
`outputs/v41-visual-8card/`，内含 `MANIFEST.sha256`）：

| 文件 | 作用 |
| --- | --- |
| `GIT_PINS.md` | 仓库与版本固定清单（每个仓库的 URL、完整提交 SHA、用途、确切的获取命令），与 `docs/developer-guide/v41-visual-git-pins.md` 相同 |
| `patch/0001-tracked-changes.patch` | **回退用**：已跟踪文件相对基线 `6d2e45ad` 的改动（由 `git diff 6d2e45ad` 生成，不含提交） |
| `tarball/untracked-files.tar.gz` | **回退用**：基线之上新增的文件（模块、示例、测试、文档、脚本），精确清单见 `package_info.json` |
| `stack/` | 离线栈包：`src/pypto-315c7572-src.tar.gz`（pypto 及其三个子模块）、`src/pto-isa-0beeffdd-src.tar.gz`、`wheels/`（Linux aarch64 / CPython 3.12：PTOAS 0.80 cp312 轮子与构建依赖，各带 SHA256）、`build_offline.sh`、`SHA256SUMS` |
| `scripts/v41_visual/` | 全部验证脚本（含 `golden/` 基准文件、`cannlab/` Pod 侧脚本） |
| `images/` | 合成图像集、`expected_answers.json`、`manifest.json`（可用脚本重新生成） |
| `docs/` | 本手册、`v41-visual-prevalidation.md` 与 `v41-visual-reference.md` |
| `stack-pins.txt` | 栈固定版本一览 |

仓库地址、提交 SHA 与获取命令以 `GIT_PINS.md` 为准；未打包的项（torch/torch_npu、官方模型分片、W8A8 检查点）也列在那里。

### 取得代码：首选从 fork 取回分支

分支已推送到所有者 fork，内网机器能访问该地址时直接取回，不需要应用补丁（**不做任何 git 提交**）：

```bash
git clone https://github.com/XieYCC/pypto-serving.git /path/to/pypto-serving
cd /path/to/pypto-serving
git checkout XieYCC/dsv4-a3-multimodal
git submodule update --init --recursive
git merge-base --is-ancestor 42b82597 HEAD
```

预期：`git -C pypto-lib rev-parse HEAD` 为 `644cba1381b8b1d4c93ac3eda77d18403d2c9728`；`git status --short` 为空。
之后把验证包里的 `images/` 拷到 `outputs/v41-visual-images`（下面的回退步骤中有这一条），再按第 1 节继续。

### 回退：应用补丁与文件包（仅在 fork 不可达时）

前提：pypto-serving 仓库已检出 `6d2e45ad`，并执行过 `git submodule update --init --recursive`（**不做任何 git 提交**）：

```bash
cd /path/to/pypto-serving
git apply --check /path/to/v41-visual-8card/patch/0001-tracked-changes.patch && \
git apply /path/to/v41-visual-8card/patch/0001-tracked-changes.patch
# git apply 不会更新子模块工作树。离线时需预先导入该提交。
git -C pypto-lib checkout --detach 644cba1381b8b1d4c93ac3eda77d18403d2c9728
tar xzf /path/to/v41-visual-8card/tarball/untracked-files.tar.gz -C .
cp -r /path/to/v41-visual-8card/scripts/v41_visual ./scripts/
cp -r /path/to/v41-visual-8card/images ./outputs/v41-visual-images
cd /path/to/v41-visual-8card && sha256sum -c MANIFEST.sha256 | grep -v ': OK' || echo "包校验通过"
```

预期：`git status --short` 显示已跟踪文件被修改（`M`）以及新增的未跟踪文件；`git apply --check` 无输出。
若 `git apply --check` 报错，先用 `GIT_PINS.md` (a) 节的命令确认 HEAD 仍是 `6d2e45ad…`；仍失败则不要强行应用，记录报错。

### 0.2 硬件与拓扑（硬性限制）

V4.1 A3 W8A8 图固定要求 **16 个逻辑 NPU**：`tp ∈ {1,2,4}`、`ep = 16`、`dp × tp = 16`
（`pypto-lib/models/deepseek_v4_1_flash_w8a8/config.py:40-41`，`serving_config.py:41-48`，
`weights.py:399-402,520-526`）。8 个逻辑设备会被 `serving configure` 直接拒绝。
本手册默认 `--tp 4 --dp 4 --ep 16`。

### 0.3 软件栈：必须与 pypto-lib 固定版本匹配（预检重点）

**内网完整模型配套**：pypto-lib `644cba13` 搭配 CI 固定版本
**pypto `315c7572a629f06c0c80b16e05ecb0d4c8689f28`**（其 `runtime` 子模块即 **simpler `dc6cb311634f473dba18876740da1187ebe5f7c3`**，
并要求 **PTOAS v0.80**）。此前 cannlab 单算子测试用旧版 pypto 运行时（`9e28e61b`，PTOAS 0.72）编译当时的 `gate.py` 会在 JIT
特化阶段直接失败：

```
ValueError: @pl.jit: missing inferred tensor metadata for parameter 'xg_buf' of '_gate_panel_from_fp32__4'.
```

这不是模型代码问题。换成固定版本栈之后，同一个 `gate.py` 在 die 0 上 `[RUN] PASS (4.98s)`。
因此内网机器**必须**提供 pypto `315c7572` + simpler `dc6cb311` + PTOAS v0.80，否则后续步骤无意义。

CI 构建配方（摘自 `.github/actions/setup-ci-job/action.yml`，`a2a3` 作业）：

```bash
# 1) 检出 pypto 固定版本及其子模块（runtime = simpler）
git clone https://github.com/hw-native-sys/pypto.git pypto && cd pypto
git fetch --depth=1 origin 315c7572a629f06c0c80b16e05ecb0d4c8689f28 && git checkout FETCH_HEAD
git submodule update --init --recursive --depth=1
# 2) 工具链版本来自仓库本身：toolchain/versions.env（PTOAS_VERSION、PTOAS_SHA256_<ARCH>）与 runtime/pto_isa.pin
grep PTOAS_ toolchain/versions.env; cat runtime/pto_isa.pin
# 3) PTOAS 装进独立 venv（PTOAS_ROOT 指向它）：wheel 来自 GitHub Release v0.80，先校验 SHA256
python3.10 -m venv /opt/ptoas-0.80 && /opt/ptoas-0.80/bin/pip install ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl
echo "<versions.env 中的 PTOAS_SHA256_AARCH64>  ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl" | sha256sum -c -
# 4) 构建 pypto 与 simpler（构建依赖：scikit-build-core>=0.10.0、nanobind>=2.0.0,<3、cmake>=3.20、ninja>=1.11.0）
pip install --no-build-isolation /path/to/pypto
pip install --no-build-isolation --config-settings="build.targets=build_package_a2a3" /path/to/pypto/runtime
# 5) 运行环境
export PTOAS_ROOT=/opt/ptoas-0.80 PYPTO_CACHE=1 PYPTO_CACHE_DIR=/path/to/pypto_cache
python -c "from simpler_setup.pto_isa import ensure_pto_isa_root; print(ensure_pto_isa_root())"   # 需要网络或预置的 pto-isa 检出
export SIMPLER_OP_EXECUTE_TIMEOUT_US=400000000 SIMPLER_STREAM_SYNC_TIMEOUT_MS=440000 SIMPLER_SCHEDULER_TIMEOUT_MS=320000
```

Python 3.12 环境的替代做法（cannlab 上 verified）：从 PyPI 镜像取 `ptoas-0.80-cp312-cp312-manylinux_2_34_aarch64.whl`，
用 GitHub API 的资产 `digest` 校验（`dec7d646a9c07d22b1e6a3d455cb901eedf7ef17e2f93942360474a3cd41f617`），
再 `pip install --no-build-isolation --no-deps --target <隔离目录>` 安装 pypto 与 simpler，不触碰机器上已有的运行时。

**离线栈包（推荐，内网无需联网）**：验证包的 `stack/` 目录已包含全部源码与轮子，`GIT_PINS.md` (c)(d)(e) 节列出了其中每个提交与 SHA256。
在 CPython 3.12 的 Linux aarch64 机器上执行：

```bash
bash v41-visual-8card/stack/build_offline.sh          # 默认安装到 ~/v41-stack/pypto_runtime_315c；成功时最后一行打印 STACK_OK
source ~/v41-stack/env_stack.sh                        # 写入 PYTHONPATH、PTOAS_ROOT、PYPTO_CACHE、三个 SIMPLER_* 超时
```

脚本先校验 `stack/SHA256SUMS`，再按 cannlab 上验证过的配方构建（`build.targets=build_package_a2a3`，隔离的 `--target` 目录），
最后检查 `import pypto, simpler` 、`_task_interface.__build_commit__ == dc6cb311…` 与 `ptoas --version`。
它不包含 torch / torch_npu：请使用机器上已有的服务解释器（或按 `GIT_PINS.md` 未打包清单的命令预先下载）。
脚本本身在 cannlab 上以联网形式逐步验证过；整体离线流程尚未在内网机器上执行，首次运行请把完整输出保存并带回。
若 CANN 的 `set_env.sh` 不在默认位置，先 `export CANN_SETENV=<路径>`。

**Pillow**：视觉路径的图像预处理（`pypto_serving/model/deepseek_v41/image_preprocess.py`）需要 Pillow，
对应 `pyproject.toml` 的可选依赖组 `vision = ["Pillow>=10"]`。验证包的 `stack/wheels/` 已带
`pillow-13.0.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl`（sha256 `8bf295fe459343bc6093c8e5e0df60bfa189e0fcb775a22e2c2488fdeccc6c0d`），
`build_offline.sh` 第 10 步会把它装进运行 pypto-serving 的解释器（`$PY`）。手工安装或核对：

```bash
python3.12 -m pip install --no-index --no-deps --find-links v41-visual-8card/stack/wheels "Pillow>=10"
python3.12 -c "import PIL; print(PIL.__version__)"        # 联网机器也可用 pip install -e ".[vision]"
```

步骤 1 的 `env_check.py` 会以 `pillow.import` 一行报告 Pillow 是否可导入，缺失时 `--strict` 预检失败。

### 0.4 cannlab 侧操作的硬性规则（如需在 cannlab 上执行任何步骤）

- **每一次** `remote_tool.sh exec` 都必须带 `--no-sync`：`remote_tool.sh exec --no-sync --command '<cmd>'`。
  不带该参数会触发 `rsync --delete` 覆盖 `<workspace-root>`，已多次毁掉其他任务的文件。
- 自己的文件一律放在 Pod 的 HOME 目录（如 `~/v41-preval`），不要放在 `<workspace-root>`。
- 长任务用 `nohup setsid bash <脚本> > <日志> 2>&1 < /dev/null &` 启动（注意 `cd X && nohup ... &` 会让子 shell
  持有 ssh 管道而阻塞会话），再用短 exec 轮询日志。
- 结束前用一次 `--no-sync` exec 列出并清理自己在 `v41-preval` 下的进程，附上 `npu-smi info` 进程表，然后
  `remote_tool.sh shutdown`。禁止直连 Pod IP。
- Pod 上 `~/pyfix312` 只适用于 CPU 容器的 Python 3.12.3；在 Pod 的 3.12.9 上加入 `PYTHONPATH` 会让
  `import torch` 段错误。Pod 上使用 `<workspace-root>/pypto_serving_deploy/env_npu.sh`。

## 1. 配置文件

### 1.0 权重：两组权重与视觉 sidecar

验证需要两组权重，用途不同：

| 权重集 | 用途 | 位置 |
| --- | --- | --- |
| V4.1 A3 **W8A8 检查点**（Ascend `W8A8_DYNAMIC` 布局） | 语言模型的全部内核（`--model`） | 内网机器上由官方模型转换得到（见 1.0.1），或由所有者提供；尚未找到公开下载地址 |
| 官方 **DeepSeek-V4.1-Flash-1214** 目录中的视觉侧张量 | 视觉塔、aligner、图像边界向量、主干与 MTP 的 `bias_vl`（`--source`） | 完整官方目录，或按下文构建的 sidecar |

视觉路径从官方目录读取的张量共 **309 个，970,599,936 字节（925.64 MiB）**（数字来自 Hugging Face 仓库
`deepseek-ai/DeepSeek-V4.1-Flash-1214` 版本 `1589ebaad349c28fa53ee02584ff0b48c1728522` 的 safetensors 头部，未下载权重）：

| 张量族 | 数量 | 字节 | 形状 / dtype |
| --- | --- | --- | --- |
| `vision.*`（32 个 ViT 块 + `patch_embed.proj` + `norm`） | 259 | 823,685,120 | 宽度 1024，BF16 |
| `aligner.w1.{weight,bias}`、`aligner.w2.{weight,bias}` | 4 | 146,821,120 | (5120, 9216) / (5120,) / (5120, 5120) / (5120,)，BF16 |
| `image_start`、`image_newline`、`image_end` | 3 | 30,720 | (5120,)，BF16 |
| `layers.0..39.ffn.gate.bias_vl`（主干） | 40 | 61,440 | (384,)，F32 |
| `mtp.0..2.ffn.gate.bias_vl`（MTP） | 3 | 1,536 | (128,)，F32 |

**规则**：如果 W8A8 检查点只是缺少视觉侧张量，**不需要**携带完整的官方检查点（48 个分片）；携带这 925.64 MiB 的 sidecar 即可。
例外：`examples/v41_a3_visual_prefill.py` 的旋转校验会读取官方 `embed.weight` 的 7 行，因此用 sidecar 作为 `--source` 时要加
`--include-embedding`（多 1,323,827,200 字节，约 1.26 GiB），或者让 `--source` 指向完整官方目录。
A3 会话另外读取 `layers.N.ffn.gate.{bias,weight}`（各 40 个，合计 157,347,840 字节），`--include-session-tensors` 会一并复制。

构建与校验（在能访问官方目录的机器上执行；`measure` 只读取头部，`build` 只复制上述张量）：

```bash
# 1) 仅读取 Hugging Face 上的 safetensors 头部，得到张量清单与大小（scripts/v41_visual/visual_sidecar_tensors.json 已随包提供）
python scripts/v41_visual/extract_visual_sidecar.py measure --out-dir out/weights
# 2) 从本地官方目录复制到 sidecar 目录；目录内带 model.safetensors.index.json，可直接作为 --source
python scripts/v41_visual/extract_visual_sidecar.py build --source /data/models/DeepSeek-V4.1-Flash-1214 \
  --out /data/models/dsv41-visual-sidecar --include-session-tensors --include-embedding
# 3) 校验：逐张量比对 SHA256、dtype、形状，并与张量清单比对
python scripts/v41_visual/extract_visual_sidecar.py verify --sidecar /data/models/dsv41-visual-sidecar \
  --list scripts/v41_visual/visual_sidecar_tensors.json
```

预期输出：`build` 打印 `"tensors": 309`（加会话张量与 embedding 时为 390）与 `"mib": 925.64`（含全部可选项时约 2338）；
`verify` 全部 `verified`。失败处理：`sidecar.matches_manifest` 失败说明文件损坏，重新 `build`；
`sidecar.matches_tensor_list` 失败说明源目录版本与清单版本不一致，用 `--revision` 重新 `measure` 后再比对。

#### 1.0.1 权重路线：在内网由官方模型转换出 W8A8

内网机器没有现成的 W8A8 检查点，也尚未找到公开下载地址；所有者决定在内网机器上由官方模型转换。
完整的依据、源码行号、验收清单与待确认事项见 `GIT_PINS.md` 的 (g) 节，这里只给出顺序与命令。
转换程序不在 pypto-serving 与 pypto-lib 中：两个仓库自带的 `scripts/convert_deepseek_v4_to_w8a8.py` 与官方仓库的
`inference/convert.py` 都**不是**这条路线的步骤（原因见 `GIT_PINS.md` (g.3)）。候选转换工具是 msModelSlim。

| 步骤 | 做什么 | 磁盘（实测） | 依据 |
| --- | --- | --- | --- |
| 1 | 按 `GIT_PINS.md` (f) 的方式一或方式二，把官方模型**完整**下载到 `SOURCE_DIR` | 48 个分片共 510,296,712,944 字节（475.25 GiB） | verified（实测，Hugging Face 文件元数据） |
| 2 | 用 msModelSlim 把 `SOURCE_DIR` 量化为 W8A8，得到 `MODEL_DIR` | 输出大小**未测量** | 命令来自 msModelSlim 的公开文档，**not verified** |
| 3 | 按 `GIT_PINS.md` (g.6) 验收 `MODEL_DIR`，不满足要求时停止并核实转换流程 | — | 加载器的要求 verified（源码）；msModelSlim 的导出能否直接满足 not verified |
| 4 | 若 `MODEL_DIR` 不含视觉侧张量，从 `SOURCE_DIR` 提取 sidecar，或让 `--source` 直接指向 `SOURCE_DIR` | sidecar 925.64 MiB | verified（实测） |

```bash
# 步骤 1：完整下载（需要全部 48 个分片，包括存放 Engram 表的 model-00047 与 model-00048）
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214

# 步骤 2：转换（not verified：命令形态来自 msModelSlim 的 CLI 文档与 PR #1100；设备编号按实际空闲情况填写）
git clone https://gitcode.com/Ascend/msmodelslim
cd msmodelslim && bash install.sh && cd ..
export OMP_NUM_THREADS=32
msmodelslim quant \
  --model_type DeepSeek-V4.1-Flash \
  --model_path /data/models/DeepSeek-V4.1-Flash-1214 \
  --save_path /data/models/DeepSeek-V4.1-Flash-W8A8-A3 \
  --quant_type w8a8 \
  --device npu --device_id 0 1 2 3 \
  --trust_remote_code true

# 步骤 3：验收。四条命令的期望输出依次是：W8A8_DYNAMIC、ascend、True、optional/quarot.safetensors
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-W8A8-A3
python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('model_quant_type'))" "$MODEL_DIR/quant_model_description.json"
python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('quantization_config',{}).get('quant_method'))" "$MODEL_DIR/config.json"
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(c.get('engram_rotation_config')=={'value_projection_rotated':True,'value_basis':'quarot_global','key_and_gate_basis':'original','runtime_delta_rotation':False})" "$MODEL_DIR/config.json"
python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['optional']['quarot']['rotation_map']['global_rotation'])" "$MODEL_DIR/quant_model_description.json"
```

步骤 3 仅检查元数据。任何一项不符都应停止，核实量化方式、Engram 旋转基底和实际矩阵后重新导出。
不能仅修改配置来宣称兼容；通过这些检查仍需验证真实权重加载和推理。

### 1.1 配置文件

复制 `scripts/v41_visual/validation.template.json` 为 `validation.json` 并填写路径：

| 字段 | 说明 |
| --- | --- |
| `model_dir` | V4.1 A3 W8A8 检查点目录（含 `config.json`、`quant_model_description.json` 与 `quant_model_weights.safetensors.index.json`；见 1.0.1 与 `GIT_PINS.md` (g.2)） |
| `source_dir` | 官方 Flash-1214 原始目录（视觉塔、aligner、`bias_vl`、图像边界向量） |
| `ref` / `tokenizer_dir` | 官方 `inference/`、`encoding/` 源码目录与分词器目录（用于格式化提示词） |
| `devices` | 默认 `0,1,...,15` |
| `base_repo` | 基线 `6d2e45ad` 的 pypto-serving 检出目录（步骤 3 需要） |
| `images_dir` / `answers_path` | 合成图像目录与手写答案文件 |
| `bf16_logits` | 步骤 9 使用的 BF16 线性层参考文件绝对路径，见 1.2 节。未配置时为 `null` |

总入口（逐步或全部）：

```bash
python scripts/v41_visual/run_validation.py --config validation.json --out-dir /data/v41-val/out --steps all
# 单步：--steps 1；无设备演练：加 --mock
```

每步结束都会重写 `out/report.json` 与 `out/report.md`（含提交号、栈信息、命令、日志路径、样本与结果）。
**每一步完成后立即把 `out/` 拷出内网机器。**

### 1.2 BF16 参考补齐指南

**当前先按 A 节在内网执行步骤 3、4、7。** 步骤 9 目前不具备执行条件，保留 B 至 D 节供日后有合适的 CUDA 机器时使用。
只有步骤 9 读取 `bf16_logits`。以下路径相对于同一个新建输出目录 `$OUT`。

| 步骤 | 输入和配置键 | 生产者与产物 |
| --- | --- | --- |
| 3 文本零回归 | `base_repo`、当前分支、相同 `model_dir`、`devices`、`tp`、`new_tokens` 和 `ids/text.json` | `text_logits_probe.py --repo` 分别从两个检出目录导入 runner，保存 `step3/base.pt` 和 `step3/branch.pt`，再比较首步 logits |
| 4 分段不变性 | 同一文本 ID、`model_dir`、`source_dir`、`text_split`，仅用当前分支 | `examples.v41_a3_visual_prefill` 写 `step4/single.pt` 和 `step4/split.pt`。文本长度必须大于切分长度 |
| 7 性能 | 同上，另需 `images_dir/three_red_circles.png`、`ids/three_red_circles.json` 和 `perf_reps` | 同一 A3 示例分别测文本和单图。`step7/` 下是逐次日志，`report.json` 的 `step7.timings` 给出两组中位数 |
| 9 首步比较 | `bf16_logits` 指向下文 CUDA 导出的参考文件，候选为固定的 `step6/three_red_circles.pt` | `compare_logits.py` 在 CPU 上读取两份文件，结果见 `step9/` 日志。没有步骤 6 文件时必须先生成 |

#### A. 在 A3 主机准备输入

从已同步子模块的验证分支根目录运行。沿用第 0.3 节的运行环境。另备一份干净的 `6d2e45ad` 基线检出，
初始化其自身记录的子模块。用 `validation.template.json` 的副本 `validation.json`，把所有尖括号字段替换成
实际绝对路径。`model_dir` 是 W8A8 目录，`source_dir`、`ref`、`tokenizer_dir` 均可填已有的完整官方目录，
`base_repo` 是基线根目录，`images_dir` 和 `answers_path` 对应同一批合成图像。`python` 填当前环境解释器的绝对路径。
保留 `tp=4`、16 个逻辑设备、`new_tokens=8`、`text_split=7`、`perf_reps=3`，`bf16_logits` 保持为 `null`。日后执行步骤 9 时再填入
`<输出目录绝对路径>/ref/three_red_circles.pt`。以下变量从配置读取，避免两套路径不一致。

```bash
CFG="$PWD/validation.json"
read_cfg() { python -c 'import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])' "$CFG" "$1"; }
REF=$(read_cfg ref)
MODEL_DIR=$(read_cfg model_dir)
SOURCE_DIR=$(read_cfg source_dir)
DEVICES=$(read_cfg devices)
IMAGE="$(read_cfg images_dir)/three_red_circles.png"
OUT='<输出目录绝对路径>'
IDS="$OUT/ids/three_red_circles.json"
Q='How many circles are in the image?'
python scripts/v41_visual/make_ids.py --ref "$REF" --tokenizer "$(read_cfg tokenizer_dir)" \
  --question 'The capital of France is' --out "$OUT/ids/text.json"
python scripts/v41_visual/make_ids.py --ref "$REF" --tokenizer "$(read_cfg tokenizer_dir)" \
  --image "$IMAGE" --question "$Q" --out "$IDS"
```

确认第二条打印 `image_placeholders: 1`。若文本不够长，减小 `text_split` 或换长文本重新制备两侧共用的 ID。
请勿复用 mock 目录。以下第一条只演练，后面三条才占用 A3。每条完成后先查看并归档 `report.json`、
`report.md` 和对应步骤日志，下一条会重写报告。任何步骤失败都保留现场，单独重跑该步。

```bash
python scripts/v41_visual/run_validation.py --config "$CFG" --out-dir "$OUT-mock" --steps 3,4,7 --mock
python scripts/v41_visual/run_validation.py --config "$CFG" --out-dir "$OUT" --steps 3
python scripts/v41_visual/run_validation.py --config "$CFG" --out-dir "$OUT" --steps 4
python scripts/v41_visual/run_validation.py --config "$CFG" --out-dir "$OUT" --steps 7
```

步骤 3 的基线可能重现旧栈的完整模型故障。若 `probe_base` 失败，记录两个仓库和子模块的提交号、
环境和日志，标为阻塞。不要把当前分支当基线，也不要把基线改过后报告为原始 `6d2e45ad` 零回归。
步骤 4 和 7 不依赖基线。步骤 7 要求两组所有重复均成功。视觉编码是单独计时的额外一次调用，
不要把它与预填充耗时相加。HTTP 纯文本基准另做，不计入这两组离线测量。

#### B. 保存与参考完全对应的 A3 候选

若已有同一张 PNG、同一份未展开 ID 和默认 `vl` 偏置的首步文件，可复用。只有问答文本时须重新运行：

```bash
python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" \
  --devices "$DEVICES" --image "$IMAGE" --ids "$IDS" --new-tokens 8 \
  --logits-out "$OUT/step6/three_red_circles.pt"
```

#### C. 在有 CUDA 的参考机上生成参考

**精度范围。** 这里使用从官方发布权重反量化得到的 BF16 线性层参考。Flash-1214 的
[官方配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/config.json)
为 FP8 主干和 FP4 专家。`--bf16-linears` 在严格加载后按 32×32 FP8 块、每行 32 个 FP4 值及其 scale 展开
量化 Linear 权重，再用 BF16 线性层前向。Engram 表仍按官方实现查行反量化，注意力内部量化保留，输出头为 FP32。
这不能恢复量化前的参数。若验收要求原生全 BF16 模型，仍需模型提供方给出原始权重与匹配的推理实现，
本路线不能证明该项通过。仅改配置、把 logits 转为 BF16 或使用 W8A8 自比都不构成参考。
`examples/v41_visual_oracle.py` 使用缩小的随机算子，`make_golden.py` 用合成权重，均不能生成完整模型 logits。

**资源规划（未实测）**：

- 需要完整官方目录的 48 个分片（约 510.3 GB，见 `GIT_PINS.md`）、索引、分词器和同版本 `inference/`、
  `encoding/`。官方转换核对完整索引，前向需要嵌入、全部主干层、路由专家、Engram、视觉塔、对齐器和输出头。
  只有视觉 sidecar 或部分层不够。源目录不要混放其他 safetensors。
- [官方转换器](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214/blob/1589ebaad349c28fa53ee02584ff0b48c1728522/inference/convert.py)
  在 CPU 上构造各 rank 的字典再写盘。建议主机 RAM 预留 1 TiB，除源文件外预留约 0.7–1 TB 空间给 MP 分片、
  复制的张量和临时量。BF16 展开发生在显存，不另写全量 BF16 文件。
- 完整前向依赖官方 CUDA 内核和 NCCL，不能在纯 CPU 或仅有 A3 的主机运行。使用支持官方
  `inference/requirements.txt` 的环境（含 PyTorch ≥2.10、safetensors ≥0.7、TileLang 0.1.12）和本分支代码。
  以下按单机 MP=8 规划。粗算两个 Engram 分片约 203 GB，其余约 307 GB 按最多 4 倍展开，
  合计约 1.43 TB，均分约 179 GB/卡，另有复制、缓存和临时张量。建议先评估 8 张每卡 256 GB 级别或更大显存的 GPU，
  这不是实测最低配置。不要按 8×80 GB 预估可运行，也不要直接增大 MP，需先核实头数、分组和切分维度。
- 时间估算只作排期参考。读源、写 MP、重读 MP 共约 1.5 TB，若有效带宽 0.5–2 GB/s，仅 I/O 约 13–50 分钟。
  CPU 重排、GPU 展开、编译、通信和两次预填充另计，首次建议预留数小时，实际以日志为准。

在参考机相同分支根目录运行。将 A3 使用的 PNG 和 `ids/three_red_circles.json` 原样带过去，问题文本保持一致。
`REF` 指向参考机上的可信官方目录（版本 `1589ebaa`），`MP_DIR` 使用独立空目录。已有相同版本的 8 路官方
MP 分片和分词器时跳过转换。下列转换只为 CUDA 推理切分权重，与 A3 的 W8A8 转换无关。

```bash
REF='<官方 Flash-1214 完整目录>'
MP_DIR='<CUDA MP 分片目录>'
IMAGE='<输入目录>/three_red_circles.png'
IDS='<输入目录>/three_red_circles.json'
RESULT='<参考输出目录>/three_red_circles.pt'
Q='How many circles are in the image?'
python "$REF/inference/convert.py" --hf-ckpt-path "$REF" --save-path "$MP_DIR" --model-parallel 8
PYTHONPATH="$REF/inference:$REF/encoding:$PWD" torchrun --standalone --nproc-per-node=8 \
  -m examples.v41_visual_reference --checkpoint "$MP_DIR" --config "$REF/inference/config.json" \
  --image "$IMAGE" --ids "$IDS" --question "$Q" --tokens 1 --bf16-linears --logits-out "$RESULT"
```

程序先核对分词结果，再对官方和分支的图像预填充做一致性检查。仅 rank 0 写参考文件。
若分词、严格加载、显存或内部一致性检查失败，保留错误，勿沿用旧文件。将 `$RESULT` 原样拷回 A3 机
`bf16_logits` 指定的位置，核对传输前后的 SHA256。只需传回这一份文件。单行 FP32 logits
为 `1 × 129280 × 4 = 517120` 字节，含 PyTorch 封装约 0.52 MB，无需传回 MP 分片。

#### D. 在 A3 主机用 CPU 比较

恢复 A 节的 `CFG` 和 `OUT`，候选与参考分开放置。该命令只执行比较，不启动设备。

```bash
python scripts/v41_visual/run_validation.py --config "$CFG" --out-dir "$OUT" --steps 9
```

查 `step9/` 日志，要求形状一致、数值有限、`atol=rtol=0.02` 的 `allclose` 和 argmax 同时通过。
保存 `max_abs_diff`、`mean_abs_diff` 和完整报告。失败先核对图像、ID、版本和精度，勿为通过临时放宽阈值。
`--mock` 只比较合成数据；`make_ids.py`、A3 示例和 CUDA 示例可加 `--dry-run` 检查参数，
不执行实际分词或设备计算。官方转换器没有 dry-run，参数检查不代表转换或全模型推理成功。

## 2. 步骤（成本由低到高）

### 步骤 1：环境与权重预检

```bash
python scripts/v41_visual/env_check.py --out-dir out/step1 --repo . --pypto-lib pypto-lib \
  --expect-devices 16 --device-probe --strict --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR"
python scripts/v41_visual/weight_coverage.py --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR" --out-dir out/step1/coverage
```

预期输出：`env_check.md` 中 python、pillow.import、torch、torch_npu、device.count（16）、device.alloc、cann、driver、pypto、simpler、
ptoas.bin、pypto-lib、repo、ram、shm 均为 `verified`；`weight_coverage` 报告中 `source` 的 `trunk_bias_vl` 为 40、
`vision_aligner_bounds` 通过、无 missing 模式；`unconsumed` 列出的张量族需人工确认（例如 Engram、indexer 系列）。
`weight_coverage` 的 `a3.vision_side_status` 一行会明确说明 W8A8 检查点**是否已经包含**视觉侧张量：
显示 "contains the vision-side tensors" 时无需 sidecar；显示 "lacks ... build the sidecar" 时按 1.0 节构建 sidecar，
并把它配置为 `source_dir`。
两个脚本同时识别 AscendV1 的 `quant_model_weights.safetensors.index.json` 与 Hugging Face 的 `model.safetensors.index.json`
（AscendV1 的名字优先，与 A3 加载器一致）；`env_check.md` 中权重一行的 `model_quant_type` 应为 `W8A8_DYNAMIC`。
指定权重目录时，`--strict` 要求 A3 目录包含量化索引、配置和上述量化类型。提供独立视觉源时，在该源检查主干的 40 个 `bias_vl`。

通过判据：两个命令退出码为 0。失败处理：见第 3 节故障表第 10–12 行；权重缺失时 `weight_coverage` 会指出
缺哪一族张量，先补齐权重再做后续步骤。

### 步骤 2：纯文本冒烟（小参数）

```bash
pypto-serving --model "$MODEL_DIR" --platform a2a3 --devices "$DEVICES" --tp 4 --dp 4 --ep 16 \
  --max-model-len 512 --max-num-seqs 4 --max-num-batched-tokens 4096 \
  --prompt 'The capital of France is' --generate-config '{"max_new_tokens": 8}'
```

预期输出：退出码 0，生成 8 个 token 且文本非空。通过判据：进程正常结束、输出非空、无 CANN 报错。
失败处理：首次分发若在约 30 秒后被看门狗杀死（21008 / 507018 / `TENSOR_WAIT_TIMEOUT`），设置三个
`SIMPLER_*` 超时变量后重跑（故障表第 1 行）。

### 步骤 3：纯文本零回归（对比基线 `6d2e45ad`）

```bash
# 在本分支根目录运行，BASE_REPO 指向独立的基线检出：
python scripts/v41_visual/text_logits_probe.py --repo "$BASE_REPO" --model "$MODEL_DIR" \
  --devices "$DEVICES" --tp 4 --ids out/ids/text.json --new-tokens 8 --out out/step3/base.pt
# 本分支检出目录中：
python scripts/v41_visual/text_logits_probe.py --repo . --model "$MODEL_DIR" \
  --devices "$DEVICES" --tp 4 --ids out/ids/text.json --new-tokens 8 --out out/step3/branch.pt
python scripts/v41_visual/compare_logits.py out/step3/base.pt out/step3/branch.pt
```

预期输出：`compare_logits` 打印 `"passed": true`，并给出 `bit_identical`、`max_abs_diff`。
通过判据：`passed` 为 true（atol=rtol=1e-2 且 argmax 一致）；`bit_identical` 为 false 时记录差值。
失败处理：差值大时先用 `--dry-run` 核对两侧 `devices/tp/ids` 完全一致；仍不一致则为分支回归，停止后续步骤。

### 步骤 4：分段不变性（单段 vs 多段连续续算）

```bash
python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" --devices "$DEVICES" \
  --ids out/ids/text.json --new-tokens 8 --logits-out out/step4/single.pt
python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" --devices "$DEVICES" \
  --ids out/ids/text.json --new-tokens 8 --text-segment-tokens 7 --logits-out out/step4/split.pt
python scripts/v41_visual/compare_logits.py out/step4/single.pt out/step4/split.pt
```

预期输出：两次运行的 JSON 中 `prompt_tokens` 相同，第二次 `text_segment_tokens` 为 7；比较 `passed: true`。
通过判据：`passed` 为 true。这是视觉预填充的核心假设（多次续算等价于单次预填充）；失败则说明
L3 续算契约或 Engram 历史在设备上不成立，停止后续步骤并保留两份 `.pt`。

### 步骤 5：`bias_vl` 绑定检查

```bash
python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" --devices "$DEVICES" \
  --ids out/ids/three_red_circles.json --image outputs/v41-visual-images/three_red_circles.png \
  --bias-mode vl --new-tokens 8 --logits-out out/step5/bias_vl.pt
python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" --devices "$DEVICES" \
  --ids out/ids/three_red_circles.json --image outputs/v41-visual-images/three_red_circles.png \
  --bias-mode text --new-tokens 8 --logits-out out/step5/bias_text.pt
python scripts/v41_visual/compare_logits.py out/step5/bias_vl.pt out/step5/bias_text.pt
python scripts/v41_visual/gate_bias_probe.py --pypto-lib pypto-lib --device 0 --out-dir out/step5/gate
```

预期输出：`compare_logits` 打印 `"passed": false`（两次 logits **应当不同**，证明偏置绑定真的到达设备）；
`gate_bias_probe` 全部 `verified`。通过判据：logits 不同且两次运行均有限；探针全部 verified。
cannlab 上已 verified 的参考值：单 die 探针 17/17 行因偏置不同而改变专家选择，且设备输出与 CPU 参考一致。
失败处理：若两次 logits 相同，说明 `bias_vl` 未生效（检查 `--source` 是否含 `bias_vl`）；若出现 JIT
特化报错，回到 0.3 节核对栈版本。

### 步骤 6：端到端合成图像问答与追问

```bash
python scripts/v41_visual/make_ids.py --ref "$REF" --tokenizer "$TOKENIZER" --image outputs/v41-visual-images/three_red_circles.png \
  --question "How many circles are in the image?" --out out/ids/three_red_circles.json
python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" --devices "$DEVICES" \
  --ids out/ids/three_red_circles.json --image outputs/v41-visual-images/three_red_circles.png --new-tokens 16 --logits-out out/step6/three_red_circles.pt
# 追问：把第一轮问答写进提示，再次预填充
python scripts/v41_visual/make_ids.py --ref "$REF" --tokenizer "$TOKENIZER" --image outputs/v41-visual-images/three_red_circles.png \
  --question "How many circles are in the image?" --assistant-text "There are three circles." \
  --follow-up "What color are they?" --out out/ids/follow_up.json
python scripts/v41_visual/make_ids.py --tokenizer "$TOKENIZER" --decode out/ids/answer_ids.json
```

预期输出：第一条命令打印 `image_placeholders: 1`；生成文本包含答案关键词（`expected_answers.json`：
三个圆 → `three`/`3`；颜色 → `red`）。通过判据：单图 7 组问答与 2 组双图对比、1 组追问均命中关键词。
失败处理：全部答非所问时先用 `--bias-mode text` 对照——若 text 模式同样错误，问题在视觉特征或对齐，
而非偏置绑定；个别错误记录样本即可（关键词匹配只是冒烟判据，不是准确率）。

### 步骤 7：性能

```bash
for i in 1 2 3; do python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" \
  --devices "$DEVICES" --ids out/ids/text.json --new-tokens 32 --measure-vision; done
for i in 1 2 3; do python -m examples.v41_a3_visual_prefill --model "$MODEL_DIR" --source "$SOURCE_DIR" \
  --devices "$DEVICES" --ids out/ids/three_red_circles.json --image outputs/v41-visual-images/three_red_circles.png \
  --new-tokens 32 --measure-vision; done
```

预期输出：JSON 中的 `prefill_seconds`（预填充耗时）、`vision_seconds`（CPU 视觉编码耗时）、`total_seconds`。
报告取三次中位数：图像请求 TTFT = `prefill_seconds`，分解为 `vision_seconds`（CPU）与分段预填充
（`prefill_seconds - vision_seconds`）；TPOT = `(total_seconds - prefill_seconds) / (new_tokens - 1)`。
通过判据：数值有限且图像请求 TTFT 明显高于纯文本（证明确实走了视觉路径）；不设吞吐门槛。
HTTP 层吞吐 / TTFT / TPOT 基线对比（基线 vs 分支）请按 `vllm-bench-perf` 技能对纯文本服务执行；
HTTP 图像入口当前关闭（`npu_executor.py:146`），图像请求无法走 HTTP。

### 步骤 8：健壮性

```bash
# 多图；图在中间；最高分辨率；宽幅
python -m examples.v41_a3_visual_prefill ... --image pair_two_circles.png --image pair_four_circles.png --ids out/ids/two_images.json
python -m examples.v41_a3_visual_prefill ... --ids out/ids/text_image_text.json --image three_red_circles.png
python -m examples.v41_a3_visual_prefill ... --ids out/ids/max_resolution.json --image max_resolution_corner_mark.png
python -m examples.v41_a3_visual_prefill ... --ids out/ids/wide_banner.json --image wide_banner.png
# 强制失败：占位符数量与图像数不一致，应干净退出
python -m examples.v41_a3_visual_prefill ... --ids out/ids/bad_placeholders.json --image three_red_circles.png --new-tokens 4
```

预期输出：前四条各打印带 `output_ids` 的 JSON；最后一条以 `ValueError: image count does not match placeholders`
非零退出且不挂起。通过判据：四条生成均输出有限 token；强制失败非零退出。混合批（图像请求与文本请求
同一批）当前只在 CPU 记录器演练中验证（`scripts/v41_visual/mock_dry_run.py`），设备上 blocked。

### 步骤 9（可选）：与 BF16 参考 logits 对比

```bash
python scripts/v41_visual/compare_logits.py "$BF16_LOGITS" out/step6/three_red_circles.pt --atol 2e-2 --rtol 2e-2 --require-bf16-linears
```

预期输出：`passed: true` 与 `max_abs_diff`。通过判据：在 W8A8 量化误差范围内一致；无 BF16 参考时标为 blocked。

## 3. 故障处理速查

| # | 症状 | 原因 | 处理 |
| --- | --- | --- | --- |
| 1 | 首次分发约 30 秒后进程退出；AICPU `sub_class=S1:running-stalled`，随后 `TENSOR_WAIT_TIMEOUT` / 21008 / 507018 | 冷启动主机建图需要数分钟，默认看门狗过早杀死 | 设置 `SIMPLER_OP_EXECUTE_TIMEOUT_US=400000000 SIMPLER_STREAM_SYNC_TIMEOUT_MS=440000 SIMPLER_SCHEDULER_TIMEOUT_MS=320000` 后重跑（`PTO2_*` 已废弃） |
| 2 | plog 中出现 `EE9999 ... ExportToShareableHandleV2` | HCCL 对称内存初始化噪音 | 忽略 |
| 3 | 预填充通过，首次携带新缓冲区的分发 SMMU 故障（`DDR address of the MTE instruction is out of range`） | 主机共享张量在 L3 worker fork 之后分配 | 把分配移到 fork 之前（`_ensure_l3_shared_buffers` 顺序），不要在分发时分配 |
| 4 | 输出全为 token 0（`!!!!`，`finish_reason=length`），日志无错误 | 偶发的主机侧首次分发抖动 | 重跑一次；复现再查 |
| 5 | 同一提示两次输出文本不同 | 已接受的内核非确定性 | 断言输出契约（合法结束原因、非空、token 计数闭合），不断言精确文本；logits 对比使用容差 |
| 6 | 预热报 AICPU `ERR99999`，内核需要的 sync-start 块数超过 20 | 24 块内核跑在 20 块 die 上（910B3），或栈版本偏差 | 16 卡 A3 机器应为 24 块；若复现先核对栈版本 |
| 7 | 找不到内核模块，`pypto-lib/` 为空 | 子模块未初始化 | `git submodule update --init --recursive` |
| 8 | 每次运行都重新编译内核，JIT 缓存不命中 | simpler 运行时检出不干净，或显式设置了 `PYPTO_PROG_BUILD_DIR` | `git -C <pypto>/runtime status --porcelain` 应为空；`PYPTO_CACHE=1` 并指定 `PYPTO_CACHE_DIR` |
| 9 | 设备日志缺失或与其他任务混在 `~/ascend/log` | 默认日志目录按主机共享 | 启动前设置 `ASCEND_PROCESS_LOG_PATH=<运行目录>/ascend-logs`，并确认目录确实收到文件 |
| 10 | `ValueError: @pl.jit: missing inferred tensor metadata for parameter 'xg_buf' of '_gate_panel_from_fp32__4'`（或其他 JIT 特化错误） | **栈版本偏差**：pypto/simpler 不是 `315c7572` / `dc6cb311` | 按 0.3 节重新构建固定版本栈；不要改模型代码 |
| 11 | `import torch` 报 `libhccl.so: cannot open shared object file` 或直接段错误（退出码 139） | `LD_LIBRARY_PATH` 被覆盖丢失 CANN `lib64`；或把 `~/pyfix312` 加进了 Pod Python 的 `PYTHONPATH` | 用 `$HOME/pylib:$LD_LIBRARY_PATH` 追加而不是覆盖；Pod 上不要加 `pyfix312` |
| 12 | 权重加载报共享内存不足 | `/dev/shm` 只有 64 MB | 扩容 `/dev/shm`（如 40 GB）后再跑 |
| 13 | 服务启动报 `checkpoint must use Ascend W8A8_DYNAMIC quantization` | `config.json` 缺少 `quantization_config.quant_method = "ascend"`，或 `model_quant_type` 的取值不是 `W8A8_DYNAMIC`（msModelSlim 导出的 `config.json` 会移除 `quantization_config`） | 按 1.0.1 步骤 3 停止验收，核实量化产物并重新导出 |
| 14 | 服务启动报 `unsupported Engram key/value basis contract` 或 `unsupported global rotation payload location` | `config.json` 缺少 `engram_rotation_config`，或描述文件中的 `optional.quarot.rotation_map.global_rotation` 不是 `optional/quarot.safetensors` | 停止验收，核实 Engram 实际旋转基底与矩阵位置，记录并交回所有者 |
| 15 | `weight_coverage.py` 报 `no quant_model_weights.safetensors.index.json or model.safetensors.index.json and not exactly one safetensors shard` | `model_dir` 指向的目录不是 W8A8 检查点（两种索引文件名都没有） | 核对 `model_dir`；W8A8 目录应含 `quant_model_weights.safetensors.index.json` |

## 4. 结果标签说明

- **verified**：有命令输出或文件为证（例如 cannlab 上的 `hello_world` PASS、`gate.py` / `engram.py` PASS、
  偏置探针全项通过）。
- **not verified**：已执行但未通过或结果不明确，需人工判断。
- **blocked**：当前环境无法执行（例如 16 卡图在 2 逻辑 NPU 上、HTTP 图像入口关闭、无 BF16 参考）。

任何情况下都不要把单 die 算子级检查表述为「语言模型设备验证」。
