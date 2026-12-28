# V4.1 A3 视觉验证：仓库与版本固定清单（GIT_PINS）

本清单中的每一个值都来自 2026-12-29 在构建机上对真实仓库、远程和接口的读取，没有凭记忆填写。
构建机为 Windows，`git` 版本 2.43；远程通过 `git remote -v`、`git submodule status`、`git archive`，
Hugging Face 与 GitHub 的版本号通过各自 API 读取。命令一律为英文，直接复制执行。

本清单同时放在验证包根目录（`v41-visual-8card/GIT_PINS.md`），由 `scripts/v41_visual/build_package.py` 从本文件复制。

## (a) pypto-serving（服务仓库，本次改动的宿主）

| 项目 | 值 |
| --- | --- |
| 上游仓库（`origin`） | `https://github.com/hw-native-sys/pypto-serving.git` |
| 所有者分支（`fork`） | `https://github.com/XieYCC/pypto-serving.git` |
| 其他远程（`sjduan`） | `https://github.com/sjduan/pypto-serving.git`，用途无法从地址判断 |
| 基线提交 | `6d2e45adffcdbab61e98aa13a6c3540df56c2e50`（"Merge pull request #523 from high-cloud/fix/v41"，2026-12-26 10:32:20 +0800，包含于 `origin/main`） |
| 工作分支 | `XieYCC/dsv4-a3-multimodal`，**已推送**到所有者 fork（2026-12-29，普通推送，无 force） |
| 代码提交 | `af6bcb3c52def488281ed3cf3eae7dae3595aed4`（"feat(v41): add experimental visual prefill for V4.1 A3"；基线 `6d2e45ad` 之上的第一个提交；59 个文件，+14214 / −13 行） |
| 文档对齐提交 | 代码提交之后的一个提交，只更新本清单、验证手册、包说明与打包脚本，使它们与已推送状态一致。它记录的是前一个提交，因此这里不写它的 SHA，以分支顶端为准 |
| 提交状态 | 源码改动已全部提交；分支顶端 = 代码提交 + 文档对齐提交。`git log --oneline -3` 应依次显示文档对齐提交、`af6bcb3c`、`6d2e45ad` |

用途：视觉预填充的全部改动（`pypto_serving/model/deepseek_v41/visual_reference.py`、`pypto_serving/model/deepseek_v41_a3/visual_prefill.py` 等）都位于本仓库。
`origin` 判为上游的依据：它是项目组织 `hw-native-sys` 的仓库，`origin/HEAD` 指向 `origin/main`，且 `.gitmodules` 中的子模块也来自同一组织；
`fork` 判为所有者分支的依据：用户名与分支前缀 `XieYCC/` 一致。

```bash
# 首选：直接从所有者 fork 取得分支（分支顶端已含全部改动，不需要再应用补丁）
git clone https://github.com/XieYCC/pypto-serving.git pypto-serving
cd pypto-serving
git checkout XieYCC/dsv4-a3-multimodal
git submodule update --init --recursive        # pypto-lib 停在 8a0d53c1b8850c899398463b9a9ce270cd278b7f
git log --oneline -3                           # 期望：文档对齐提交、af6bcb3c、6d2e45ad

# 已有上游检出时，不重新 clone，改为添加 fork 远程后取回分支：
# git remote add fork https://github.com/XieYCC/pypto-serving.git
# git fetch fork XieYCC/dsv4-a3-multimodal
# git checkout -B XieYCC/dsv4-a3-multimodal FETCH_HEAD
# git submodule update --init --recursive

# 回退（fork 不可达时）：检出基线，再应用验证包中的补丁与文件包（命令见 v41-visual-8card-validation.md 0.1 节）
# git checkout -b XieYCC/dsv4-a3-multimodal 6d2e45adffcdbab61e98aa13a6c3540df56c2e50
```

## (b) pypto-lib（服务仓库的子模块，内核源码）

| 项目 | 值 |
| --- | --- |
| 子模块路径 | `pypto-lib`（`.gitmodules`：`url = https://github.com/hw-native-sys/pypto-lib.git`） |
| 固定提交 | `8a0d53c1b8850c899398463b9a9ce270cd278b7f`（`git submodule status`：`8a0d53c1… pypto-lib (remotes/origin/vllm-599-g8a0d53c1)`） |

用途：V4.1 A3 W8A8 内核与单设备校验入口（`models/deepseek_v4_1_flash_w8a8/gate.py`、`engram.py` 等）；**不允许修改**。

```bash
git clone https://github.com/hw-native-sys/pypto-lib.git pypto-lib
cd pypto-lib && git checkout 8a0d53c1b8850c899398463b9a9ce270cd278b7f
```

## (c) pypto（编译框架）及其子模块、pto-isa

| 项目 | 值 |
| --- | --- |
| 仓库 | `https://github.com/hw-native-sys/pypto.git` |
| 固定提交 | `315c7572a629f06c0c80b16e05ecb0d4c8689f28`（"perf(runtime): reuse HOST tensor descriptors on prepared L3 dispatches (#4038)"，2026-12-23 10:59:37 +0800） |
| 固定依据 | 服务仓库 `.github/workflows/ci.yml` 的 `a2a3` 作业默认 `pypto-revision` |
| 子模块 `3rdparty/libbacktrace` | `https://github.com/ianlancetaylor/libbacktrace.git`，`6f8310e238fc3ce68f42f391cbe93fd156bb2c23` |
| 子模块 `3rdparty/msgpack-c` | `https://github.com/msgpack/msgpack-c.git`，`919908742b4fdbc575e77fe1a8657e70c9573c44` |
| 子模块 `runtime`（即 simpler） | `https://github.com/hw-native-sys/simpler`，`dc6cb311634f473dba18876740da1187ebe5f7c3` |
| pto-isa 仓库 | `https://github.com/hw-native-sys/pto-isa.git`（simpler 的 `simpler_setup/pto_isa.py` 另列镜像 `https://gitcode.com/luohuan40/pto-isa.git`） |
| pto-isa 固定提交 | `0beeffddf404c17dc7ff26e88c3e90bee1e3413a`（`runtime/pto_isa.pin`；提交日期 2026-12-18，"Merge pull request #493 from chenshengxin2026/gitcode-sync"） |

用途：编译并运行 pypto-lib 内核。cannlab 上已证明：版本不一致时固定版本的 `gate.py` 在 JIT 特化阶段失败（见 `v41-visual-prevalidation.md` 5.1 节）。

```bash
git clone --recursive https://github.com/hw-native-sys/pypto.git pypto
cd pypto
git checkout 315c7572a629f06c0c80b16e05ecb0d4c8689f28
git submodule update --init --recursive
git -C runtime checkout dc6cb311634f473dba18876740da1187ebe5f7c3
git -C 3rdparty/libbacktrace checkout 6f8310e238fc3ce68f42f391cbe93fd156bb2c23
git -C 3rdparty/msgpack-c checkout 919908742b4fdbc575e77fe1a8657e70c9573c44
git clone https://github.com/hw-native-sys/pto-isa.git pto-isa
git -C pto-isa checkout 0beeffddf404c17dc7ff26e88c3e90bee1e3413a
```

内网机器**不需要**执行以上命令：验证包的 `stack/src/pypto-315c7572-src.tar.gz` 已包含上述四个提交的完整源码
（由 `git archive` 生成，内容为提交对象本身，不含 `.git`），`stack/src/pto-isa-0beeffdd-src.tar.gz` 包含 pto-isa。

## (d) simpler（运行时，可作为独立仓库使用）

| 项目 | 值 |
| --- | --- |
| 仓库 | `https://github.com/hw-native-sys/simpler` |
| 固定提交 | `dc6cb311634f473dba18876740da1187ebe5f7c3`（2026-12-21 21:26:42 +0800） |

用途：PTO 运行时。它就是 pypto 的 `runtime` 子模块；构建时执行 `pip install --no-build-isolation --no-deps --config-settings build.targets=build_package_a2a3 --target <目录> <pypto>/runtime`。
构建产物中的 `_task_interface.__build_commit__` 应等于该提交（cannlab 上 verified）。

```bash
git clone https://github.com/hw-native-sys/simpler.git simpler
git -C simpler checkout dc6cb311634f473dba18876740da1187ebe5f7c3
```

## (e) PTOAS v0.80

| 项目 | 值 |
| --- | --- |
| 发布页 | `https://github.com/hw-native-sys/PTOAS/releases/tag/v0.80`（发布于 2026-12-03T07:17:37Z） |
| 版本依据 | pypto `toolchain/versions.env`：`PTOAS_VERSION=v0.80`，`PTOAS_SHA256_AARCH64=cb67e0fbf1ad3f09d1c1cdc906b8ac08807a18dcf356b320abd522741acbfae2`，`PTOAS_SHA256_X86_64=6de40a7559b5115f39561c998609d489b9b2b0b285b8320dbf6712a90605425f` |
| `ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl` | GitHub 资产摘要 `cb67e0fbf1ad3f09d1c1cdc906b8ac08807a18dcf356b320abd522741acbfae2`（与 `versions.env` 一致），30,575,550 字节。CI 使用的就是这一个 |
| `ptoas-0.80-cp311-cp311-manylinux_2_34_aarch64.whl` | GitHub 资产摘要 `08f2eced0071d7a12088014d3385f1ef3d3d5b0e39e05a41fc8078052fa720db` |
| `ptoas-0.80-cp312-cp312-manylinux_2_34_aarch64.whl` | GitHub 资产摘要 `dec7d646a9c07d22b1e6a3d455cb901eedf7ef17e2f93942360474a3cd41f617`，30,550,352 字节。cannlab 上用它运行（从 PyPI 镜像获取并与 GitHub 资产摘要比对通过） |
| `ptoas-bin-aarch64.tar.gz` | GitHub 资产摘要 `f4923ba7faff9e3b0a187ac26ffeca7cbcd19cff3462e71faedd188b2833e36a` |

用途：内核 JIT 所需的汇编器；运行时通过 `PTOAS_ROOT/bin/ptoas` 找到它，内网机器用它装进独立的 Python 3.12 venv。
验证包的 `stack/wheels/` 已包含 cp312 轮子（**已打包**）；cp310 与 cp311 轮子**未打包**（从构建机下载发布资产被限速，未完成），需要时的获取命令：

```bash
curl -L -o ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl \
  https://github.com/hw-native-sys/PTOAS/releases/download/v0.80/ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl
echo "cb67e0fbf1ad3f09d1c1cdc906b8ac08807a18dcf356b320abd522741acbfae2  ptoas-0.80-cp310-cp310-manylinux_2_34_aarch64.whl" | sha256sum -c -
```

## (f) 官方模型仓库（参考路径读取的文件）

| 项目 | 值 |
| --- | --- |
| 仓库 | `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214` |
| 版本 | 提交 `1589ebaad349c28fa53ee02584ff0b48c1728522`（`lastModified` 2026-12-14T15:00:11Z；仓库公开、无访问门槛，均为 Hugging Face API 返回值） |
| 权重文件 | `model.safetensors.index.json` 与 48 个 safetensors 分片；验证读取其中 `vision.*`（视觉塔）、`aligner.w1/w2`、`image_start`、`image_newline`、`image_end`、`layers.N.ffn.gate.{weight,bias,bias_vl}`（40 层主干）与 `embed.weight` |
| 分词与模板 | `tokenizer.json`、`tokenizer_config.json`、`chat_template.jinja`（`scripts/v41_visual/make_ids.py` 用它们格式化提示词） |
| 官方源码 | `inference/config.json`、`inference/model.py`、`inference/image_processor.py`、`inference/vision.py`、`inference/engram.py`、`inference/kernel.py`、`inference/convert.py`、`encoding/encoding.py`（参考路径 `examples/v41_visual_reference.py` 与 `make_ids.py --ref` 从这里导入） |

**未打包**（48 个分片，体积以数十 GB 计，未从构建机下载，验证包中没有任何权重字节；构建机上也不存在官方检查点或 W8A8 检查点，下列数字全部来自 Hugging Face 的 safetensors 头部）。
内网机器若无法访问 Hugging Face，需由所有者用离线介质携带；能访问时用下面的命令下载。

### 下载地址（官方模型）

官方仓库 `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214` 是**公开**仓库，无访问门槛，不需要凭据；
固定版本为提交 `1589ebaad349c28fa53ee02584ff0b48c1728522`。它的分片**不随验证包打包**，必须另行下载。
三种方式按需选一种；下载后先执行 `sha256sum -c` 之类的完整性确认（仓库未提供分片摘要，以 Hugging Face 的 LFS 元数据为准）。

方式一：用 `huggingface-cli` 下载完整仓库（48 个分片，含全部语言模型权重）：

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214
```

方式二：用 `git lfs` 下载完整仓库：

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214 /data/models/DeepSeek-V4.1-Flash-1214
cd /data/models/DeepSeek-V4.1-Flash-1214
git checkout 1589ebaad349c28fa53ee02584ff0b48c1728522
git lfs pull
```

方式三：只下载视觉侧张量所在的 **45 个分片**（`model-00001` 到 `model-00042`、`model-00044` 到 `model-00046`；分片与张量的对应关系记录在
`scripts/v41_visual/visual_sidecar_tensors.json`）。随包脚本 `extract_visual_sidecar.py build` 只读取这 45 个分片，因此可以从这种
部分下载直接提取 sidecar，不必携带另外 3 个分片（`model-00043`、`model-00047`、`model-00048`）。
命令同时取回索引、分词器与官方 `inference/`、`encoding/` 源码，供参考路径与 `make_ids.py --ref` 使用：

```bash
huggingface-cli download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --revision 1589ebaad349c28fa53ee02584ff0b48c1728522 \
  --local-dir /data/models/DeepSeek-V4.1-Flash-1214 \
  --include "model.safetensors.index.json" "config.json" "tokenizer.json" "tokenizer_config.json" "chat_template.jinja" \
            "inference/*" "encoding/*" \
            "model-000[0-3][0-9]-of-00048.safetensors" "model-0004[0-2]-of-00048.safetensors" "model-0004[4-6]-of-00048.safetensors"
```

用 `git lfs` 做同样的部分下载时，在方式二的检出目录中执行：

```bash
git lfs pull --include="model-000[0-3][0-9]-of-00048.safetensors,model-0004[0-2]-of-00048.safetensors,model-0004[4-6]-of-00048.safetensors"
```

视觉路径实际读取的张量清单（通过 HTTP Range 请求只读取 45 个分片的 safetensors 头部得到；每个分片的前 8 字节为头部长度，
随后是头部 JSON；没有下载任何权重字节，也没有任何 Range 请求被拒绝）。完整逐张量清单见验证包的
`scripts/v41_visual/visual_sidecar_tensors.json`：

| 张量族 | 张量名 | 数量 | 合计字节 | 形状 / dtype |
| --- | --- | --- | --- | --- |
| 视觉塔 | `vision.blocks.{0..31}.{norm1.weight, norm2.weight, attn.wqkv.weight, attn.wqkv.bias, attn.wo.weight, attn.wo.bias, mlp.w1.weight, mlp.w2.weight}`，`vision.patch_embed.proj.{weight,bias}`，`vision.norm.weight` | 259 | 823,685,120 | 宽度 1024，BF16（`attn.wqkv.weight` (3072, 1024)，`attn.wo.weight` (1024, 1024)，`mlp.w1.weight` (3072, 1024)，`mlp.w2.weight` (1024, 3072)） |
| aligner | `aligner.w1.weight`，`aligner.w1.bias`，`aligner.w2.weight`，`aligner.w2.bias` | 4 | 146,821,120 | (5120, 9216)、(5120,)、(5120, 5120)、(5120,)，BF16 |
| 图像边界向量 | `image_start`，`image_newline`，`image_end` | 3 | 30,720 | (5120,)，BF16 |
| 主干 `bias_vl` | `layers.{0..39}.ffn.gate.bias_vl` | 40 | 61,440 | (384,)，F32 |
| MTP `bias_vl` | `mtp.{0..2}.ffn.gate.bias_vl` | 3 | 1,536 | (128,)，F32 |
| **合计（必需）** | | **309** | **970,599,936（925.64 MiB）** | |
| A3 会话另行读取 | `layers.{0..39}.ffn.gate.bias` | 40 | 61,440 | (384,)，F32 |
| A3 会话另行读取 | `layers.{0..39}.ffn.gate.weight` | 40 | 157,286,400 | (384, 5120)，BF16 |
| A3 会话另行读取（旋转校验取 7 行） | `embed.weight` | 1 | 1,323,827,200 | (129280, 5120)，BF16 |

只需要视觉侧张量时不必携带完整官方检查点，按下面的命令从官方目录提取 sidecar（随包脚本 `scripts/v41_visual/extract_visual_sidecar.py`）：

```bash
python scripts/v41_visual/extract_visual_sidecar.py measure --out-dir out/weights
python scripts/v41_visual/extract_visual_sidecar.py build --source /data/models/DeepSeek-V4.1-Flash-1214 --out /data/models/dsv41-visual-sidecar --include-session-tensors --include-embedding
python scripts/v41_visual/extract_visual_sidecar.py verify --sidecar /data/models/dsv41-visual-sidecar --list scripts/v41_visual/visual_sidecar_tensors.json
```

## (g) V4.1 A3 W8A8 检查点（内部工件）

| 项目 | 值 |
| --- | --- |
| 来源 | 内部转换流程产出的 A3 W8A8 检查点，**不是**公开仓库；cannlab 与构建机上均不存在 |
| 公开下载地址 | **没有**。本次任务没有找到任何公开下载地址，这里也不填写猜测的位置；下载位置必须由所有者提供 |
| 内网位置 | 由所有者填写：`MODEL_DIR=________________________________` |
| 最低要求 | 目录含 `config.json` 与 `model.safetensors.index.json`；`scripts/v41_visual/weight_coverage.py --model-dir "$MODEL_DIR"` 必须报告 40 层主干 `ffn.gate.bias`、全部专家张量且无缺失的暂存模式 |

## 未打包清单

| 项目 | 状态 | 获取方式 |
| --- | --- | --- |
| pypto 315c7572 + 子模块 + pto-isa 源码 | 已打包（`stack/src/`） | — |
| PTOAS 0.80 cp312 aarch64 轮子及构建依赖轮子 | 已打包（`stack/wheels/`，含 SHA256） | — |
| Pillow（`pyproject.toml` 的可选依赖组 `vision = ["Pillow>=10"]`，图像预处理必需） | 已打包：`stack/wheels/pillow-13.0.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl`，sha256 `8bf295fe459343bc6093c8e5e0df60bfa189e0fcb775a22e2c2488fdeccc6c0d` | `build_offline.sh` 第 10 步把它装进服务解释器；手工安装：`python3.12 -m pip install --no-index --no-deps --find-links v41-visual-8card/stack/wheels "Pillow>=10"`。重新下载：`pip download --no-deps --only-binary=:all: --python-version 3.12 --implementation cp --abi cp312 --platform manylinux_2_34_aarch64 --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 -d wheels "Pillow>=10"` |
| PTOAS 0.80 cp310 / cp311 aarch64 轮子 | 未打包 | 见 (e) 的 `curl` 命令 |
| `torch`、`torch_npu`（CPython 3.12，Linux aarch64） | 未打包（应使用内网机器现有的服务环境） | `pip download --platform manylinux_2_34_aarch64 --python-version 3.12 --only-binary=:all: -d wheels torch==2.14.0 torch-npu==2.14.0` |
| 官方模型仓库（分片） | 未打包。仓库公开，分片不随包携带 | 见 (f) 的三种下载命令；只需要视觉 sidecar 时用方式三只下载 45 个分片 |
| 视觉 sidecar（309 个张量，925.64 MiB） | 未打包（构建机上没有官方检查点，无法提取） | 见 (f) 的 `extract_visual_sidecar.py build` 命令 |
| V4.1 A3 W8A8 检查点 | 未打包；**没有公开下载地址** | 见 (g)，下载位置由所有者提供 |

## For an agent on the intranet machine

按以下顺序执行；全程**不要**执行 `git commit`、`git push` 或创建 pull request。

1. 取得代码并初始化子模块，**首选从所有者 fork 取回分支**（命令见 (a) 的首选代码块）。取回后确认：
   `git merge-base --is-ancestor 6d2e45adffcdbab61e98aa13a6c3540df56c2e50 HEAD` 退出码为 0，
   `git log --oneline -3` 依次显示文档对齐提交、`af6bcb3c`（代码提交）、`6d2e45ad`（基线），
   `git -C pypto-lib rev-parse HEAD` 为 `8a0d53c1b8850c899398463b9a9ce270cd278b7f`。
2. 只有在 fork 不可达时才使用回退方式：检出基线 `6d2e45ad`（见 (a) 的回退注释），再应用验证包中的补丁与文件包
   （`patch/0001-tracked-changes.patch`、`tarball/untracked-files.tar.gz`，命令见 `v41-visual-8card-validation.md` 0.1 节）。
   应用后 `git status --short` 应显示 12 个已跟踪文件被修改以及新增的未跟踪文件。
3. 构建固定版本栈：`bash v41-visual-8card/stack/build_offline.sh`（只用包内文件，含 SHA256 校验；需要 CANN 的 `set_env.sh`
   与 CPython 3.12）。成功标志为最后一行 `STACK_OK`，以及 `simpler build commit: dc6cb311…`。
4. 激活环境：`source ~/v41-stack/env_stack.sh`（已写入三个 `SIMPLER_*` 超时变量与 `PYPTO_CACHE` 设置）。
   确认 Pillow 已装进运行 pypto-serving 的那个解释器（视觉路径的图像预处理必需；`build_offline.sh` 第 10 步已自动安装）：
   `python3.12 -c "import PIL; print(PIL.__version__)"`；缺失时执行
   `python3.12 -m pip install --no-index --no-deps --find-links v41-visual-8card/stack/wheels "Pillow>=10"`，
   联网机器也可用 `pip install -e ".[vision]"`。
5. 运行预检：`python scripts/v41_visual/env_check.py --out-dir out/step1 --repo . --pypto-lib pypto-lib --expect-devices 16 --device-probe --strict --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR"`，
   然后 `python scripts/v41_visual/weight_coverage.py --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR" --out-dir out/step1/coverage`。
   预检通过后再按手册第 2 节逐步执行，每一步结束立即把 `out/` 拷出机器。
