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

**未打包**（48 个分片，**实测合计 510,296,712,944 字节，即 475.25 GiB / 510.3 GB**，方法与逐项数字见 (g) 的"磁盘空间"；未下载任何权重字节，验证包中没有任何权重字节；构建机上也不存在官方检查点或 W8A8 检查点）。
内网机器若无法访问 Hugging Face，需由所有者用离线介质携带；能访问时用下面的命令下载。

### 下载地址（官方模型）

官方仓库 `https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214` 是**公开**仓库，无访问门槛，不需要凭据；
固定版本为提交 `1589ebaad349c28fa53ee02584ff0b48c1728522`。它的分片**不随验证包打包**，必须另行下载。
走 (g) 的 W8A8 转换路线时必须用方式一或方式二下载**完整**仓库（量化需要全部 48 个分片）；方式三只够提取视觉 sidecar。
每个分片的 SHA256 就是 Hugging Face 文件元数据中该文件的 LFS `oid`，下载后可用 `sha256sum` 逐个核对。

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

## (g) V4.1 A3 W8A8 检查点：内网由官方模型转换（权重路线）

本节每条结论都标注依据：**verified（源码）** 表示从本地仓库或官方仓库的源码逐行读出；**verified（实测）** 表示本次从接口或文件元数据读出；
**not verified** 表示来自公开文档的描述或推断，本任务没有运行验证。

### (g.1) 结论

| 项目 | 值 | 依据 |
| --- | --- | --- |
| 公开下载地址 | 本次任务没有找到任何公开下载地址，这里也不填写猜测的位置 | not verified（无法证明不存在；已搜索 Hugging Face 公开仓库与下列两个代码仓库） |
| 所有者的决定 | 内网机器下载官方模型后，在内网机器上转换为 W8A8 | 所有者决定 |
| 转换程序所在 | **不在** pypto-serving 与 pypto-lib（`8a0d53c1`）中：两处都没有生成 V4.1 A3 W8A8 布局的脚本，搜索范围见 (g.4)。候选转换工具是华为 **msModelSlim**（MindStudio-ModelSlim）的 `msmodelslim quant --model_type DeepSeek-V4.1-Flash --quant_type w8a8`，见 (g.5) | 两个仓库的搜索结果为 verified（源码）；msModelSlim 部分为 not verified（来自其公开文档与 PR #1058、#1100 的说明，本任务未安装、未运行） |
| 内网位置 | 由所有者填写：`MODEL_DIR=________________________________` | — |

### (g.2) 服务加载器要求的目录布局（verified，源码）

A3 加载器 `pypto_serving/model/deepseek_v41_a3/weights.py` 与 `npu_executor.py` 对 W8A8 目录的硬性要求；转换产物必须逐条满足，否则服务在启动时拒绝加载。

| 要求 | 源码位置 |
| --- | --- |
| `config.json` 的 `quantization_config.quant_method` 必须是 `"ascend"`，并且 `quantization_config.model_quant_type` 与描述文件里的 `model_quant_type` 两者的非空取值合起来恰好是 `{"W8A8_DYNAMIC"}` | `weights.py:81-89` |
| 目录识别：`model_quant_type == "W8A8_DYNAMIC"`，先读 `config.json` 的 `quantization_config`，缺省时读 `quant_model_description.json` | `npu_executor.py:42-52` |
| `config.json` 含 `text_config`，其中 `hidden_size`、`num_hidden_layers`（40）、`num_attention_heads`、`head_dim`、`sliding_window`、`kv_source_layer_ids`、`index_source_layer_ids`、各 `engram_*` 字段必须与加载器内置维度逐一相等 | `weights.py:162-183` |
| 索引文件名是 **`quant_model_weights.safetensors.index.json`**（不是 Hugging Face 的 `model.safetensors.index.json`），内容含 `weight_map` | `weights.py:184-185` |
| `config.json` 的 `engram_rotation_config` 必须恰好是 `{"value_projection_rotated": true, "value_basis": "quarot_global", "key_and_gate_basis": "original", "runtime_delta_rotation": false}` | `weights.py:186-193` |
| `quant_model_description.json` 存在，且 `optional.quarot.rotation_map.global_rotation` 必须是 `"optional/quarot.safetensors"` | `weights.py:194-199` |
| 各层 `layers.N.attn.{wq_a,wkv}.weight` 在描述文件中的类型要么全是 `W8A8_DYNAMIC`（I8 输入），要么全是 `FLOAT`（BF16 输入，此时读取 `text_config.rms_norm_eps`）；两种格式都支持 | `weights.py:90-103` |
| I8 输入格式下 `wq_a`/`wkv` 必须带 `.weight_scale` 与 `.weight_offset`，BF16 格式下不得带 | `weights.py:202-209` |
| 每个张量的 safetensors 头部不超过 64 MiB，数据区间必须与形状、文件大小一致 | `weights.py:217-249` |

### (g.3) 两个容易被误认为转换步骤的程序（verified，源码：都不是）

| 程序 | 实际作用 | 为什么不是本路线的步骤 |
| --- | --- | --- |
| pypto-serving 的 `scripts/convert_deepseek_v4_to_w8a8.py` | 把 **DeepSeek-V4-Flash** 的 FP8/MXFP4 混合权重转成 A2A3 MTP/DSpark 使用的 `compressed-tensors` W8A8 布局 | 输入检查要求 `model_type == "deepseek_v4"`（`:199-202`）、顶层的 `num_hidden_layers`、`compress_ratios`、`n_routed_experts`（`:211-224`）以及 128×128 的 FP8 块（`:316-323`）。官方 V4.1 的 `config.json` 是 `model_type: "deepseek_v41"`，这些字段位于 `text_config` 之下，并且是 32×32 块加 `expert_dtype: "fp4"`，因此会被直接拒绝。它的输出是 `quant_method: "compressed-tensors"`（`:441`）与 `model.safetensors.index.json`（`:851`），与 (g.2) 不符 |
| 官方仓库的 `inference/convert.py`（版本 `1589ebaa`，共 205 行） | 为官方 CUDA 推理栈把 Hugging Face 权重按 `--model-parallel` 切分成 `model{i}-mp{mp}.safetensors`：改写张量名、切分专家与 Engram 表，并可选把 MXFP4 专家转成 MXFP8 | 文档串写明 "Shard an exported HuggingFace checkpoint into `mp` files for this inference stack"（`:81`）；它只做改名与切分（`:104-146`）和可选的 MXFP4 到 MXFP8 转换（`:174-181`），没有 INT8 量化，也不写 `quant_model_description.json` 或 `quant_method: "ascend"` |

### (g.4) 已搜索但未找到转换程序的位置（verified）

- pypto-serving：`scripts/`（只有上面那个 V4-Flash 转换器）、`docs/models/deepseek-v4/`（`mtp.md`、`dspark.md`、`v41-deployment.md`、`index.md` 等）、`docs/models/index.md`、
  `docs/user-guide/*.md`、`docs/developer-guide/*.md`（含 `weight-staging.md`）、`tools/`（只有 `monitor/`）、
  `.github/workflows/`（`ci.yml`、`daily_ci.yml`、`daily_v41_a5.yml` 只使用 runner 上预先存在的 `PYPTO_DSV41_MODEL_DIR`，没有生成 A3 W8A8 检查点的作业）、
  `tests/test_deepseek_v4_conversion.py`。
- pypto-lib（`8a0d53c1`）：`README.md`、`docs/models/index.md`、`docs/models/deepseek_v4_1_flash_w8a8/index.md`、
  `models/deepseek_v4_1_flash_w8a8/*.py`（`quant.py`、`config.py` 等只包含量化算子、NZ 打包与测试夹具，没有导出脚本），
  以及按 `convert`、`quant`、`w8a8` 文件名对整个仓库的搜索（只命中 Qwen3.8-27B 的 `hf_weights.py`、`modelslim_quantize_rows` 与 GLM-5.3-Flash 的读取代码，二者与 V4.1 无关）。

### (g.5) 转换步骤：msModelSlim（**not verified**：命令与环境来自其公开文档及 PR #1058、#1100 的说明，本任务没有安装或运行）

前提：一台带 NPU 的机器（PR #1100 的全量导出使用 4 个 NPU；最少需要几个 not verified），并且已按 (f) 的方式一或方式二下载**完整**官方模型。
量化需要全部 48 个分片，包括存放两层 Engram 表的 `model-00047` 与 `model-00048`（索引 verified：`layers.1.engram.*`、`layers.14.engram.*`）。

```bash
# 1) 安装 msModelSlim（安装方式来自其 V4-Flash 案例文档；版本要求见 (g.8)）
git clone https://gitcode.com/Ascend/msmodelslim
cd msmodelslim && bash install.sh && cd ..
msmodelslim --help

# 2) 量化。命令形态来自 msmodelslim quant 的 CLI 文档与 PR #1100 的复现步骤；设备编号按实际空闲情况填写
export OMP_NUM_THREADS=32
msmodelslim quant \
  --model_type DeepSeek-V4.1-Flash \
  --model_path /data/models/DeepSeek-V4.1-Flash-1214 \
  --save_path /data/models/DeepSeek-V4.1-Flash-W8A8-A3 \
  --quant_type w8a8 \
  --device npu --device_id 0 1 2 3 \
  --trust_remote_code true
```

配方文件是 msModelSlim 源码中的 `lab_practice/deepseek_v4_1_flash/deepseek_v4_1_flash_w8a8.yaml`（PR #1100 重命名后的名字）。
按 PR #1100 的描述，这份 W8A8 配方把主干与草稿块（`mtp.*`）的 `wq_a`、`wkv` 保持为 BF16，只量化 `wq_b` 与专家；
`wo_a`、`wo_b`、`gate`、`main_proj` 保持 BF16；Engram 表导出为 INT8 加 E8M0 scale，并按行分块流式写盘
（384,006,168 行 × 256 的表源数据约 98.3 GB，`OMP_NUM_THREADS=32` 时约 9 分钟一层）。以上全部 not verified。

预期输出目录是 msModelSlim 的 AscendV1 格式：`quant_model_description.json`、`quant_model_weights.safetensors`（可分片）与分片时附带的
`quant_model_weights.safetensors.index.json`、`config.json`（复制自官方配置，并**移除了 `quantization_config`**）以及其他辅助文件。

### (g.6) 转换后验收（加载器一侧 verified，源码见 (g.2)；msModelSlim 的导出能否直接满足 not verified）

按 (g.2) 逐项核对。其中两处需要特别注意：msModelSlim 的格式说明称导出的 `config.json` 移除了 `quantization_config`，
而加载器要求 `quantization_config.quant_method == "ascend"`（`weights.py:88`）；加载器还要求 `engram_rotation_config`（`weights.py:186-193`），
msModelSlim 的公开说明中没有提到这个键。两者缺失时服务会分别报 "checkpoint must use Ascend W8A8_DYNAMIC quantization" 与
"unsupported Engram key/value basis contract"。

```bash
MODEL_DIR=/data/models/DeepSeek-V4.1-Flash-W8A8-A3

ls "$MODEL_DIR"
# 期望含：config.json  quant_model_description.json  quant_model_weights*.safetensors  quant_model_weights.safetensors.index.json

# 期望打印 W8A8_DYNAMIC
python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('model_quant_type'))" "$MODEL_DIR/quant_model_description.json"

# 期望打印 ascend；不符时停止验收
python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('quantization_config',{}).get('quant_method'))" "$MODEL_DIR/config.json"

# 期望打印 True；不符时停止验收
python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(c.get('engram_rotation_config')=={'value_projection_rotated':True,'value_basis':'quarot_global','key_and_gate_basis':'original','runtime_delta_rotation':False})" "$MODEL_DIR/config.json"

# 期望打印 optional/quarot.safetensors
python3 -c "import json,sys; print(json.load(open(sys.argv[1]))['optional']['quarot']['rotation_map']['global_rotation'])" "$MODEL_DIR/quant_model_description.json"
```

以上只是元数据检查。若字段缺失或不符，停止验收并核实转换配方和导出器。确认实际量化张量、scale、Engram 基底和旋转矩阵均满足 (g.2)，必要时重新转换。不得仅修改元数据来绕过检查。最终兼容性仍需真实加载和推理验证。

再用随包脚本做覆盖检查。两个脚本现在同时识别 AscendV1 与 Hugging Face 两种索引文件名，并以 AscendV1 的名字优先（verified：本次修改，
`scripts/v41_visual/weight_coverage.py`、`scripts/v41_visual/env_check.py`）：

```bash
python scripts/v41_visual/env_check.py --out-dir out/step1 --repo . --pypto-lib pypto-lib --expect-devices 16 --device-probe --strict --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR"
python scripts/v41_visual/weight_coverage.py --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR" --out-dir out/step1/coverage
```

`weight_coverage.py` 会报告 W8A8 目录是否已含视觉侧张量。若缺少（msModelSlim 是否导出视觉塔 not verified），按 (f) 的
`extract_visual_sidecar.py build` 从官方目录提取 sidecar（925.64 MiB，verified 实测），或者让 `SOURCE_DIR` 直接指向官方目录。

### (g.7) 磁盘空间（只用实测数字）

| 步骤 | 实测 | 来源 |
| --- | --- | --- |
| 官方模型完整下载（48 个分片） | **510,296,712,944 字节 = 475.25 GiB = 510.3 GB** | Hugging Face 文件元数据（tree API 的 `size` 与 `lfs.size`），2026-12-29 读取，未下载权重字节。索引文件自带的 `metadata.total_size` 为 510,286,023,000 字节（张量净荷，不含文件头），两者相差 10.7 MB |
| 官方仓库全部 85 个文件 | 510,311,320,090 字节 = 475.26 GiB | 同上 |
| 其中视觉 sidecar 所需的 45 个分片 | 305,899,797,744 字节 = 284.89 GiB | 同上；即 `model-00001` 到 `model-00042`、`model-00044` 到 `model-00046` |
| 其中只有量化才需要的 3 个分片 | 204,396,915,200 字节 = 190.36 GiB | `model-00047`（101,535,150,936 字节）与 `model-00048`（101,537,926,640 字节）各存放一层 Engram 表，`model-00043`（1,323,837,624 字节）存放 `norm.weight` 与 `head.weight`；对应关系 verified（索引） |
| 视觉 sidecar | 309 个张量共 970,599,936 字节 = 925.64 MiB | safetensors 头部，先前实测 |
| W8A8 转换输出 | **未测量**：没有可测量的产物 | — |

本路线的磁盘下限因此是官方模型完整下载的 475.3 GiB，再加上 W8A8 输出与 sidecar。W8A8 输出的大小没有实测值，
不要把任何推算当作实测值使用；转换期间官方目录必须保留（它既是量化输入，也是 `SOURCE_DIR`），两份同时在线。

### (g.8) 仍待所有者确认（gap）

1. msModelSlim 的版本：V4.1-Flash 的 W8A8 适配由 Issue #624 与 PR #1058 提出，PR #1100 于 2026-10-19 合入 master；哪个发布版本最先包含它 not verified。
2. 运行环境：msModelSlim 的 V4-Flash 案例文档给出 Atlas 800I A3 单节点 16 卡、镜像 `quay.io/ascend/vllm-ascend:v0.22.1rc1-a3`、CANN 9.0.0、torch 2.10.0；V4.1 是否相同 not verified。
   该案例要求 `transformers==4.48.2`，而官方 V4.1 的 `config.json` 标注 `transformers_version: "5.6.0"`（verified），V4.1 适配器需要的版本 not verified。
3. NPU 数量、主机内存与耗时：只有 PR #1100 的描述（4 个 NPU；Engram 表约 9 分钟一层），均 not verified。
4. 内部那份 W8A8 检查点的真实生成方式没有记录在这两个仓库中；(g.6) 的验收清单是从加载器反推出来的，msModelSlim 的导出能否直接通过 not verified。
5. W8A8 输出是否包含视觉侧张量 not verified；不包含时使用 sidecar。

## 未打包清单

| 项目 | 状态 | 获取方式 |
| --- | --- | --- |
| pypto 315c7572 + 子模块 + pto-isa 源码 | 已打包（`stack/src/`） | — |
| PTOAS 0.80 cp312 aarch64 轮子及构建依赖轮子 | 已打包（`stack/wheels/`，含 SHA256） | — |
| Pillow（`pyproject.toml` 的可选依赖组 `vision = ["Pillow>=10"]`，图像预处理必需） | 已打包：`stack/wheels/pillow-13.0.0-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl`，sha256 `8bf295fe459343bc6093c8e5e0df60bfa189e0fcb775a22e2c2488fdeccc6c0d` | `build_offline.sh` 第 10 步把它装进服务解释器；手工安装：`python3.12 -m pip install --no-index --no-deps --find-links v41-visual-8card/stack/wheels "Pillow>=10"`。重新下载：`pip download --no-deps --only-binary=:all: --python-version 3.12 --implementation cp --abi cp312 --platform manylinux_2_34_aarch64 --platform manylinux_2_28_aarch64 --platform manylinux_2_27_aarch64 -d wheels "Pillow>=10"` |
| PTOAS 0.80 cp310 / cp311 aarch64 轮子 | 未打包 | 见 (e) 的 `curl` 命令 |
| `torch`、`torch_npu`（CPython 3.12，Linux aarch64） | 未打包（应使用内网机器现有的服务环境） | `pip download --platform manylinux_2_34_aarch64 --python-version 3.12 --only-binary=:all: -d wheels torch==2.14.0 torch-npu==2.14.0` |
| 官方模型仓库（分片） | 未打包。仓库公开，分片不随包携带；48 个分片实测合计 510,296,712,944 字节（475.25 GiB） | 见 (f) 的三种下载命令；只需要视觉 sidecar 时用方式三只下载 45 个分片（实测 305,899,797,744 字节），走 W8A8 转换路线时必须下载完整仓库 |
| 视觉 sidecar（309 个张量，925.64 MiB） | 未打包（构建机上没有官方检查点，无法提取） | 见 (f) 的 `extract_visual_sidecar.py build` 命令 |
| V4.1 A3 W8A8 检查点 | 未打包；**尚未找到公开下载地址**；转换程序不在两个代码仓库中，公开的是 msModelSlim | 见 (g)：在内网用 msModelSlim 由官方模型转换（not verified），或由所有者提供现成检查点的位置 |

## For an agent on the intranet machine

按以下顺序执行；全程**不要**执行 `git commit`、`git push` 或创建 pull request。

1. 取得代码并初始化子模块，**首选从所有者 fork 取回分支**（命令见 (a) 的首选代码块）。取回后确认：
   `git merge-base --is-ancestor 6d2e45adffcdbab61e98aa13a6c3540df56c2e50 HEAD` 退出码为 0，
   `git log --oneline -3` 依次显示文档对齐提交、`af6bcb3c`（代码提交）、`6d2e45ad`（基线），
   `git -C pypto-lib rev-parse HEAD` 为 `8a0d53c1b8850c899398463b9a9ce270cd278b7f`。
2. 只有在 fork 不可达时才使用回退方式：检出基线 `6d2e45ad`（见 (a) 的回退注释），再应用验证包中的补丁与文件包
   （`patch/0001-tracked-changes.patch`、`tarball/untracked-files.tar.gz`，命令见 `v41-visual-8card-validation.md` 0.1 节）。
   应用后 `git status --short` 应显示 12 个已跟踪文件被修改以及新增的未跟踪文件。
3. 准备权重，按 (g) 的权重路线：
   先按 (f) 的方式一或方式二把官方模型**完整**下载到 `SOURCE_DIR`（实测 475.3 GiB，需要全部 48 个分片）；
   再按 (g.5) 用 msModelSlim 转换为 W8A8 得到 `MODEL_DIR`（转换步骤 not verified），并按 (g.6) 逐项验收，
   特别是 `config.json` 中的 `quantization_config` 与 `engram_rotation_config` 两段。
   若所有者直接提供现成的 W8A8 检查点，则跳过转换，但仍要执行 (g.6) 的验收。
4. 构建固定版本栈：`bash v41-visual-8card/stack/build_offline.sh`（只用包内文件，含 SHA256 校验；需要 CANN 的 `set_env.sh`
   与 CPython 3.12）。成功标志为最后一行 `STACK_OK`，以及 `simpler build commit: dc6cb311…`。
5. 激活环境：`source ~/v41-stack/env_stack.sh`（已写入三个 `SIMPLER_*` 超时变量与 `PYPTO_CACHE` 设置）。
   确认 Pillow 已装进运行 pypto-serving 的那个解释器（视觉路径的图像预处理必需；`build_offline.sh` 第 10 步已自动安装）：
   `python3.12 -c "import PIL; print(PIL.__version__)"`；缺失时执行
   `python3.12 -m pip install --no-index --no-deps --find-links v41-visual-8card/stack/wheels "Pillow>=10"`，
   联网机器也可用 `pip install -e ".[vision]"`。
6. 运行预检：`python scripts/v41_visual/env_check.py --out-dir out/step1 --repo . --pypto-lib pypto-lib --expect-devices 16 --device-probe --strict --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR"`，
   然后 `python scripts/v41_visual/weight_coverage.py --model-dir "$MODEL_DIR" --source-dir "$SOURCE_DIR" --out-dir out/step1/coverage`。
   `env_check.py` 的结果中 `model_quant_type` 应为 `W8A8_DYNAMIC`，索引文件名应为 `quant_model_weights.safetensors.index.json`。
   预检通过后再按手册第 2 节逐步执行，每一步结束立即把 `out/` 拷出机器。
