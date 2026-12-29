# V4.1 A3 视觉验证包（8 卡 / 16 逻辑 NPU）

完整步骤见 `docs/v41-visual-8card-validation.md`（中文手册），cannlab 上的预验证记录见
`docs/v41-visual-prevalidation.md`。仓库地址、提交 SHA、用途与确切的获取命令见 `GIT_PINS.md`，
其中也列出未打包的项（torch / torch_npu、官方模型分片、W8A8 检查点）及其下载命令。

分支 `XieYCC/dsv4-a3-multimodal` 已推送到所有者 fork `https://github.com/XieYCC/pypto-serving.git`
（包含 A3 参数绑定修复 `42b82597`）。取回分支后同步子模块，确认 pypto-lib 为 `644cba13`。
本包中的补丁与文件包只作回退，回退安装也需单独检出该子模块版本。

内网完整模型使用 pypto `315c7572`、pypto-lib `644cba13` 和 A3 runner 的 `_bind_phase_args`。
三组图像问答和纯文本冒烟已通过，尚未与 BF16 参考做 logits 比对。
步骤 3、4、7 待内网执行，请按手册第 1.2 节的 A 部分先跑这三项。步骤 9 因缺少生成 BF16 线性层参考的 CUDA 机器，暂未验证。
各步骤结果见 `docs/v41-visual-8card-validation.md` 的“内网最终结果”。

| 目录 | 内容 |
| --- | --- |
| `patch/`、`tarball/` | **回退用**：相对基线 `6d2e45ad` 的已跟踪文件补丁（`git diff --diff-filter=M 6d2e45ad`）与新增文件包（不含任何 git 提交） |
| `stack/` | 离线栈包：pypto `315c7572` 及子模块、pto-isa `0beeffdd` 源码，PTOAS 0.80 cp312 与构建依赖轮子，以及视觉路径必需的 Pillow（`vision` 可选依赖）轮子（均带 SHA256），`build_offline.sh` |
| `scripts/v41_visual/` | 验证脚本与基准文件 |
| `images/` | 合成图像集与手写答案 |

从 fork 取回分支的方法与回退应用方法见手册第 0.1 节，栈的构建见第 0.3 节。代码就位之后，先构建栈：

```bash
bash v41-visual-8card/stack/build_offline.sh
source ~/v41-stack/env_stack.sh
```

然后运行第一条检查命令（环境预检）：

```bash
python scripts/v41_visual/env_check.py --out-dir out/step1 --repo . --pypto-lib pypto-lib \
  --expect-devices 16 --device-probe --strict --model-dir <W8A8 目录> --source-dir <官方目录>
```
