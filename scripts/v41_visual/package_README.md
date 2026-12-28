# V4.1 A3 视觉验证包（8 卡 / 16 逻辑 NPU）

完整步骤见 `docs/v41-visual-8card-validation.md`（中文手册），cannlab 上的预验证记录见
`docs/v41-visual-prevalidation.md`。仓库地址、提交 SHA、用途与确切的获取命令见 `GIT_PINS.md`，
其中也列出未打包的项（torch / torch_npu、官方模型分片、W8A8 检查点）。

| 目录 | 内容 |
| --- | --- |
| `patch/`、`tarball/` | 基线 `6d2e45ad` 之上的已跟踪文件补丁与未跟踪文件包（不含任何 git 提交） |
| `stack/` | 离线栈包：pypto `315c7572` 及子模块、pto-isa `0beeffdd` 源码，PTOAS 0.80 cp312 与构建依赖轮子，以及视觉路径必需的 Pillow（`vision` 可选依赖）轮子（均带 SHA256），`build_offline.sh` |
| `scripts/v41_visual/` | 验证脚本与基准文件 |
| `images/` | 合成图像集与手写答案 |

应用方法见手册第 0.1 节，栈的构建见第 0.3 节。补丁与文件包应用之后，先构建栈：

```bash
bash v41-visual-8card/stack/build_offline.sh
source ~/v41-stack/env_stack.sh
```

然后运行第一条检查命令（环境预检）：

```bash
python scripts/v41_visual/env_check.py --out-dir out/step1 --repo . --pypto-lib pypto-lib \
  --expect-devices 16 --device-probe --strict --model-dir <W8A8 目录> --source-dir <官方目录>
```
