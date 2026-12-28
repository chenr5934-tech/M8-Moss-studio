# M8-Moss-studio

KohakuMoss 便携训练包：解压双击，就能在自己的电脑上跑 MOSS-Image 的 LoRA / 全量微调训练，自带训练面板（丹炉）。

![参数页 · 简单档](images/01-params-simple.png)

## 怎么用

1. 到 [Releases](https://github.com/chenr5934-tech/M8-Moss-studio/releases/latest) 下载 `KohakuMoss-portable.zip`，解压到任意目录（路径里有中文也没关系）。
2. 双击 `启动.bat`（Linux：`bash start.sh`）。
3. 第一次启动会校验包、装环境（约 5–8 GB，按你的显卡自动选 torch），然后打开面板。
4. 面板的权重卡下面点「下载底模」（约 25.4 GiB，从 hf-mirror 下到 `models\MOSS-Image-Base-Heal`，边下边校验 SHA-256，可以中断续传）。自己已经有底模的话，在「底模路径」里指过去就行，探测通过就不会再提示下载。
5. 「数据集路径」选你的图片目录，点「校验配置」，通过后点「开始训练」。

## 面板里有什么

**简单档**：36 项常用参数（滑块模式 21 项），顶部可以切到高级档。

![参数页 · 简单档（整页）](images/02-params-simple-full.png)

**高级档**：全部 160 项参数，按 10 组铺开，带条件的字段自己进出。

![参数页 · 高级档](images/03-params-advanced.png)

![高级档 · 适配器与优化](images/04-params-advanced-groups.png)

**配置预览与校验**：右边实时显示生成的 config.py、逐行差异和校验结果。

![配置预览与校验](images/05-config-preview.png)

**滑块炼制**：参数页顶部的「滑块炼制」开关把整套参数页切到通用概念滑块训练（一个 LoRA 学一个概念轴，如年龄 / 质感 / 表情）。用「样本编辑器」直接新增样本填写 `content` / `positive` / `negative`，或导入文本对（JSON / JSONL / 制表符或 `||` 分隔的文本行），也可以从图片目录读取（可选）；保存即可作为训练参数；简单 / 高级档位同样可用。冻结底模按描述生成正负目标图 → 带符号 LoRA 训练 → 导出标准 ComfyUI LoRA，可选导出后按强度档位生成多权重预览图（0 档为底模对照）。

**更新页**：左侧栏「更新」，查看 M8 仓库的最新提交、变更文件和更新日志；便携包可直接「一键拉取同步」，逐文件 SHA-256 校验并原子替换，不会覆盖 `models/`、`datasets/`、`runs/`、`outputs/`、训练队列和日志。源码工作区只读跟踪 M8 的发布信息，不会覆盖本地源码。

![更新页](images/06-updates.png)

此外还有训练中出图、监控页（loss / lr 曲线、采样图、日志）、历史回填、输出汇总和训练队列。完整说明见包里的 `使用说明.md`。

## 包里有什么

- `src/ scripts/ configs/`：引擎本体。
- `webui/`：训练面板。
- `bootstrap/`：首次启动脚本（校验、装环境、下底模）和钉死的模型清单。
- `models/ datasets/ runs/ outputs/`：空目录，运行时才写入。
- `MANIFEST.sha256`：包内每个文件的 SHA-256，每次启动都会核对。

包里不带权重、数据集和任何训练记录。

## 常用命令

| 想做的事 | 怎么做 |
| --- | --- |
| 命令行下底模（不开面板） | `启动.bat --model-only` |
| 启动时弹窗问要不要下底模 | `启动.bat --ask-model` |
| 换端口 | `启动.bat --port 7799` |
| 看一遍会做什么但不执行 | `启动.bat --dry-run` |
| 重新校验包 | `python bootstrap\verify.py` |
| 重装依赖 | `启动.bat --reinstall` |

环境变量：`KM_PYPI_INDEX`、`KM_TORCH_INDEX`、`KM_HF_ENDPOINT`、`KM_PYTHON`、`KM_NO_MIRROR=1`。

## 已知边界

- 需要 NVIDIA 显卡（8 GB 显存起步）或 Intel Arc；没有独显能装上，但训练会非常慢。
- 驱动低于 CUDA 12.6 会被拒绝；12.6 / 12.8 的驱动在 Windows 上可能找不到 torch 2.13+ 的轮子，升级到 CUDA 13 那一档最省事。
- 多卡训练只在 Linux 上支持。
- 下载优先走国内镜像（hf-mirror、清华 PyPI、南京大学的 torch 镜像、华为云的 Python 安装包），连不上才回官方源。

## 许可

引擎按 `LICENSE`（KohakuMoss License 1.0）发布。底模权重不随包分发，下载后按其各自的许可使用。
