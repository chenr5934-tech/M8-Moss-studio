# 更新日志

## 0.2.0 · 2026-12-24

### 修复
- 修复 `webui/panel/config_builder.py` 的 `_same()` 将 `False` 与 `None` / `'auto'` / `'never'` 误判为相等的 bug：
  - `MEMORY_PROFILE='manual'` 下 `manualKnobs` 里的 `PINNED=False`、`ACT_OFFLOAD=False`、`GRAD_OFFLOAD=False`、`FUSED_STEP=False` 不再被悄悄吞掉（锁页内存配额不足的机器现可正常关闭）。
  - 编码器 `tePinned='off'`（`TEXT_ENCODE['pinned'] = False`）不再被吞掉。
  - `dataKnobs` 里的 `DATA_RESCAN='never'` 不再被 `False` 默认值吞掉。
- 修复排队任务（`/api/queue/add`）丢失 `changes` 显式改动清单的问题，与直接点火行为一致。
- 修复排队队列不显示训练名称、`full` 微调误显示 `DIM 16`、`↑`/`↓` 按钮在非等待条目上也能点的问题。
- 修复 `cache_estimate()` 只扫描单层目录导致 `kohya` / 子目录数据集无预计时间的问题。
- 修复 `queue.json` 非原子写入可能在异常退出时截断队列的问题。

### 新增
- 左侧栏新增「更新」页（`#/updates`，快捷键 `g u`）：支持查看更新详情、检查 GitHub 新版本与变更文件，以及一键拉取同步（Git 仓库走 `git pull --ff-only`，便携包走逐文件 SHA256 校验更新，绝不覆盖模型/数据集/训练记录）。
- 更新页对源码工作区（本机 `kohaku-moss` 根源码）改为只读跟踪 M8 发布仓库：展示 M8 的提交、发布版本与更新日志，不再拿便携包清单比对源码，也不会覆盖本地源码；提交记录改走 GitHub Atom 源，避开 GitHub API 限流。
- 参数页「训练步数」下方实时估算每张图预计训练遍数与每步张数（支持 `count` 精确计算、`tokens` 按当前尺寸与字幕估算，以及 `kohya` 前缀加权轮数）。
- 监控页概览区与吞吐卡片新增每图已训遍数、预计总遍数与实际每步张数；训练器 `LogMetrics` 新增精确累计 `samples_seen`（老 run 自动退回积分估算）。
- 排队队列支持点击已有 `rel` 的条目直接跳转监控页。

### 优化
- 监控页日志搜索增加签名缓存；日志筛选改为单遍 $O(N)$ 并去掉重复正则。
- 参数页 `MutationObserver` 切视图释放与重绑，收窄 `click` 监听，数据集探针缓存增加 60 秒 TTL。
- 后台标签页暂停前端增强层定时器；切换 run 或离开监控页主动取消在途请求。
- `server.py` 返回 `index.html` 时自动给本地 JS/CSS 挂上 `?v=<mtime>` 防缓存，更新前端无需手动强刷。
