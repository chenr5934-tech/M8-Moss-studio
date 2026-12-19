"""面板后端：参数 schema / 配置生成 / 校验 / 权重探测 / 回填 / 导出汇总。

只做「提前拦截 + 生成文本」，运行时（队列、进程、GPU、日志、进度、历史）仍在
`webui/server.py` 里 —— 那部分已验证可用，拆出去只增加风险。

模块分工：

| 模块 | 职责 |
|---|---|
| `layers.py` | 层栈推导 + 层默认值折叠（唯一默认值来源） |
| `registries.py` | 下拉选项（注册表 / 磁盘缓存 / 静态清单三级） |
| `fields.py` | 字段声明（纯数据） |
| `schema.py` | `/api/schema`、`defaults_for`、字段自检 |
| `pylit.py` | Python 字面量渲染 |
| `config_builder.py` | `config.py` 生成 + diff + 生效值 |
| `checks.py` | 三级校验 + 组合规则 + 深校验 |
| `weights.py` | 权重形态探测（pipeline / Comfy 单文件或文件夹；只有 DiT 的目录只报问题） |
| `backfill.py` | 训练快照 -> 表单参数 |
| `outputs.py` | 导出清单汇总 + 复制到统一目录 |

**导入方式（重要）**：`webui/server.py` 是用脚本方式启动的
（`.venv\\Scripts\\python.exe webui\\server.py`），此时 `sys.path[0]` 是 `webui/`
而不是仓库根，所以这里是一个**顶层包 `panel`**，一律这样导入：

```python
from panel import config_builder, schema      # 对
from webui.panel import config_builder        # 错：会变成 webui.panel，两套模块对象
```

`webui/` 下没有 `__init__.py`（它不是包），所以 `webui.panel.*` 这种写法在有 `webui`
包的机器上会把同一份代码加载两次，`_CACHE` / `_FIELD_CACHE` 各存一份，schema_hash
就会对不上。测试从仓库根跑时用 `sys.path.insert(0, "webui")` 再 `import panel`。
"""

from __future__ import annotations

__all__ = [
    "backfill",
    "checks",
    "config_builder",
    "fields",
    "layers",
    "outputs",
    "pylit",
    "registries",
    "schema",
    "weights",
]
