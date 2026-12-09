"""KVCacheFactory —— 把 KV Cache 当**动态内存管理系统**来研究。

与 OS 虚拟内存同构：分页 ≈ paging，前缀缓存 ≈ 内容寻址的共享页，
淘汰 ≈ page replacement，换出 ≈ swap，抖动 ≈ thrashing。

五种机制（`paged` / `prefix` / `sharing` / `eviction` / `offload`）的
2^5 = 32 个组合 × 5 档显存压力 = **160 格机制消融矩阵**，每格真跑一遍。

⚠️ 全部读数来自**解析代价模型 + 离散事件模拟**，不是真实执行。
这条口径要一直写到报告里（`report.py` 的 `metric_scope`）。
"""

from __future__ import annotations

__version__ = "0.1.0"

#: 只导出配置入口，其余模块按需 import —— 让 `import kvcache` 不拉起
#: 整条流水线（CLI 的 `--help` 也会因此快一点，且不会有意外的副作用）。
from . import config  # noqa: F401

__all__ = ["config", "__version__"]
