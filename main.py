#!/usr/bin/env python3
"""入口。

⚠️ 这一层**只做一件事**：把 `src/` 放进 `sys.path`，然后把参数交给
`kvcache.cli`。它自己不含任何逻辑 —— 逻辑在包里，这样
「从工作区根跑」和「从项目目录跑」走的是同一份代码。

⚠️ 路径锚定在 `kvcache.config.PROJECT_ROOT`（`__file__` 往上三级），
不是 `cwd`。所以下面这一行用的是 `Path(__file__).resolve().parent`，
而不是 `os.getcwd()` —— 从工作区根执行
`python L7-kvcachefactory/main.py run` 时，`cwd` 是工作区根，
用它拼 `src/` 会找不到包。
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_SRC = _HERE / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from kvcache.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
