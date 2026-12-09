"""产物落盘：**唯一**写 `out/` 的地方。

⚠️ 三条硬规则：

1. **原子写**。先写 `.tmp` 再 `os.replace`。中断在半个文件上，
   下游 `json.loads` 会炸 —— 而那个错看起来像「产物坏了」，
   不像「上次运行被打断了」。本项目里 `out/` 是**唯一**的交付物，
   半个文件等于没有交付。

2. **确定性序列化**。键排序 + `allow_nan=False` + 固定缩进。
   「同一份配置跑两次产物逐位相同」是本项目的验收判据之一，
   而它会被 `dict` 插入顺序、浮点格式、NaN 一起破坏。

3. **不写 NaN / Infinity**。`json.dumps` 默认会把它们写成裸的
   `NaN` / `Infinity` —— 那不是合法 JSON。宁可在产生它的地方炸，
   也不要让它流进产物：产物一旦带上它，所有下游解析器都会炸，
   而错误信息会指向解析器，不指向源头。

⚠️ **报告里的每一个数字都必须来自这里写出的文件**，不许在
`report.py` 里现算一遍。同一条读数两处算法 ⇒ 迟早分叉，而分叉
在产物里看不出来（两个数都「看起来合理」）。`invariants.py`
里有一条用例专门比对「报告里的数」与「`out/` 里的数」。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

from .config import resolve


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_bytes(obj: Any) -> bytes:
    """稳定 JSON 字节串。`sort_keys` + 拒绝 NaN。"""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")


def fingerprint(obj: Any, n: int = 12) -> str:
    return sha256_bytes(canonical_bytes(obj))[:n]


def file_fingerprint(path: str | Path, n: int = 12) -> str:
    p = resolve(path)
    if not p.exists():
        return ""
    return sha256_bytes(p.read_bytes())[:n]


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_json(rel: str | Path, obj: Any) -> Path:
    """写 JSON（缩进 1，键排序）。返回绝对路径。"""
    p = resolve(rel)
    _atomic_write(p, json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                indent=1, allow_nan=False).encode("utf-8")
                  + b"\n")
    return p


def write_text(rel: str | Path, text: str) -> Path:
    p = resolve(rel)
    _atomic_write(p, text.encode("utf-8"))
    return p


def write_csv(rel: str | Path, rows: Iterable[dict[str, Any]],
              columns: Sequence[str]) -> Path:
    """写 CSV。**列顺序由调用方给定**，不从第一行的键推 ——
    推出来的列序会随数据变化，于是「同一份配置跑两次」产物不同。"""
    p = resolve(rel)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns),
                                extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _csv_cell(row.get(k, "")) for k in columns})
    os.replace(tmp, p)
    return p


def _csv_cell(value: Any) -> Any:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            raise ValueError(f"CSV 里不允许出现 {value!r}")
        return repr(value)
    if isinstance(value, (list, tuple)):
        return ";".join(str(v) for v in value)
    return value


def read_json(rel: str | Path) -> Any:
    return json.loads(resolve(rel).read_text(encoding="utf-8"))


def prune_out_dir(rel: str | Path, keep_suffixes: Sequence[str]) -> list[str]:
    """清掉 `out/` 里上次运行留下的、这次不会再写的文件。

    ⚠️ **只删已知扩展名**，不做通配删除。`out/` 里的文件**不在版本控制里**
    （本项目除 `README.md` 外都还没 `git add`），误删没有 `git checkout` 兜底；
    一个过宽的 glob（`*`）在路径写错时会安静地删掉别的东西。
    返回被删掉的相对路径列表，进血缘记录。

    ⚠️ **另外清掉名字以下划线开头的文件**（不管扩展名）。
    它们按约定是**临时文件**，永远不是产物。这条规则是被一次真翻车
    逼出来的：自检要往 `out/` 里写一个「必须让它红」的坏 JSON 探针
    （`_selftest_nan.json`），它由 `finally` 清理 —— 但如果进程在
    写完探针之后被打断（Ctrl-C / 崩溃），它就会**留到下一次运行**。
    而下一次运行的 `artifacts_are_strict_json` 是在 `run_all` 里跑的，
    **先于** `self_test`，于是它会看到这个残留并变红 ——
    也就是说：**一次运行会因为上一次的测试残留而红**。

    一个真读数被一个假原因触发，比不报还糟：它会逼着人去忽略那条判据。
    """
    root = resolve(rel)
    if not root.exists():
        return []
    removed: list[str] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.name.startswith("_"):
            p.unlink()          # 约定：下划线前缀 = 临时文件，不是产物
            removed.append(str(p.relative_to(root)))
            continue
        if p.suffix in keep_suffixes:
            continue
        p.unlink()
        removed.append(str(p.relative_to(root)))
    return removed


#: `out/` 里允许出现的扩展名。其余一律清掉。
OUT_SUFFIXES: tuple[str, ...] = (".json", ".csv", ".md", ".svg", ".txt")
