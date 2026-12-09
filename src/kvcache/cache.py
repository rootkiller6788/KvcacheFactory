"""前缀缓存：**内容寻址**的块索引。

它回答的问题只有一个：「这个块键的内容，现在池子里有没有？」
答案是「有」时，返回**持有这份内容的页号**（可能在 GPU，也可能在 CPU）。

⚠️ 三个刻意设计，每一个都对应一类会静默失效的错：

1. **值是页号的集合，不是单个页号。**
   `sharing=off` 时同一份内容会被**复制**成多份，于是「这个键」对应多个页。
   只存一个页号的话，那一页被释放时索引就断了 —— 而**别的副本还在**。
   后果是缓存静默穿透：查不到 → 重算 → 收益凭空消失，且没有任何报错。

2. **只索引「算完的」块。** 半算完的块被查中，会把「还没算的 token」
   当成已算 —— 一个不会报错、只会让**结果错**的洞。所以 `add()` 只在
   `Sequence.computed_tokens` 覆盖到该块末尾时被调用。

3. **换出 / 换入时页号会变，索引必须跟着走（`move`）。** 忘了这一步的
   表现是：换出之后前缀缓存全失效，offload 越开收益越低 —— 而且看起来
   像「offload 本来就没用」，不像一个 bug。

`audit()` 把「两张表互为逆映射」变成一条能跑的判据。
"""

from __future__ import annotations


class PrefixCache:
    """`块键 → 页号集合`，以及反向的 `页号 → 块键`。"""

    __slots__ = ("_by_key", "_by_pid")

    def __init__(self) -> None:
        self._by_key: dict[str, set[int]] = {}
        self._by_pid: dict[int, str] = {}

    # ---- 维护 ----

    def add(self, key: str, pid: int) -> None:
        self._by_key.setdefault(key, set()).add(pid)
        self._by_pid[pid] = key

    def drop(self, pid: int) -> None:
        """页被回收 —— 索引里去掉它。**别的副本不受影响。**"""
        key = self._by_pid.pop(pid, None)
        if key is None:
            return
        bucket = self._by_key.get(key)
        if bucket is None:
            return
        bucket.discard(pid)
        if not bucket:
            del self._by_key[key]

    def move(self, pid: int, new_pid: int) -> None:
        """页号变了（换出 / 换入 / 迁移）—— 内容键不变，索引跟着走。"""
        key = self._by_pid.pop(pid, None)
        if key is None:
            return
        bucket = self._by_key.get(key)
        if bucket is None:  # 不该发生：两张表已经分叉
            self._by_pid[new_pid] = key
            self._by_key.setdefault(key, set()).add(new_pid)
            return
        bucket.discard(pid)
        bucket.add(new_pid)
        self._by_pid[new_pid] = key

    def rename(self, pid: int, key: str) -> None:
        """同一页换了内容键（同一个物理页被重新分配给另一个块）。"""
        self.drop(pid)
        self.add(key, pid)

    # ---- 查询 ----

    def get(self, key: str) -> int | None:
        """返回一个持有该内容的页号。

        ⚠️ `min()` 而不是「随便取一个」：集合的迭代顺序取决于插入历史，
        跨运行会变 ⇒ 同一份配置两次运行选到不同的页 ⇒ 产物不同。
        """
        bucket = self._by_key.get(key)
        if not bucket:
            return None
        return min(bucket)

    def pids_of(self, key: str) -> set[int]:
        return set(self._by_key.get(key, ()))

    def key_items(self):
        """`块键 → 页号集合` 的**只读**视图（不复制）。

        ⚠️ 给 `MemorySystem.audit` 用的：自检每一格跑一次，`keys()`
        会复制整张表的键集合，再对每个键 `pids_of()` 再复制一次集合。
        自检是**只读**的，不需要快照 —— 但调用方不许改返回值。
        """
        return self._by_key.items()

    def key_of(self, pid: int) -> str | None:
        return self._by_pid.get(pid)

    def keys(self) -> set[str]:
        return set(self._by_key)

    def __len__(self) -> int:
        return len(self._by_pid)

    def __contains__(self, key: object) -> bool:
        return key in self._by_key

    # ---- 自检 ----

    def audit(self) -> list[str]:
        """两张表必须互为逆映射。返回问题列表（空 = 一致）。

        ⚠️ 这条判据的价值全在「它什么时候会红」：任何一处 `drop` / `move`
        漏写，这里立刻报出来，而不是等到「命中率莫名其妙低了」。
        """
        problems: list[str] = []
        for key, bucket in self._by_key.items():
            if not bucket:
                problems.append(f"键 {key!r} 挂着空集合（应当被删掉）")
            for pid in bucket:
                back = self._by_pid.get(pid)
                if back != key:
                    problems.append(
                        f"页 {pid} 在键 {key!r} 下，但反向表说是 {back!r}")
        for pid, key in self._by_pid.items():
            if pid not in self._by_key.get(key, set()):
                problems.append(f"页 {pid} 在反向表里键为 {key!r}，但正向表里没有它")
        return problems
