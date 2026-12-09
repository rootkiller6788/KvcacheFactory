"""在不重跑 160 格矩阵的前提下，单独跑那 9 条**进程级**用例。

用法（从项目目录）：

    python diagnostics/check_artifacts.py

为什么要有它
------------
进程级用例盯的是「产物还站得住吗」，而它们的输入里有报告与图 ——
于是它们只能在 `run` 的第 11 步跑，也就是**在 160 格矩阵跑完之后**。
改一条用例就要等 4 分钟，而改一条用例往往要试五六次。

这个脚本把「矩阵」这一步跳过：它读 `out/` 里已有的产物，现算一份报告，
然后把报告与产物喂给 `invariants.run_artifact_cases`。
于是「改一条进程级用例」的反馈从 4 分钟变成 5 秒。

⚠️ 它**不能**代替 `run`：它不重新生成矩阵 / 四张表 / 前沿，
所以「矩阵这一层的读数」它一个都核不到。它只用来迭代**用例本身**。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.kvcache import config as C          # noqa: E402
from src.kvcache import invariants as INV    # noqa: E402
from src.kvcache import report as REP        # noqa: E402
from src.kvcache import visualize as VIS     # noqa: E402
from src.kvcache import pipeline as PIPE     # noqa: E402


def main() -> int:
    claims, sources, text = REP.build(None)
    cfg = json.loads((ROOT / "out/config.json").read_text(encoding="utf-8"))
    wlsum = json.loads((ROOT / "out/workload.json").read_text(encoding="utf-8"))
    abl = {"matrix": json.loads(
        (ROOT / "out/matrix.json").read_text(encoding="utf-8"))}
    abl.update(json.loads((ROOT / "out/ablation.json").read_text(
        encoding="utf-8")))
    figures = {name: rel for name, rel in VIS.FIGURES.items()}
    cases = INV.run_artifact_cases(
        {"cfg": cfg, "wlsum": wlsum, "abl": abl, "out": "out",
         "artifacts": dict(PIPE.ARTIFACTS),
         "claims": claims, "sources": sources,
         "figures": figures, "report": text})
    bad = 0
    for c in cases:
        print(("PASS " if c["passed"] else "FAIL "), c["name"])
        if not c["passed"]:
            bad += 1
            print("      ", c["detail"][:900].replace("\n", "\n       "))
    print(f"\n{len(cases) - bad}/{len(cases)} 通过")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
