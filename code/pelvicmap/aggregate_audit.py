from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from .decision import drift_budget, net_benefit
from .followup import Association


@dataclass(frozen=True)
class ArithmeticCheck:
    source: str
    quantity: str
    printed: float
    calculated: float
    tolerance: float
    difference: float


def check(
    source: str, quantity: str, printed: float, calculated: float, tolerance: float
) -> ArithmeticCheck:
    if tolerance < 0 or not np.isfinite([printed, calculated, tolerance]).all():
        raise ValueError("Invalid aggregate audit operands")
    return ArithmeticCheck(
        source, quantity, printed, calculated, tolerance, calculated - printed
    )


def screening(data: dict[str, Any]) -> list[ArithmeticCheck]:
    result = []
    for cohort, flow in data.items():
        assessed = flow["screened"]
        removed = sum(flow["excluded"])
        result.append(check("Table 2", cohort, flow["analysed"], assessed - removed, 0))
    return result


def confusion(data: dict[str, Any]) -> list[ArithmeticCheck]:
    matrix = np.asarray(data["cells"], dtype=np.int64)
    result = []
    total = float(matrix.sum())
    result.append(check("Table S5", "named points", data["total"], total, 0))
    for i, n in enumerate(data["names"]):
        row = int(matrix[i].sum())
        col = int(matrix[:, i].sum())
        tp = int(matrix[i, i])
        result.extend(
            [
                check("Table S5", n + " reference total", data["row"][i], row, 0),
                check("Table S5", n + " prediction total", data["column"][i], col, 0),
                check(
                    "Tables 4 and S5",
                    n + " sensitivity",
                    data["sensitivity"][i],
                    tp / row,
                    0.0005,
                ),
                check("Tables 4 and S5", n + " PPV", data["ppv"][i], tp / col, 0.0005),
                check(
                    "Tables 4 and S5",
                    n + " F1",
                    data["f1"][i],
                    2 * tp / (row + col),
                    0.0005,
                ),
            ]
        )
    result.append(
        check(
            "Tables 4 and S5",
            "all points",
            data["all"],
            total + data["indeterminate"],
            0,
        )
    )
    return result


def operating(data: dict[str, Any]) -> list[ArithmeticCheck]:
    rows = []
    for cohort, point in data.items():
        pi, sens, spec = point["prevalence"], point["sensitivity"], point["specificity"]
        pos = pi * sens + (1 - pi) * (1 - spec)
        ppv = pi * sens / pos
        rows.append(
            check(
                "Tables 3, 6, 7, S13",
                cohort + " alerts per 100",
                point["alerts"],
                100 * pos,
                0.16,
            )
        )
        rows.append(
            check("Tables 3, 6, 7, S13", cohort + " PPV", point["ppv"], ppv, 0.002)
        )
    return rows


def ablation_gaps(records: list[dict[str, Any]]) -> list[ArithmeticCheck]:
    return [
        check(
            "Table S4",
            r["design"] + " shift gap pp",
            r["gap"],
            100 * (r["macro"] - r["cross"]),
            0.15,
        )
        for r in records
    ]


def benefits(data: dict[str, Any]) -> list[ArithmeticCheck]:
    result = []
    pi, pt = data["prevalence"], data["threshold"]
    for row in data["grid"]:
        estimate = net_benefit(row["sensitivity"], 1 - row["fpr"], pi, pt)
        result.append(
            check(
                "Table S8",
                f'net benefit at FPR {row["fpr"]}',
                row["net"],
                estimate,
                0.0015,
            )
        )
    result.append(
        check(
            "Table S8",
            "treat all",
            data["treat_all"],
            net_benefit(1.0, 0.0, pi, pt),
            0.0015,
        )
    )
    result.append(
        check(
            "Corollary 2",
            "false-positive drift",
            data["drift"],
            drift_budget(data["loss_budget"], pi, pt),
            0.0005,
        )
    )
    return result


def economics(data: dict[str, Any]) -> list[ArithmeticCheck]:
    relation = Association(
        Decimal(data["assessed"]),
        Decimal(data["unassessed"]),
        Decimal(data["unit_cost"]),
    )
    figures = relation.estimates()
    return [
        check(
            "Table S16",
            "repeat procedures per 1000",
            data["repeats"],
            float(figures["associated_repeat_difference"]),
            0.05,
        ),
        check(
            "Table S16",
            "associated cost difference",
            data["amount"],
            float(figures["associated_cost_difference_eur"]),
            0.5,
        ),
        check(
            "Table S16",
            "extra imaging per 100",
            data["venograms_per_100"],
            100 * data["imaging"] / data["visible"],
            0.05,
        ),
    ]


def audit(path: Path) -> dict[str, object]:
    with path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    checks = [
        *screening(data["screening"]),
        *confusion(data["confusion"]),
        *operating(data["operating"]),
        *ablation_gaps(data["sweep"]),
        *benefits(data["decision_curve"]),
        *economics(data["cost"]),
    ]
    discrepancies = sum(abs(c.difference) > c.tolerance + 1e-12 for c in checks)
    return {
        "comparisons": len(checks),
        "discrepancies": discrepancies,
        "items": [asdict(c) for c in checks],
    }
