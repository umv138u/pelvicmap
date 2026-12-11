from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import torch

from .aggregate_audit import audit
from .anatomy import Source
from .case_mix import CaseMix, sensitivity_sets, site_spread
from .cohort import composition, objects, read_cohort
from .decision import decision_curve
from .design import Design
from .discrimination import Counts
from .experiments import evaluate_locked, run_folds
from .followup import followup_report
from .prospective import (
    AlertHarm,
    FalseAlert,
    Miss,
    MissHarm,
    ObservationWindow,
    safety_register,
)
from .reader_study import ReaderPanel
from .scorecards import Series, partitions
from .storage import write_json
from .surveillance import Review


def arguments() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pelvicmap",
        description="Pelvic territory training and retrospective analysis",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    cohort = commands.add_parser(
        "cohort", help="Count confirmed points and eligible study units"
    )
    cohort.add_argument("manifest", type=Path)
    cohort.add_argument(
        "--reference",
        type=Path,
        help="Compare a screening register with the published cohort counts",
    )
    published = commands.add_parser(
        "paper-cohorts", help="Extract cohort denominators directly from the manuscript"
    )
    published.add_argument("pdf", type=Path)
    train = commands.add_parser("train", help="Fit patient-grouped development folds")
    frozen = commands.add_parser(
        "frozen-study", help="Measure performance on a labelled independent cohort"
    )
    for command in (train, frozen):
        command.add_argument("manifest", type=Path)
        command.add_argument(
            "--design", type=Path, default=Path("research-design.toml")
        )
        command.add_argument("--variant", default="full")
        command.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    train.add_argument("--fold", type=int, action="append")
    train.add_argument("--fold-register", type=Path)
    train.add_argument("--adapted-venogram", type=Path)
    train.add_argument("--run", type=Path, required=True)
    train.add_argument("--resume", action="store_true")
    train.add_argument(
        "--distributed",
        action="store_true",
        help="Use a CPU process group launched by torchrun",
    )
    frozen.add_argument("--selected", type=Path, required=True)
    frozen.add_argument("--score-table", type=Path)
    frozen.add_argument("--source", choices=("external", "prospective"), required=True)
    diagnostic = commands.add_parser(
        "expert-usage",
        help="Measure expert selection, discarded mass and collapse by observation mask",
    )
    diagnostic.add_argument("manifest", type=Path)
    diagnostic.add_argument("--design", type=Path, default=Path("research-design.toml"))
    diagnostic.add_argument("--variant", default="full")
    diagnostic.add_argument("--selected", type=Path, required=True)
    selective = commands.add_parser(
        "selective",
        help="Evaluate observed error rates across attainable coverage levels",
    )
    selective.add_argument("scores", type=Path)
    selective.add_argument("--flag-cut", type=float, required=True)
    resources = commands.add_parser(
        "reader-cost", help="Measure parameters and kernel work for an observed mask"
    )
    resources.add_argument("manifest", type=Path)
    resources.add_argument("--design", type=Path, default=Path("research-design.toml"))
    resources.add_argument("--index", type=int, default=0)
    metric = commands.add_parser(
        "territories", help="Measure named-point and limb-level agreement"
    )
    metric.add_argument("scores", type=Path)
    metric.add_argument("--paired", type=Path)
    metric.add_argument("--resamples", type=int, default=2000)
    mix = commands.add_parser(
        "case-mix", help="Measure acquisition availability and subgroup performance"
    )
    mix.add_argument("scores", type=Path)
    mix.add_argument("baseline", type=Path)
    mix.add_argument("--age-edge", action="append", type=int, required=True)
    mix.add_argument("--prospective-site", action="append", default=[])
    decision = commands.add_parser(
        "benefit", help="Estimate the binormal decision curve from binary outcomes"
    )
    decision.add_argument("scores", type=Path)
    decision.add_argument(
        "--standard-cells",
        nargs=4,
        metavar=("TP", "FP", "TN", "FN"),
        type=int,
        required=True,
    )
    decision.add_argument("--prevalence", type=float, required=True)
    observed = commands.add_parser(
        "service-study", help="Audit recorded phase-specific outcomes"
    )
    observed.add_argument("events", type=Path)
    observed.add_argument("--misses", type=Path)
    observed.add_argument("--false-alerts", type=Path)
    monitoring = commands.add_parser(
        "time-windows", help="Audit completed readings by month and two-week interval"
    )
    monitoring.add_argument("events", type=Path)
    monitoring.add_argument("scores", type=Path)
    monitoring.add_argument("--start", type=date.fromisoformat, required=True)
    monitoring.add_argument("--through", type=date.fromisoformat, required=True)
    consensus = commands.add_parser(
        "panel", help="Audit reference adjudication and reader agreement"
    )
    consensus.add_argument("decisions", type=Path)
    challenge = commands.add_parser(
        "challenge", help="Retrain with a site, protocol or period held out"
    )
    challenge.add_argument("manifest", type=Path)
    challenge.add_argument("axis", choices=("period", "site", "protocol"))
    challenge.add_argument("value")
    challenge.add_argument("--design", type=Path, default=Path("research-design.toml"))
    challenge.add_argument("--variant", default="full")
    challenge.add_argument("--run", type=Path, required=True)
    challenge.add_argument("--adapted-venogram", type=Path)
    challenge.add_argument("--resume", action="store_true")
    transport = commands.add_parser(
        "cohort-gap", help="Compare independent populations at the frozen threshold"
    )
    for source in Source:
        transport.add_argument(source.value, type=Path)
    transport.add_argument("--resamples", type=int, default=2000)
    readers = commands.add_parser(
        "paired-readings", help="Analyse pre-map and post-map reader decisions"
    )
    readers.add_argument("pairs", type=Path)
    readers.add_argument("--resamples", type=int, default=2000)
    costs = commands.add_parser(
        "follow-up", help="Compare follow-up in the two assessment groups"
    )
    costs.add_argument("outcomes", type=Path)
    costs.add_argument("--repeat-eur", type=Decimal, default=Decimal("2340"))
    aggregate = commands.add_parser(
        "paper-arithmetic", help="Cross-check published counts, margins and costs"
    )
    aggregate.add_argument("aggregates", type=Path)
    for sub in commands.choices.values():
        sub.add_argument("--output", type=Path, required=True)
    return parser


def run(args: argparse.Namespace) -> dict[str, Any]:
    cmd = args.command
    if cmd == "paper-cohorts":
        from .published_cohorts import extract_cohorts

        return extract_cohorts(args.pdf)
    if cmd == "cohort":
        if args.manifest.is_dir():
            from .registers import load_extract

            extract = load_extract(args.manifest)
            report = extract.summary()
            if args.reference:
                import json

                report["published_comparison"] = extract.comparison(
                    json.loads(args.reference.read_text()), report
                )
            return report
        if args.reference:
            raise ValueError("The published flow comparison needs a screening register")
        rows = read_cohort(args.manifest)
        return {s.value: composition(r for r in rows if r.source == s) for s in Source}
    if cmd in {"train", "frozen-study"}:
        design = Design.load(args.design).variant(args.variant)
        rows = read_cohort(args.manifest)
        device = torch.device(args.device)
        if cmd == "train":
            folds = args.fold or list(range(design.training.folds))
            register = args.fold_register
            if (
                register is None
                and args.manifest.is_dir()
                and (args.manifest / "folds.jsonl").is_file()
            ):
                register = args.manifest / "folds.jsonl"
            pooled = run_folds(
                rows,
                design,
                folds,
                args.run,
                device,
                register,
                args.adapted_venogram,
                args.resume,
            )
            summary = pooled.summarize()
            summary["fold_assignment"] = (
                "supplied patient register"
                if register is not None
                else "patient-grouped allocation"
            )
            return summary
        subset = tuple(r for r in rows if r.source.value == args.source)
        evaluation = evaluate_locked(subset, design, args.selected, device)
        if args.score_table:
            from .storage import write_text

            write_text(args.score_table, evaluation.lines())
        return evaluation.summarize()
    if cmd == "expert-usage":
        from .experiments import locked_reader
        from .routing_audit import audit_routing

        design = Design.load(args.design).variant(args.variant)
        device = torch.device("cpu")
        model, batches, _ = locked_reader(
            read_cohort(args.manifest), design, args.selected, device
        )
        return audit_routing(model, batches, device)
    if cmd == "selective":
        from .selective_audit import (
            empirical_risk_coverage,
            integrated_selective_risk,
            learned_flag_report,
        )

        series = Series.read(args.scores)
        points = empirical_risk_coverage(series)
        return {
            **learned_flag_report(series, args.flag_cut),
            "coverage_curve": [asdict(p) for p in points],
            "binary_area_under_risk_coverage": integrated_selective_risk(points),
        }
    if cmd == "reader-cost":
        from .acquisition import Examination, read_exam
        from .mixture import PelvicMap
        from .resource_counts import profile

        design = Design.load(args.design)
        rows = read_cohort(args.manifest)
        if not 0 <= args.index < len(rows):
            raise ValueError("Examination index outside manifest")
        exam = read_exam(rows[args.index].archive, design.grid)
        batch = Examination(*(v.unsqueeze(0) for v in (*exam.inputs(), exam.present)))
        return profile(PelvicMap(design), batch).report()
    if cmd == "territories":
        series = Series.read(args.scores)
        report = series.summarize()
        from .endpoint_intervals import EndpointFamily

        report["patient_clustered"] = series.interval(args.resamples)
        report["patient_clustered_operating_measures"] = EndpointFamily(
            series, 0.31
        ).intervals(args.resamples)
        report["strata"] = partitions(series)
        report["site_variation"] = site_spread(series)
        if args.paired:
            from .transport import stratified_paired

            paired = Series.read(args.paired)
            report["paired"] = series.compare(paired, args.resamples)
            report["paired_by_site"] = stratified_paired(
                series, paired, lambda c: c.site, args.resamples
            )
            report["paired_by_protocol"] = stratified_paired(
                series, paired, lambda c: c.protocol, args.resamples
            )
        return report
    if cmd == "case-mix":
        series = Series.read(args.scores)
        study = CaseMix.read(series, args.baseline)
        return {
            "baseline": study.describe(),
            "subgroups": {
                k: s.summarize() for k, s in study.subsets(args.age_edge).items()
            },
            "sensitivity": {
                k: s.summarize()
                for k, s in sensitivity_sets(series, set(args.prospective_site)).items()
            },
        }
    if cmd == "benefit":
        series = Series.read(args.scores)
        if min(args.standard_cells) < 0:
            raise ValueError("Standard-care counts cannot be negative")
        return {
            "net_benefit": decision_curve(
                series.positive,
                series.presence,
                [0.05, 0.10, 0.15, 0.20, 0.24, 0.30, 0.40],
                args.prevalence,
                Counts(*args.standard_cells),
            )
        }
    if cmd == "service-study":
        window = ObservationWindow.read(args.events)
        report = window.summarize()
        if bool(args.misses) != bool(args.false_alerts):
            raise ValueError("Safety requires both adjudicated registers")
        if args.misses:
            misses = [
                Miss(
                    str(r["limb"]),
                    str(r["point"]),
                    None if r["territory"] is None else str(r["territory"]),
                    MissHarm(r["harm"]),
                )
                for r in objects(args.misses)
            ]
            false_alerts = [
                FalseAlert(str(r["limb"]), AlertHarm(r["harm"]))
                for r in objects(args.false_alerts)
            ]
            report["harm"] = safety_register(window, misses, false_alerts)
        return report
    if cmd == "time-windows":
        review = Review(ObservationWindow.read(args.events), Series.read(args.scores))
        result: dict[str, Any] = {}
        if args.start > args.through or args.start.day != 1:
            raise ValueError(
                "Choose an initial month boundary and an inclusive final day"
            )
        for site in [None, *sorted({e.site for e in review.events.events})]:
            result["pooled" if site is None else "site/" + site] = {
                "months": [
                    asdict(r) for r in review.monthly(args.start, args.through, site)
                ],
                "two_week": [
                    {**asdict(r), **r.boundary()}
                    for r in review.rolling(args.start, args.through, site)
                ],
            }
        for group in result.values():
            for windows in group.values():
                for entry in windows:
                    entry["start"] = entry["start"].isoformat()
                    entry["through"] = entry["through"].isoformat()
        return result
    if cmd == "panel":
        from .adjudication import ReferenceAudit

        return ReferenceAudit.read(args.decisions).report()
    if cmd == "challenge":
        from .transport import train_challenge

        design = Design.load(args.design).variant(args.variant)
        return train_challenge(
            read_cohort(args.manifest),
            args.axis,
            args.value,
            design,
            args.run,
            torch.device("cpu"),
            args.adapted_venogram,
            args.resume,
        )
    if cmd == "cohort-gap":
        from .transport import cohort_transport

        return cohort_transport(
            Series.read(args.development),
            Series.read(args.external),
            Series.read(args.prospective),
            args.resamples,
        )
    if cmd == "paired-readings":
        panel = ReaderPanel.read(args.pairs)
        return {
            **panel.summary(),
            "paired_area_contrast": panel.area_difference(args.resamples),
        }
    if cmd == "follow-up":
        return followup_report(args.outcomes, args.repeat_eur)
    if cmd == "paper-arithmetic":
        return audit(args.aggregates)
    raise ValueError("Unknown study operation")


def main(argv: Sequence[str] | None = None) -> None:
    parser = arguments()
    args = parser.parse_args(argv)
    try:
        from .replicas import distributed_study, writer_rank

        distributed = getattr(args, "distributed", False)
        if distributed and args.device != "cpu":
            raise ValueError("Distributed training uses CPU replicas")
        with distributed_study(distributed):
            summary = run(args)
            if writer_rank():
                write_json(args.output, summary)
    except (ValueError, KeyError, ArithmeticError) as exc:
        parser.exit(2, f"{exc}\n")


if __name__ == "__main__":
    main()
