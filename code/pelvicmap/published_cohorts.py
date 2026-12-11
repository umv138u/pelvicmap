from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from .anatomy import Source
from .storage import digest


def page_text(pdf: Path) -> list[str]:
    extract = subprocess.run(
        ["pdftotext", "-layout", str(pdf), "-"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [page for page in extract.stdout.split("\f") if page.strip()]


def table(page: str, caption: str, until: str | None = None) -> str:
    if page.count(caption) != 1:
        raise ValueError(f"Expected one caption for {caption.strip()}")
    section = page.split(caption, 1)[1]
    if until is not None:
        if until not in section:
            raise ValueError("Unexpected end of manuscript table")
        section = section.split(until, 1)[0]
    return section


def row_values(section: str, label: str, width: int) -> list[str]:
    pattern = re.compile(r"^\s*" + re.escape(label) + r"\s+(?=\d)(.+)$")
    rows = [
        match.group(1)
        for line in section.splitlines()
        if (match := pattern.match(line))
    ]
    if len(rows) != 1:
        raise ValueError(f"Expected one numeric row for {label}")
    raw = rows[0].replace("(IV)", "").replace(",", "")
    values = re.findall(r"\d+(?:\.\d+)?", raw)
    if len(values) != width:
        raise ValueError(f"Unexpected number of values for {label}")
    return values


def extract_cohorts(pdf: Path) -> dict[str, Any]:
    pages = page_text(pdf)
    title = "Before the first ablation mapping the pelvic source of atypical lower-limb varicosities"
    if len(pages) < 37 or title not in " ".join(pages[0].split()):
        raise ValueError("Expected the pelvic source mapping manuscript")
    baseline = table(pages[4], "Table 1 Cohort composition", "Sites are identified")
    flow = table(pages[4], "Table 2 Screening and exclusion", "The prospective column")
    labels = ("Development", "Independent", "Prospective")
    counts = {
        key: [int(v) for v in row_values(flow, label, 3)]
        for key, label in {
            "screened": "Limbs assessed for eligibility",
            "incomplete_protocol": "Incomplete acquisition protocol",
            "non_diagnostic": "Non-diagnostic study",
            "records_unavailable": "Records unavailable",
            "prior_pelvic_intervention": "Prior pelvic vein intervention",
            "analysed": "Analysed",
        }.items()
    }
    cohorts = {}
    for i, (source, label) in enumerate(zip(Source, labels, strict=True)):
        row = row_values(baseline, label, 10)
        sites, regions, patients, limbs, age, q25, q75 = map(int, row[:7])
        populations = {name: values[i] for name, values in counts.items()}
        excluded = sum(
            populations[k]
            for k in (
                "incomplete_protocol",
                "non_diagnostic",
                "records_unavailable",
                "prior_pelvic_intervention",
            )
        )
        if (
            limbs != populations["analysed"]
            or limbs + excluded != populations["screened"]
        ):
            raise ValueError("Tables 1 and 2 disagree on a cohort denominator")
        cohorts[source.value] = {
            "sites": sites,
            "regions": regions,
            "patients": patients,
            "limbs": limbs,
            "age_median": age,
            "age_iqr": [q25, q75],
            "female_percent": float(row[7]),
            "point_positive_limb_percent": float(row[8]),
            "prior_ablation_percent": float(row[9]),
            "screening_flow": populations,
        }

    site_table = table(pages[36], "Table S9 Site-level detail", "Site W is the smaller")
    external = {}
    for site in ("V", "W", "Pooled"):
        site_row = row_values(site_table, site, 6)
        external[site] = {
            "limbs": int(site_row[0]),
            "escape_points_as_labelled": int(site_row[1]),
        }
    protocols = table(pages[36], "Table S10 Robustness", "These four classes")
    acquisition_classes = {
        label: int(row_values(protocols, label, 4)[0])
        for label in (
            "Cart-based duplex with CT venography",
            "Handheld duplex with CT venography",
            "Cart-based duplex with MR venography",
            "Handheld duplex without cross-sectional imaging",
        )
    }
    temporal = table(pages[36], "Table S11 Temporal stability", "The slope is stable")
    periods = {
        label: int(row_values(temporal, label, 4)[0])
        for label in ("2016–2018", "2019–2021", "2022–2024")
    }
    prospective = table(
        pages[36], "Table S12 Prospective performance", "Site C carries"
    )
    normalized = "\n".join(" ".join(line.split()) for line in prospective.splitlines())
    site_phase = {
        site: {
            phase: int(row_values(normalized, f"{site} {phase}", 4)[0])
            for phase in ("silent", "visible")
        }
        for site in ("A", "B", "C")
    }
    if (
        sum(acquisition_classes.values()) != cohorts["development"]["limbs"]
        or sum(periods.values()) != cohorts["development"]["limbs"]
    ):
        raise ValueError("Development strata do not reconcile with Table 1")
    if (
        external["V"]["limbs"] + external["W"]["limbs"] != external["Pooled"]["limbs"]
        or external["Pooled"]["limbs"] != cohorts["external"]["limbs"]
    ):
        raise ValueError("Independent site totals do not reconcile")
    if (
        sum(sum(v.values()) for v in site_phase.values())
        != cohorts["prospective"]["limbs"]
    ):
        raise ValueError("Prospective site-phase totals do not reconcile")
    return {
        "kind": "published_aggregate_counts",
        "manuscript": title,
        "pdf_sha256": digest(pdf),
        "source_tables": {
            "cohorts": "Tables 1–2, page 5",
            "external_sites": "Table S9, page 37",
            "development_protocols": "Table S10, page 37",
            "development_periods": "Table S11, page 37",
            "prospective_site_phase": "Table S12, page 37",
        },
        "cohorts": cohorts,
        "external_sites": external,
        "development_protocols": acquisition_classes,
        "development_periods": periods,
        "prospective_site_phase": site_phase,
    }
