"""
Insight prioritisation: detect patterns, score impact, optional Ollama policy briefs.
Preprocessing (NDA, HarmScore, etc.) is expected to be done via build_derived_fields().
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, pointbiserialr, spearmanr

MIN_N = 40
MAX_INSIGHTS = 10
MIN_EFFECT = 0.08


@dataclass
class PrioritisedInsight:
    title: str
    raw_description: str
    impact_score: float
    impact_level: str
    involved_variables: list[str]
    p_value: float | None = None
    test_name: str = ""
    llm_brief: str | None = None
    effect_norm: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


def _sig_score(p: float | None) -> float:
    if p is None or not math.isfinite(p):
        return 0.5
    if p < 0.01:
        return 1.0
    if p < 0.05:
        return 0.7
    return 0.3


def _relevance(involved: list[str]) -> float:
    s = " ".join(involved).lower()
    if "nda" in s:
        return 1.0
    if any(
        x in s
        for x in (
            "harm",
            "report",
            "didnot",
            "noreport",
            "reporting",
            "severity",
            "sector",
        )
    ):
        return 0.8
    return 0.5


def _impact(
    effect_norm: float, p: float | None, involved: list[str]
) -> float:
    """
    Weighted blend (0–1) so policy tiers (0.75 / 0.6 / 0.4) are usable.
    (Product of partial weights would be vanishingly small; spec intent is a composite score.)
    """
    e = max(0.0, min(1.0, effect_norm))
    return 0.5 * e + 0.3 * _sig_score(p) + 0.2 * _relevance(involved)


def _level(score: float) -> str:
    if score >= 0.75:
        return "Critical"
    if score >= 0.6:
        return "High"
    if score >= 0.4:
        return "Medium"
    return "Low"


def _rel_pct_vs_baseline(group_val: float, baseline: float) -> str:
    """% difference: (group − baseline) / baseline; for harm rates etc."""
    if not (np.isfinite(group_val) and np.isfinite(baseline)) or abs(baseline) < 1e-12:
        return "n/a"
    return f"{100.0 * (group_val - baseline) / baseline:+.1f}%"


def _cramers_v(table: np.ndarray) -> float:
    t = np.asarray(table, dtype=float)
    chi2, p, _dof, ex = chi2_contingency(t)
    n = float(np.sum(t))
    if n <= 0 or not np.isfinite(chi2) or chi2 <= 0:
        return 0.0
    r, k = t.shape
    return float(np.sqrt(chi2 / (n * min(max(r - 1, 1), max(k - 1, 1)))))


def discover_prioritised_insights(df: pd.DataFrame) -> list[PrioritisedInsight]:
    """
    Build scored insights (max MAX_INSIGHTS), dropping weak/trivial items.
    Expects NDA, HarmScore, SeverityScore, DidNotReport, ReportedToEmployer, IsNoReport.
    """
    out: list[PrioritisedInsight] = []
    n = len(df)
    if n < MIN_N:
        return out

    nda_i = (
        df["NDA"].astype(int).to_numpy()
        if "NDA" in df.columns
        else None
    )
    if nda_i is None:
        return out

    # 1) NDA × HarmScore
    if "HarmScore" in df.columns:
        try:
            r, p = pointbiserialr(nda_i, df["HarmScore"].astype(float).to_numpy())
        except (ValueError, TypeError):
            r, p = np.nan, 1.0
        if np.isfinite(r) and np.isfinite(p) and abs(r) >= MIN_EFFECT:
            inv = ["NDA", "HarmScore", "point_biserial_r"]
            en = min(1.0, abs(r))
            sc = _impact(en, float(p), inv)
            ohm = float(df["HarmScore"].mean())
            m_nda = float(df.loc[df["NDA"] == True, "HarmScore"].mean())
            m_non = float(df.loc[df["NDA"] == False, "HarmScore"].mean())
            rvd = _rel_pct_vs_baseline(m_nda, ohm)
            rvg = _rel_pct_vs_baseline(m_nda, m_non)
            out.append(
                PrioritisedInsight(
                    title="People with an NDA report higher work-related harm on average in this sample",
                    raw_description=(
                        f"There is a statistical **link** between having an NDA and the self-reported harm score "
                        f"(how strongly the two line up: r ≈ {r:.3f}; **rough p-value** ≈ {p:.4f}, meaning how unlikely "
                        f"this pattern would be if there were no real link; n = {n} people). "
                        f"Average harm score (0 = none, 5 = every harm type): with an NDA {m_nda:.2f}, without {m_non:.2f}, "
                        f"across everyone {ohm:.2f}. Compared with the whole sample: {rvd}; compared with people without an NDA: {rvg}. "
                        "This is an **association only**—it does **not** prove that NDAs caused the harm."
                    ),
                    impact_score=sc,
                    impact_level=_level(sc),
                    involved_variables=inv,
                    p_value=float(p) if p < 0.1 else None,
                    test_name="Statistical link: NDA and harm score",
                    effect_norm=en,
                )
            )

    # 2) NDA × DidNotReport
    if "DidNotReport" in df.columns:
        try:
            r, p = pointbiserialr(nda_i, df["DidNotReport"].astype(int).to_numpy())
        except (ValueError, TypeError):
            r, p = np.nan, 1.0
        if np.isfinite(r) and np.isfinite(p) and abs(r) >= MIN_EFFECT:
            inv = ["NDA", "DidNotReport", "not_reporting_barriers"]
            en = min(1.0, abs(r))
            sc = _impact(en, float(p), inv)
            p_all = float(df["DidNotReport"].astype(int).mean())
            p_nda = float(df.loc[df["NDA"] == True, "DidNotReport"].astype(int).mean())
            p_non = float(df.loc[df["NDA"] == False, "DidNotReport"].astype(int).mean())
            out.append(
                PrioritisedInsight(
                    title="NDA and ticking at least one ‘reason I didn’t report’ tend to appear together in this data",
                    raw_description=(
                        f"**Link** between NDA and having any not-reporting reason selected (r ≈ {r:.3f}; **rough p** ≈ {p:.4f}). "
                        f"Share of people who ticked a barrier: with an NDA {100*p_nda:.1f}%, without {100*p_non:.1f}%, across everyone {100*p_all:.1f}%. "
                        f"Change vs whole sample: {_rel_pct_vs_baseline(p_nda, p_all)}; vs people without an NDA: {_rel_pct_vs_baseline(p_nda, p_non)}. "
                        "Association, not cause."
                    ),
                    impact_score=sc,
                    impact_level=_level(sc),
                    involved_variables=inv,
                    p_value=float(p) if p < 0.1 else None,
                    test_name="Statistical link: NDA and not-reporting reasons",
                    effect_norm=en,
                )
            )

    # 3) NDA × SeverityScore
    if "SeverityScore" in df.columns:
        try:
            r, p = pointbiserialr(nda_i, df["SeverityScore"].astype(float).to_numpy())
        except (ValueError, TypeError):
            r, p = np.nan, 1.0
        if np.isfinite(r) and np.isfinite(p) and abs(r) >= MIN_EFFECT:
            inv = ["NDA", "SeverityScore", "abuse_type_flags"]
            en = min(1.0, abs(r))
            sc = _impact(en, float(p), inv)
            ms = float(df["SeverityScore"].mean())
            s1 = float(df.loc[df["NDA"] == True, "SeverityScore"].mean())
            s0 = float(df.loc[df["NDA"] == False, "SeverityScore"].mean())
            out.append(
                PrioritisedInsight(
                    title="Heavier treatment, discrimination, or harassment (more item types ticked) lines up with having an NDA",
                    raw_description=(
                        f"**Link** with NDA (r ≈ {r:.3f}; **rough p** ≈ {p:.4f}). “Severity” here means how many of the treatment / "
                        f"discrimination / harassment item types are ticked. Average of that count: with an NDA {s1:.2f}, without {s0:.2f}, across everyone {ms:.2f}. "
                        f"Change vs whole sample: {_rel_pct_vs_baseline(s1, ms)}; vs people without an NDA: {_rel_pct_vs_baseline(s1, s0)}. Association only."
                    ),
                    impact_score=sc,
                    impact_level=_level(sc),
                    involved_variables=inv,
                    p_value=float(p) if p < 0.1 else None,
                    test_name="Statistical link: NDA and severity (count of experience types)",
                    effect_norm=en,
                )
            )

    # 4) Spearman: Harm × Severity
    if "HarmScore" in df.columns and "SeverityScore" in df.columns:
        try:
            r, p = spearmanr(
                df["HarmScore"],
                df["SeverityScore"],
                nan_policy="omit",
            )
        except (ValueError, TypeError):
            r, p = np.nan, 1.0
        if np.isfinite(r) and np.isfinite(p) and abs(r) >= MIN_EFFECT + 0.02:
            inv = ["HarmScore", "SeverityScore", "Spearman"]
            en = min(1.0, abs(r))
            sc = _impact(
                en,
                float(p),
                inv,  # relevance 0.8 (harm+severity, no NDA in name)
            )
            mh = float(df["HarmScore"].mean())
            ms2 = float(df["SeverityScore"].mean())
            out.append(
                PrioritisedInsight(
                    title="A heavier mix of treatment, discrimination, or harassment is linked to higher self-reported harm",
                    raw_description=(
                        f"**Rank-based link** between harm score and the severity count (ρ ≈ {r:.3f}; **rough p** ≈ {p:.4f}—i.e. when one is high, the other tends to be high, without assuming exact scales). "
                        f"For context only: average harm {mh:.2f} (0–5) and average severity count {ms2:.2f} in the whole sample. **Association, not cause.**"
                    ),
                    impact_score=sc,
                    impact_level=_level(sc),
                    involved_variables=inv,
                    p_value=float(p) if p < 0.1 else None,
                    test_name="Statistical link: harm score and severity count",
                    effect_norm=en,
                )
            )

    # 5) Categorical: Gender (or first valid) vs NDA
    for gcol in ("Gender", "Ethnicity", "Religion"):
        if gcol not in df.columns:
            continue
        vc = df[gcol].fillna("Not stated").astype(str).str.strip()
        if vc.nunique() < 2 or vc.nunique() > 18:
            continue
        table = pd.crosstab(vc, df["NDA"])
        if table.shape[0] < 2 or table.shape[1] < 2:
            continue
        _chi, p, _d, ex = chi2_contingency(table)
        if (ex < 5).any():
            continue
        v = _cramers_v(table.to_numpy().astype(float))
        if p >= 0.05 or v < 0.12:
            break
        inv = ["NDA", gcol, "Cramers_V"]
        en = min(1.0, v)
        sc = _impact(en, float(p), inv)
        out.append(
            PrioritisedInsight(
                title=f"Who has an NDA is not the same across {gcol} groups in this data",
                raw_description=(
                    f"A standard table test suggests the split of NDAs is **unlikely** to be purely random here "
                    f"(**rough p** ≈ {p:.4f}; **strength of link** Cramér’s V ≈ {v:.2f}, on a 0–1 scale). "
                    f"This is **association**, not proof of *why*; job type or sector mixed with {gcol} can matter."
                ),
                impact_score=sc,
                impact_level=_level(sc),
                involved_variables=inv,
                p_value=float(p),
                test_name=f"Table test: NDA and {gcol}",
                effect_norm=en,
            )
        )
        break

    # 6) Sector: top NDA-rate z (up to 2 sectors)
    if "Sector" in df.columns and "NDA" in df.columns:
        g = (
            df.groupby("Sector", dropna=False, sort=False)
            .agg(n=("Sector", "size"), nda=("NDA", "mean"))
        )
        g = g[g["n"] >= 15]
        if len(g) >= 4:
            s = g["nda"] * 100.0
            mu, sd = float(s.mean()), float(s.std()) or 1.0
            if sd > 1e-6:
                g = g.assign(z=(s - mu) / sd)
                gsort = g.sort_values("z", ascending=False)
                for rank in range(min(2, len(gsort))):
                    top = gsort.iloc[rank]
                    if float(top["z"]) < 1.2:
                        break
                    z0 = float(top["z"])
                    p_oneside = 1.0 - 0.5 * (1.0 + math.erf(z0 / math.sqrt(2)))
                    p = min(1.0, 2.0 * p_oneside * max(1, len(g) - 1) * 0.1)
                    p = max(1e-4, p)
                    en = min(1.0, (z0 - 0.8) / 2.0)
                    inv = ["NDA", "Sector", "z_score"]
                    sc = _impact(en, p, inv)
                    lab = f" (second of two sectors highlighted by this test)" if rank else ""
                    out.append(
                        PrioritisedInsight(
                            title=f"“{str(top.name)[:45]}” stands out: a higher than typical share of people with an NDA{lab}",
                            raw_description=(
                                f"About **{float(top['nda'])*100:.1f}%** of people in this sector have an NDA, in a sample of **{int(top['n'])}** people. "
                                f"That’s **{z0:.1f}** “typical steps” (standard deviations) **above the average** NDA share across all sectors in this file—an **exploratory** check, "
                                f"**not** adjusted for the fact that many sectors are compared at once (so take it as a **pointer**, not a proof)."
                            ),
                            impact_score=sc,
                            impact_level=_level(sc),
                            involved_variables=inv,
                            p_value=None,
                            test_name="Sector NDA share vs all-sector average (exploratory)",
                            effect_norm=en,
                        )
                    )

    # 6b) Chi²: NDA × self-reported mental health impact
    if "Impact_MentalHealth" in df.columns and "NDA" in df.columns:
        t = pd.crosstab(df["NDA"], df["Impact_MentalHealth"])
        if t.size >= 4 and t.shape[0] >= 2 and t.shape[1] >= 2:
            _chi, p, _d, ex = chi2_contingency(t)
            if (ex >= 5).all() and p < 0.10 and np.isfinite(p):
                v = _cramers_v(t.to_numpy().astype(float))
                if v >= 0.04:
                    inv = ["NDA", "Impact_MentalHealth", "Cramers_V"]
                    en = min(1.0, 2.0 * v)
                    sc = _impact(en, float(p), inv)
                    out.append(
                        PrioritisedInsight(
                            title="Reporting mental health impact from work differs for people with and without an NDA",
                            raw_description=(
                                f"A table test for NDA (yes/no) against self-reported mental health impact: **rough p** ≈ {p:.4f}; "
                                f"**strength of link** (Cramér’s V) ≈ {v:.2f} (0 = no link, 1 = as strong as it gets). "
                                "This is an **association**—it does **not** prove that NDAs **caused** a health effect."
                            ),
                            impact_score=sc,
                            impact_level=_level(sc),
                            involved_variables=inv,
                            p_value=float(p),
                            test_name="Table test: NDA and mental health impact",
                            effect_norm=en,
                        )
                    )

    # 6c) Chi²: ReportingType × NDA
    if "ReportingType" in df.columns and "NDA" in df.columns:
        t2 = pd.crosstab(df["ReportingType"], df["NDA"])
        if t2.size >= 4 and t2.min().min() >= 5:
            _c2, p2, _d2, ex2 = chi2_contingency(t2)
            if p2 < 0.05 and (ex2 >= 3).all():
                v2 = _cramers_v(t2.to_numpy().astype(float))
                if v2 >= 0.08:
                    inv = ["NDA", "ReportingType", "Cramers_V"]
                    en = min(1.0, v2 * 1.2)
                    sc = _impact(en, float(p2), inv)
                    out.append(
                        PrioritisedInsight(
                            title="NDA is uneven across how people said they reported the issue (e.g. formal, informal, not to the employer)",
                            raw_description=(
                                f"Table test: **rough p** ≈ {p2:.4f}; **strength of link** (Cramér’s V) ≈ {v2:.2f}."
                            ),
                            impact_score=sc,
                            impact_level=_level(sc),
                            involved_variables=inv,
                            p_value=float(p2),
                            test_name="Table test: NDA and reporting route",
                            effect_norm=en,
                        )
                    )

    # 7) Risk cluster: NDA & high harm
    if "HarmScore" in df.columns:
        high_h = df["HarmScore"] >= df["HarmScore"].quantile(0.75)
        o = float(((df["NDA"] == True) & high_h).mean())
        e = float((df["NDA"] == True).mean() * high_h.mean())
        if e > 0 and o / e >= 1.25 and o * n >= 20:
            inv = ["NDA", "HarmScore", "joint_cluster"]
            en = min(1.0, (o - e) / max(e, 0.01))
            p_est = 0.04 if o / e > 1.4 else 0.06
            sc = _impact(en, p_est, inv)
            out.append(
                PrioritisedInsight(
                    title="High harm and an NDA show up together more often than you would expect if the two were unrelated",
                    raw_description=(
                        f"**{100*o:.1f}%** of people are both in the top quarter for harm and have an NDA, compared with about **{100*e:.1f}%** if there were **no** link between the two (about **{o/e:.2f}×** as common; n = {n}). Not a formal causal test."
                    ),
                    impact_score=sc,
                    impact_level=_level(sc),
                    involved_variables=inv,
                    p_value=None,
                    test_name="How often high harm and NDA appear together (vs random)",
                    effect_norm=en,
                )
            )

    # 8) NDA + employer non-report
    if "IsNoReport" in df.columns and "NDA" in df.columns:
        nda_ = df["NDA"] == True
        nr_ = df["IsNoReport"] == True
        o3 = float((nda_ & nr_).mean())
        e3 = float(nda_.mean() * nr_.mean())
        if e3 > 0 and o3 / e3 >= 1.25 and o3 * n >= 15:
            inv = ["NDA", "IsNoReport", "employer_non_reporting"]
            en = min(1.0, (o3 - e3) / max(e3, 0.01))
            sc = _impact(en, 0.05, inv)
            out.append(
                PrioritisedInsight(
                    title="Not reporting to the employer and having an NDA show up together more than if unrelated",
                    raw_description=(
                        f"**{100*o3:.1f}%** of people are both in that situation, vs about **{100*e3:.1f}%** if NDA and non-reporting were unconnected (about **{o3/e3:.2f}×** as common). Association only."
                    ),
                    impact_score=sc,
                    impact_level=_level(sc),
                    involved_variables=inv,
                    p_value=None,
                    test_name="How often NDA and non-reporting to employer appear together (vs random)",
                    effect_norm=en,
                )
            )

    # Deduplicate similar titles, sort, cap
    seen: set[str] = set()
    uniq: list[PrioritisedInsight] = []
    for ins in sorted(out, key=lambda x: -x.impact_score):
        k = (ins.title[:50], ins.test_name)
        if k in seen:
            continue
        seen.add(k)
        uniq.append(ins)
        if len(uniq) >= MAX_INSIGHTS:
            break
    return uniq


# ---------------------------------------------------------------------------
# Compounded risk (deterministic only — not used for LLM)
# ---------------------------------------------------------------------------

MIN_SECTOR_N_COMPOUND = 12


@dataclass
class CompoundedRiskFlag:
    """Entity worth extra scrutiny: repeated in high-impact tests or multi-axis sector stress."""

    entity: str
    reason: str
    severity: str


def _extract_entity_strings(title: str, raw: str) -> set[str]:
    text = f"{title}\n{raw}"
    out: set[str] = set()
    for m in re.finditer(
        r"Sector\s*[“\"']([^”\"']{1,60})[”\"']",
        text,
    ):
        s = m.group(1).strip()
        if s and s not in ("Not stated", "nan", "None"):
            out.add(s[:50])
    for m in re.finditer(
        r"[“\"]([^”\"']{1,50})[”\"]\s+in\s+(Sector|Gender|Ethnicity|Religion)\b",
        text,
    ):
        s = m.group(1).strip()
        if s and s not in ("Not stated", "nan", "None"):
            out.add(s[:50])
    return out


def discover_compounded_risk_signals(
    df: pd.DataFrame, prioritised: list[PrioritisedInsight]
) -> list[CompoundedRiskFlag]:
    """
    Flag entities that either:
    (1) appear in multiple Critical/High prioritised insights, or
    (2) (sectors) are at/above the cross-sector median on 2+ of: NDA rate, mean harm,
    non-reporting rate (negative outcomes in the policy sense; descriptive only).
    """
    reasons_by_entity: dict[str, list[str]] = {}
    if len(df) < 2 or not prioritised:
        pass
    else:
        high = [p for p in prioritised if p.impact_level in ("Critical", "High")]
        ent_counts: dict[str, int] = {}
        for p in high:
            for e in _extract_entity_strings(p.title, p.raw_description):
                ent_counts[e] = ent_counts.get(e, 0) + 1
        for ent, c in ent_counts.items():
            if c >= 2 and ent:
                reasons_by_entity.setdefault(ent, []).append(
                    f"Shows up in {c} of the strongest-priority patterns in this data — worth a closer look."
                )

    if "Sector" in df.columns and "NDA" in df.columns and len(df) > 0:
        parts: list[tuple[str, str]] = [("nda_r", "NDA")]
        if "HarmScore" in df.columns:
            parts.append(("harm_m", "HarmScore"))
        norep_col = None
        if "IsNoReport" in df.columns:
            norep_col = "IsNoReport"
        elif "DidNotReport" in df.columns:
            norep_col = "DidNotReport"
        if norep_col:
            parts.append((norep_col, norep_col))

        if len(parts) >= 2:
            agg: dict[str, Any] = {"n": ("Sector", "size"), "nda_r": ("NDA", "mean")}
            if "HarmScore" in df.columns:
                agg["harm_m"] = ("HarmScore", "mean")
            if norep_col:
                agg["norep_r"] = (norep_col, "mean")

            g = df.groupby("Sector", dropna=False).agg(**agg)
            g = g[g["n"] >= MIN_SECTOR_N_COMPOUND]
            if len(g) >= 2:
                med: dict[str, float] = {}
                if "nda_r" in g.columns:
                    med["nda_r"] = float(g["nda_r"].median())
                if "harm_m" in g.columns:
                    med["harm_m"] = float(g["harm_m"].median())
                if "norep_r" in g.columns:
                    med["norep_r"] = float(g["norep_r"].median())
                for sec, row in g.iterrows():
                    n_bad = 0
                    if "nda_r" in med and "nda_r" in row and float(row["nda_r"]) >= med["nda_r"] - 1e-12:
                        n_bad += 1
                    if "harm_m" in med and "harm_m" in row and float(row["harm_m"]) >= med["harm_m"] - 1e-12:
                        n_bad += 1
                    if "norep_r" in med and "norep_r" in row and float(row["norep_r"]) >= med["norep_r"] - 1e-12:
                        n_bad += 1
                    if n_bad >= 2:
                        seclab = str(sec)[:60]
                        nsec = int(row["n"])
                        # Build a plain-English description of which metrics are elevated
                        elevated_parts = []
                        if "nda_r" in med and "nda_r" in row and float(row["nda_r"]) >= med["nda_r"] - 1e-12:
                            elevated_parts.append(f"share with an NDA ({100*float(row['nda_r']):.0f}%)")
                        if "harm_m" in med and "harm_m" in row and float(row["harm_m"]) >= med["harm_m"] - 1e-12:
                            elevated_parts.append(f"self-reported harm (average {float(row['harm_m']):.1f} out of 5)")
                        if "norep_r" in med and "norep_r" in row and float(row["norep_r"]) >= med["norep_r"] - 1e-12:
                            elevated_parts.append(f"not reporting in the way asked ({100*float(row['norep_r']):.0f}%)")
                        elevated_str = " and ".join(elevated_parts) if elevated_parts else "multiple negative outcomes"

                        reasons_by_entity.setdefault(seclab, []).append(
                            f"This sector is above average on {elevated_str} compared to other sectors "
                            f"({nsec} respondents). When multiple warning signs appear together in one sector, "
                            f"it warrants closer investigation."
                        )

    return [
        CompoundedRiskFlag(entity=ent, reason=" ".join(rs), severity="High")
        for ent, rs in sorted(reasons_by_entity.items(), key=lambda x: x[0].lower())
    ]


