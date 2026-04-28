"""
Automatic insight generation for NDA Impact Engine.
Statistical checks + plain-English, policy-relevant copy.

All headlines and findings are written for a non-technical audience
(campaigners, policymakers, legislators). Statistical backing is kept
in a separate 'technical note' line inside the finding text so that
peer reviewers can verify without cluttering the main message.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import chi2_contingency, pointbiserialr, spearmanr

# ---------------------------------------------------------------------------
MIN_SAMPLE = 30
MIN_GROUP_N = 12
Z_ANOM = 1.65  # ~top ~5% in one tail for normal, used as "unusual" sector
MIN_EFFECT_R = 0.07
MIN_CRAMER_V = 0.1
MAX_INSIGHTS = 10
TOP_CLUSTER_RATIO = 1.25
HIGH_QUANT = 0.75


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pct_diff_versus(a: float, b: float) -> str:
    """Percent difference: (a-b)/b as a string; used for 'vs mean' baselines."""
    if not (np.isfinite(a) and np.isfinite(b)) or abs(b) < 1e-12:
        return "n/a"
    return f"{100.0 * (a - b) / b:+.1f}%"


def _human_pct_higher(a: float, b: float) -> str:
    """Return e.g. '37% higher' or '22% lower'. For plain-English copy."""
    if not (np.isfinite(a) and np.isfinite(b)) or abs(b) < 1e-12:
        return "different"
    diff = 100.0 * (a - b) / b
    if abs(diff) < 1.0:
        return "about the same"
    word = "higher" if diff > 0 else "lower"
    return f"{abs(diff):.0f}% {word}"


def _x_in_y(rate: float) -> str:
    """Turn a proportion into 'roughly 1 in N' for readability."""
    if rate <= 0 or rate > 1 or not np.isfinite(rate):
        return ""
    inv = 1.0 / rate
    if inv < 1.5:
        return "nearly all"
    if inv < 2.5:
        return "roughly 1 in 2"
    return f"roughly 1 in {round(inv)}"


def _stat_note(text: str) -> str:
    """Wrap a technical note so it's visually subordinate in the card."""
    return f"[Statistical backing: {text}]"


@dataclass
class Insight:
    headline: str
    finding: str
    policy: str
    weight: float = 0.0
    tags: list[str] = field(default_factory=list)


def _cramers_v(table: np.ndarray) -> float:
    t = np.asarray(table, dtype=float)
    chi2, _p, _dof, ex = chi2_contingency(t)
    n = float(np.sum(t))
    if n <= 0 or chi2 <= 0 or not np.isfinite(chi2):
        return 0.0
    r, k = t.shape
    return float(np.sqrt(chi2 / (n * min(max(r - 1, 1), max(k - 1, 1)))))


def _pointbis(x: np.ndarray, y: np.ndarray) -> tuple[float, float] | None:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < MIN_SAMPLE or np.std(x[ok]) < 1e-9 or np.std(y[ok]) < 1e-9:
        return None
    r, p = pointbiserialr(x[ok], y[ok])
    return float(r), float(p)


def _proportions_z(
    a_pos: int, a_n: int, b_pos: int, b_n: int
) -> tuple[float, float] | None:
    if a_n < MIN_GROUP_N or b_n < MIN_GROUP_N:
        return None
    p1, p2 = a_pos / a_n, b_pos / b_n
    p_pool = (a_pos + b_pos) / (a_n + b_n)
    se = np.sqrt(p_pool * (1 - p_pool) * (1.0 / a_n + 1.0 / b_n))
    if se < 1e-9:
        return 0.0, 1.0
    z = (p1 - p2) / se
    p = float(2 * (1.0 - stats.norm.cdf(abs(z))))
    return float(z), p


# ---------------------------------------------------------------------------
# SCAN: Correlations (NDA x Harm, NDA x DidNotReport, NDA x Severity, etc.)
# ---------------------------------------------------------------------------

def scan_correlations(df: pd.DataFrame) -> list[Insight]:
    out: list[Insight] = []
    n = len(df)
    if n < MIN_SAMPLE:
        return out
    nda = df["NDA"].astype(int).to_numpy() if "NDA" in df.columns else None
    if nda is None:
        return out

    # -- NDA x Harm --
    h = _pointbis(nda, df["HarmScore"].to_numpy()) if "HarmScore" in df.columns else None
    if h and h[1] < 0.05 and abs(h[0]) >= MIN_EFFECT_R:
        m_nda = float(df.loc[df["NDA"] == True, "HarmScore"].mean())
        m_non = float(df.loc[df["NDA"] == False, "HarmScore"].mean())
        human_diff = _human_pct_higher(m_nda, m_non)

        out.append(
            Insight(
                headline=f"People who signed NDAs report {human_diff} harm than those who didn't",
                finding=(
                    f"On a 0\u20135 scale covering mental health, physical health, confidence, performance, and lost opportunities, "
                    f"respondents with an NDA scored an average of {m_nda:.1f} compared to {m_non:.1f} for those without. "
                    f"This gap is statistically significant and suggests NDAs are not being used in low-harm situations \u2014 "
                    f"they cluster with the most damaging experiences. "
                    f"{_stat_note(f'Point-biserial r = {h[0]:.3f}, p < 0.05, n = {n}')}"
                ),
                policy=(
                    "If NDAs consistently appear alongside the worst harm, policy cannot treat them as neutral settlement tools. "
                    "Reform should link NDA oversight to well-being support, redress, and mandatory outcome tracking."
                ),
                weight=abs(h[0]) * -float(np.log10(max(h[1], 1e-9))),
                tags=["correlation", "NDA", "harm"],
            )
        )

    # -- NDA x DidNotReport --
    if "DidNotReport" in df.columns:
        dr = _pointbis(nda, df["DidNotReport"].astype(int).to_numpy())
        if dr and dr[1] < 0.05 and abs(dr[0]) >= MIN_EFFECT_R:
            p_nda = float(df.loc[df["NDA"] == True, "DidNotReport"].astype(int).mean())
            p_nonda = float(df.loc[df["NDA"] == False, "DidNotReport"].astype(int).mean())
            nda_1in = _x_in_y(p_nda)
            nonda_1in = _x_in_y(p_nonda)

            out.append(
                Insight(
                    headline="NDA signers are significantly more likely to stay silent about what happened to them",
                    finding=(
                        f"Among people with NDAs, {100*p_nda:.0f}% ({nda_1in}) cited at least one reason for not reporting, "
                        f"compared to {100*p_nonda:.0f}% ({nonda_1in}) of those without. "
                        f"This points to a \u2018silence stack\u2019 \u2014 NDAs don\u2019t just restrict what people can say; they appear alongside "
                        f"other barriers (fear of retaliation, lack of trust, career risk) that together shut down reporting entirely. "
                        f"{_stat_note(f'Point-biserial r = {dr[0]:.3f}, p < 0.05')}"
                    ),
                    policy=(
                        "Effective reform needs routes that work even when gagging clauses are already in place \u2014 "
                        "independent advice lines, regulator-led data collection, and whistleblower protections that "
                        "explicitly override NDA restrictions."
                    ),
                    weight=abs(dr[0]) * -float(np.log10(max(dr[1], 1e-9))),
                    tags=["correlation", "NDA", "reporting"],
                )
            )

    # -- NDA x Severity --
    if "SeverityScore" in df.columns:
        sev = _pointbis(nda, df["SeverityScore"].to_numpy())
        if sev and sev[1] < 0.05 and abs(sev[0]) >= MIN_EFFECT_R:
            s_nda = float(df.loc[df["NDA"] == True, "SeverityScore"].mean())
            s_non = float(df.loc[df["NDA"] == False, "SeverityScore"].mean())
            human_diff = _human_pct_higher(s_nda, s_non)

            out.append(
                Insight(
                    headline=f"NDA cases involve {human_diff} severity flags \u2014 these are not minor disputes",
                    finding=(
                        f"Severity counts how many serious types of misconduct a person experienced "
                        f"(discrimination, sexual harassment, bullying, etc.). NDA cases average {s_nda:.1f} flags vs "
                        f"{s_non:.1f} for non-NDA cases. In other words, NDAs tend to appear in situations involving "
                        f"multiple, overlapping forms of mistreatment \u2014 not isolated incidents. "
                        f"{_stat_note(f'Point-biserial r = {sev[0]:.3f}, p < 0.05')}"
                    ),
                    policy=(
                        "Regulators should give extra scrutiny to NDA use in complex, multi-issue cases \u2014 "
                        "for example in tribunal settings or where misconduct spans several categories. "
                        "These are the cases where silencing does the most damage."
                    ),
                    weight=abs(sev[0]) * -float(np.log10(max(sev[1], 1e-9))),
                    tags=["correlation", "NDA", "severity"],
                )
            )

    # -- Severity x Harm (Spearman) --
    if "SeverityScore" in df.columns and "HarmScore" in df.columns:
        try:
            rw, p = spearmanr(
                df["SeverityScore"],
                df["HarmScore"],
                nan_policy="omit",
            )
        except (ValueError, TypeError):
            rw, p = 0.0, 1.0
        if p < 0.05 and not np.isnan(rw) and abs(rw) >= MIN_EFFECT_R + 0.02:
            direction = "more" if rw > 0 else "less"
            strength = "strongly" if abs(rw) >= 0.3 else "moderately" if abs(rw) >= 0.15 else "noticeably"

            out.append(
                Insight(
                    headline=f"The more types of misconduct someone faces, the {direction} harm they report",
                    finding=(
                        f"People experiencing multiple forms of mistreatment (e.g. harassment AND discrimination) "
                        f"report {strength} higher harm scores than those facing a single type. "
                        f"This confirms that compound misconduct is not just \u2018more of the same\u2019 \u2014 "
                        f"each additional layer deepens the damage to mental health, careers, and confidence. "
                        f"{_stat_note(f'Spearman rho = {rw:.3f}, p < 0.05')}"
                    ),
                    policy=(
                        "Interventions should be designed for compound harm, not single-issue fixes. "
                        "People facing multiple misconduct types need coordinated support across well-being, "
                        "legal, and career recovery \u2014 not just a complaints process for one incident."
                    ),
                    weight=abs(rw) * -float(np.log10(max(p, 1e-9))),
                    tags=["correlation", "harm", "severity"],
                )
            )

    return out


# ---------------------------------------------------------------------------
# SCAN: Categorical associations (NDA share by gender, ethnicity, etc.)
# ---------------------------------------------------------------------------

def scan_categorical_assoc(df: pd.DataFrame, cols: list[str]) -> list[Insight]:
    out: list[Insight] = []
    n = len(df)
    if n < MIN_SAMPLE or "NDA" not in df.columns:
        return out
    for col in cols:
        if col not in df.columns:
            continue
        vc = df[col].fillna("Not stated").astype(str).str.strip()
        if vc.nunique() < 2 or vc.nunique() > 20:
            continue
        table = pd.crosstab(vc, df["NDA"])
        if table.size == 0 or table.shape[0] < 2 or table.shape[1] < 2:
            continue
        _chi2, _p, _d, expected = chi2_contingency(table)
        if (expected < 5).any():
            continue
        p = _p
        v = _cramers_v(table.to_numpy().astype(float))
        if p < 0.05 and v >= MIN_CRAMER_V:
            # Find the group with the highest NDA rate for a concrete example
            nda_rates = df.groupby(vc)["NDA"].mean()
            nda_rates = nda_rates[nda_rates.index != "Not stated"]
            if len(nda_rates) >= 2:
                top_group = nda_rates.idxmax()
                bot_group = nda_rates.idxmin()
                top_rate = 100 * nda_rates[top_group]
                bot_rate = 100 * nda_rates[bot_group]
                col_label = col.lower().replace("isuk", "UK/non-UK status")

                out.append(
                    Insight(
                        headline=f"NDA use is unevenly distributed across {col_label} groups",
                        finding=(
                            f"The rate of NDA use varies significantly depending on a respondent\u2019s {col_label}. "
                            f"For example, {top_rate:.0f}% of {top_group} respondents reported an NDA, "
                            f"compared to {bot_rate:.0f}% of {bot_group} respondents. "
                            f"This uneven pattern suggests that NDAs may not be applied equally \u2014 "
                            f"some communities could be disproportionately silenced. "
                            f"{_stat_note(f'Chi-squared test p < 0.05, Cramers V = {v:.2f}')}"
                        ),
                        policy=(
                            f"Transparency and equal treatment rules should be tested for disparate impact across {col_label}. "
                            f"Further breakdown by sector can reveal whether this is sector-driven or a broader pattern, "
                            f"and guide targeted outreach to affected communities."
                        ),
                        weight=v * -float(np.log10(max(p, 1e-9))),
                        tags=["categorical", "NDA", col],
                    )
                )
                return out[:1]  # one such insight to avoid flooding
    return out


# ---------------------------------------------------------------------------
# SCAN: Group lift (specific sector or gender with notably different NDA rate)
# ---------------------------------------------------------------------------

def group_lift_insights(
    df: pd.DataFrame, by_cols: list[str], target: str = "NDA"
) -> list[Insight]:
    """Compare group rate to everyone else; strong z and meaningful lift only."""
    out: list[Insight] = []
    if target not in df.columns or len(df) < MIN_SAMPLE:
        return out
    t = df[target].astype(int)
    global_m = float(t.mean()) if target == "NDA" else float(df[target].mean())
    for gcol in by_cols:
        if gcol not in df.columns:
            continue
        lab = (
            df[gcol]
            .fillna("Not stated")
            .astype(str)
            .str.strip()
        )
        for name in lab.unique():
            if name in ("", "Not stated", "nan", "None"):
                continue
            mask = lab == name
            if int(mask.sum()) < MIN_GROUP_N:
                continue
            a_n, a_pos = int(mask.sum()), int(t[mask].sum())
            b_mask = ~mask
            b_n, b_pos = int(b_mask.sum()), int(t[b_mask].sum())
            zpr = _proportions_z(a_pos, a_n, b_pos, b_n)
            if not zpr or zpr[1] >= 0.05 or abs(zpr[0]) < 1.5:
                continue
            lift = 100.0 * (a_pos / a_n - global_m) if target == "NDA" else 0.0
            if target == "NDA" and (abs(lift) < 6.0 and abs(zpr[0]) < 2.2):
                continue
            gmean = 100.0 * a_pos / a_n
            direction = "more" if lift > 0 else "less"
            abs_lift = abs(lift)
            gcol_label = gcol.lower()

            out.append(
                Insight(
                    headline=f"{name} workers are {abs_lift:.0f} percentage points {direction} likely to have an NDA than average",
                    finding=(
                        f"In the {gcol_label} category \u2018{name}\u2019, {gmean:.0f}% of respondents reported having an NDA, "
                        f"compared to {100*global_m:.0f}% across the full sample \u2014 a gap of {abs_lift:.0f} percentage points. "
                        f"This difference is statistically significant based on {a_n} respondents in this group. "
                        f"It suggests that NDA use may be concentrated in particular {gcol_label} groups rather than spread evenly. "
                        f"{_stat_note(f'Two-proportion z = {zpr[0]:.2f}, p < 0.05, n = {a_n}')}"
                    ),
                    policy=(
                        f"This is a descriptive pattern, not proof of targeting. But it warrants closer investigation \u2014 "
                        f"do listening sessions and case reviews in {name} ({gcol_label}) to understand whether structural "
                        f"factors (power imbalances, sector norms, contract types) explain the gap."
                    ),
                    weight=min(abs(zpr[0]) * 0.1 + abs(lift) * 0.01, 10.0),
                    tags=["group-diff", gcol, target],
                )
            )
        if out:
            break
    return out[:2]


# ---------------------------------------------------------------------------
# SCAN: Sector outliers (z-score anomalies)
# ---------------------------------------------------------------------------

def sector_z_anomalies(df: pd.DataFrame) -> list[Insight]:
    if "Sector" not in df.columns or len(df) < MIN_SAMPLE:
        return []
    if "HarmScore" in df.columns:
        g = (
            df.groupby("Sector", dropna=False, sort=False)
            .agg(n=("Sector", "size"), nda=("NDA", "mean"), harm=("HarmScore", "mean"))
        )
    else:
        g = (
            df.groupby("Sector", dropna=False, sort=False)
            .agg(n=("Sector", "size"), nda=("NDA", "mean"))
        )
    g = g[g["n"] >= MIN_GROUP_N]
    if len(g) < 4:
        return []
    out: list[Insight] = []

    # -- NDA: single strongest positive outlier --
    s = g["nda"] * 100.0
    mu, sd = float(s.mean()), float(s.std()) or 1.0
    if sd > 1e-9:
        g = g.assign(z_nda=(s - mu) / sd)
        top = g.sort_values("z_nda", ascending=False).iloc[0]
        if top["z_nda"] >= Z_ANOM and int(top["n"]) >= MIN_GROUP_N:
            idx = g.sort_values("z_nda", ascending=False).index[0]
            sec_pct = float(top["nda"]) * 100.0
            sec_name = str(idx)[:50]
            sec_n = int(top["n"])
            z_val = float(top["z_nda"])

            out.append(
                Insight(
                    headline=f"The {sec_name} sector stands out with an unusually high NDA rate of {sec_pct:.0f}%",
                    finding=(
                        f"While the average NDA rate across all sectors is {mu:.0f}%, "
                        f"the {sec_name} sector sits at {sec_pct:.0f}% \u2014 "
                        f"well above the range seen in other sectors ({sec_n} respondents in this sector). "
                        f"This makes it a clear outlier that deserves closer scrutiny. "
                        f"{_stat_note(f'z = {z_val:.2f} across sector means, exceeding the 1.65 threshold')}"
                    ),
                    policy=(
                        f"Treat this as a triage flag: the {sec_name} sector should be prioritised for "
                        f"case studies, enforcement review, and worker interviews. A high NDA rate alone "
                        f"doesn\u2019t prove wrongdoing, but it signals where silencing may be normalised."
                    ),
                    weight=float(top["z_nda"]),
                    tags=["anomaly", "sector", "NDA"],
                )
            )

    # -- Harm: single strongest positive outlier --
    if "harm" in g.columns:
        s2 = g["harm"]
        mu2, sd2 = float(s2.mean()), float(s2.std()) or 1.0
        if sd2 > 1e-9:
            g2 = g.assign(z_harm=(s2 - mu2) / sd2)
            top2 = g2.sort_values("z_harm", ascending=False).iloc[0]
            if top2["z_harm"] >= Z_ANOM and int(top2["n"]) >= MIN_GROUP_N:
                idx2 = g2.sort_values("z_harm", ascending=False).index[0]
                sec_name2 = str(idx2)[:50]
                sec_harm = float(top2["harm"])
                sec_n2 = int(top2["n"])
                z_harm_val = float(top2["z_harm"])

                out.append(
                    Insight(
                        headline=f"Workers in {sec_name2} report the highest average harm of any sector",
                        finding=(
                            f"The average harm score in {sec_name2} is {sec_harm:.1f} out of 5, "
                            f"compared to a cross-sector average of {mu2:.1f}. "
                            f"This means workers in this sector are reporting significantly worse impacts on their "
                            f"mental health, physical health, confidence, performance, and career opportunities. "
                            f"{_stat_note(f'z = {z_harm_val:.2f} across sector means, n = {sec_n2}')}"
                        ),
                        policy=(
                            f"Prioritise well-being support and escalation pathways in {sec_name2}. "
                            f"Combine this finding with qualitative context \u2014 high harm may reflect "
                            f"industry-specific power dynamics, contract precarity, or cultural normalisation of misconduct."
                        ),
                        weight=float(top2["z_harm"]),
                        tags=["anomaly", "sector", "harm"],
                    )
                )
    return out[:2]


# ---------------------------------------------------------------------------
# SCAN: Risk clusters (co-occurrence of NDA + high harm, severity + not reporting, etc.)
# ---------------------------------------------------------------------------

def risk_cluster_insight(df: pd.DataFrame) -> list[Insight]:
    out: list[Insight] = []
    n = len(df)
    if n < MIN_SAMPLE or "NDA" not in df.columns or "HarmScore" not in df.columns:
        return out

    # -- NDA + top-quartile harm --
    high_h = df["HarmScore"] >= df["HarmScore"].quantile(HIGH_QUANT)
    nda = df["NDA"] == True
    obs = float((nda & high_h).mean())
    exp = float(nda.mean() * high_h.mean())
    if exp > 0 and (obs / exp) >= TOP_CLUSTER_RATIO and obs * n >= 15:
        rto = obs / (exp + 1e-9)
        pct_both = 100 * obs

        out.append(
            Insight(
                headline=f"{pct_both:.0f}% of respondents face both an NDA and the worst harm \u2014 far more than chance would predict",
                finding=(
                    f"If NDAs and severe harm were unrelated, we\u2019d expect about {100*exp:.0f}% of people to experience both. "
                    f"Instead, {pct_both:.0f}% do \u2014 {rto:.1f} times what random overlap would produce. "
                    f"This \u2018toxic bundle\u2019 suggests NDAs are not randomly distributed; they concentrate "
                    f"around the people suffering the most. These are the cases where silencing does the deepest damage."
                ),
                policy=(
                    "This is where regulators can have the biggest impact: mandatory independent advice before NDA signing, "
                    "limitations on NDA scope in high-harm cases, and outcome tracking to ensure people aren\u2019t "
                    "silenced and then abandoned."
                ),
                weight=float(obs / (exp + 1e-9)),
                tags=["combination", "NDA", "harm"],
            )
        )

    # -- High severity + not reported to employer --
    if (
        "SeverityScore" in df.columns
        and "ReportedToEmployer" in df.columns
        and n >= MIN_SAMPLE
    ):
        sev = df["SeverityScore"] >= df["SeverityScore"].quantile(HIGH_QUANT)
        not_rep = ~df["ReportedToEmployer"]
        o2 = float((sev & not_rep).mean())
        e2 = float(sev.mean() * not_rep.mean())
        if e2 > 0 and o2 / e2 >= TOP_CLUSTER_RATIO and o2 * n >= 10:
            rto2 = o2 / (e2 + 1e-9)

            out.append(
                Insight(
                    headline="The most severe cases are disproportionately going unreported to employers",
                    finding=(
                        f"{100*o2:.0f}% of respondents experienced both top-quartile severity AND did not report to their employer \u2014 "
                        f"{rto2:.1f} times more than would be expected if severity and reporting were unrelated. "
                        f"The people facing the worst misconduct are the least likely to use internal channels. "
                        f"This points to a fundamental gap between the seriousness of what\u2019s happening and "
                        f"people\u2019s willingness or ability to come forward."
                    ),
                    policy=(
                        "Internal reporting processes are failing the people who need them most. "
                        "Reform should address the root barriers \u2014 fear of retaliation, distrust of HR, "
                        "and lack of safe alternatives \u2014 especially for complex, multi-type misconduct cases."
                    ),
                    weight=float(o2 / (e2 + 1e-9)),
                    tags=["combination", "severity", "reporting"],
                )
            )

    # -- NDA + non-reporting --
    if (
        "NDA" in df.columns
        and "IsNoReport" in df.columns
        and n >= MIN_SAMPLE
    ):
        nda = df["NDA"] == True
        nr = df["IsNoReport"] == True
        o3 = float((nda & nr).mean())
        e3 = float(nda.mean() * nr.mean())
        if e3 > 0 and o3 / e3 >= TOP_CLUSTER_RATIO and o3 * n >= 10:
            rto3 = o3 / (e3 + 1e-9)

            out.append(
                Insight(
                    headline="People with NDAs are also more likely to have stayed silent entirely \u2014 a double silencing effect",
                    finding=(
                        f"{100*o3:.0f}% of respondents have both an NDA and at least one reason for not reporting \u2014 "
                        f"{rto3:.1f} times more than random overlap would produce. "
                        f"This \u2018compounded silence\u2019 means some people face a formal gag AND informal barriers "
                        f"(fear, distrust, career concerns) simultaneously. They are silenced by contract and by circumstance."
                    ),
                    policy=(
                        "Policy should assume that some people face both gagging and no viable reporting path. "
                        "Solutions must work outside the employer \u2014 regulator-led reporting duties, "
                        "external advice services, and legal protections that explicitly override NDA restrictions."
                    ),
                    weight=float(o3 / (e3 + 1e-9)),
                    tags=["combination", "NDA", "non-reporting"],
                )
            )
    return out


# ---------------------------------------------------------------------------
# SCAN: Not-reporting reason mining
# ---------------------------------------------------------------------------

def reason_mining(
    df: pd.DataFrame, nrcols: list[str] | None = None
) -> list[Insight]:
    out: list[Insight] = []
    if nrcols is None:
        nrcols = [c for c in df.columns if c.startswith("NoReportDecision_")]
    if not nrcols or len(df) < MIN_SAMPLE:
        return out
    n = len(df)

    # -- Overall top reason --
    tot: dict[str, int] = {}
    for c in nrcols:
        s = df[c]
        m = s.fillna(0).astype(int) if s.dtype in (int, "int64", "Int64", float) else s.map(
            lambda x: 1
            if str(x).lower() in ("1", "true", "yes")
            or (isinstance(x, (int, float)) and int(x) == 1)
            else 0
        )
        tot[re.sub(r"^NoReportDecision_", "", c).replace("_", " ")] = int(m.sum())
    top = max(tot, key=tot.get) if tot else None
    if top:
        top_pct = 100.0 * float(tot[top]) / max(n, 1)
        # Get the second-highest for context
        sorted_reasons = sorted(tot.items(), key=lambda x: -x[1])
        runner_up = sorted_reasons[1] if len(sorted_reasons) > 1 else None
        runner_up_txt = ""
        if runner_up:
            runner_up_pct = 100.0 * runner_up[1] / max(n, 1)
            runner_up_txt = f" It\u2019s followed by \u2018{runner_up[0]}\u2019 at {runner_up_pct:.0f}%."

        out.append(
            Insight(
                headline=f"The #1 reason people don\u2019t report: \u2018{top}\u2019 \u2014 cited by {top_pct:.0f}% of respondents",
                finding=(
                    f"When people explain why they didn\u2019t come forward, \u2018{top}\u2019 is the most commonly selected barrier, "
                    f"chosen by {int(tot[top])} of {n} respondents ({top_pct:.0f}%).{runner_up_txt} "
                    f"Respondents can select multiple reasons, so this reflects emphasis rather than a single-cause explanation."
                ),
                policy=(
                    f"Reform should directly tackle \u2018{top}\u2019 as a barrier \u2014 whether through stronger retaliation protections, "
                    f"trusted independent channels, or cultural change programmes. "
                    f"If the top barrier isn\u2019t addressed, new reporting routes will be underused."
                ),
                weight=float(tot[top]) / max(len(df), 1),
                tags=["reasons", "aggregate"],
            )
        )

    # -- Sector spike: any reason where sector share >> global --
    if "Sector" in df.columns:
        best: tuple[str, str, float, float, float] | None = None
        for c in nrcols[:8]:
            s = df[c].fillna(0).astype(int)
            g_rate = max(float(s.mean()), 0.02)
            name = re.sub(r"^NoReportDecision_", "", c).replace("_", " ")
            for sec, sub in df.groupby("Sector", sort=False):
                if len(sub) < MIN_GROUP_N:
                    continue
                p_sec = float(s.loc[sub.index].sum()) / len(sub)
                if p_sec > 0 and p_sec / g_rate >= 1.5 and p_sec - g_rate >= 0.05:
                    pr = p_sec / g_rate
                    if not best or pr > best[2]:
                        best = (str(sec)[:50], name, pr, 100*p_sec, 100*g_rate)
        if best:
            out.append(
                Insight(
                    headline=f"In {best[0]}, \u2018{best[1]}\u2019 is a much bigger barrier to reporting than in other sectors",
                    finding=(
                        f"{best[3]:.0f}% of respondents in {best[0]} selected \u2018{best[1]}\u2019 as a reason for not reporting, "
                        f"compared to {best[4]:.0f}% across all sectors \u2014 roughly {best[2]:.1f} times the overall rate. "
                        f"This suggests sector-specific power dynamics or cultural norms are amplifying this particular barrier."
                    ),
                    policy=(
                        f"Sector-targeted interventions are needed: what stops someone reporting in {best[0]} "
                        f"may be quite different from other industries. Use this to design sector-specific "
                        f"communications and support, not to stereotype the whole sector."
                    ),
                    weight=float(best[2]),
                    tags=["reasons", "sector", "spike"],
                )
            )
    return out[:2]


# ---------------------------------------------------------------------------
# Dedupe + sort
# ---------------------------------------------------------------------------

def dedupe_sort(ins: list[Insight]) -> list[Insight]:
    seen: set[str] = set()
    uniq: list[Insight] = []
    for it in sorted(ins, key=lambda x: -x.weight):
        k = (it.headline[:40], it.tags[0] if it.tags else "")
        if k in seen:
            continue
        seen.add(k)
        uniq.append(it)
    return uniq[:MAX_INSIGHTS]


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def generate_all_insights(df: pd.DataFrame) -> list[Insight]:
    """Run all modules; return top insights."""
    if len(df) < MIN_SAMPLE:
        return [
            Insight(
                headline="Not enough data for reliable pattern detection",
                finding=(
                    f"The current filter shows fewer than {MIN_SAMPLE} responses. "
                    f"The insight engine needs a minimum sample size to avoid spurious patterns."
                ),
                policy="Widen your filters or use the full dataset to unlock the insight engine.",
                weight=0.0,
                tags=["meta"],
            )
        ]
    all_i: list[Insight] = []
    all_i.extend(scan_correlations(df))
    all_i.extend(
        scan_categorical_assoc(df, ["Gender", "Ethnicity", "Religion", "IsUK"])
    )
    all_i.extend(
        group_lift_insights(df, ["Sector", "Gender"], "NDA")
    )
    all_i.extend(sector_z_anomalies(df))
    all_i.extend(risk_cluster_insight(df))
    all_i.extend(reason_mining(df))
    if not all_i:
        return [
            Insight(
                headline="No standout patterns found with current filters",
                finding=(
                    "The engine checks for correlations, group differences, sector outliers, and risk clusters, "
                    "but none cleared the significance and effect-size thresholds in this view. "
                    "This doesn\u2019t mean there\u2019s nothing here \u2014 it means the signal isn\u2019t strong enough in this slice."
                ),
                policy=(
                    "Try broader filters to give the engine more data. "
                    "Pair quantitative screens with qualitative evidence and disaggregation (e.g. sector x protected characteristics)."
                ),
                weight=0.0,
                tags=["meta"],
            )
        ]
    return dedupe_sort(all_i)


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_insight_cards(insights: list[Insight]) -> None:
    import streamlit as st  # local to avoid import cycle if any

    for i, ins in enumerate(insights, 1):
        h = html.escape(ins.headline)
        # Split finding into main text and statistical backing
        raw_finding = ins.finding
        stat_note = ""
        if "[Statistical backing:" in raw_finding:
            parts = raw_finding.rsplit("[Statistical backing:", 1)
            main_finding = parts[0].strip()
            stat_note = parts[1].rstrip("]").strip() if len(parts) > 1 else ""
        else:
            main_finding = raw_finding

        f_ = html.escape(main_finding)
        p_ = html.escape(ins.policy)
        stat_html = ""
        if stat_note:
            sn = html.escape(stat_note)
            stat_html = f'<div style="color:#9ca3af; font-size:0.78rem; margin-top:6px; font-style:italic;">Statistical backing: {sn}</div>'

        with st.container():
            st.markdown(
                f"""
<div class="ie-card" style="border:1px solid #4b5563; border-radius:8px; padding:14px 16px; margin:12px 0; background:linear-gradient(145deg, #1e2936 0%, #111827 100%);">
  <div style="color:#93c5fd; font-size:0.8rem; letter-spacing:0.04em; text-transform:uppercase;">Insight {i}</div>
  <div style="color:#f9fafb; font-size:1.05rem; font-weight:600; margin:6px 0 10px 0;">{h}</div>
  <div style="color:#d1d5db; font-size:0.95rem; line-height:1.45; margin-bottom:8px;">{f_}</div>
  {stat_html}
  <div style="color:#a7f3d0; font-size:0.9rem; line-height:1.45; margin-top:8px;"><b>Policy relevance:</b> {p_}</div>
</div>
""",
                unsafe_allow_html=True,
            )
