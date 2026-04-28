"""
NDA Impact Engine – Streamlit decision-support dashboard for policy analysis.
Load survey data from Excel; supports filters and CSV export.
"""

from __future__ import annotations

import io
import re
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from insight_engine import MIN_SAMPLE, generate_all_insights, render_insight_cards
from llm import (
    build_insight_payload,
    build_synthesis_payload,
    default_model,
    is_ollama_running,
    ollama_base_url,
    rewrite_insight_for_policy,
    rewrite_synthesis_narrative,
)
from interactive_dashboard import render_interactive_dashboard
from prioritisation_engine import (
    discover_compounded_risk_signals,
    discover_prioritised_insights,
)

SHEET_NAME = 0

# Max policy rewrites per run (Critical + High, by score) — each response cached separately. Target band 5–8.
LLM_MAX_INSIGHTS = 6
# Top-N precomputed findings passed into the optional cross-insight narrative.
LLM_SYNTHESIS_MAX = 5


@st.cache_data(ttl=7200, show_spinner="Refining with local LLM (Ollama)…")
def cached_policy_rewrite(payload: str, model: str, base: str) -> str:
    """Aggressive cache: same precomputed text + model + host → no repeat HTTP."""
    return rewrite_insight_for_policy(payload, model=model, base_url=base)


@st.cache_data(ttl=7200, show_spinner="Stitching cross-insight narrative (Ollama)…")
def cached_synthesis_narrative(payload: str, model: str, base: str) -> str:
    return rewrite_synthesis_narrative(payload, model=model, base_url=base)

HARM_COLS = [
    "Impact_MentalHealth",
    "Impact_PhysicalHealth",
    "Impact_Confidence",
    "Impact_Performance",
    "Impact_Opportunities",
]


# ---------------------------------------------------------------------------
# Data transforms
# ---------------------------------------------------------------------------
def _is_trueish(val: Any) -> bool:
    if pd.isna(val):
        return False
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val) == 1
    if isinstance(val, (float, np.floating)):
        return not np.isnan(val) and int(val) == 1
    s = str(val).strip().lower()
    return s in ("1", "true", "yes", "y", "1.0")


def _formal_nda_yes(s: Any) -> bool:
    if pd.isna(s):
        return False
    return str(s).strip() == "Yes"


def _informal_nda_yes(s: Any) -> bool:
    if pd.isna(s):
        return False
    t = str(s).strip().lower()
    if t == "no":
        return False
    return t.startswith("yes")


def _prefix_cols(df: pd.DataFrame, prefix: str, exclude_ends: tuple[str, ...]) -> list[str]:
    out = [c for c in df.columns if c.startswith(prefix)]
    for e in exclude_ends:
        out = [c for c in out if not c.endswith(e)]
    return out


def build_derived_fields(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    if "FormalNDA" in out.columns:
        formal_yes = out["FormalNDA"].map(_formal_nda_yes)
    else:
        formal_yes = pd.Series(False, index=out.index)
    if "InformalNDA" in out.columns:
        informal_yes = out["InformalNDA"].map(_informal_nda_yes)
    else:
        informal_yes = pd.Series(False, index=out.index)
    out["NDA"] = formal_yes | informal_yes

    harm_parts = []
    for c in HARM_COLS:
        if c not in out.columns:
            continue
        harm_parts.append(
            out[c]
            .map(lambda v: 1 if _is_trueish(v) else 0)
            .astype("Int64")
        )
    if harm_parts:
        out["HarmScore"] = pd.concat(harm_parts, axis=1).sum(axis=1).astype(float)
    else:
        out["HarmScore"] = 0.0

    treat = _prefix_cols(out, "Treatment_", ("_None", "_Other"))
    disc = _prefix_cols(out, "Discrimination_", ("_None", "_Other"))
    sex = _prefix_cols(out, "SexHarass_", ("_None", "_Other"))
    sev_cols = [c for c in treat + disc + sex if c in out.columns]
    if sev_cols:
        m = out[sev_cols].map(lambda v: 1 if _is_trueish(v) else 0)
        out["SeverityScore"] = m.sum(axis=1).astype(int)
    else:
        out["SeverityScore"] = 0

    nrcols = [c for c in out.columns if c.startswith("NoReportDecision_")]
    if nrcols:
        nr = out[nrcols].map(lambda v: 1 if _is_trueish(v) else 0)
        out["DidNotReport"] = nr.sum(axis=1) > 0
    else:
        out["DidNotReport"] = False

    if "ReportingType" in out.columns:
        out["ReportedToEmployer"] = out["ReportingType"].astype(str).isin(
            ("Formal report", "Informal report")
        )
    else:
        out["ReportedToEmployer"] = True

    def _combined_satisfaction(row: pd.Series) -> float:
        rt = str(row.get("ReportingType", ""))
        if rt == "Formal report" and "FormalSatisfaction" in out.columns:
            return float(row["FormalSatisfaction"])
        if rt == "Informal report" and "InformalSatisfaction" in out.columns:
            return float(row["InformalSatisfaction"])
        return np.nan

    out["Satisfaction_Combined"] = out.apply(_combined_satisfaction, axis=1)
    out["LowSatisfaction"] = (out["Satisfaction_Combined"].notna()) & (
        out["Satisfaction_Combined"] <= 2
    )
    if "ReportingType" in out.columns:
        out["IsNoReport"] = out["ReportingType"].astype(str) == "No report"
    else:
        out["IsNoReport"] = False

    return out


def sector_silence_index(df: pd.DataFrame) -> pd.DataFrame:
    """Per-sector index: weighted linear blend (0-1), then min-max to 0-100."""
    if "Sector" not in df.columns or df["Sector"].isna().all():
        return pd.DataFrame(
            columns=["Sector", "NDA_rate", "avg_harm", "no_report_rate", "low_sat_rate", "SilenceIndex"]
        )
    g = df.groupby("Sector", dropna=False)
    n = g.size()
    nda_r = g["NDA"].mean()
    harm = g["HarmScore"].mean() / 5.0
    norep = g["IsNoReport"].mean() if "IsNoReport" in df.columns else 0.0
    rep = df["Satisfaction_Combined"].notna() & (df["ReportingType"].astype(str) != "No report")
    def _low_sat_rate(sector: str) -> float:
        sub = df[(df["Sector"] == sector) & (rep)]
        if len(sub) == 0:
            return 0.0
        return float(sub["LowSatisfaction"].mean())
    low_sat = pd.Series({s: _low_sat_rate(s) for s in nda_r.index}, dtype=float)
    raw = (
        0.4 * nda_r
        + 0.3 * harm
        + 0.2 * norep
        + 0.1 * low_sat
    )
    rmin, rmax = float(raw.min()), float(raw.max())
    if rmax - rmin < 1e-9:
        norm = raw * 0.0 + 50.0
    else:
        norm = 100.0 * (raw - rmin) / (rmax - rmin)
    out = pd.DataFrame(
        {
            "n": n,
            "NDA_rate": nda_r,
            "avg_harm": g["HarmScore"].mean(),
            "no_report_rate": norep,
            "low_sat_rate": low_sat,
            "SilenceIndex": norm,
        }
    )
    out.index.name = "Sector"
    return out.reset_index().sort_values("SilenceIndex", ascending=False)


@st.cache_data(show_spinner=False)
def load_excel_from_bytes(b: bytes) -> pd.DataFrame:
    return pd.read_excel(io.BytesIO(b), sheet_name=SHEET_NAME)


def noreport_reason_aggregates(df: pd.DataFrame) -> pd.Series:
    nrcols = [c for c in df.columns if c.startswith("NoReportDecision_")]
    if not nrcols:
        return pd.Series(dtype=float)
    counts: dict[str, int] = {}
    for c in nrcols:
        s = df[c]
        if s.dtype in (int, "int64", "Int64", "bool", "boolean"):
            cnt = int((s.fillna(0).astype(int) == 1).sum())
        else:
            cnt = int(s.map(_is_trueish).sum())
        label = re.sub(r"^NoReportDecision_", "", c).replace("_", " ")
        counts[label] = cnt
    return pd.Series(counts, dtype="int64").sort_values(ascending=False)


# Focused barrier labels (maps to NoReportDecision_* columns) for community-level analysis
NOREPORT_REASON_FOCUS: list[tuple[str, str]] = [
    ("NoReportDecision_Retaliation", "Retaliation (fear)"),
    ("NoReportDecision_Career", "Career impact"),
    ("NoReportDecision_Ashamed", "Shame"),
    ("NoReportDecision_Belief", "Not believed / dismissed"),
    ("NoReportDecision_Trauma", "Trauma"),
]

RELIGION_MIN_N = 5
OTHER_REL_LABEL = "Other (small groups)"


def add_religion_display_column(
    df: pd.DataFrame, col: str = "Religion", min_n: int = RELIGION_MIN_N
) -> pd.DataFrame:
    """Bucket sparse religion categories to reduce unstable estimates."""
    o = df.copy()
    s = o[col].map(lambda v: "Not stated" if pd.isna(v) or str(v).strip() == "" else str(v).strip())
    s = s.replace("nan", "Not stated")
    vc = s.value_counts()
    small = set(vc[vc < min_n].index)
    o["Religion_display"] = s.map(lambda x: OTHER_REL_LABEL if x in small else x)
    return o


def religion_aggregate_metrics(
    dfr: pd.DataFrame, religion_col: str = "Religion_display"
) -> pd.DataFrame:
    """Per-religion NDA rate, mean harm, non-reporting rate, n."""
    g = dfr.groupby(religion_col, dropna=False, sort=True)
    out = (
        pd.DataFrame(
            {
                "n": g.size(),
                "NDA_pct": g["NDA"].mean() * 100.0,
                "HarmScore_mean": g["HarmScore"].mean(),
                "DidNotReport_pct": g["DidNotReport"].mean() * 100.0,
            }
        )
        .reset_index()
        .sort_values(religion_col)
    )
    return out


def religion_reasons_long(
    dfr: pd.DataFrame, religion_col: str = "Religion_display"
) -> pd.DataFrame:
    """Count selections per focused reason, per religion (multiple responses per person possible)."""
    rows: list[dict[str, str | int]] = []
    for rel, sub in dfr.groupby(religion_col, sort=True):
        for col, label in NOREPORT_REASON_FOCUS:
            if col not in sub.columns:
                continue
            s = sub[col]
            m = s.fillna(0).astype(int) == 1
            if s.dtype not in (int, "int64", "Int64"):
                m = s.map(_is_trueish)
            rows.append({"Religion": str(rel), "Reason": label, "Count": int(m.sum())})
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["Religion", "Reason", "Count"])


def compounded_silence_risk(agg: pd.DataFrame) -> pd.Series:
    """Flag groups at or above sample median on both NDA% and not-reporting-barrier % (indicative)."""
    if len(agg) < 2:
        return pd.Series(["—"] * len(agg), index=agg.index, dtype=object)
    m_nda = float(agg["NDA_pct"].median())
    m_nr = float(agg["DidNotReport_pct"].median())
    y = (agg["NDA_pct"] >= m_nda) & (agg["DidNotReport_pct"] >= m_nr)
    return y.map(
        {True: "Flagged (at/above median on both dimensions)", False: "—"}
    )


def _filter_reset_keys() -> tuple[str, ...]:
    return (
        "f_mode",
        "f_q_sector",
        "f_q_gender",
        "f_loc",
        "f_adv_sector",
        "f_adv_gender",
    )


def apply_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Filter rows via sidebar. Quick = one value or all; Advanced = any combination + All/Clear."""
    f = df.copy()
    with st.sidebar:
        st.subheader("Filters")
        st.caption(
            "**Quick** = one sector & one gender, or *All*. **Advanced** = multi-select, like before, with All / Clear."
        )
        if st.button(
            "↺ Reset filters",
            use_container_width=True,
            help="Clear choices and use the full file again (subject to filters below on next run).",
        ):
            for k in _filter_reset_keys():
                st.session_state.pop(k, None)
            st.rerun()

        fmode = st.radio(
            "Filter style",
            ["Quick (recommended)", "Advanced"],
            index=0,
            horizontal=True,
            key="f_mode",
            help="Quick is fastest for a single sector or group. Use Advanced to combine several.",
        )
        quick = fmode == "Quick (recommended)"

        if quick:
            if "Sector" in f.columns:
                sec_opts = sorted(str(x) for x in df["Sector"].dropna().unique().tolist())
                ch = st.selectbox(
                    "Sector",
                    options=["All sectors"] + sec_opts,
                    key="f_q_sector",
                )
                if ch != "All sectors":
                    f = f[f["Sector"].astype(str) == ch]
            if "Gender" in f.columns:
                gopts = sorted(str(x) for x in df["Gender"].dropna().unique().tolist())
                gch = st.selectbox(
                    "Gender",
                    options=["All genders"] + gopts,
                    key="f_q_gender",
                )
                if gch != "All genders":
                    f = f[f["Gender"].astype(str) == gch]
        else:
            if "Sector" in f.columns:
                opts = sorted(str(x) for x in df["Sector"].dropna().unique().tolist())
                a1, a2 = st.columns(2)
                with a1:
                    if st.button("All sectors", use_container_width=True, key="f_sec_all"):
                        st.session_state["f_adv_sector"] = list(opts)
                        st.rerun()
                with a2:
                    if st.button("None", use_container_width=True, key="f_sec_none"):
                        st.session_state["f_adv_sector"] = []
                        st.rerun()
                ms = st.multiselect(
                    "Sectors to include",
                    options=opts,
                    default=opts,
                    key="f_adv_sector",
                )
                if ms:
                    f = f[f["Sector"].astype(str).isin(ms)]
            if "Gender" in f.columns:
                gopts2 = sorted(str(x) for x in df["Gender"].dropna().unique().tolist())
                b1, b2 = st.columns(2)
                with b1:
                    if st.button("All genders", use_container_width=True, key="f_gen_all"):
                        st.session_state["f_adv_gender"] = list(gopts2)
                        st.rerun()
                with b2:
                    if st.button("None", use_container_width=True, key="f_gen_none"):
                        st.session_state["f_adv_gender"] = []
                        st.rerun()
                mg = st.multiselect(
                    "Genders to include",
                    options=gopts2,
                    default=gopts2,
                    key="f_adv_gender",
                )
                if mg:
                    f = f[f["Gender"].astype(str).isin(mg)]

        if "IsUK" in f.columns:
            u = st.selectbox(
                "Location",
                options=["All", "UK", "Non-UK"],
                key="f_loc",
            )
            if u == "UK":
                f = f[f["IsUK"].astype(str) == "UK"]
            elif u == "Non-UK":
                f = f[f["IsUK"].astype(str) == "Non-UK"]

    return f


def plotly_theme() -> dict[str, Any]:
    return {
        "template": "plotly_white",
        "color_discrete_sequence": ["#1f4e79", "#c55a11", "#2e7d32", "#5c2d91", "#0d7377"],
    }


def main() -> None:
    pt = plotly_theme()
    st.set_page_config(
        page_title="NDA Impact Engine",
        page_icon="📊",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(
        """
        <style>
        /* Readability: dark theme keeps light text; light metric cards need explicit dark
           (Streamlit may use divs + -webkit-text-fill, so p/span selectors are not enough). */
        h1, h2, h3 { color: #eceff4 !important; }
        div[data-testid="stMetric"] {
            background-color: #e2e4e8 !important;
            border: 1px solid #9ca3af !important;
            border-radius: 8px;
            padding: 0.75rem 0.5rem;
            /* Default text for anything we don't override */
            color: #0f172a !important;
        }
        /* Every text node under metrics (label + value; DOM varies by Streamlit version) */
        div[data-testid="stMetric"] p,
        div[data-testid="stMetric"] div,
        div[data-testid="stMetric"] span,
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] h1,
        div[data-testid="stMetric"] h2,
        div[data-testid="stMetric"] h3,
        div[data-testid="stMetric"] h4 {
            color: #0f172a !important;
            -webkit-text-fill-color: #0f172a !important;
        }
        /* Smaller label row */
        div[data-testid="stMetricLabel"] p,
        div[data-testid="stMetricLabel"] div,
        div[data-testid="stMetricLabel"] span {
            color: #1e293b !important;
            -webkit-text-fill-color: #1e293b !important;
        }
        /* Main number */
        div[data-testid="stMetricValue"] p,
        div[data-testid="stMetricValue"] div,
        div[data-testid="stMetricValue"] span {
            color: #020617 !important;
            -webkit-text-fill-color: #020617 !important;
        }
        div[data-testid="stMetricDelta"] p,
        div[data-testid="stMetricDelta"] div,
        div[data-testid="stMetricDelta"] span {
            color: #047857 !important;
            -webkit-text-fill-color: #047857 !important;
        }
        p.insight, .stMarkdown p.insight {
            color: #d1d5db !important;
            -webkit-text-fill-color: #d1d5db !important;
            font-size: 0.95rem;
            font-style: italic;
            margin: -0.3rem 0 1rem 0;
        }
        .prio-crit { border-left: 4px solid #f87171; padding-left: 12px; margin: 10px 0; }
        .prio-high { border-left: 4px solid #fb923c; padding-left: 12px; margin: 10px 0; }
        .prio-mid  { border-left: 4px solid #fbbf24; padding-left: 12px; margin: 8px 0; }
        .prio-low  { border-left: 4px solid #60a5fa; padding-left: 12px; margin: 6px 0; }
        /* Dark theme: captions + expander body can inherit near-white on near-white (looks "blank") */
        section.main [data-testid="stCaptionContainer"] p,
        section.main [data-testid="stCaptionContainer"] span,
        section.main [data-testid="stCaptionContainer"] label {
            color: #9ca3af !important;
            -webkit-text-fill-color: #9ca3af !important;
        }
        [data-testid="stExpanderDetails"] p,
        [data-testid="stExpanderDetails"] span,
        [data-testid="stExpanderDetails"] li {
            color: #e5e7eb !important;
            -webkit-text-fill-color: #e5e7eb !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.title("NDA Impact Engine – Evidence for Policy Reform")
    _, center, _ = st.columns([1, 2, 1])
    with center:
        up = st.file_uploader(
            "Upload survey Excel",
            type=["xlsx", "xls"],
            help="The dashboard stays empty until a file is loaded.",
            label_visibility="visible",
        )
    if up is None:
        st.stop()

    try:
        raw = load_excel_from_bytes(up.getvalue())
    except Exception as e:  # noqa: BLE001
        st.error(f"Could not read the Excel file: {e}")
        st.stop()

    if raw.empty or len(raw.columns) < 5:
        st.warning("That file looks empty or too small to be a survey export (need at least a few columns).")
        st.stop()

    st.caption(
        "Interactive evidence for regulators, legislators, and campaigners. "
        "Use **Quick** filters in the sidebar for one sector or gender (fastest) or **Advanced** to combine; **↺ Reset** starts over."
    )
    with st.expander("How to use this app", expanded=False):
        st.markdown(
            """
            0. **Interactive dashboard** (top): slicers, charts, pivot table, and drill-down for a sector — on top of sidebar filters.  
            1. **NDA** = formal or informal NDA. **Harm** sums five impact items. **Severity** counts 
               treatment, discrimination, and sexual harassment items (excludes 'None' rows).  
            2. **Silence Index** blends NDA rate, average harm, non-reporting, and low satisfaction 
               (per sector, scaled 0–100).  
            3. **Filters:** choose **Quick** in the sidebar for dropdowns (All, or one sector / gender) or **Advanced** for multi-select, **All/None** shortcuts, and location. **Export** is at the bottom.
            """
        )

    df0 = build_derived_fields(raw)
    df = apply_sidebar_filters(df0)
    if df.empty:
        st.warning("No rows match the selected filters.")
        st.stop()

    n_total = len(df)
    st.sidebar.markdown("---")
    st.sidebar.metric("Rows (filtered)", f"{n_total:,}")
    st.sidebar.caption("Prioritised insights (local AI)")
    enable_ai_insights = st.sidebar.checkbox(
        "Enable AI-generated insights",
        value=True,
        help="Policy briefs for Critical/High (Ollama): NDA *misuse* in harassment/discrimination & silencing; "
        "translation, actions, and caveats. Injects DBT *Make Work Pay* consultation framing into the model input. "
        "Set LLM_STRICT_GROUNDING=0 to skip output checks (not recommended).",
    )
    narrative_synthesis = st.sidebar.checkbox(
        "Cross-insight narrative (LLM)",
        value=False,
        help="Weaves the top 5 precomputed findings into one story (same data only; no new numbers).",
        disabled=not enable_ai_insights,
    )
    ollama_model = st.sidebar.text_input(
        "Ollama model",
        value=default_model(),
        help="Use the exact name from `ollama list` (e.g. llama3:latest). The app also tries to map llama3 → a tagged name. If Streamlit runs on another machine, set OLLAMA_HOST to a reachable Ollama URL (localhost here is the machine running the app, not your laptop if the app is on a server).",
    )

    render_interactive_dashboard(df)

    # —— Section 1: Overview
    st.header("1. Overview")
    m_nda = 100.0 * float(df["NDA"].mean()) if n_total else 0.0
    m_mh = (
        100.0 * float((df.get("Impact_MentalHealth", 0).map(_is_trueish)).mean())
        if "Impact_MentalHealth" in df.columns
        else 0.0
    )
    m_norep = 100.0 * float(df["IsNoReport"].mean()) if "IsNoReport" in df.columns else 0.0
    m_harm = float(df["HarmScore"].mean())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cases involving NDAs", f"{m_nda:.1f}%", help="Formal or informal NDA")
    c2.metric("Mental health impact reported", f"{m_mh:.1f}%", help="Impact_MentalHealth")
    c3.metric("Did not report (employer)", f"{m_norep:.1f}%", help="ReportingType = No report")
    c4.metric("Average harm score", f"{m_harm:.2f}", help="0–5 (five impact items)")
    st.markdown(
        '<p class="insight">Use these as headline indicators: NDA prevalence, self-reported harm, '
        "and barriers to coming forward.</p>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.header("2. Prioritised insights")
    st.caption(
        "Precomputed, scored patterns (other sections do the numbers). For **Critical / High**, an optional local LLM (Ollama) "
        "can produce a **policy brief** (translation, *why it matters*, evidence-linked next steps, caveats) — **not** new stats, "
        "re-ranking, or invented patterns. The AI is instructed to treat findings in the **misuse of NDAs** in **harassment, "
        "discrimination, and silencing** contexts (not generic commercial NDAs) and to align with the UK *Make Work Pay* "
        "consultation framing embedded in the LLM input. The **Evidence (data)** under each card is still authoritative for numbers. "
        "Optional **cross-insight narrative** in the sidebar uses the same rules."
    )
    st.markdown(
        f"**Score** = 0.5×effect + 0.3×significance + 0.2×relevance (0–1). "
        f"Significance: p&lt;0.01 → 1.0, p&lt;0.05 → 0.7, else 0.3. "
        f"**Tiers:** ≥0.75 Critical, ≥0.6 High, ≥0.4 Medium, else Low. Correlation **≠** causation."
    )
    prior = discover_prioritised_insights(df)
    compound_flags = discover_compounded_risk_signals(df, prior)
    _base = ollama_base_url()
    _ollama_ok = is_ollama_running(_base)

    st.subheader("🚨 Key Findings")
    st.caption("The three strongest patterns in this data.")
    if prior:
        for rank, it in enumerate(
            sorted(prior, key=lambda x: -x.impact_score)[:3], start=1
        ):
            st.markdown(
                f"**{rank}.** {it.title}"
            )
    else:
        st.caption("No key findings with the current filters — try widening your selection.")

    st.subheader("⚠️ Compounded risk signals")
    st.caption("Sectors or groups that appear in multiple serious findings, or score above average on several warning signs at once.")
    if compound_flags:
        for fl in compound_flags:
            st.markdown(
                f"**{fl.entity}**  \n{fl.reason}"
            )
    else:
        st.caption("No compounded risk flags for this view.")

    if prior and len(prior) >= 2:
        st.subheader("Narrative across top findings (AI)")
        st.caption(
            f"Stitches the top {min(len(prior), LLM_SYNTHESIS_MAX)} prioritised items by impact score (up to {LLM_SYNTHESIS_MAX} blocks passed to the model). "
            "Turn on “Cross-insight narrative (LLM)” in the sidebar to generate it."
        )
        if not enable_ai_insights:
            st.caption("_Enable **AI-generated insights** in the sidebar to use this._")
        elif not narrative_synthesis:
            st.caption("_Enable **Cross-insight narrative (LLM)** in the sidebar to generate this._")
        elif not _ollama_ok:
            st.warning("Start Ollama to generate the cross-insight narrative (same host as the policy briefs).")
        else:
            syn_list = sorted(prior, key=lambda x: -x.impact_score)[:LLM_SYNTHESIS_MAX]
            _syn_pl = build_synthesis_payload(
                [(x.title, x.raw_description) for x in syn_list],
                max_items=LLM_SYNTHESIS_MAX,
            )
            syn_out = cached_synthesis_narrative(_syn_pl, ollama_model, _base)
            if syn_out and not str(syn_out).startswith("["):
                st.markdown(syn_out)
            elif syn_out:
                if str(syn_out).startswith("[Guardrail"):
                    st.warning(syn_out)
                else:
                    st.error(syn_out)
            st.caption(
                "Association ≠ causation. This is an interpretive layer only; the tiered cards below are the detailed evidence."
            )

    if not prior:
        st.info("Not enough rows or no strong patterns met the effect thresholds. Try fewer filters or a larger sample.")
    else:
        if enable_ai_insights and not _ollama_ok:
            st.warning(
                "⚠️ Local AI not running. Start Ollama with: `ollama run llama3` — "
                f"or ensure the API is up at `{_base}`. Raw statistical text is shown below."
            )
        by_level: dict[str, list] = {"Critical": [], "High": [], "Medium": [], "Low": []}
        for it in prior:
            by_level.setdefault(it.impact_level, []).append(it)

        ch_pool = [x for x in prior if x.impact_level in ("Critical", "High")]
        ch_pool.sort(key=lambda x: -x.impact_score)
        llm_key_set = {
            (x.title, x.raw_description) for x in ch_pool[:LLM_MAX_INSIGHTS]
        }

        def _card(it: Any) -> None:
            level = it.impact_level
            do_llm = (it.title, it.raw_description) in llm_key_set
            brief = ""
            if (
                enable_ai_insights
                and _ollama_ok
                and level in ("Critical", "High")
                and do_llm
            ):
                payload = build_insight_payload(it.title, it.raw_description)
                brief = cached_policy_rewrite(payload, ollama_model, _base)
            with st.container():
                st.markdown(f"**{it.title}**")
                st.caption(
                    f"**{level}** · Impact score **{it.impact_score:.2f}** · {it.test_name or 'n/a'}"
                )
                if (
                    enable_ai_insights
                    and level in ("Critical", "High")
                    and do_llm
                ):
                    st.markdown("**AI policy brief**")
                    st.caption(
                        "_Framed for **NDA misuse** in workplace misconduct and silencing (see GOV *Make Work Pay* consultation context in the model input). "
                        "Numbers and tests are only authoritative in **Evidence (data)** below._"
                    )
                    if not _ollama_ok:
                        st.caption("_Ollama not reachable — see warning above. Evidence below is unchanged._")
                    elif brief and not str(brief).startswith("["):
                        st.markdown(brief)
                    elif brief:
                        if str(brief).startswith("[Guardrail"):
                            st.warning(brief)
                        else:
                            st.error(brief)
                elif (
                    enable_ai_insights
                    and level in ("Critical", "High")
                    and not do_llm
                ):
                    st.caption(
                        f"_(Not in top {LLM_MAX_INSIGHTS} Critical/High by impact score here — data only, no extra LLM call.)_"
                    )
                st.markdown("**Evidence (data)**")
                st.markdown(it.raw_description)
                st.caption(f"Involved: {', '.join(it.involved_variables)}")

        st.subheader("Critical")
        if not by_level.get("Critical"):
            st.caption("_No Critical-tier items in this filter._")
        for it in by_level.get("Critical", []):
            _card(it)
        st.subheader("High impact")
        if not by_level.get("High"):
            st.caption("_No High-tier items in this filter._")
        for it in by_level.get("High", []):
            _card(it)
        st.subheader("Medium impact")
        if not by_level.get("Medium"):
            st.caption("_No Medium-tier items in this filter._")
        for it in by_level.get("Medium", []):
            _card(it)
        st.subheader("Lower priority")
        if not by_level.get("Low"):
            st.caption("_No Low-tier items in this filter._")
        for it in by_level.get("Low", []):
            _card(it)

    st.divider()
    st.header("3. Insight engine: hidden patterns")
    st.caption("Hidden insights you wouldn’t see at a glance — statistical screens, not proof of causation.")
    st.markdown(
        "This block scans correlations (point-biserial / Spearman), **χ²** associations, group contrasts, **sector** outliers "
        "(*z* vs other sectors), **risk combinations** (joint shares vs independence), and **not-reporting** reason spikes. "
        f"**Strong-only rule:** p &lt; 0.05 (where applicable), minimum effect, and n ≥ {MIN_SAMPLE} in the filtered sample for most tests."
    )
    with st.expander("What counts as a ‘strong’ insight here?", expanded=False):
        st.markdown(
            """
            - **Correlations:** point-biserial (binary × numeric) and Spearman (ordinal harm × severity) with a minimum |r|.
            - **Categorical vs NDA:** chi-squared, Cramér’s V, expected counts ≥ 5.
            - **Group lift:** two-proportion *z* vs everyone else, meaningful lift, minimum group size.
            - **Sectors:** *z* of sector rate vs the cross-sector mean (only the strongest outlier per metric shown).
            - **Clusters:** co-occurrence of events vs multiply-independent benchmark (e.g. NDA & high-harm tercile).
            """
        )
    insights = generate_all_insights(df)
    render_insight_cards(insights)

    st.divider()
    st.header("4. NDA vs no NDA")
    st.caption("Compare people with any NDA to those without; clarifies whether NDAs sit alongside worse outcomes.")
    g = (
        df.groupby("NDA", dropna=False)
        .agg(
            n=("NDA", "size"),
            harm_mean=("HarmScore", "mean"),
            reported=("ReportedToEmployer", "mean"),
            sat_mean=("Satisfaction_Combined", "mean"),
        )
        .reset_index()
    )
    g["label"] = g["NDA"].map({True: "With NDA", False: "No NDA"})
    c1, c2, c3 = st.columns(3)
    fig_harm = px.bar(
        g,
        x="label",
        y="harm_mean",
        text_auto=".2f",
        color="label",
        color_discrete_sequence=pt["color_discrete_sequence"][:2],
        labels={"harm_mean": "Average harm score", "label": ""},
        title="Average harm score",
    )
    fig_harm.update_layout(**{k: v for k, v in pt.items() if k in ("template",)})
    fig_harm.update_layout(showlegend=False)
    c1.plotly_chart(fig_harm, use_container_width=True)

    fig_rep = px.bar(
        g,
        x="label",
        y="reported",
        text_auto=".0%",
        color="label",
        color_discrete_sequence=pt["color_discrete_sequence"][:2],
        labels={"reported": "Reporting to employer (share)", "label": ""},
        title="Reporting rate",
    )
    fig_rep.update_layout(yaxis_tickformat=",.0%", showlegend=False)
    c2.plotly_chart(fig_rep, use_container_width=True)

    g_sat = g.dropna(subset=["sat_mean"])
    fig_sat = px.bar(
        g_sat,
        x="label",
        y="sat_mean",
        text_auto=".2f",
        color="label",
        color_discrete_sequence=pt["color_discrete_sequence"][:2],
        labels={"sat_mean": "Mean satisfaction (formal or informal path)", "label": ""},
        title="Satisfaction (where reported)",
    )
    fig_sat.update_layout(showlegend=False)
    c3.plotly_chart(fig_sat, use_container_width=True)
    st.markdown(
        '<p class="insight">If harm is higher and reporting or satisfaction is lower in NDA cases, '
        "NDAs are associated with worse harm–silence dynamics (correlation, not proof of causation).</p>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.header("5. Severity vs NDA use")
    st.caption("Do NDAs co-occur with more complex or severe experience types (treatment, discrimination, harassment flags)?")
    s_tab = (
        df.groupby("NDA")["SeverityScore"]
        .agg(["mean", "median", "std", "count"])
        .round(2)
    )
    st.dataframe(s_tab, use_container_width=True)
    dfp = df.assign(
        NDA_group=df["NDA"].map({True: "With NDA", False: "No NDA", np.nan: "Unknown"})
    )
    fig_v = px.histogram(
        dfp,
        x="SeverityScore",
        color="NDA_group",
        barmode="overlay",
        opacity=0.6,
        nbins=30,
        color_discrete_sequence=pt["color_discrete_sequence"],
        labels={"SeverityScore": "Severity score (count of flags)"},
    )
    fig_v.update_layout(
        **{k: v for k, v in pt.items() if k in ("template",)},
        legend_title="",
    )
    st.plotly_chart(fig_v, use_container_width=True)
    st.markdown(
        '<p class="insight">Severe or multi-type experiences often cluster with NDA use—worth targeting '
        "oversight and support where complexity is high.</p>",
        unsafe_allow_html=True,
    )

    st.divider()
    st.header("6. Sector risk: Silence Index")
    st.caption("Higher = higher blend of NDA use, average harm, non-reporting, and low satisfaction in that sector.")
    si = sector_silence_index(df)
    if not si.empty:
        top = si.head(15)
        fig_si = px.bar(
            top.sort_values("SilenceIndex", ascending=True),
            x="SilenceIndex",
            y="Sector",
            orientation="h",
            labels={"SilenceIndex": "Silence Index (0–100, within sample)", "Sector": ""},
        )
        fig_si.update_layout(**{k: v for k, v in pt.items() if k in ("template",)})
        st.plotly_chart(fig_si, use_container_width=True)
        st.dataframe(
            si[
                [
                    "Sector",
                    "SilenceIndex",
                    "NDA_rate",
                    "avg_harm",
                    "no_report_rate",
                    "low_sat_rate",
                    "n",
                ]
            ].head(20),
            use_container_width=True,
            hide_index=True,
        )
    st.markdown(
        '<p class="insight">Sectors at the top warrant targeted policy attention: transparency, NDA limitations, and reporting routes.</p>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.header("7. Why people do not report")
    st.caption("Counts of each barrier selected (multiple answers allowed per respondent).")
    reasons = noreport_reason_aggregates(df)
    if not reasons.empty:
        fig_r = px.bar(
            x=reasons.values,
            y=reasons.index,
            orientation="h",
            labels={"x": "Times selected", "y": "Barrier"},
        )
        fig_r.update_layout(
            yaxis={"categoryorder": "total ascending"},
            **{k: v for k, v in pt.items() if k in ("template",)},
        )
        st.plotly_chart(fig_r, use_container_width=True)
    st.markdown(
        '<p class="insight">Fear of retaliation, disbelief, and trauma are common—reforms should make reporting safe and credible.</p>',
        unsafe_allow_html=True,
    )

    st.divider()
    st.header("8. Hidden patterns across religious groups")
    st.caption(
        "Community-level **patterns** (not causes of behaviour). Small groups are combined to avoid unstable estimates. "
        "Differences can reflect many factors, including workplace, sector, and local culture—not religion alone."
    )
    st.info(
        "**Findings are indicative** and may be influenced by sample size, survey design, and unobserved confounders. "
        f"Religion categories with fewer than {RELIGION_MIN_N} responses are combined into “{OTHER_REL_LABEL}”."
    )
    if "Religion" not in df.columns:
        st.warning("This dataset has no `Religion` column; skip this section or add the field in your export.")
    else:
        dfr = add_religion_display_column(df)
        ag = religion_aggregate_metrics(dfr)
        if ag.empty or len(ag) < 1:
            st.caption("Not enough data after grouping.")
        else:
            # --- Chart 1: NDA rate
            f1 = px.bar(
                ag,
                x="Religion_display",
                y="NDA_pct",
                text_auto=".1f",
                labels={
                    "NDA_pct": "NDA rate (%)",
                    "Religion_display": "Religious group (aggregated where n is small)",
                },
                title="NDA rate by religious group (share of respondents with any NDA)",
            )
            f1.update_layout(
                xaxis_tickangle=-28,
                **{k: v for k, v in pt.items() if k in ("template",)},
            )
            f1.update_traces(textposition="outside")
            st.plotly_chart(f1, use_container_width=True)
            st.markdown(
                '<p class="insight">Variation in NDA usage is observed across religious groups; interpret alongside '
                "sector, role, and local policy context.</p>",
                unsafe_allow_html=True,
            )

            # --- Chart 2: Harm
            f2 = px.bar(
                ag,
                x="Religion_display",
                y="HarmScore_mean",
                text_auto=".2f",
                labels={
                    "HarmScore_mean": "Average harm score (0–5)",
                    "Religion_display": "Religious group",
                },
                title="Average harm score by religious group (five impact items summed)",
            )
            f2.update_layout(
                xaxis_tickangle=-28,
                **{k: v for k, v in pt.items() if k in ("template",)},
            )
            f2.update_traces(textposition="outside")
            st.plotly_chart(f2, use_container_width=True)
            st.markdown(
                '<p class="insight">Differences in average harm suggest varied experiences across groups; they do not '
                "imply a single cause.</p>",
                unsafe_allow_html=True,
            )

            # --- Chart 3: Non-reporting (DidNotReport)
            f3 = px.bar(
                ag,
                x="Religion_display",
                y="DidNotReport_pct",
                text_auto=".1f",
                labels={
                    "DidNotReport_pct": "Share with any not-reporting barrier ticked (%)",
                    "Religion_display": "Religious group",
                },
                title="Non-reporting reasons selected (at least one) by religious group (%)",
            )
            f3.update_layout(
                xaxis_tickangle=-28,
                **{k: v for k, v in pt.items() if k in ("template",)},
            )
            f3.update_traces(textposition="outside")
            st.plotly_chart(f3, use_container_width=True)
            st.markdown(
                '<p class="insight">Some groups show higher reported barrier tick rates, which may connect to perceived risks '
                "or access to support—not to any group as a monolith.</p>",
                unsafe_allow_html=True,
            )

            # --- Chart 4: Top reasons (grouped bar)
            long_r = religion_reasons_long(dfr)
            if not long_r.empty and long_r["Count"].sum() > 0:
                f4 = px.bar(
                    long_r,
                    x="Religion",
                    y="Count",
                    color="Reason",
                    barmode="group",
                    color_discrete_sequence=pt["color_discrete_sequence"],
                    labels={
                        "Count": "Times selected (multiple reasons per person possible)",
                        "Religion": "Religious group",
                    },
                    title="Selected barriers to reporting (key reasons, counts by group)",
                )
                f4.update_layout(
                    xaxis_tickangle=-28,
                    barmode="group",
                    legend_title="Barrier",
                    template=pt["template"],
                )
                st.plotly_chart(f4, use_container_width=True)
            else:
                st.caption("No `NoReportDecision_*` data available for the focused reason list.")
            st.markdown(
                '<p class="insight">Retaliation, career, shame, and trauma are policy-relevant themes to watch when '
                "tailoring support by community context—without stigmatising any group.</p>",
                unsafe_allow_html=True,
            )

            # --- Bonus: table + compounded silence risk
            st.subheader("Summary table: compounded silence risk (indicative)")
            tshow = ag.copy()
            tshow["Compounded silence risk"] = compounded_silence_risk(ag)
            tshow = tshow.rename(
                columns={
                    "Religion_display": "Religious group (aggregated where n<5)",
                    "n": "n",
                    "NDA_pct": "NDA %",
                    "HarmScore_mean": "Harm (avg)",
                    "DidNotReport_pct": "Not-reporting barriers %*",
                }
            )
            st.caption(
                "*% of respondents who selected **at least one** `NoReportDecision_*` reason (synthetic and live data can differ)."
            )
            display_cols = [
                "Religious group (aggregated where n<5)",
                "n",
                "NDA %",
                "Harm (avg)",
                "Not-reporting barriers %*",
                "Compounded silence risk",
            ]
            tshow = tshow[[c for c in display_cols if c in tshow.columns]]
            st.dataframe(tshow, use_container_width=True, hide_index=True)
            st.markdown(
                f"**Compounded silence risk** flags groups with both NDA % and the not-reporting-barriers % metric at or "
                f"above the **median** across groups in this sample (n≥{RELIGION_MIN_N} per label before aggregation; “Other” "
                "combines smaller categories). This is not a diagnosis of cause; use to prioritise follow-up work."
            )
            st.markdown(
                '<p class="insight">Use this table to prioritise further disaggregation and qualitative research, '
                "not to label communities.</p>",
                unsafe_allow_html=True,
            )

    st.divider()
    st.subheader("Export")
    ex_cols = [
        c
        for c in [
            "Sector",
            "Religion",
            "Gender",
            "IsUK",
            "ReportingType",
            "NDA",
            "HarmScore",
            "SeverityScore",
            "Satisfaction_Combined",
            "IsNoReport",
            "DidNotReport",
        ]
        if c in df.columns
    ]
    out_df = df[ex_cols] if ex_cols else df
    st.download_button(
        "Download filtered data (CSV)",
        data=out_df.to_csv(index=False).encode("utf-8"),
        file_name="nda_impact_engine_filtered.csv",
        mime="text/csv",
    )
    lines = [
        f"NDA Impact Engine – summary ({n_total} rows)",
        f"NDA prevalence: {m_nda:.1f}%",
        f"Did not report (employer): {m_norep:.1f}%",
        f"Average harm: {m_harm:.2f} / 5",
    ]
    st.download_button(
        "Download summary (TXT)",
        data="\n".join(lines) + "\n",
        file_name="nda_impact_engine_summary.txt",
        mime="text/plain",
    )


if __name__ == "__main__":
    main()
