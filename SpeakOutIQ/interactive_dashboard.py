"""
Interactive explorer: slicers, Plotly charts, pivot-style table, and correlation views.
Reuses the already sidebar-filtered dataframe; dashboard slicers refine further for this block only.
"""

from __future__ import annotations

import inspect
from typing import Any, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def _st_plotly_supports_on_select() -> bool:
    try:
        return "on_select" in inspect.signature(st.plotly_chart).parameters
    except (TypeError, ValueError):
        return False


def _plotly_chart(
    fig: go.Figure,
    *,
    key: str,
) -> None:
    if _st_plotly_supports_on_select():
        st.plotly_chart(
            fig,
            on_select="rerun",
            key=key,
            selection_mode="points",
            use_container_width=True,
        )
    else:
        st.plotly_chart(fig, use_container_width=True, key=key)


def _selection_from_plotly_key(key: str) -> list[dict[str, Any]]:
    if key not in st.session_state:
        return []
    state = st.session_state[key]
    if state is None:
        return []
    if isinstance(state, dict):
        sel = state.get("selection") or state.get("select") or {}
        pts = sel.get("points") or sel.get("point_indices") or []
        if isinstance(pts, list):
            return [p for p in pts if isinstance(p, dict)]
    return []


def _apply_dash_slicers(
    d: pd.DataFrame,
    *,
    nda: str,
    rep: str,
    loc: str,
) -> pd.DataFrame:
    out = d
    if nda == "With NDA" and "NDA" in out.columns:
        out = out[out["NDA"].map(lambda x: bool(x) if pd.notna(x) else False)]
    elif nda == "No NDA" and "NDA" in out.columns:
        out = out[~out["NDA"].map(lambda x: bool(x) if pd.notna(x) else True)]
    if rep != "All" and "ReportingType" in out.columns:
        out = out[out["ReportingType"].astype(str) == rep]
    if loc == "UK" and "IsUK" in out.columns:
        out = out[out["IsUK"].astype(str) == "UK"]
    elif loc == "Non-UK" and "IsUK" in out.columns:
        out = out[out["IsUK"].astype(str) == "Non-UK"]
    return out


# Static streamlit-plotly keys used in this dashboard (selection state lives in session_state).
_DASH_PLOTLY_KEYS: tuple[str, ...] = (
    "dash_pie_nda",
    "dash_pie_rt",
    "dash_bar_harm",
    "dash_bar_nda_rate",
    "dash_sun",
    "dash_heat_corr",
    "dash_scatter",
)


def _default_sector_drill_options(df: pd.DataFrame) -> list[str]:
    if "Sector" in df.columns:
        return ["(all)"] + sorted(df["Sector"].dropna().astype(str).unique().tolist())
    return ["(all)"]


def _reset_dashboard_state(df: pd.DataFrame) -> None:
    """Return slicers, drill, pivot, and plot selections to their initial defaults."""
    st.session_state["dash_slicer_nda"] = "All"
    st.session_state["dash_slicer_loc"] = "All"
    st.session_state["dash_slicer_report"] = "All"
    st.session_state["dash_drill_sector"] = _default_sector_drill_options(df)[0]
    for k in _DASH_PLOTLY_KEYS:
        st.session_state.pop(k, None)
    for k in list(st.session_state.keys()):
        if k.startswith("cd_") and k.endswith("_mini"):
            st.session_state.pop(k, None)
    for k in ("pivot_row", "pivot_col", "pivot_val"):
        st.session_state.pop(k, None)


def _numeric_corr_frame(d: pd.DataFrame) -> pd.DataFrame:
    cols: list[pd.Series] = []
    names: list[str] = []
    if "HarmScore" in d.columns:
        s = pd.to_numeric(d["HarmScore"], errors="coerce")
        cols.append(s)
        names.append("HarmScore")
    if "SeverityScore" in d.columns:
        s = pd.to_numeric(d["SeverityScore"], errors="coerce")
        cols.append(s)
        names.append("SeverityScore")
    if "NDA" in d.columns:
        cols.append(d["NDA"].map(lambda x: 1.0 if bool(x) else 0.0).astype(float))
        names.append("NDA(0/1)")
    if "IsNoReport" in d.columns:
        cols.append(d["IsNoReport"].map(lambda x: 1.0 if bool(x) else 0.0).astype(float))
        names.append("IsNoReport(0/1)")
    if "DidNotReport" in d.columns:
        cols.append(d["DidNotReport"].map(lambda x: 1.0 if bool(x) else 0.0).astype(float))
        names.append("DidNotReport(0/1)")
    if not cols:
        return pd.DataFrame()
    m = pd.concat(cols, axis=1)
    m.columns = names
    return m


def _drill_down_sector(
    d: pd.DataFrame,
    sector: str,
) -> None:
    if "Sector" not in d.columns or not sector or sector == "(all)":
        return
    sub = d[d["Sector"].astype(str) == sector]
    n = len(sub)
    st.markdown(f"**{sector}** — *n* = {n:,}")
    c1, c2, c3, c4 = st.columns(4)
    if n:
        m_nda = 100.0 * float(sub["NDA"].mean()) if "NDA" in sub.columns else float("nan")
        m_harm = float(sub["HarmScore"].mean()) if "HarmScore" in sub.columns else float("nan")
        m_sev = float(sub["SeverityScore"].mean()) if "SeverityScore" in sub.columns else float("nan")
        m_nr = 100.0 * float(sub["IsNoReport"].mean()) if "IsNoReport" in sub.columns else float("nan")
    else:
        m_nda = m_harm = m_sev = m_nr = float("nan")
    c1.metric("NDA %", f"{m_nda:.1f}%" if n else "—")
    c2.metric("Mean harm", f"{m_harm:.2f}" if n else "—")
    c3.metric("Mean severity (count)", f"{m_sev:.2f}" if n else "—")
    c4.metric("No report to employer", f"{m_nr:.1f}%" if n else "—")
    m2 = _numeric_corr_frame(sub)
    if len(m2) > 1 and m2.shape[0] >= 2:
        c = m2.corr(numeric_only=True, min_periods=2)
        st.caption("Correlations *within this sector* (pairwise, numeric fields above).")
        fig_h = px.imshow(
            c,
            text_auto=".2f",
            color_continuous_scale="RdBu",
            zmin=-1.0,
            zmax=1.0,
            aspect="auto",
        )
        fig_h.update_layout(margin=dict(l=40, r=20, t=20, b=40), height=360)
        st.plotly_chart(fig_h, use_container_width=True, key=f"cd_{sector}_mini")
    elif n and len(m2) <= 1:
        st.caption("Not enough numeric columns for a within-sector correlation heatmap.")


def render_interactive_dashboard(df: pd.DataFrame) -> None:
    d_top, d_btn = st.columns((4, 1))
    with d_top:
        st.header("Interactive dashboard")
        st.caption(
            "Slicers **below** only affect this block (on top of your sidebar filters). "
            "Use **Drill into sector** to mirror “click through”; chart selections are shown when supported by your Streamlit version."
        )
    with d_btn:
        st.write("")
        st.write("")
        if st.button(
            "↺ Reset dashboard",
            key="dash_reset",
            use_container_width=True,
            help="Slicers → All, drill → (all), clear chart selections, pivot to first options. Sidebar file filters are unchanged.",
        ):
            _reset_dashboard_state(df)
            st.rerun()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        nda_s = st.selectbox(
            "Slicer: NDA",
            ("All", "With NDA", "No NDA"),
            key="dash_slicer_nda",
        )
    with c2:
        rt_choices: tuple[str, ...] = ("All",)
        if "ReportingType" in df.columns:
            u = sorted({str(x) for x in df["ReportingType"].dropna().unique() if str(x) and str(x) != "nan"})
            rt_choices = ("All",) + tuple(u) if u else ("All",)
        rep_s = st.selectbox("Slicer: reporting", rt_choices, key="dash_slicer_report")
    with c3:
        loc_s = st.selectbox(
            "Slicer: location",
            ("All", "UK", "Non-UK"),
            key="dash_slicer_loc",
        )
    with c4:
        st.caption("Use **↺ Reset dashboard** (top right) to restore this block; sidebar **↺ Reset** clears file filters.")

    d = _apply_dash_slicers(df, nda=nda_s, rep=rep_s, loc=loc_s)
    if d.empty:
        st.warning("No rows match the dashboard slicers. Widen a slicer or the sidebar filters.")
        return

    n_d = len(d)
    st.metric("Rows in this dashboard view", f"{n_d:,}")

    # When Streamlit supports plotly on_select, bar-chart clicks can suggest a sector (x = sector name on horizontal bars).
    b_sel_nda = _selection_from_plotly_key("dash_bar_nda_rate")
    b_sel_harm = _selection_from_plotly_key("dash_bar_harm")
    picked_sector: Optional[str] = None
    if "Sector" in d.columns:
        valid_sec = set(d["Sector"].dropna().astype(str))
        for ev in b_sel_nda + b_sel_harm:
            for key in ("y", "x", "text"):
                v = ev.get(key)
                if v is not None and str(v) in valid_sec:
                    picked_sector = str(v)
                    break
            if picked_sector:
                break
            lab = ev.get("label")
            if isinstance(lab, str) and lab in valid_sec:
                picked_sector = lab
                break

    sec_opts = (
        ["(all)"] + sorted(d["Sector"].dropna().astype(str).unique().tolist())
        if "Sector" in d.columns
        else ["(all)"]
    )
    st.subheader("Drill through & correlations")
    dd1, dd2 = st.columns((1, 2))
    with dd1:
        if (
            "dash_drill_sector" in st.session_state
            and st.session_state.get("dash_drill_sector") not in sec_opts
        ):
            st.session_state["dash_drill_sector"] = sec_opts[0]
        drill = st.selectbox(
            "Drill into sector (detail + mini-correlation)",
            sec_opts,
            key="dash_drill_sector",
        )
    from_chart = bool(
        (b_sel_nda or b_sel_harm) and picked_sector and picked_sector in sec_opts[1:],
    )
    effective = picked_sector if from_chart else drill
    with dd2:
        if from_chart and picked_sector:
            st.caption(
                f"**Chart selection:** {picked_sector} — details below. "
                "The dropdown is unchanged; use it to explore another sector without re-clicking the chart."
            )
    if effective == "(all)":
        st.caption("Pick a sector in the list (or a bar in **NDA %** / **mean harm** charts) for segment stats and a mini correlation matrix.")
    else:
        _drill_down_sector(d, effective)

    tab_a, tab_b, tab_c = st.tabs(
        ("Charts", "Correlations & scatter", "Pivot & cross-tab"),
    )

    with tab_a:
        g1, g2 = st.columns(2)
        with g1:
            if "NDA" in d.columns:
                vc = d["NDA"].map(lambda x: "With NDA" if bool(x) else "No NDA")
                figp = px.pie(
                    vc.value_counts().reset_index(),
                    values="count",
                    names="NDA",
                    title="NDA in this view",
                )
                _plotly_chart(figp, key="dash_pie_nda")
            else:
                st.caption("No NDA column.")
        with g2:
            if "ReportingType" in d.columns:
                rt = d["ReportingType"].astype(str)
                top = rt.value_counts().head(7)
                rest = rt[~rt.isin(top.index)].shape[0]
                ser = top.copy()
                if rest:
                    ser = pd.concat([ser, pd.Series({"Other / missing": int(rest)})])
                fig2 = px.pie(
                    values=ser.values,
                    names=ser.index.astype(str),
                    title="Reporting type (top categories)",
                )
                _plotly_chart(fig2, key="dash_pie_rt")
            else:
                st.caption("No ReportingType column.")

        g3, g4 = st.columns(2)
        with g3:
            if "Sector" in d.columns and "HarmScore" in d.columns:
                hm = d.groupby("Sector", dropna=False).agg(
                    n=("HarmScore", "size"),
                    mean_harm=("HarmScore", "mean"),
                ).reset_index()
                hm = hm[hm["n"] >= 1].sort_values("mean_harm", ascending=False).head(15)
                fgb = px.bar(
                    hm,
                    x="mean_harm",
                    y="Sector",
                    orientation="h",
                    title="Mean harm score by sector (top 15, by mean harm)",
                    labels={"mean_harm": "Mean harm (0–5)"},
                )
                fgb.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
                _plotly_chart(fgb, key="dash_bar_harm")
            else:
                st.caption("Need Sector and HarmScore for this chart.")
        with g4:
            if "Sector" in d.columns and "NDA" in d.columns:
                g_nda = d.groupby("Sector", dropna=False).agg(
                    n=("NDA", "size"),
                    rate=("NDA", "mean"),
                )
                g_nda = g_nda[g_nda["n"] >= 1].reset_index()
                g_nda = g_nda.sort_values("rate", ascending=False).head(15)
                g_nda["NDA %"] = 100.0 * g_nda["rate"]
                fgn = px.bar(
                    g_nda,
                    x="NDA %",
                    y="Sector",
                    orientation="h",
                    title="NDA rate by sector (top 15 by rate, min 1 row)",
                )
                fgn.update_layout(yaxis={"categoryorder": "total ascending"}, height=420)
                _plotly_chart(fgn, key="dash_bar_nda_rate")
            else:
                st.caption("Need Sector and NDA for this chart.")

        if "Sector" in d.columns and "NDA" in d.columns and "HarmScore" in d.columns:
            try:
                sun = d.copy()
                sun["NDA_label"] = sun["NDA"].map(lambda x: "With NDA" if bool(x) else "No NDA")
                stc = sun.groupby(["Sector", "NDA_label"], dropna=False).size().reset_index(name="n")
                stc = stc[stc["n"] > 0]
                top_sec = d["Sector"].value_counts().head(12).index
                stc = stc[stc["Sector"].isin(top_sec)]
                if not stc.empty and len(stc) > 1:
                    figs = px.sunburst(
                        stc,
                        path=["Sector", "NDA_label"],
                        values="n",
                        title="Sunburst: sector → NDA (12 largest sectors by count)",
                    )
                    st.plotly_chart(figs, use_container_width=True, key="dash_sun")
            except Exception:  # noqa: BLE001
                st.caption("Sunburst could not be built for this selection.")

    with tab_b:
        m2 = _numeric_corr_frame(d)
        if m2.shape[1] < 2 or m2.shape[0] < 2:
            st.caption("Not enough numeric / binary columns to compute a correlation matrix.")
        else:
            cmat = m2.corr(numeric_only=True, min_periods=2)
            figh = px.imshow(
                cmat,
                text_auto=".2f",
                color_continuous_scale="RdBu",
                zmin=-1.0,
                zmax=1.0,
                title="Pairwise correlation (this dashboard view)",
                aspect="auto",
            )
            figh.update_layout(height=500)
            st.plotly_chart(figh, use_container_width=True, key="dash_heat_corr")

        st.subheader("Harm vs severity (jitter; colour = NDA)")
        if "HarmScore" in d.columns and "SeverityScore" in d.columns:
            plot_df = d.sample(n=min(4000, len(d)), random_state=42) if len(d) > 4000 else d
            plot_df = plot_df.copy()
            if "NDA" in plot_df.columns:
                plot_df["_nda_c"] = plot_df["NDA"].map(
                    lambda x: "With NDA" if bool(x) else "No NDA"
                )
            figs2 = px.scatter(
                plot_df,
                x="SeverityScore",
                y="HarmScore",
                color="_nda_c" if "_nda_c" in plot_df.columns else None,
                title="Severity score vs harm score (sample if large)",
                labels={"SeverityScore": "Severity (count of flags)", "HarmScore": "Harm (0–5)"},
                opacity=0.35,
            )
            figs2.update_traces(marker=dict(size=6))
            _plotly_chart(figs2, key="dash_scatter")
            if m2.shape[0] >= 2 and "HarmScore" in m2.columns and "SeverityScore" in m2.columns:
                pair = m2[["HarmScore", "SeverityScore"]].dropna()
                if len(pair) >= 2:
                    r = float(pair["HarmScore"].corr(pair["SeverityScore"]))
                    st.caption(
                        f"Pearson *r* (harm, severity) in this view: **{r:.3f}** (correlation is not causation)."
                    )
        else:
            st.caption("Need HarmScore and SeverityScore for scatter.")

    with tab_c:
        st.caption("Build a **pivot-style** table: pick row/column fields and a measure. Like Excel, empty combinations show as 0 for counts.")
        dim_cols = [c for c in ("Sector", "Gender", "ReportingType", "IsUK") if c in d.columns]
        if not dim_cols:
            st.caption("No common dimension columns for pivoting.")
        else:
            p1, p2, p3 = st.columns(3)
            with p1:
                row_f = st.selectbox("Row labels", dim_cols, key="pivot_row")
            with p2:
                col_opts = [c for c in dim_cols if c != row_f] + ["(none)"]
                col_f = st.selectbox("Column labels", col_opts, key="pivot_col")
            with p3:
                measure = st.selectbox(
                    "Values",
                    (
                        "Count of rows",
                        "Mean harm",
                        "NDA %",
                        "Mean severity",
                    ),
                    key="pivot_val",
                )

            sub = d.dropna(subset=[row_f]) if row_f in d.columns else d
            if col_f not in (None, "(none)") and col_f in d.columns:
                sub = sub.dropna(subset=[col_f])

            if col_f in (None, "(none)"):
                if measure == "Count of rows":
                    pv = sub.groupby(row_f, dropna=False).size().rename("n").to_frame()
                elif measure == "Mean harm" and "HarmScore" in sub.columns:
                    pv = sub.groupby(row_f, dropna=False).agg(avg=("HarmScore", "mean"))
                elif measure == "NDA %" and "NDA" in sub.columns:
                    pv = (100.0 * sub.groupby(row_f, dropna=False)["NDA"].mean()).to_frame("NDA %")
                elif measure == "Mean severity" and "SeverityScore" in sub.columns:
                    pv = sub.groupby(row_f, dropna=False).agg(avg=("SeverityScore", "mean"))
                else:
                    pv = sub.groupby(row_f, dropna=False).size().rename("n").to_frame()
                st.dataframe(pv, use_container_width=True, height=min(500, 60 + 28 * len(pv)))
            else:
                if measure == "Count of rows":
                    pv = pd.crosstab(
                        sub[row_f].astype(str),
                        sub[col_f].astype(str),
                        dropna=False,
                    )
                elif measure == "Mean harm" and "HarmScore" in sub.columns:
                    pv = sub.pivot_table(
                        index=row_f,
                        columns=col_f,
                        values="HarmScore",
                        aggfunc="mean",
                    )
                elif measure == "NDA %" and "NDA" in sub.columns:
                    g = sub.groupby([row_f, col_f], dropna=False)["NDA"].mean() * 100.0
                    pv = g.unstack(fill_value=0.0)
                elif measure == "Mean severity" and "SeverityScore" in sub.columns:
                    pv = sub.pivot_table(
                        index=row_f,
                        columns=col_f,
                        values="SeverityScore",
                        aggfunc="mean",
                    )
                else:
                    pv = pd.crosstab(
                        sub[row_f].astype(str),
                        sub[col_f].astype(str),
                        dropna=False,
                    )
                show_pv = pv
                with np.errstate(all="ignore"):
                    try:
                        show_pv = pv.round(3)
                    except (TypeError, ValueError):
                        show_pv = pv
                st.dataframe(
                    show_pv,
                    use_container_width=True,
                    height=min(520, 60 + 28 * min(18, max(len(pv), 1))),
                )

            st.subheader("Raw slice for the pivot (download)")
            st.dataframe(sub.head(5000), use_container_width=True, height=280)
            csv = sub.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download filtered CSV (dashboard + sidebar)",
                data=csv,
                file_name="nda_dashboard_slice.csv",
                mime="text/csv",
                key="dash_dl_csv",
            )

    st.divider()
