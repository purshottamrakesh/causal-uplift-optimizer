"""Causal Uplift & Conformal Decision Simulator — Streamlit Dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import polars as pl
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from causal_uplift.models.inference import FEATURE_COLUMNS  # noqa: E402
from causal_uplift.ui.data import (  # noqa: E402
    DashboardArtifacts,
    evaluate_holdout_kpi,
    load_dashboard_artifacts,
    load_design_tokens,
    score_single_customer,
)

st.set_page_config(
    page_title="Causal Uplift & Conformal Optimizer",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def _cached_tokens() -> dict:
    return load_design_tokens(ROOT_DIR / "design_tokens.json")


@st.cache_data(show_spinner=False)
def _cached_artifacts() -> DashboardArtifacts:
    return load_dashboard_artifacts(ROOT_DIR / "reports")


def _inject_linear_css(tokens: dict) -> None:
    colors = tokens["colors"]
    radii = tokens["radii"]
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        html, body, [class*="css"], .stApp {{
            background-color: {colors["bg_canvas"]};
            color: {colors["text_primary"]};
            font-family: {tokens["typography"]["font_sans"]};
        }}
        [data-testid="stSidebar"] {{
            background-color: {colors["bg_surface"]};
            border-right: 1px solid {colors["border_hairline"]};
        }}
        .linear-header {{
            display: flex;
            flex-wrap: wrap;
            justify-content: space-between;
            align-items: center;
            padding: 16px 20px;
            background: {colors["bg_surface"]};
            border: 1px solid {colors["border_hairline"]};
            border-radius: {radii["card_px"]}px;
            margin-bottom: 16px;
        }}
        .linear-title {{
            font-size: 24px;
            font-weight: 600;
            letter-spacing: -0.025em;
            color: {colors["text_primary"]};
            margin: 0;
        }}
        .linear-subtitle {{
            font-size: 13px;
            color: {colors["text_secondary"]};
            margin: 4px 0 0 0;
        }}
        .pill-row {{
            display: flex;
            gap: 8px;
            align-items: center;
            flex-wrap: wrap;
        }}
        .pill {{
            font-size: 12px;
            font-weight: 500;
            padding: 4px 10px;
            border-radius: {radii["badge_px"]}px;
            border: 1px solid {colors["border_hairline"]};
            background: rgba(255, 255, 255, 0.04);
            color: {colors["text_primary"]};
        }}
        .pill-indigo {{
            background: {colors["accent_indigo_soft"]};
            border-color: rgba(158, 168, 255, 0.35);
            color: {colors["accent_indigo_text"]};
        }}
        .pill-lime {{
            background: rgba(228, 242, 34, 0.14);
            border-color: rgba(228, 242, 34, 0.45);
            color: {colors["accent_lime"]};
        }}
        .pill-teal {{
            background: rgba(38, 181, 206, 0.14);
            border-color: rgba(38, 181, 206, 0.45);
            color: {colors["accent_teal"]};
        }}
        .pill-coral {{
            background: rgba(242, 95, 92, 0.16);
            border-color: rgba(242, 95, 92, 0.50);
            color: {colors["accent_coral_alert"]};
        }}
        .kpi-card {{
            background: {colors["bg_surface"]};
            border: 1px solid {colors["border_hairline"]};
            border-radius: {radii["card_px"]}px;
            padding: 18px 20px;
            height: 100%;
        }}
        .kpi-label {{
            font-size: 11px;
            font-weight: 500;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: {colors["text_secondary"]};
            margin-bottom: 6px;
        }}
        .kpi-value {{
            font-size: clamp(18px, 1.55vw, 23px);
            font-weight: 600;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
            color: {colors["text_primary"]};
            line-height: 1.25;
        }}
        .kpi-delta {{
            font-size: 12px;
            color: {colors["text_secondary"]};
            margin-top: 6px;
        }}
        .stButton > button {{
            border-radius: {radii["button_px"]}px !important;
            font-weight: 500;
        }}
        div[data-baseweb="tab-list"] {{
            gap: 8px;
            border-bottom: 1px solid {colors["border_hairline"]};
        }}
        button[data-baseweb="tab"] {{
            border-radius: 6px 6px 0 0;
            color: {colors["text_secondary"]};
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            color: {colors["text_primary"]};
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def _apply_plotly_theme(fig: go.Figure, tokens: dict, title: str) -> go.Figure:
    p_tok = tokens["plotly"]
    fig.update_layout(
        title={
            "text": title,
            "y": 0.96,
            "x": 0.0,
            "xanchor": "left",
            "font": {"size": 14, "color": p_tok["font_color"]},
        },
        paper_bgcolor=p_tok["paper_bgcolor"],
        plot_bgcolor=p_tok["plot_bgcolor"],
        font={
            "family": tokens["typography"]["font_sans"],
            "color": p_tok["font_color"],
            "size": 12,
        },
        margin={"l": 52, "r": 28, "t": 48, "b": 84},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11, "color": p_tok["muted_font_color"]},
        },
        xaxis={"gridcolor": p_tok["gridcolor"], "zerolinecolor": p_tok["zerolinecolor"]},
        yaxis={"gridcolor": p_tok["gridcolor"], "zerolinecolor": p_tok["zerolinecolor"]},
    )
    return fig


def _render_kpi_card(label: str, value: str, delta: str, accent_class: str = "") -> None:
    val_style = ""
    if accent_class == "lime":
        val_style = 'style="color:#E4F222;"'
    elif accent_class == "teal":
        val_style = 'style="color:#26B5CE;"'
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value" {val_style}>{value}</div>
            <div class="kpi-delta">{delta}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    """Render the 4-tab Causal Uplift & Conformal Decision Optimizer dashboard."""
    tokens = _cached_tokens()
    artifacts = _cached_artifacts()
    colors = tokens["colors"]
    _inject_linear_css(tokens)

    analytics = artifacts.analytics
    drift = artifacts.drift
    default_api = os.getenv("CAUSAL_UPLIFT_API_URL", "").strip()
    if not default_api:
        try:
            default_api = str(st.secrets.get("CAUSAL_UPLIFT_API_URL", "")).strip()
        except Exception:
            default_api = ""
    if not default_api:
        default_api = "https://causal-uplift-api.onrender.com"

    with st.sidebar:
        st.markdown("### Campaign Controls")
        budget_pct = st.slider(
            "Targeting Budget (%)",
            min_value=5,
            max_value=100,
            value=15,
            step=5,
            help="Top-ranked share of population eligible for marketing intervention.",
        )
        conversion_value = st.number_input(
            "Conversion Value ($)", min_value=1.0, max_value=500.0, value=25.0, step=1.0
        )
        offer_cost = st.number_input(
            "Offer Cost per Targeted User ($)",
            min_value=0.005,
            max_value=5.0,
            value=0.02,
            step=0.005,
            format="%.3f",
        )
        filter_label = st.radio(
            "Conformal Uncertainty Gate",
            options=["None (Point CATE)", "90% Lower > 0", "95% Lower > 0"],
            index=0,
        )
        filter_map = {
            "None (Point CATE)": "none",
            "90% Lower > 0": "lower_90",
            "95% Lower > 0": "lower_95",
        }
        confidence_filter = filter_map[filter_label]

        st.divider()
        st.markdown("### Observability & API")
        drift_mode = st.radio(
            "Drift Inspection Batch",
            options=["Clean Holdout", "Simulated +1.5 std Shift"],
            index=1,
        )
        api_url_input = st.text_input(
            "FastAPI Endpoint (optional)",
            value=default_api,
            placeholder="http://localhost:8000",
            help="Leave blank to score via local 0.67 MB joblib bundle.",
        ).strip()

    sim_kpi = evaluate_holdout_kpi(
        artifacts,
        budget_fraction=budget_pct / 100.0,
        conversion_value=float(conversion_value),
        offer_cost=float(offer_cost),
        confidence_filter=confidence_filter,  # type: ignore[arg-type]
    )

    st.markdown(
        f"""
        <div class="linear-header">
            <div>
                <h1 class="linear-title">Causal Uplift &amp; Conformal Targeting Optimizer</h1>
                <p class="linear-subtitle">
                    Criteo Uplift v2.1 · 13.98M Rows · IPW S-Learner + Split-Conformal Bounds
                </p>
            </div>
            <div class="pill-row">
                <span class="pill pill-indigo">{analytics["best_model_name"]}</span>
                <span class="pill">{analytics["test_rows"]:,} Holdout Rows</span>
                <span class="pill pill-teal">50k Stratified UI Cache</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_kpi_card(
            "Scaled Targeted Users",
            f"{sim_kpi.n_targeted_scaled:,}",
            f"{sim_kpi.budget_fraction_selected * 100:.2f}% of holdout cohort",
        )
    with c2:
        _render_kpi_card(
            "Realized Uplift (ATE)",
            f"{sim_kpi.uplift:+.5f}",
            f"{sim_kpi.incremental_conversions:,.0f} incremental conversions",
            accent_class="teal",
        )
    with c3:
        _render_kpi_card(
            "Projected Net Profit",
            f"${sim_kpi.net_profit:,.0f}",
            f"Campaign spend ${sim_kpi.total_cost:,.2f}",
            accent_class="lime",
        )
    with c4:
        _render_kpi_card(
            "Campaign ROI",
            f"{sim_kpi.roi_pct:,.1f}%",
            f"Gate: {filter_label}",
        )

    st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

    tab_roi, tab_shap, tab_drift, tab_score = st.tabs(
        [
            "Budget ROI & Conformal",
            "Causal TreeSHAP Drivers",
            "Evidently Drift Monitor",
            "Live Customer Scorer",
        ]
    )

    with tab_roi:
        col_left, col_right = st.columns(2)
        curves_df = artifacts.budget_curves
        with col_left:
            fig_roi = go.Figure()
            style_map = {
                analytics["best_model_name"]: (
                    colors["accent_indigo_text"],
                    "solid",
                    "Causal Uplift",
                ),
                "baseline_propensity": (
                    colors["text_secondary"],
                    "dash",
                    "Naive Propensity Baseline",
                ),
                "conformal_90_lower_ranked": (
                    colors["accent_teal"],
                    "dot",
                    "Conformal 90% Floor Ranked",
                ),
            }
            for m_name, (col_hex, dash_style, label) in style_map.items():
                sub = curves_df.filter(pl.col("model_name") == m_name).sort("budget_fraction")
                if sub.height > 0:
                    fig_roi.add_trace(
                        go.Scatter(
                            x=sub["budget_fraction"].to_numpy() * 100.0,
                            y=sub["net_profit"].to_numpy(),
                            mode="lines+markers",
                            name=label,
                            line={"color": col_hex, "dash": dash_style, "width": 2.4},
                        )
                    )
            opt_pt = analytics["optimal_uplift_point"]
            fig_roi.add_trace(
                go.Scatter(
                    x=[opt_pt["budget_fraction"] * 100.0],
                    y=[opt_pt["net_profit"]],
                    mode="markers",
                    name="Optimal Profit (15%)",
                    marker={"color": colors["accent_lime"], "size": 11, "symbol": "diamond"},
                )
            )
            _apply_plotly_theme(fig_roi, tokens, "Holdout Net Profit ($) by Budget")
            fig_roi.update_xaxes(title_text="Targeted Population (%)")
            fig_roi.update_yaxes(title_text="Net Profit ($)")
            st.plotly_chart(fig_roi, width="stretch")

        with col_right:
            sorted_sample = artifacts.scored_sample.sort("cate", descending=True)
            step = max(1, sorted_sample.height // 250)
            thin = sorted_sample.gather_every(step)
            pct_axis = np.linspace(0.0, 100.0, thin.height)

            fig_conf = go.Figure()
            fig_conf.add_trace(
                go.Scatter(
                    x=np.concatenate([pct_axis, pct_axis[::-1]]),
                    y=np.concatenate(
                        [thin["upper_90"].to_numpy(), thin["lower_90"].to_numpy()[::-1]]
                    ),
                    fill="toself",
                    fillcolor="rgba(94, 106, 210, 0.22)",
                    line={"color": "rgba(255,255,255,0)"},
                    name="90% Split-Conformal Band",
                )
            )
            fig_conf.add_trace(
                go.Scatter(
                    x=pct_axis,
                    y=thin["cate"].to_numpy(),
                    mode="lines",
                    name="Predicted CATE",
                    line={"color": colors["accent_indigo_text"], "width": 2.2},
                )
            )
            fig_conf.add_hline(
                y=0.0, line_dash="dash", line_color=colors["accent_lime"], line_width=1
            )
            _apply_plotly_theme(
                fig_conf, tokens, "Sorted CATE & 90% Conformal Band"
            )
            fig_conf.update_xaxes(title_text="Population Rank Percentile (%)")
            fig_conf.update_yaxes(title_text="Predicted CATE")
            st.plotly_chart(fig_conf, width="stretch")

        c90 = analytics["conformal_90_cohort"]
        c95 = analytics["conformal_95_cohort"]
        st.caption(
            f"Verified holdout conformal filtering ($25 value / $0.02 cost): "
            f"90% Lower > 0 targets {c90['n_targeted']:,} users "
            f"(+{c90['uplift']:.4f} uplift, {c90['roi_pct']:,.1f}% ROI); "
            f"95% Lower > 0 targets {c95['n_targeted']:,} users "
            f"(+{c95['uplift']:.4f} uplift, {c95['roi_pct']:,.1f}% ROI)."
        )

    with tab_shap:
        drivers = analytics["shap_drivers"]
        feats = [d["feature"] for d in drivers][::-1]
        abs_vals = [d["mean_abs_shap"] for d in drivers][::-1]
        signed_vals = [d["mean_signed_shap"] for d in drivers][::-1]
        bar_colors = [
            colors["accent_teal"] if s >= 0 else colors["accent_indigo"] for s in signed_vals
        ]

        fig_shap = go.Figure(
            go.Bar(
                x=abs_vals,
                y=feats,
                orientation="h",
                marker_color=bar_colors,
                text=[f"{v:.4f}" for v in abs_vals],
                textposition="outside",
            )
        )
        _apply_plotly_theme(
            fig_shap,
            tokens,
            f"Causal TreeSHAP Uplift Drivers ({analytics['shap_sample_size']:,} Sample)",
        )
        fig_shap.update_xaxes(
            title_text="Mean |Causal SHAP|",
            range=[0.0, max(abs_vals) * 1.18 if abs_vals else 0.1],
        )
        fig_shap.update_yaxes(title_text="Feature")
        st.plotly_chart(fig_shap, width="stretch")

    with tab_drift:
        scenario_key = (
            "clean_holdout" if drift_mode == "Clean Holdout" else "simulated_covariate_shift"
        )
        d_rep = drift[scenario_key]
        recal = bool(d_rep["recalibration_recommended"])
        badge_cls = "pill-coral" if recal else "pill-teal"
        status_txt = (
            "ALERT: Recalibration Recommended (PSI & Wasserstein Share Exceeds 25%)"
            if recal
            else "HEALTHY: Clean Holdout Distribution (No Recalibration Needed)"
        )
        st.markdown(
            f"<span class='pill {badge_cls}'>{status_txt}</span> &nbsp; "
            f"<span class='pill'>PSI Drifted: {d_rep['psi_drift_share'] * 100:.1f}%</span> "
            f"&nbsp; <span class='pill'>Wasserstein Drifted: "
            f"{d_rep['wasserstein_drift_share'] * 100:.1f}%</span>",
            unsafe_allow_html=True,
        )
        st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

        psi_m = d_rep["psi_metrics"]
        was_lookup = {m["column"]: m["score"] for m in d_rep["wasserstein_metrics"]}
        cols_ordered = [m["column"] for m in psi_m]

        fig_drift = go.Figure()
        fig_drift.add_trace(
            go.Bar(
                x=cols_ordered,
                y=[m["score"] for m in psi_m],
                name="PSI",
                marker_color=colors["accent_coral_alert"] if recal else colors["accent_teal"],
            )
        )
        fig_drift.add_trace(
            go.Bar(
                x=cols_ordered,
                y=[was_lookup[c] for c in cols_ordered],
                name="Wasserstein Distance",
                marker_color=colors["accent_indigo_text"],
            )
        )
        fig_drift.add_hline(
            y=0.10, line_dash="dash", line_color=colors["accent_lime"], line_width=1
        )
        _apply_plotly_theme(
            fig_drift, tokens, f"Evidently Drift Metrics — {d_rep['scenario_name']}"
        )
        fig_drift.update_yaxes(title_text="Drift Score (Threshold = 0.10)")
        st.plotly_chart(fig_drift, width="stretch")

    with tab_score:
        p1, p2 = st.columns([1, 3])
        with p1:
            preset = st.radio(
                "Profile Preset",
                options=["High-Uplift Candidate", "Median Zero-Centered", "Negative-Uplift Guard"],
                index=0,
            )
            alpha_choice = st.radio("Conformal Miscoverage Alpha", options=[0.10, 0.05], index=0)

        sample_top = artifacts.scored_sample.sort("cate", descending=True).row(0, named=True)
        sample_bot = artifacts.scored_sample.sort("cate", descending=False).row(0, named=True)
        preset_vals = {
            "High-Uplift Candidate": {c: float(sample_top[c]) for c in FEATURE_COLUMNS},
            "Median Zero-Centered": {c: 0.0 for c in FEATURE_COLUMNS},
            "Negative-Uplift Guard": {c: float(sample_bot[c]) for c in FEATURE_COLUMNS},
        }[preset]

        with p2:
            grid_cols = st.columns(4)
            user_features: dict[str, float] = {}
            for idx_f, col_name in enumerate(FEATURE_COLUMNS):
                with grid_cols[idx_f % 4]:
                    user_features[col_name] = st.number_input(
                        col_name,
                        value=round(preset_vals[col_name], 4),
                        format="%.4f",
                        key=f"feat_{preset}_{col_name}",
                    )

        scored = score_single_customer(
            user_features,
            alpha=alpha_choice,  # type: ignore[arg-type]
            conversion_value=float(conversion_value),
            offer_cost=float(offer_cost),
            models_dir=ROOT_DIR / "models",
            api_url=api_url_input or None,
        )
        pred = scored["prediction"]
        verdict = (
            ("TARGET OFFER (Conformal Profitable Floor)", "pill-lime")
            if pred["net_profitable_at_floor"]
            else ("HOLD OUT (Below Break-Even Conformal Floor)", "pill-coral")
        )
        s1, s2, s3 = st.columns(3)
        with s1:
            _render_kpi_card("Point CATE", f"{pred['cate']:+.5f}", f"Source: {scored['source']}")
        with s2:
            _render_kpi_card(
                f"{int((1 - alpha_choice) * 100)}% Conformal Interval",
                f"[{pred['lower']:+.4f}, {pred['upper']:+.4f}]",
                f"Conformal Positive: {pred['conformal_positive']}",
            )
        with s3:
            _render_kpi_card(
                "Expected Net Value",
                f"${pred['expected_net_value']:+.4f}",
                f"<span class='pill {verdict[1]}'>{verdict[0]}</span>",
            )


if __name__ == "__main__":
    main()
