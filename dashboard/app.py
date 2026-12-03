"""
AEGIS
Cybersecurity Financial Impact Intelligence

Interactive research and financial estimation dashboard.
"""

import sys
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ================= PROJECT IMPORTS =================

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:

    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    REPORT_DIR,
    VISUALIZATION_DIR,
)

from src.inference import AegisInference


# ================= PAGE CONFIGURATION =================

st.set_page_config(

    page_title="AEGIS | Financial Impact Intelligence",

    page_icon="🛡️",

    layout="wide",

    initial_sidebar_state="expanded",
)


# ================= COLOUR SYSTEM =================

GOLD = "#C5A36A"
BLUE = "#6899CC"
GREEN = "#729C85"
BACKGROUND = "#090909"
PANEL = "#151515"


# ================= APPLICATION STYLING =================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 2.5rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stSidebar"] {
        background: #101010;
        border-right: 1px solid #292929;
    }

    [data-testid="stMetric"] {
        background: #141414;
        border: 1px solid #292929;
        border-radius: 6px;
        padding: 20px;
    }

    [data-testid="stMetricValue"] {
        color: #C5A36A;
    }

    h1, h2, h3 {
        letter-spacing: 0.5px;
    }

    .aegis-brand {
        font-size: 52px;
        font-weight: 800;
        letter-spacing: 16px;
        color: #C5A36A;
        margin-bottom: 0px;
    }

    .aegis-subtitle {
        font-size: 12px;
        color: #999999;
        letter-spacing: 3px;
        margin-bottom: 20px;
    }

    .system-label {
        color: #C5A36A;
        font-size: 11px;
        letter-spacing: 2px;
        font-weight: 600;
    }

    .intel-panel {
        background: #141414;
        border: 1px solid #292929;
        border-left: 3px solid #C5A36A;
        border-radius: 5px;
        padding: 20px;
        margin: 12px 0;
    }

    .prediction-value {
        font-size: 48px;
        font-weight: 700;
        color: #C5A36A;
    }

    .research-note {
        font-size: 13px;
        color: #AAAAAA;
        line-height: 1.7;
    }

    </style>
    """,

    unsafe_allow_html=True
)



# ================= AEGIS DESIGN SYSTEM =================

ASSET_DIR = ROOT_DIR / "dashboard" / "assets"

stylesheet = (
    ASSET_DIR / "style.css"
).read_text(encoding="utf-8-sig")

st.markdown(
    "<style>" + stylesheet + "</style>",
    unsafe_allow_html=True
)

import base64

logo_data = base64.b64encode(
    (ASSET_DIR / "aegis.svg").read_bytes()
).decode("ascii")


def render_brand(compact=False):

    size = 58 if compact else 88
    title_size = 26 if compact else 44
    spacing = 5 if compact else 12

    html = (
        '<div style="display:flex;align-items:center;'
        'gap:16px;margin-bottom:12px;">'

        f'<img src="data:image/svg+xml;base64,{logo_data}" '
        f'alt="AEGIS shield" '
        f'style="width:{size}px;height:auto;flex-shrink:0;">'

        '<div>'

        f'<div style="color:#C5A36A;'
        f'font-size:{title_size}px;'
        f'font-weight:800;'
        f'letter-spacing:{spacing}px;'
        'line-height:1.2;">AEGIS</div>'

        '<div style="color:#AAAAAA;'
        'font-size:10px;'
        'letter-spacing:1px;'
        'margin-top:6px;">'
        'FINANCIAL IMPACT INTELLIGENCE'
        '</div>'

        '</div>'
        '</div>'
    )

    st.html(html)

def clean_label(value):

    labels = {
        "Dummy_Mean": "Dummy Mean",
        "Hist_Gradient_Boosting": "Histogram Gradient Boosting",
        "Numerical_Only": "Ransom + Downtime",
        "Numerical_Linear_Regression": "Numerical Linear Regression",
        "Full_Model": "Full Model",
        "Ransom_Only": "Ransom Only",
        "DownTime_Only": "Downtime Only",
        "Metadata_Only": "Metadata Only",
        "DownTime": "Downtime",
        "early": "Early Prediction",
        "post_incident": "Post-Incident Estimation",
        "part2": "Part 2",
        "part3": "Part 3",
    }

    return labels.get(
        str(value),
        str(value).replace("_", " ")
    )


def display_table(df):

    display = df.copy()

    label_columns = [
        "Model",
        "Experiment",
        "Source",
        "Feature"
    ]

    for column in label_columns:

        if column in display.columns:

            display[column] = display[column].map(
                clean_label
            )

    column_names = {
        "R2": "R²",
        "Training_Seconds": "Training (s)",
        "Prediction_Seconds": "Prediction (s)",
        "RMSE_Improvement_Percent": "RMSE Reduction (%)",
        "Median_AE": "Median Absolute Error",
        "Validation_2024": "Validation 2024",
        "Test_2025": "Test 2025",
        "Nominal_Coverage_Percent": "Nominal Coverage (%)",
        "Observed_Coverage_Percent": "Observed Coverage (%)",
        "Absolute_Error_Threshold": "Error Threshold",
        "Mean_Interval_Width": "Mean Interval Width",
    }

    display = display.rename(
        columns={
            column: column_names.get(
                column,
                column.replace("_", " ")
            )
            for column in display.columns
        }
    )

    formats = {}

    for column in display.select_dtypes(
        include="number"
    ).columns:

        if column in ["R²", "Explained Variance"]:
            formats[column] = "%.6f"

        elif column in [
            "Rank", "Features", "Observations",
            "Negative Predictions",
            "Covered Observations",
            "Total Observations",
            "Training Records", "Validation Records",
            "Nominal Coverage (%)"
        ]:
            formats[column] = "%d"

        elif column.endswith("(%)"):
            formats[column] = "%.4f"

        elif column.endswith("(s)"):
            formats[column] = "%.4f"

        else:
            formats[column] = "%.2f"

    configuration = {

        column: st.column_config.NumberColumn(
            column,
            format=number_format
        )

        for column, number_format in formats.items()
    }

    st.dataframe(
        display,
        hide_index=True,
        width="stretch",
        column_config=configuration
    )


# ================= REPORT LOADING =================

@st.cache_data
def load_csv(filename):

    return pd.read_csv(
        REPORT_DIR / filename
    )


@st.cache_data
def load_json(filename):

    with open(

        REPORT_DIR / filename,

        encoding="utf-8"

    ) as file:

        return json.load(file)


@st.cache_resource
def load_engine():

    return AegisInference()


# ================= COMPONENTS =================

def header(section, title, description):

    st.markdown(

        f'<div class="system-label">'
        f'AEGIS / {section}</div>',

        unsafe_allow_html=True
    )

    st.title(title)

    st.caption(description)

    st.divider()


def intel_panel(title, description):

    st.markdown(

        f"""
        <div class="intel-panel">
            <strong style="color:#C5A36A;">
                {title}
            </strong>
            <p style="color:#CCCCCC;
                      margin-top:10px;">
                {description}
            </p>
        </div>
        """,

        unsafe_allow_html=True
    )


def style_chart(fig):

    fig.update_layout(

        template="plotly_dark",

        paper_bgcolor=BACKGROUND,

        plot_bgcolor=PANEL,

        font=dict(
            color="#DDDDDD",
            size=13
        ),

        margin=dict(
            l=30,
            r=45,
            t=25,
            b=30
        ),

        legend_title_text="",

        colorway=[GOLD, BLUE, GREEN],

        hoverlabel=dict(
            bgcolor="#202020",
            font_color="#EEEEEE"
        ),
    )

    fig.update_xaxes(
        gridcolor="#2B2B2B",
        zerolinecolor="#666666",
        automargin=True
    )

    fig.update_yaxes(
        gridcolor="#2B2B2B",
        automargin=True
    )

    fig.update_traces(
        selector=dict(type="bar"),
        textfont_size=12,
        insidetextfont_color="#111111",
        outsidetextfont_color="#EEEEEE"
    )

    return fig


def image_gallery(folder):

    images = sorted(folder.glob("*.png"))

    if not images:

        st.warning("No visualisations found.")

        return

    st.caption(
        f"{len(images)} analytical visualisations"
    )

    mode = st.radio(

        "Gallery layout",

        ["Two-column gallery", "Full-width viewer"],

        horizontal=True,

        key=f"gallery_mode_{folder.name}"
    )

    def image_title(image):

        title = image.stem.split("_", 1)[-1]

        return title.replace("_", " ").title()

    def render_image(image):

        st.subheader(image_title(image))

        st.image(
            str(image),
            width="stretch"
        )

        st.download_button(

            label="Download chart",

            data=image.read_bytes(),

            file_name=image.name,

            mime="image/png",

            key=f"download_{folder.name}_{image.name}"
        )

    if mode == "Full-width viewer":

        selected = st.selectbox(

            "Select analytical visualisation",

            images,

            format_func=image_title,

            key=f"gallery_select_{folder.name}"
        )

        render_image(selected)

    else:

        for start in range(0, len(images), 2):

            pair = images[start:start + 2]

            columns = st.columns(2)

            for column, image in zip(columns, pair):

                with column:

                    with st.container(border=True):

                        render_image(image)


def get_final_results():

    results = load_csv(
        "final_test_results.csv"
    )

    early = results.loc[
        results["Experiment"].eq("early")
    ].iloc[0]

    post = results.loc[
        results["Experiment"].eq("post_incident")
    ].iloc[0]

    return early, post


# ================= SIDEBAR =================

with st.sidebar:

    render_brand(compact=True)

    st.markdown(
        '<div class="system-status">'
        '● INTERFACE ONLINE</div>',
        unsafe_allow_html=True
    )

    st.divider()

    st.caption("INTELLIGENCE MODULES")

    pages = [

        "Command Centre",
        "Statistical Intelligence",
        "Model Benchmark",
        "Model Explainability",
        "Financial Impact Estimator",
        "Holdout Evaluation",
        "Research Findings",
    ]

    page = st.radio(

        "Navigation",

        pages,

        format_func=lambda name: (
            f"{pages.index(name) + 1:02d}  /  {name}"
        ),

        label_visibility="collapsed"
    )

    st.divider()

    st.caption("AEGIS v1.0")

    st.caption("EXPERIMENTAL RESEARCH SYSTEM")

    st.caption("R · Python · Machine Learning")

    st.caption("Evaluation cohort: 2020–2025")


# ================= COMMAND CENTRE =================

if page == "Command Centre":

    render_brand()

    st.markdown(
        '<div class="system-status">'
        '● RESEARCH SYSTEM / EVALUATION COMPLETE'
        '</div>',
        unsafe_allow_html=True
    )

    st.title("Command Centre")

    st.caption(
        "Integrated statistical analytics, machine learning "
        "and financial impact research."
    )

    st.divider()

    early, post = get_final_results()

    comparison = load_json(
        "final_performance_summary.json"
    )

    a, b, c, d = st.columns(4)

    a.metric("Integrated Records", "592,258")
    b.metric("ML Observations", "361,837")
    c.metric("Final Test R²", f"{post['R2']:.4f}")
    d.metric(
        "RMSE Reduction",
        f"{comparison['RMSE_Reduction_Percent']:.2f}%"
    )

    a, b, c, d = st.columns(4)

    a.metric("Benchmark Pipelines", "14")
    b.metric("Algorithms", "7")
    c.metric("Analytical Charts", "23")
    d.metric(
        "Holdout Records",
        f"{int(post['Observations']):,}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Chronological Data Distribution")

        splits = load_csv(
            "temporal_split_summary.csv"
        ).copy()

        splits["Split"] = splits["Split"].map({

            "train": "Training · 2020–2023",

            "validation": "Validation · 2024",

            "test": "Testing · 2025"
        })

        fig = px.pie(

            splits,

            names="Split",

            values="Records",

            hole=0.72,

            color_discrete_sequence=[
                GOLD, BLUE, GREEN
            ]
        )

        fig.update_traces(
            textinfo="percent",
            textfont_size=14
        )

        fig.add_annotation(
            text="<b>361,837</b><br>ML records",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=16, color=GOLD)
        )

        fig.update_layout(height=360)

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    with right:

        st.subheader("Final Test Performance")

        results = load_csv(
            "final_test_results.csv"
        ).copy()

        results["Scenario"] = (
            results["Experiment"].map(clean_label)
        )

        fig = px.bar(

            results,

            x="Scenario",

            y="RMSE",

            color="Scenario",

            text_auto=",.2f",

            color_discrete_sequence=[BLUE, GOLD]
        )

        fig.update_layout(
            showlegend=False,
            height=360,
            xaxis_title=None
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    st.subheader("Core Research Findings")

    left, right = st.columns(2)

    with left:

        intel_panel(
            "01 — EARLY PREDICTION LIMITATION",
            "Incident metadata alone did not outperform "
            "the historical mean baseline."
        )

        intel_panel(
            "02 — MODEL PARSIMONY",
            "Two numerical predictors matched the "
            "eleven-feature regression model."
        )

    with right:

        intel_panel(
            "03 — TEMPORAL GENERALISATION",
            "The selected model achieved a holdout "
            "R² of approximately 0.8722."
        )

        intel_panel(
            "04 — EMPIRICAL UNCERTAINTY",
            "Both validation-derived intervals achieved "
            "approximately their intended test coverage."
        )

    st.divider()

    st.subheader("Original Statistical Dashboard")

    dashboard = (
        VISUALIZATION_DIR
        / "r_analytics"
        / "09_analytical_dashboard.png"
    )

    if dashboard.exists():

        st.image(
            str(dashboard),
            width="stretch"
        )

    st.caption(
        "Experimental research system. Dataset provenance "
        "and real-world financial validity remain unverified."
    )


# ================= R ANALYTICS =================

elif page == "Statistical Intelligence":

    header(

        "STATISTICAL ANALYTICS",

        "Statistical Intelligence",

        "Exploratory and statistical analysis "
        "generated through the R data pipeline."
    )

    image_gallery(

        VISUALIZATION_DIR / "r_analytics"
    )


# ================= MODEL BENCHMARK =================

elif page == "Model Benchmark":

    header(
        "MACHINE LEARNING",
        "Comparative Model Benchmark",
        "Seven algorithms across two matched experimental scenarios."
    )

    benchmark = load_csv(
        "combined_benchmark.csv"
    )

    left, right = st.columns(2)

    with left:

        experiment = st.radio(

            "Prediction scenario",

            ["early", "post_incident"],

            format_func=clean_label,

            horizontal=True
        )

    with right:

        metric = st.selectbox(

            "Evaluation metric",

            [
                "RMSE",
                "MAE",
                "R2",
                "Training_Seconds",
                "Prediction_Seconds"
            ],

            format_func=lambda value: {
                "R2": "R²",
                "Training_Seconds": "Training duration",
                "Prediction_Seconds": "Prediction duration"
            }.get(value, value)
        )

    subset = benchmark.loc[
        benchmark["Experiment"].eq(experiment)
    ].copy()

    best = subset.sort_values("RMSE").iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Lowest-RMSE Model",
        clean_label(best["Model"])
    )

    b.metric(
        "Selected Model R²",
        f"{best['R2']:.6f}"
    )

    c.metric(
        "RMSE Reduction",
        f"{best['RMSE_Improvement_Percent']:.2f}%"
    )

    higher_is_better = metric == "R2"

    subset = subset.sort_values(
        metric,
        ascending=higher_is_better
    )

    subset["Display Model"] = (
        subset["Model"].map(clean_label)
    )

    winner = subset.iloc[-1]["Model"]

    colors = [

        GOLD if name == winner else "#626262"

        for name in subset["Model"]
    ]

    fig = px.bar(

        subset,

        x=metric,

        y="Display Model",

        orientation="h",

        text_auto=".6f" if metric == "R2" else ",.2f"
    )

    fig.update_traces(
        marker_color=colors,
        textposition="auto",
        cliponaxis=False
    )

    fig.update_layout(
        height=420,
        yaxis_title=None,
        xaxis_title=clean_label(metric)
    )

    st.plotly_chart(
        style_chart(fig),
        width="stretch"
    )

    if experiment == "early":

        st.info(
            "None of the tested learned models surpassed "
            "the mean baseline on validation RMSE."
        )

    else:

        st.caption(
            "The two-feature ablation model is evaluated "
            "separately under Model Explainability."
        )

    display_table(

        subset[[
            "Rank",
            "Model",
            "MAE",
            "RMSE",
            "R2",
            "Training_Seconds",
            "RMSE_Improvement_Percent"
        ]].sort_values("Rank")
    )

    st.caption(
        "Table ranks are based on validation RMSE. "
        "Gold highlights the best value for the selected chart metric."
    )

    st.download_button(

        "Download complete benchmark",

        benchmark.to_csv(index=False),

        file_name="aegis_model_benchmark.csv",

        mime="text/csv"
    )


# ================= MODEL EXPLAINABILITY =================

elif page == "Model Explainability":

    header(
        "EXPLAINABLE AI",
        "Model Explainability",
        "Feature contribution, model simplicity and error analysis."
    )

    ablation = load_csv(
        "ablation_results.csv"
    ).copy()

    importance = load_csv(
        "permutation_importance.csv"
    ).copy()

    a, b, c = st.columns(3)

    best = ablation.sort_values("RMSE").iloc[0]

    a.metric(
        "Best Validation R²",
        f"{best['R2']:.6f}"
    )

    b.metric(
        "Selected Predictors",
        str(int(best["Features"]))
    )

    c.metric(
        "Input Feature Reduction",
        "81.82%"
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Feature Ablation")

        ablation["Configuration"] = (
            ablation["Experiment"].map(clean_label)
        )

        chart_data = ablation.sort_values("R2")

        fig = px.bar(

            chart_data,

            x="R2",

            y="Configuration",

            orientation="h",

            text_auto=".6f"
        )

        fig.update_traces(

            marker_color=[

                GOLD if name == "Numerical_Only"
                else "#626262"

                for name in chart_data["Experiment"]
            ],

            textposition="outside",

            cliponaxis=False
        )

        fig.update_xaxes(range=[-0.18, 1.08])

        fig.update_layout(
            height=360,
            yaxis_title=None,
            xaxis_title="Validation R²"
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    with right:

        st.subheader("Permutation Importance")

        importance["Feature"] = (
            importance["Feature"].map(clean_label)
        )

        importance = importance.sort_values(
            "Importance_Mean"
        )

        fig = px.bar(

            importance,

            x="Importance_Mean",

            y="Feature",

            error_x="Importance_SD",

            orientation="h",

            text_auto=".4f"
        )

        fig.update_traces(
            marker_color=[
                GOLD if feature == "Ransom"
                else BLUE

                for feature in importance["Feature"]
            ],
            textposition="outside",
            cliponaxis=False
        )

        fig.update_xaxes(range=[0, 2])

        fig.update_layout(
            height=360,
            yaxis_title=None,
            xaxis_title="Decrease in R²"
        )

        st.plotly_chart(
            style_chart(fig),
            width="stretch"
        )

    display_table(

        ablation[[
            "Experiment",
            "Features",
            "MAE",
            "RMSE",
            "R2",
            "Mean_Residual",
            "Observations"
        ]]
    )

    st.caption(
        "Permutation importance measures the decrease "
        "in R² after feature shuffling. These values "
        "are not percentages or causal effects."
    )

    st.download_button(

        "Download complete ablation report",

        load_csv("ablation_results.csv").to_csv(index=False),

        file_name="aegis_ablation_results.csv",

        mime="text/csv"
    )

    st.divider()

    st.subheader("Machine Learning Analytical Gallery")

    image_gallery(
        VISUALIZATION_DIR / "ml_analytics"
    )


# ================= LIVE PREDICTION =================

elif page == "Financial Impact Estimator":

    import plotly.graph_objects as go

    header(
        "INFERENCE ENGINE",
        "Financial Impact Estimator",
        "Experimental financial estimation with empirical uncertainty."
    )

    engine = load_engine()

    mode = st.radio(

        "Prediction mode",

        [
            "Early Incident Reference",
            "Post-Incident Estimation"
        ],

        horizontal=True
    )

    if mode == "Early Incident Reference":

        result = engine.predict_early()

        st.metric(

            "Historical Mean Loss",

            f"{result['estimated_loss']:,.2f}"
        )

        st.caption(
            "Reported loss units — currency unconfirmed"
        )

        st.warning(result["warning"])

    else:

        left, right = st.columns([1, 2])

        with left:

            with st.container(border=True):

                st.subheader("Incident Parameters")

                ransom = st.number_input(

                    "Ransom (reported thousands)",

                    min_value=0.0,

                    value=10.0,

                    step=0.5,

                    format="%.2f"
                )

                downtime = st.number_input(

                    "Downtime (days)",

                    min_value=0.0,

                    value=5.0,

                    step=1.0
                )

                level = st.radio(

                    "Empirical interval",

                    [90, 95],

                    format_func=lambda value: f"{value}%",

                    horizontal=True
                )

        with right:

            try:

                result = engine.predict(
                    ransom,
                    downtime
                )

                estimate = result["estimated_loss"]

                interval = result["intervals"][str(level)]

                lower = interval["lower"]

                upper = interval["upper"]

                coverage = load_csv(
                    "test_uncertainty_coverage.csv"
                )

                observed = coverage.loc[

                    coverage[
                        "Nominal_Coverage_Percent"
                    ].eq(level),

                    "Observed_Coverage_Percent"

                ].iloc[0]

                st.markdown(

                    f"""
                    <div class="prediction-panel">
                        <div class="system-label">
                            ESTIMATED FINANCIAL LOSS
                        </div>
                        <div class="prediction-value">
                            {estimate:,.2f}
                        </div>
                        <div class="research-note">
                            Reported loss units —
                            currency unconfirmed
                        </div>
                    </div>
                    """,

                    unsafe_allow_html=True
                )

                a, b = st.columns(2)

                a.metric(
                    f"{level}% Lower Estimate",
                    f"{lower:,.2f}"
                )

                b.metric(
                    f"{level}% Upper Estimate",
                    f"{upper:,.2f}"
                )

                fig = go.Figure()

                fig.add_trace(

                    go.Scatter(

                        x=[lower, upper],

                        y=[0, 0],

                        mode="lines+markers",

                        line=dict(
                            color=GOLD,
                            width=12
                        ),

                        marker=dict(size=10),

                        name=f"{level}% empirical interval"
                    )
                )

                fig.add_trace(

                    go.Scatter(

                        x=[estimate],

                        y=[0],

                        mode="markers",

                        marker=dict(
                            color="#FFFFFF",
                            size=15,
                            symbol="diamond"
                        ),

                        name="Point estimate"
                    )
                )

                fig.update_layout(

                    height=165,

                    showlegend=False,

                    yaxis=dict(
                        visible=False,
                        range=[-0.5, 0.5]
                    ),

                    xaxis=dict(
                        range=[
                            0,
                            max(upper * 1.1, 1)
                        ],
                        tickformat=",",
                        title="Reported financial loss"
                    )
                )

                st.plotly_chart(

                    style_chart(fig),

                    width="stretch"
                )

                st.caption(

                    f"Observed 2025 holdout coverage: "
                    f"{observed:.4f}%. "
                    f"Ranges calibrated using 2024 residuals."
                )

                st.subheader("Estimated Loss Components")

                contributions = pd.DataFrame({

                    "Component": list(
                        result["contributions"].keys()
                    ),

                    "Contribution": list(
                        result["contributions"].values()
                    )
                })

                fig = px.bar(

                    contributions,

                    x="Contribution",

                    y="Component",

                    color="Component",

                    orientation="h",

                    text_auto=",.2f",

                    color_discrete_map={

                        "Intercept": "#666666",

                        "Ransom": GOLD,

                        "Downtime": BLUE
                    }
                )

                fig.update_layout(

                    height=260,

                    showlegend=False,

                    yaxis_title=None,

                    xaxis_title="Model contribution"
                )

                st.plotly_chart(

                    style_chart(fig),

                    width="stretch"
                )

                st.download_button(

                    "Export estimation report",

                    json.dumps(
                        result,
                        indent=4
                    ),

                    file_name="aegis_estimation.json",

                    mime="application/json"
                )

                st.warning(result["warning"])

            except ValueError as error:

                st.error(str(error))

        st.divider()

        st.subheader("Learned Regression Equation")

        st.latex(

            r"\widehat{L}="

            + f"{engine.intercept:.2f}"

            + f"+{engine.ransom_coefficient:.2f}R"

            + f"+{engine.downtime_coefficient:.2f}D"
        )

        st.caption(
            "R = reported ransom in thousands. "
            "D = downtime in days. "
            "Coefficients describe learned associations, "
            "not causal economic effects."
        )


# ================= HOLDOUT EVALUATION =================

elif page == "Holdout Evaluation":

    header(
        "FINAL EVALUATION",
        "2025 Holdout Evaluation",
        "Locked models evaluated on 51,869 reserved observations."
    )

    early, post = get_final_results()

    coverage = load_csv(
        "test_uncertainty_coverage.csv"
    )

    stability = load_csv(
        "model_stability.csv"
    )

    sources = load_csv(
        "test_source_performance.csv"
    )

    a, b, c, d = st.columns(4)

    a.metric("Final R²", f"{post['R2']:.6f}")
    b.metric("Final RMSE", f"{post['RMSE']:,.2f}")
    c.metric("Final MAE", f"{post['MAE']:,.2f}")
    d.metric(
        "Test Observations",
        f"{int(post['Observations']):,}"
    )

    st.subheader("Validation vs Test Stability")

    chart_data = stability.loc[

        stability["Metric"].isin(["MAE", "RMSE"])

    ].melt(

        id_vars="Metric",

        value_vars=[
            "Validation_2024",
            "Test_2025"
        ],

        var_name="Period",

        value_name="Error"
    )

    chart_data["Period"] = (
        chart_data["Period"].map({

            "Validation_2024": "Validation 2024",

            "Test_2025": "Holdout 2025"
        })
    )

    fig = px.bar(

        chart_data,

        x="Metric",

        y="Error",

        color="Period",

        barmode="group",

        text_auto=",.2f",

        color_discrete_sequence=[BLUE, GOLD]
    )

    fig.update_layout(height=330)

    st.plotly_chart(
        style_chart(fig),
        width="stretch"
    )

    display_table(stability)

    st.subheader("Empirical Interval Coverage")

    a, b = st.columns(2)

    for column, (_, row) in zip(
        [a, b],
        coverage.iterrows()
    ):

        nominal = row[
            "Nominal_Coverage_Percent"
        ]

        observed = row[
            "Observed_Coverage_Percent"
        ]

        column.metric(

            f"{nominal:.0f}% Nominal Coverage",

            f"{observed:.4f}%",

            f"{observed - nominal:+.4f} pp",

            delta_color="off"
        )

    display_table(coverage)

    st.subheader("Source-Specific Performance")

    display_table(

        sources[[
            "Source",
            "MAE",
            "RMSE",
            "R2",
            "Mean_Residual",
            "Observations"
        ]]
    )

    st.caption(
        "No fitting or model selection was performed "
        "using the reserved 2025 test observations. "
        "Temporal holdout performance is not proof of "
        "external real-world generalisation."
    )

    st.download_button(

        "Download final evaluation",

        load_csv(
            "final_test_results.csv"
        ).to_csv(index=False),

        file_name="aegis_final_evaluation.csv",

        mime="text/csv"
    )


# ================= RESEARCH FINDINGS =================

elif page == "Research Findings":

    header(

        "RESEARCH INTELLIGENCE",

        "Methodology and Research Findings",

        "Experimental design, conclusions "
        "and scientific limitations."
    )

    st.subheader("Research Question")

    st.write(

        "How accurately can reported cybersecurity "
        "financial loss be estimated from incident "
        "metadata alone, compared with situations "
        "where ransom and downtime are known?"
    )

    st.subheader("Methodology")

    st.markdown(

        """
        1. Multi-source data integration using R.
        2. Data cleaning and statistical analysis.
        3. Matched-cohort construction.
        4. Chronological training, validation and test splits.
        5. Training-only preprocessing.
        6. Seven-algorithm comparative benchmarking.
        7. Feature ablation and model explainability.
        8. Empirical uncertainty calibration.
        9. Final chronological holdout evaluation.
        """
    )

    st.subheader("Main Findings")

    intel_panel(

        "LIMITED EARLY PREDICTIVE SIGNAL",

        "Incident metadata alone did not demonstrate "
        "an RMSE advantage over a historical mean baseline."
    )

    intel_panel(

        "NUMERICAL FEATURE DOMINANCE",

        "Ransom and downtime provided nearly all "
        "the observed linear predictive signal."
    )

    intel_panel(

        "MODEL PARSIMONY",

        "Linear regression outperformed the tested "
        "nonlinear algorithms under their initial "
        "benchmark configurations."
    )

    intel_panel(

        "POSSIBLE DATA GENERATION MECHANISM",

        "Similar source-specific coefficients suggest "
        "a shared mathematical relationship. Synthetic "
        "data generation remains a hypothesis."
    )

    st.subheader("Scientific Limitations")

    st.markdown(

        """
        - Original dataset provenance is unverified.
        - Financial currency and loss scale are unconfirmed.
        - Results do not establish causal economic effects.
        - Ransom and downtime are post-incident information.
        - The matched cohort excludes incomplete numerical records.
        - Model performance may not generalise to other organisations.
        - Hyperparameters were not exhaustively optimised.
        - Temporal evaluation is not independent external validation.
        - Empirical interval coverage is not guaranteed for future incidents.
        - Out-of-distribution inputs may produce unreliable estimates.
        """
    )

    st.subheader("Source-Specific Learned Relationships")

    display_table(

        load_csv("source_relationships.csv")[[
            "Source",
            "Training_Records",
            "Validation_Records",
            "Intercept",
            "Ransom_Coefficient",
            "DownTime_Coefficient",
            "RMSE",
            "R2"
        ]]
    )


# ================= FOOTER =================

st.divider()

st.caption(

    "AEGIS v1.0 | Cybersecurity Financial Impact Intelligence "
    "| Experimental Research System | R + Python"
)