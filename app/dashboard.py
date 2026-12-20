
"""Professional Streamlit dashboard for retail demand forecasting."""

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import load_config, resolve
from src.predict import Forecaster

st.set_page_config(
    page_title="Retail Demand Forecasting",
    page_icon="📈",
    layout="wide",
)

cfg = load_config()


@st.cache_resource
def get_fc():
    return Forecaster(cfg)


try:
    fc = get_fc()
except Exception as e:
    st.error(
        f"Model bundle or data not found: {e}. "
        "Run `python scripts/run_pipeline.py all` first."
    )
    st.stop()


# Header
st.title("📈 Retail Demand Forecasting")
st.caption(
    "Daily retail sales predictions using Global LightGBM "
    "with conformalised prediction intervals."
)

st.info(
    "Demo uses synthetic M5-style data. "
    "Forecasts are intended for demonstration and planning."
)

# Sidebar controls
st.sidebar.header("Forecast settings")

store = st.sidebar.selectbox("Select store", fc.stores())
item = st.sidebar.selectbox("Select item", fc.items(store))

horizon = st.sidebar.slider(
    "Forecast horizon (days)",
    min_value=7,
    max_value=28,
    value=28,
    step=1,
)

origin = st.sidebar.date_input(
    "Forecast origin",
    value=fc.default_origin.date(),
    min_value=fc.long["date"].min().date(),
    max_value=(fc.last_date - pd.Timedelta(days=28)).date(),
)

# Generate forecast
try:
    forecast = fc.forecast(store, item, origin, horizon)
except ValueError as e:
    st.warning(str(e))
    st.stop()

# KPI calculations
total_p50 = forecast["p50"].sum()
total_p10 = forecast["p10"].sum()
total_p90 = forecast["p90"].sum()
daily_average = forecast["p50"].mean()

st.subheader("Forecast overview")

k1, k2, k3, k4 = st.columns(4)

k1.metric("Expected total sales", f"{total_p50:,.1f} units")
k2.metric("Daily average", f"{daily_average:,.2f} units")
k3.metric("Lower estimate (P10)", f"{total_p10:,.1f} units")
k4.metric("Upper estimate (P90)", f"{total_p90:,.1f} units")

# Tabs
tab1, tab2, tab3 = st.tabs(
    ["Item forecast", "Model performance", "Aggregated view"]
)

with tab1:
    st.subheader(f"{item} — {store}")
    st.caption(
        f"Forecast origin: {origin} | Horizon: {horizon} days"
    )

    sid = fc.catalog[(store, item)]
    history = fc.long[
        fc.long["id"].astype(str) == sid
    ]

    historical = history[
        history["date"] <= pd.Timestamp(origin)
    ].tail(120)

    actual = history[
        (history["date"] > pd.Timestamp(origin))
        & (history["date"] <= forecast["date"].max())
    ]

    fig, ax = plt.subplots(figsize=(12, 4))

    ax.plot(
        historical["date"],
        historical["sales"],
        color="black",
        linewidth=1.3,
        label="Historical sales",
    )

    if not actual.empty:
        ax.plot(
            actual["date"],
            actual["sales"],
            color="gray",
            linestyle=":",
            linewidth=1.5,
            label="Actual holdout sales",
        )

    ax.fill_between(
        forecast["date"],
        forecast["p10"],
        forecast["p90"],
        alpha=0.2,
        label="P10–P90 prediction interval",
    )

    ax.plot(
        forecast["date"],
        forecast["p50"],
        linewidth=2,
        label="P50 forecast",
    )

    ax.axvline(
        pd.Timestamp(origin),
        linestyle="--",
        alpha=0.7,
        label="Forecast origin",
    )

    ax.set_ylabel("Units sold per day")
    ax.set_xlabel("Date")
    ax.set_title("Historical sales and demand forecast")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Daily forecast values")
    st.dataframe(
        forecast.round(2),
        use_container_width=True,
        hide_index=True,
    )

    csv = forecast.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download forecast CSV",
        data=csv,
        file_name=f"forecast_{store}_{item}.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Model vs baseline performance")

    performance_path = resolve(cfg, "results") / "cv_summary.csv"

    if performance_path.exists():
        performance = pd.read_csv(performance_path)
        st.dataframe(
            performance.round(4),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Run the CV stage to generate model performance results.")

    st.caption(
        "Performance metrics are based on the project's synthetic demo data."
    )

with tab3:
    st.subheader("Aggregated demand forecast")

    aggregate = fc.forecast_frame(origin, horizon)

    metadata = (
        fc.long.drop_duplicates("id")[["id", "store_id", "cat_id"]]
        .astype(str)
    )

    aggregate = aggregate.merge(metadata, on="id")

    group_by = st.radio(
        "Group forecasts by",
        ["store_id", "cat_id"],
        horizontal=True,
    )

    grouped = (
        aggregate.groupby(["date", group_by])[["p10", "p50", "p90"]]
        .sum()
        .reset_index()
    )

    chart_data = grouped.pivot(
        index="date",
        columns=group_by,
        values="p50",
    )

    st.line_chart(chart_data)

    st.caption(
        "Shows the sum of item-level P50 forecasts. "
        "Summed quantiles are not exact aggregate quantiles."
    )

st.divider()
st.caption(
    "Retail Demand Forecasting Project | "
    "Python • Streamlit • LightGBM • Pandas"
)
