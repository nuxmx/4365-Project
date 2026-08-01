import streamlit as st
import polars as pl
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

st.set_page_config(page_title="Time Series Analysis", layout="wide")

st.title("Time Series and Autocorrelation Analysis")
st.markdown("Examining points momentum, streaks, and mean reversion for drivers, constructors, and engine manufacturers.")

def get_driver_data(driver_id):
    points = pd.read_csv("data/f1db-races-race-results.csv")
    maxpoints = points[points["driverId"] == driver_id]
    pointsperrace = maxpoints[(maxpoints["year"] >= 2025) & (maxpoints["year"] <= 2026)]
    pointsperrace = pointsperrace[["year", "round", "points"]]
    pointsperrace["points"] = pointsperrace["points"].fillna(0)
    pointsperrace = pointsperrace.sort_values(["year", "round"]).reset_index(drop=True)
    pointsperrace["round"] = pointsperrace.index + 1
    return pointsperrace

def get_team_data(entity_id, column_name):
    points = pl.read_csv("data/f1db-races-race-results.csv", schema_overrides={'interval': pl.String}, ignore_errors=True)
    maxpoints = points.filter(pl.col(column_name) == entity_id)
    ppr = maxpoints.filter((pl.col("year") >= 2025) & (pl.col("year") <= 2026))
    grouped = ppr.group_by(["year", "round"])
    aggregated = grouped.agg(pl.col("points").sum().alias("points"))
    sorted_data = aggregated.sort("round")
    filled = sorted_data.with_columns(pl.col("points").fill_null(0))
    sorted_data = sorted_data.with_row_index("round_seq", offset=1)
    filled = sorted_data.with_columns(pl.col("points").fill_null(0))
    rounds = filled["round_seq"].to_numpy()
    points_values = filled["points"].to_numpy()
    return rounds, points_values

def plot_series_and_acf(rounds, points_values, title):
    fig, axes = plt.subplots(3, 1, figsize=(10, 12))
    
    axes[0].plot(rounds, points_values, marker='o')
    axes[0].set_title(f"{title} - Points per Race")
    axes[0].set_xlabel("Round")
    axes[0].set_ylabel("Points Scored")
    axes[0].grid(False)
    axes[0].set_xticks(rounds)
    
    max_lags = min(10, len(points_values)-1)
    if max_lags > 0:
        plot_acf(points_values, lags=max_lags, ax=axes[1])
        plot_pacf(points_values, lags=max_lags, ax=axes[2])
        
    plt.tight_layout()
    return fig

tab_drivers, tab_constructors, tab_engines = st.tabs(["Drivers", "Constructors", "Engines"])

with tab_drivers:
    driver_list = ["george-russell", "kimi-antonelli", "lewis-hamilton", "charles-leclerc"]
    selected_driver = st.selectbox("Select Driver", driver_list, format_func=lambda x: x.replace("-", " ").title())
    
    driver_df = get_driver_data(selected_driver)
    if not driver_df.empty:
        fig = plot_series_and_acf(driver_df["round"], driver_df["points"], selected_driver.replace("-", " ").title())
        st.pyplot(fig)
    else:
        st.warning("No data found for this driver in the selected timeframe.")

with tab_constructors:
    selected_constructor = st.selectbox("Select Constructor", ["ferrari", "mercedes"], format_func=lambda x: x.title())
    c_rounds, c_points = get_team_data(selected_constructor, "constructorId")
    if len(c_rounds) > 0:
        fig = plot_series_and_acf(c_rounds, c_points, f"{selected_constructor.title()} Team")
        st.pyplot(fig)
    else:
        st.warning("No data found for this constructor.")

with tab_engines:
    selected_engine = st.selectbox("Select Engine Manufacturer", ["mercedes", "ferrari"], format_func=lambda x: f"{x.title()} Engines")
    e_rounds, e_points = get_team_data(selected_engine, "engineManufacturerId")
    if len(e_rounds) > 0:
        fig = plot_series_and_acf(e_rounds, e_points, f"{selected_engine.title()} Engines")
        st.pyplot(fig)
    else:
        st.warning("No data found for this engine manufacturer.")