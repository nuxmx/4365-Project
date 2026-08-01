import streamlit as st

st.set_page_config(page_title="F1 Analytics Hub", layout="wide")

st.title("Formula 1 Advanced Analytics Hub")
st.markdown("Navigate through the pages in the sidebar to explore different analyses.")

st.markdown("""
### Available Analyses

*   **Championship Tracker:** Mathematical possibilities for drivers to win the title based on remaining races.
*   **Driver Time Series:** Driver points momentum and autocorrelation analysis.
*   **Constructor Time Series:** Constructor and engine manufacturer performance trends.
*   **Quali Trap:** Methodology explaining why raw qualifying lap times fail across different circuits.
*   **GLM Predictor:** Predicting race points using grid position via Generalized Linear Models.
*   **ITS Analysis:** Measuring the immediate impact and slope changes of regulation shifts using Interrupted Time Series.
""")