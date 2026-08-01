import streamlit as st
import polars as pl
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
import statsmodels.api as sm

st.set_page_config(page_title="GLM & Bayesian Predictor", layout="wide")

st.title("GLM and Bayesian Mixed Model Predictor")
st.markdown("Predicting race finish position using qualifying results, free practice positions, and team identifiers.")

@st.cache_data
def load_and_merge_data():
    fp1 = pl.read_csv("data/f1db-races-free-practice-1-results.csv")
    fp2 = pl.read_csv("data/f1db-races-free-practice-2-results.csv")
    fp3 = pl.read_csv("data/f1db-races-free-practice-3-results.csv")
    qualifying = pl.read_csv("data/f1db-races-qualifying-results.csv", schema_overrides={'interval': pl.String}, ignore_errors=True)
    points = pl.read_csv("data/f1db-races-race-results.csv", schema_overrides={'interval': pl.String}, ignore_errors=True)

    fp1 = fp1.filter(pl.col("year") > 2024).select([
        "raceId", "year", "round", pl.col("positionNumber").alias("positionNumberFP1"), "driverId"
    ])
    fp2 = fp2.filter(pl.col("year") > 2024).select([
        "raceId", "year", "round", pl.col("positionNumber").alias("positionNumberFP2"), "driverId"
    ])
    fp3 = fp3.filter(pl.col("year") > 2024).select([
        "raceId", "year", "round", pl.col("positionNumber").alias("positionNumberFP3"), "driverId"
    ])

    fp = fp1.join(fp2, on=["raceId","year","round", "driverId"], how="inner").join(fp3, on=["raceId","year","round", "driverId"], how="inner")
    p = points.select(["raceId","year","round", "qualificationPositionNumber", "driverId", "engineManufacturerId", "constructorId", "positionNumber", "points"])
    p = p.join(fp, on=["raceId","year","round", "driverId"], how="inner")
    
    return p.drop_nulls()

try:
    p_clean = load_and_merge_data()
    p_pd = p_clean.to_pandas()
    
    features = ["qualificationPositionNumber", "engineManufacturerId", "constructorId", "positionNumberFP1", "positionNumberFP2", "positionNumberFP3"]
    X = p_pd[features]
    y = p_pd["positionNumber"]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=216)
    
    tab_glm, tab_bayes = st.tabs(["Frequentist GLM", "Bayesian Mixed Model"])
    
    with tab_glm:
        st.subheader("Poisson GLM with One-Hot Encoded Teams")
        
        X_train_pd = X_train.copy()
        X_test_pd = X_test.copy()
        y_train_pd = y_train.astype(float)
        y_test_pd = y_test.astype(float)
        
        X_train_encoded = pd.get_dummies(X_train_pd, columns=["engineManufacturerId", "constructorId"], drop_first=True)
        X_test_encoded = pd.get_dummies(X_test_pd, columns=["engineManufacturerId", "constructorId"], drop_first=True)
        X_test_encoded = X_test_encoded.reindex(columns=X_train_encoded.columns, fill_value=0)
        
        X_train_const = sm.add_constant(X_train_encoded).astype(float)
        X_test_const = sm.add_constant(X_test_encoded).astype(float)
        
        with st.spinner("Training GLM..."):
            model = sm.GLM(y_train_pd, X_train_const, family=sm.families.Poisson())
            results = model.fit()
            
        y_pred = results.predict(X_test_const)
        
        m1, m2 = st.columns(2)
        m1.metric("MAE", f"{mean_absolute_error(y_test_pd, y_pred):.2f} positions")
        m2.metric("RMSE", f"{root_mean_squared_error(y_test_pd, y_pred):.2f} positions")
        
        with st.expander("View GLM Summary"):
            st.text(results.summary())
            
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.scatter(y_test_pd, y_pred, alpha=0.3)
        ax.plot([y_test_pd.min(), y_test_pd.max()], [y_test_pd.min(), y_test_pd.max()], 'r--')
        ax.set_xlabel("Actual Finish Position")
        ax.set_ylabel("Predicted Finish Position")
        ax.set_title("GLM: Predicted vs Actual")
        st.pyplot(fig)

    with tab_bayes:
        st.subheader("Bayesian Mixed Model (PyMC)")
        st.warning("Sampling from the posterior may take a few minutes. Cached after first run.")
        
        import pymc as pm
        
        @st.cache_resource
        def train_bayesian_model():
            constructor_ids_train, constructor_labels = pd.factorize(X_train["constructorId"])
            n_constructors = len(constructor_labels)
            label_mapping = {label: idx for idx, label in enumerate(constructor_labels)}
            constructor_ids_test = X_test["constructorId"].map(label_mapping).fillna(-1).astype(int)
            quali_train = X_train["qualificationPositionNumber"].values.astype(float)
            
            with pm.Model() as bayes_model:
                beta_quali = pm.Normal("beta_quali", mu=0, sigma=1)
                sigma_constructor = pm.HalfNormal("sigma_constructor", sigma=2)
                constructor_offset = pm.Normal("constructor_offset", mu=0, sigma=sigma_constructor, shape=n_constructors)
                mu = pm.math.exp(beta_quali * quali_train + constructor_offset[constructor_ids_train])
                y_obs = pm.Poisson("y_obs", mu=mu, observed=y_train.values)
                trace = pm.sample(1000, tune=1000, cores=2, random_seed=216, progressbar=False)
                
            beta_quali_mean = float(trace.posterior["beta_quali"].mean())
            constructor_means = trace.posterior["constructor_offset"].mean(dim=["chain", "draw"]).values
            safe_constructor_ids_test = np.where(constructor_ids_test == -1, 0, constructor_ids_test)
            mu_test = np.exp(beta_quali_mean * X_test["qualificationPositionNumber"].values + constructor_means[safe_constructor_ids_test])
            
            return mu_test, trace, constructor_labels

        with st.spinner("Sampling Posterior..."):
            bayes_preds, trace, labels = train_bayesian_model()
            
        m1, m2 = st.columns(2)
        m1.metric("MAE", f"{mean_absolute_error(y_test, bayes_preds):.2f} positions")
        m2.metric("RMSE", f"{root_mean_squared_error(y_test, bayes_preds):.2f} positions")
        
        st.markdown("### Constructor Random Effects (Offsets)")
        offset_means = trace.posterior["constructor_offset"].mean(dim=["chain", "draw"]).values
        offset_df = pd.DataFrame({"Constructor": labels, "Effect": offset_means}).sort_values("Effect")
        st.bar_chart(offset_df, x="Constructor", y="Effect", use_container_width=True)

except Exception as e:
    st.error(f"Failed to execute: {e}")