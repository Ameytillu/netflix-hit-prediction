"""
Netflix Hit Predictor: Streamlit app

Predicts whether a streaming title will stay in the Top 10 for 4 or more weeks,
using only launch time features. The model is the final model from the notebooks:
Logistic Regression (balanced class weights) with sigmoid calibration.

Run locally:
    pip install -r requirements.txt
    streamlit run app.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Netflix Hit Predictor", page_icon="🎬", layout="wide")

APP_DIR = Path(__file__).resolve().parent
DATA_CANDIDATES = [
    APP_DIR / "streaming_show_hits.csv",
    APP_DIR / "data" / "streaming_show_hits.csv",
]
RANDOM_STATE = 42

TARGET = "top10_hit"
DROP_COLS = ["title_id", "title", "views_28d_m", "weeks_in_top10", TARGET]
CAT_COLS = ["content_type", "genre", "country_of_origin", "maturity_rating"]
BINARY_COLS = ["is_original", "is_franchise", "based_on_book"]
NUM_COLS = ["release_year", "release_month", "runtime_min", "num_seasons",
            "star_power", "budget_musd", "marketing_musd", "imdb_rating", "social_buzz_k"]
LOG_COLS = ["budget_musd", "marketing_musd", "social_buzz_k"]
FEATURE_ORDER = ["content_type", "genre", "country_of_origin", "release_year", "release_month",
                 "maturity_rating", "is_original", "is_franchise", "based_on_book", "runtime_min",
                 "num_seasons", "star_power", "budget_musd", "marketing_musd", "imdb_rating",
                 "social_buzz_k"]

NICE_NAMES = {
    "content_type": "Content type", "genre": "Genre", "country_of_origin": "Country",
    "release_year": "Release year", "release_month": "Release month",
    "maturity_rating": "Maturity rating", "is_original": "Platform original",
    "is_franchise": "Franchise", "based_on_book": "Based on a book",
    "runtime_min": "Runtime", "num_seasons": "Seasons", "star_power": "Star power",
    "budget_musd": "Budget", "marketing_musd": "Marketing", "imdb_rating": "IMDb rating",
    "social_buzz_k": "Social buzz",
}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Chart colors (validated reference palette): blue = toward a hit, red = away from a hit
BLUE = "#257de0"
RED = "#ec4647"
GRAY = "#8a8a8a"
SEQ_BLUE = [[0.0, "#cce3fd"], [0.25, "#84b9f3"], [0.5, "#338ced"], [0.75, "#1b64be"], [1.0, "#0e3d7e"]]


# ----------------------------------------------------------------------------
# Data and model
# ----------------------------------------------------------------------------
@st.cache_data
def load_data() -> pd.DataFrame:
    for path in DATA_CANDIDATES:
        if path.exists():
            return pd.read_csv(path)
    st.error("Could not find `streaming_show_hits.csv`. Put it next to `app.py` or in a `data/` folder.")
    st.stop()


def prepare_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Same preparation as the notebooks: log1p on skewed columns, numeric columns as float."""
    X = raw[FEATURE_ORDER].copy()
    for col in LOG_COLS:
        X[col] = np.log1p(X[col])
    X[NUM_COLS] = X[NUM_COLS].astype(float)
    return X


@st.cache_resource
def train_model(df: pd.DataFrame) -> dict:
    """Train the final model exactly like the notebooks and return everything the app needs."""
    X = prepare_features(df)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )

    prep = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CAT_COLS),
        ("bin", "passthrough", BINARY_COLS),
    ])
    base = Pipeline([
        ("prep", prep),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    base.fit(X_train, y_train)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=cv)
    calibrated.fit(X_train, y_train)

    # Best F1 threshold, picked on training data only (cross validated)
    train_cv = cross_val_predict(CalibratedClassifierCV(base, method="sigmoid", cv=3),
                                 X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_train, train_cv)
    f1 = 2 * p * r / (p + r + 1e-9)
    threshold = float(t[np.argmax(f1[:-1])])

    proba_test = calibrated.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= threshold).astype(int)

    # Pieces for exact per feature explanations (linear model: coef x (value - train mean))
    Xt_train = base.named_steps["prep"].transform(X_train)
    Xt_train = Xt_train.toarray() if hasattr(Xt_train, "toarray") else Xt_train
    model_cols = [f.split("__", 1)[1] for f in base.named_steps["prep"].get_feature_names_out()]

    metrics = {
        "roc_auc": roc_auc_score(y_test, proba_test),
        "pr_auc": average_precision_score(y_test, proba_test),
        "precision": precision_score(y_test, pred_test),
        "recall": recall_score(y_test, pred_test),
        "f1": f1_score(y_test, pred_test),
        "brier": brier_score_loss(y_test, proba_test),
        "base_rate": float(y.mean()),
    }

    return {
        "base": base,
        "calibrated": calibrated,
        "threshold": threshold,
        "train_mean": Xt_train.mean(axis=0),
        "coef": base.named_steps["model"].coef_[0],
        "model_cols": model_cols,
        "X_train": X_train,
        "X_test": X_test,
        "y_test": y_test,
        "proba_test": proba_test,
        "pred_test": pred_test,
        "metrics": metrics,
    }


def predict_proba(art: dict, raw_rows: pd.DataFrame) -> np.ndarray:
    return art["calibrated"].predict_proba(prepare_features(raw_rows))[:, 1]


def explain(art: dict, raw_row: pd.DataFrame) -> pd.Series:
    """Contribution of each original feature to the log odds of a hit."""
    prep = art["base"].named_steps["prep"]
    xt = prep.transform(prepare_features(raw_row))
    xt = xt.toarray() if hasattr(xt, "toarray") else xt
    contrib = (xt[0] - art["train_mean"]) * art["coef"]

    def original(col):
        for c in CAT_COLS:
            if col.startswith(c + "_"):
                return c
        return col

    s = pd.Series(contrib, index=art["model_cols"])
    return s.groupby([original(c) for c in art["model_cols"]]).sum()


def style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(font_size=13), showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(128,128,128,0.15)", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


df = load_data()
with st.spinner("Training the model (only happens once)..."):
    art = train_model(df)
M = art["metrics"]
BASE_RATE = M["base_rate"]

# ----------------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------------
st.title("🎬 Netflix Hit Predictor")
st.caption(
    "Will a streaming title stay in the Top 10 for 4+ weeks? Enter its launch details and the model "
    "estimates the chance. Built on a **synthetic** dataset of 6,000 titles, so results show how the "
    "data generator works, not real Netflix performance."
)

tab_predict, tab_perf, tab_explore, tab_about = st.tabs(
    ["Predict a title", "Model performance", "Explore the data", "About the project"]
)

# ----------------------------------------------------------------------------
# Tab 1: Predict
# ----------------------------------------------------------------------------
DEFAULTS = {
    "content_type": "Series", "genre": "Drama", "country_of_origin": "United States",
    "release_year": 2020, "release_month": 6, "maturity_rating": "TV-MA",
    "is_original": True, "is_franchise": False, "based_on_book": False,
    "runtime_min": 64, "num_seasons": 1, "star_power": 3.9, "budget_musd": 10.7,
    "marketing_musd": 1.9, "imdb_rating": 6.3, "social_buzz_k": 54.0,
}
for k, v in DEFAULTS.items():
    st.session_state.setdefault(f"in_{k}", v)
st.session_state.setdefault("loaded_title", None)


def load_random_title():
    row = df.sample(1).iloc[0]
    for k in DEFAULTS:
        v = row[k]
        if k in BINARY_COLS:
            v = bool(v)
        elif k in ["release_year", "release_month", "runtime_min", "num_seasons"]:
            v = int(v)
        elif k in ["star_power", "budget_musd", "marketing_musd", "imdb_rating", "social_buzz_k"]:
            v = float(v)
        st.session_state[f"in_{k}"] = v
    st.session_state["loaded_title"] = row.to_dict()


def reset_inputs():
    for k, v in DEFAULTS.items():
        st.session_state[f"in_{k}"] = v
    st.session_state["loaded_title"] = None


with tab_predict:
    b1, b2, _ = st.columns([1.3, 1, 4])
    b1.button("🎲 Load a random title", on_click=load_random_title, width="stretch")
    b2.button("↺ Reset", on_click=reset_inputs, width="stretch")

    loaded = st.session_state["loaded_title"]
    if loaded:
        st.info(
            f"Loaded **{loaded['title']}** from the dataset. "
            f"Real outcome: **{int(loaded['weeks_in_top10'])} weeks** in the Top 10 "
            f"({'a hit' if loaded['top10_hit'] == 1 else 'not a hit'}), "
            f"{loaded['views_28d_m']:.1f}M views in 28 days."
        )

    with st.expander("Title details", expanded=True):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**What it is**")
            content_type = st.selectbox("Content type", sorted(df["content_type"].unique()), key="in_content_type")
            genre = st.selectbox("Genre", sorted(df["genre"].unique()), key="in_genre")
            country = st.selectbox("Country of origin", sorted(df["country_of_origin"].unique()), key="in_country_of_origin")
            maturity = st.selectbox("Maturity rating", ["TV-Y", "TV-PG", "TV-14", "TV-MA"], key="in_maturity_rating")
            runtime = st.slider("Runtime (minutes, per episode for series)", 20, 165, key="in_runtime_min")
            seasons = st.slider("Seasons released", 1, 6, key="in_num_seasons",
                                disabled=content_type != "Series",
                                help="Only used for series. Movies and documentaries count as 1.")
            if content_type != "Series":
                seasons = 1
        with c2:
            st.markdown("**Launch**")
            year = st.slider("Release year", 2015, 2025, key="in_release_year")
            month = st.select_slider("Release month", options=list(range(1, 13)),
                                     format_func=lambda m: MONTHS[m - 1], key="in_release_month")
            is_original = st.checkbox("Platform original", key="in_is_original")
            is_franchise = st.checkbox("Part of a franchise or sequel", key="in_is_franchise")
            based_on_book = st.checkbox("Adapted from a book", key="in_based_on_book")
        with c3:
            st.markdown("**Quality, hype and money**")
            imdb = st.slider("IMDb rating", 2.5, 9.6, step=0.1, key="in_imdb_rating")
            buzz = st.number_input("Social buzz at launch (thousand mentions)", 1.0, 2000.0,
                                   step=5.0, key="in_social_buzz_k")
            stars = st.slider("Star power (cast fame, 0 to 10)", 0.0, 10.0, step=0.1, key="in_star_power")
            budget = st.number_input("Budget (USD millions)", 0.1, 250.0, step=1.0, key="in_budget_musd")
            marketing = st.number_input("Marketing (USD millions)", 0.0, 60.0, step=0.5, key="in_marketing_musd")

    title_row = pd.DataFrame([{
        "content_type": content_type, "genre": genre, "country_of_origin": country,
        "release_year": year, "release_month": month, "maturity_rating": maturity,
        "is_original": int(is_original), "is_franchise": int(is_franchise),
        "based_on_book": int(based_on_book), "runtime_min": runtime, "num_seasons": seasons,
        "star_power": stars, "budget_musd": budget, "marketing_musd": marketing,
        "imdb_rating": imdb, "social_buzz_k": buzz,
    }])

    p_hit = float(predict_proba(art, title_row)[0])
    is_hit = p_hit >= art["threshold"]
    pct_rank = float((art["proba_test"] < p_hit).mean())

    st.divider()
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("Chance of a hit", f"{p_hit:.0%}")
    r2.metric("vs an average title", f"{p_hit / BASE_RATE:.1f}x",
              help=f"An average title has a {BASE_RATE:.0%} chance of being a hit.")
    r3.metric("Scores higher than", f"{pct_rank:.0%} of titles",
              help="Compared with the 1,200 titles in the test set.")
    r4.metric("Model verdict", "Likely hit" if is_hit else "Unlikely hit",
              help=f"A title is flagged as a likely hit when its chance is at least {art['threshold']:.0%} "
                   "(threshold that gave the best F1 score on training data).")

    if is_hit:
        st.success(f"✅ **Likely hit.** This title clears the {art['threshold']:.0%} decision threshold.")
    else:
        st.warning(f"⚠️ **Unlikely hit.** This title is below the {art['threshold']:.0%} decision threshold.")

    left, right = st.columns(2)

    with left:
        st.subheader("Why this score?")
        contrib = explain(art, title_row)
        top = contrib.reindex(contrib.abs().sort_values(ascending=False).index)[:10][::-1]
        labels = [NICE_NAMES.get(f, f) for f in top.index]
        fig = go.Figure(go.Bar(
            x=top.values, y=labels, orientation="h",
            marker=dict(color=[BLUE if v > 0 else RED for v in top.values], cornerradius=4),
            hovertemplate="%{y}: %{x:+.2f} log odds<extra></extra>",
        ))
        fig.add_vline(x=0, line_width=1, line_color=GRAY)
        fig.update_layout(title=dict(text="Top 10 factors (blue pushes toward a hit, red away)", font_size=14))
        fig.update_xaxes(title="Contribution to log odds of a hit")
        st.plotly_chart(style_fig(fig, 420), width="stretch")
        st.caption("Each bar compares this title with an average title. For a linear model these "
                   "contributions are exact (same idea as SHAP values).")

    with right:
        st.subheader("What if rating and buzz changed?")
        ratings = np.round(np.arange(4.5, 9.01, 0.5), 1)
        buzz_levels = [10, 25, 50, 100, 200, 400, 800]
        grid = pd.concat([title_row] * (len(ratings) * len(buzz_levels)), ignore_index=True)
        grid["imdb_rating"] = np.repeat(ratings, len(buzz_levels))
        grid["social_buzz_k"] = np.tile(buzz_levels, len(ratings)).astype(float)
        grid["p"] = predict_proba(art, grid)
        heat = grid.pivot(index="imdb_rating", columns="social_buzz_k", values="p").sort_index(ascending=False)

        fig = go.Figure(go.Heatmap(
            z=heat.values, x=[f"{b}k" for b in heat.columns], y=[f"{r:.1f}" for r in heat.index],
            colorscale=SEQ_BLUE, zmin=0, zmax=1, xgap=2, ygap=2,
            text=[[f"{v:.0%}" for v in row] for row in heat.values], texttemplate="%{text}",
            hovertemplate="Rating %{y}, buzz %{x}: %{text} chance<extra></extra>",
            colorbar=dict(title="Chance", tickformat=".0%"),
        ))
        fig.update_layout(title=dict(text="Chance of a hit for this title", font_size=14))
        fig.update_xaxes(title="Social buzz at launch", showgrid=False)
        fig.update_yaxes(title="IMDb rating")
        st.plotly_chart(style_fig(fig, 420), width="stretch")
        st.caption("Everything except IMDb rating and social buzz stays as entered above.")

# ----------------------------------------------------------------------------
# Tab 2: Model performance
# ----------------------------------------------------------------------------
with tab_perf:
    st.subheader("Final model: Logistic Regression (balanced) + sigmoid calibration")
    st.caption("Scores on the 1,200 test titles the model never saw during training.")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("ROC AUC", f"{M['roc_auc']:.3f}", help="How well the model ranks hits above non hits. 0.5 = random.")
    m2.metric("Recall", f"{M['recall']:.0%}", help="Share of real hits the model catches.")
    m3.metric("Precision", f"{M['precision']:.0%}", help="When the model says hit, how often it is right.")
    m4.metric("F1 score", f"{M['f1']:.2f}")
    m5.metric("Brier score", f"{M['brier']:.3f}", help="Error of the probabilities. Lower is better.")

    left, right = st.columns(2)

    with left:
        lift = pd.DataFrame({"p": art["proba_test"], "y": art["y_test"].values})
        lift["decile"] = pd.qcut(lift["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
        lt = lift.groupby("decile", observed=True)["y"].mean().reset_index()
        fig = go.Figure(go.Bar(
            x=[f"D{d}" for d in lt["decile"]], y=lt["y"], marker=dict(color=BLUE, cornerradius=4),
            hovertemplate="%{x}: %{y:.0%} real hit rate<extra></extra>",
        ))
        fig.add_hline(y=BASE_RATE, line_dash="dash", line_color=GRAY,
                      annotation_text=f"Average {BASE_RATE:.0%}", annotation_position="top right")
        fig.update_layout(title=dict(text="Real hit rate by predicted decile (D1 = highest scores)", font_size=14))
        fig.update_yaxes(tickformat=".0%", showgrid=True, gridcolor="rgba(128,128,128,0.15)")
        fig.update_xaxes(showgrid=False)
        st.plotly_chart(style_fig(fig), width="stretch")
        top_rate = lt["y"].iloc[0]
        st.caption(f"In the top 10% of scored titles, **{top_rate:.0%}** are real hits, "
                   f"**{top_rate / BASE_RATE:.1f}x** the average rate.")

    with right:
        cm = confusion_matrix(art["y_test"], art["pred_test"])
        labels = [["Correct non hit", "False alarm"], ["Missed hit", "Caught hit"]]
        fig = go.Figure(go.Heatmap(
            z=cm, x=["Predicted: not hit", "Predicted: hit"], y=["Actual: not hit", "Actual: hit"],
            colorscale=SEQ_BLUE, showscale=False, xgap=2, ygap=2,
            text=[[f"{labels[i][j]}<br><b>{cm[i, j]}</b>" for j in range(2)] for i in range(2)],
            texttemplate="%{text}", hovertemplate="%{y}, %{x}: %{z}<extra></extra>",
        ))
        fig.update_yaxes(autorange="reversed")
        fig.update_layout(title=dict(text=f"Confusion matrix (threshold {art['threshold']:.0%})", font_size=14))
        st.plotly_chart(style_fig(fig), width="stretch")

    st.subheader("Model comparison from the notebooks")
    comp = pd.DataFrame({
        "Model": ["Dummy (always 'not a hit')", "Logistic Regression (balanced)",
                  "Random Forest (tuned)", "Gradient Boosting (tuned)"],
        "CV ROC AUC": ["", "0.780", "0.776", "0.774"],
        "Test ROC AUC": ["0.500", "0.767", "0.763", "0.764"],
        "Test F1": ["0.000", "0.562", "0.539", "0.554"],
        "Overfit gap": ["", "0.014", "0.071", "0.028"],
    })
    st.dataframe(comp, hide_index=True, width="stretch")
    st.caption("The tuned tree models only tied with logistic regression, because the signal in this data is "
               "mostly linear. So the simpler, more explainable model was kept.")

# ----------------------------------------------------------------------------
# Tab 3: Explore the data
# ----------------------------------------------------------------------------
with tab_explore:
    st.subheader("Hit rate by feature")
    e1, e2 = st.columns([1, 3])
    with e1:
        feature = st.radio(
            "Pick a feature",
            ["genre", "country_of_origin", "content_type", "maturity_rating", "release_month",
             "is_franchise", "based_on_book", "is_original"],
            format_func=lambda f: NICE_NAMES[f],
        )
    with e2:
        rate = df.groupby(feature)[TARGET].agg(["mean", "count"]).reset_index()
        if feature == "release_month":
            rate["label"] = rate[feature].map(lambda m: MONTHS[m - 1])
        elif feature in BINARY_COLS:
            rate["label"] = rate[feature].map({0: "No", 1: "Yes"})
        else:
            rate = rate.sort_values("mean")
            rate["label"] = rate[feature]
        horizontal = feature in ["genre", "country_of_origin"]
        bar = go.Bar(
            x=rate["mean"] if horizontal else rate["label"],
            y=rate["label"] if horizontal else rate["mean"],
            orientation="h" if horizontal else "v",
            marker=dict(color=BLUE, cornerradius=4),
            customdata=rate["count"],
            hovertemplate="%{" + ("y" if horizontal else "x") + "}: %{"
                          + ("x" if horizontal else "y") + ":.1%} hit rate (%{customdata} titles)<extra></extra>",
        )
        fig = go.Figure(bar)
        if horizontal:
            fig.add_vline(x=BASE_RATE, line_dash="dash", line_color=GRAY,
                          annotation_text=f"Average {BASE_RATE:.0%}")
            fig.update_xaxes(tickformat=".0%")
        else:
            fig.add_hline(y=BASE_RATE, line_dash="dash", line_color=GRAY,
                          annotation_text=f"Average {BASE_RATE:.0%}", annotation_position="top right")
            fig.update_yaxes(tickformat=".0%", showgrid=True, gridcolor="rgba(128,128,128,0.15)")
            fig.update_xaxes(showgrid=False, type="category")
        fig.update_layout(title=dict(text=f"Hit rate by {NICE_NAMES[feature].lower()}", font_size=14))
        st.plotly_chart(style_fig(fig, 440), width="stretch")

    st.subheader("Hits vs non hits on the key numbers")
    num_feature = st.selectbox(
        "Numeric feature",
        ["imdb_rating", "social_buzz_k", "star_power", "budget_musd", "marketing_musd", "runtime_min"],
        format_func=lambda f: NICE_NAMES[f],
    )
    log_scale = num_feature in LOG_COLS
    fig = go.Figure()
    for val, name, color in [(0, "Not a hit", GRAY), (1, "Hit", BLUE)]:
        fig.add_trace(go.Box(
            x=df.loc[df[TARGET] == val, num_feature], name=name, marker_color=color,
            boxpoints=False, orientation="h",
        ))
    fig.update_xaxes(type="log" if log_scale else "linear", title=NICE_NAMES[num_feature] + (" (log scale)" if log_scale else ""))
    med = df.groupby(TARGET)[num_feature].median()
    fig.update_layout(title=dict(text=f"Median: {med[1]:.1f} for hits vs {med[0]:.1f} for non hits", font_size=14))
    st.plotly_chart(style_fig(fig, 300), width="stretch")

    with st.expander("Show the raw data"):
        st.dataframe(df, width="stretch", height=350)

# ----------------------------------------------------------------------------
# Tab 4: About
# ----------------------------------------------------------------------------
with tab_about:
    st.subheader("About this project")
    st.markdown(f"""
**Goal:** predict, using only launch time information, whether a streaming title stays in the Top 10
for 4 or more weeks (`top10_hit`), and understand what makes a hit.

**Data:** 6,000 synthetic titles with 16 launch time features and a {BASE_RATE:.1%} hit rate.
`weeks_in_top10` and `views_28d_m` are outcomes known only after launch, so they are removed to avoid
target leakage.

**Process**
1. **EDA:** found strong signals in IMDb rating, social buzz and star power, plus heavily skewed money and buzz columns.
2. **Baseline:** log transform, scaling, one hot encoding and a stratified split. Logistic regression reached ROC AUC 0.77.
3. **Tree models:** Random Forest and Gradient Boosting overfit by default and only tied with the baseline after tuning.
4. **Explanation:** calibrated the probabilities, built a lift table and studied the errors.

**What makes a hit (in this dataset)**
* **Quality** (IMDb rating) and **hype** (social buzz) are the two biggest drivers.
* **Star power** and being a **franchise** give a clear extra boost.
* **Budget and marketing add almost nothing** once quality, buzz and stars are known.
* Most missed hits are borderline titles that stayed exactly 4 or 5 weeks.

**Limits**
* The data is synthetic, so patterns reflect the generator, not the real world.
* IMDb rating and buzz are treated as launch time features, but real ratings build up after release.
""")
    st.caption("Dataset: 'What Makes a Netflix Show a Hit? 6,000 Titles' (CC0) by vedauv on Kaggle.")
