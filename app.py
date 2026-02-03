import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split


st.set_page_config(page_title="My First Data Dashboard", layout="wide")

st.title("📊 My Movie Analytics Dashboard")
st.caption("Upload a CSV, filter it, and explore it.")

with st.expander("About this project", expanded=True):
    st.write(
        """
        This dashboard explores a movie dataset and demonstrates how text features
        (movie descriptions) can be used to predict genres. It includes:
        - Exploratory analysis (KPIs, filtering, charts)
        - Business-style insights (what to do with the findings)
        - A simple ML baseline model (TF-IDF + Logistic Regression)
        """
    )
st.info("Note: This dataset is synthetic. Insights here demonstrate methodology rather than real-world market conclusions.")

uploaded = st.file_uploader("Upload a CSV file", type=["csv"])
if uploaded is None:
    st.info("Upload a CSV to get started.")
    st.stop()

# --- Load data ---
df = pd.read_csv(uploaded)

# --- Basic cleaning helpers (safe defaults) ---
df.columns = [c.strip() for c in df.columns]  # strip column names


# --- Sidebar filters ---
st.sidebar.header("Filters")

cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

filter_col = st.sidebar.selectbox("Filter column (optional)", ["None"] + cat_cols)

filtered = df.copy()
if filter_col != "None":
    values = sorted(filtered[filter_col].dropna().unique().tolist())
    chosen = st.sidebar.multiselect(
        f"Choose {filter_col} values",
        values,
        default=values[: min(5, len(values))]
    )
    if chosen:
        filtered = filtered[filtered[filter_col].isin(chosen)]

# --- KPIs ---
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows", f"{len(filtered):,}")
c2.metric("Columns", f"{filtered.shape[1]:,}")
c3.metric("Missing cells", f"{int(filtered.isna().sum().sum()):,}")
c4.metric("Duplicate rows", f"{int(filtered.duplicated().sum()):,}")

st.divider()

# --- Data preview ---
st.subheader("Preview")
st.dataframe(filtered.head(50), use_container_width=True)

st.divider()

# --- Charts ---
st.subheader("Charts")

num_cols = filtered.select_dtypes(include=["number"]).columns.tolist()
if not num_cols:
    st.warning("No numeric columns found. Add numeric data to chart.")
    st.stop()

left, right = st.columns(2)

with left:
    num_col = st.selectbox("Pick a numeric column", num_cols)
    fig_hist = px.histogram(filtered, x=num_col, nbins=30, title=f"Distribution of {num_col}")
    st.plotly_chart(fig_hist, use_container_width=True)

with right:
    # SMART grouping: avoid massive/high-cardinality text fields
    smart_groups = [c for c in cat_cols if c.lower() not in ["title", "description", "director"]]
    if smart_groups:
        group_col = st.selectbox("Group by (categorical)", smart_groups)
        agg = filtered.groupby(group_col, dropna=False)[num_col].mean().reset_index()
        agg = agg.sort_values(num_col, ascending=False).head(15)
        fig_bar = px.bar(agg, x=group_col, y=num_col, title=f"Average {num_col} by {group_col} (Top 15)")
        st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.info("No suitable categorical columns found for grouping charts.")

st.divider()

# --- Download filtered data ---
st.subheader("Download filtered dataset")
csv_bytes = filtered.to_csv(index=False).encode("utf-8")
st.download_button("Download CSV", csv_bytes, file_name="filtered_data.csv", mime="text/csv")

# =========================
# Business Insights
# =========================
st.divider()
st.header("📌 Business insights")

st.subheader("Executive summary")
st.write(
    """
    **What this helps with:** understanding what drives perceived quality (ratings), reach (votes),
    and revenue (box office) by segment (genre/country/language), plus a baseline model that predicts genre from text.

    **How to use it:** filter to a segment → inspect ROI/rating trends → use insights to guide content strategy or positioning.
    """
)

insight_cols = {"Budget_USD", "BoxOffice_USD", "Rating", "Votes", "Genre", "Year"}
missing = insight_cols - set(filtered.columns)

if missing:
    st.info(f"Some insight metrics are unavailable because these columns are missing: {', '.join(sorted(missing))}")
else:
    tmp = filtered.copy()

    # ROI (profitability proxy)
    tmp["ROI"] = (tmp["BoxOffice_USD"] / tmp["Budget_USD"]).replace([np.inf, -np.inf], np.nan)

    # Remove zero/negative budgets and box office to avoid divide-by-zero / nonsense
    tmp = tmp[(tmp["Budget_USD"] > 0) & (tmp["BoxOffice_USD"] > 0)].dropna(subset=["ROI"])

    if len(tmp) == 0:
        st.info("Not enough valid Budget/BoxOffice rows to compute ROI after filtering.")
    else:
        roi_by_genre = (
            tmp.groupby("Genre")["ROI"]
            .median()
            .sort_values(ascending=False)
            .head(10)
            .reset_index()
        )

        st.subheader("Which genres look most profitable (median ROI)?")
        st.write("ROI here is **BoxOffice / Budget** (a rough profitability proxy). Median is used to reduce outlier impact.")
        fig_roi = px.bar(roi_by_genre, x="Genre", y="ROI", title="Top 10 Genres by Median ROI")
        st.plotly_chart(fig_roi, use_container_width=True)

        st.subheader("Do higher-rated movies also get more votes?")
        fig_votes = px.scatter(
            filtered,
            x="Rating",
            y="Votes",
            color="Genre",
            hover_data=[c for c in ["Title", "Year"] if c in filtered.columns],
            title="Rating vs Votes (Audience Reach vs Perceived Quality)"
        )
        st.plotly_chart(fig_votes, use_container_width=True)

        st.subheader("How do ratings change over time?")
        rating_over_time = (
            filtered.groupby("Year")["Rating"]
            .mean()
            .reset_index()
            .sort_values("Year")
        )
        fig_rating_time = px.line(rating_over_time, x="Year", y="Rating", title="Average Rating Over Time")
        st.plotly_chart(fig_rating_time, use_container_width=True)

        st.subheader("Takeaways (auto)")
        best_roi = roi_by_genre.iloc[0]
        st.write(f"- **Profitability signal:** `{best_roi['Genre']}` has the highest median ROI in the current selection.")
        st.write("- **Quality vs reach:** Rating and Votes can move independently — use both when prioritizing releases.")
        st.write("- **Trend lens:** If average ratings drift over time, segment by genre/country to spot shifts in audience taste.")

# =========================
# ML: Genre Prediction from Description
# =========================
st.divider()
st.header("🧠 Genre prediction from description")

required_cols = {"Description", "Genre"}
if not required_cols.issubset(filtered.columns):
    st.warning("Required columns (Description, Genre) not found.")
    st.stop()


@st.cache_data(show_spinner=False)
def train_text_model(data: pd.DataFrame, max_rows: int = 8000):
    # Sample to keep it snappy (Streamlit reruns often)
    ml_df = data.sample(n=min(len(data), max_rows), random_state=42)

    X = ml_df["Description"].astype(str)
    y = ml_df["Genre"].astype(str)

    # If filtering leaves too few samples or too few classes, fail gracefully
    if len(ml_df) < 50 or y.nunique() < 2:
        return None, None, None, None, "Not enough data/classes to train a model with the current filters."

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    vectorizer = TfidfVectorizer(
        max_features=7000,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2
    )

    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train_vec, y_train)

    y_pred = model.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred, labels=model.classes_)

    return model, vectorizer, acc, cm, None


model, vectorizer, acc, cm, err = train_text_model(filtered, max_rows=8000)

if err:
    st.warning(err)
    st.stop()

st.metric("Model accuracy", f"{acc:.2%}")

st.subheader("Confusion matrix")
cm_df = pd.DataFrame(cm, index=model.classes_, columns=model.classes_)
st.dataframe(cm_df, use_container_width=True)

# =========================
# Model interpretability: top keywords per genre
# =========================
st.subheader("Top keywords per genre (model interpretability)")

try:
    feature_names = vectorizer.get_feature_names_out()
    coef = model.coef_  # shape: (n_classes, n_features)

    top_n = st.slider("How many keywords per genre?", 5, 30, 15)

    # Build a table: for each class, top positive-weighted words
    rows = []
    for i, genre in enumerate(model.classes_):
        top_idx = np.argsort(coef[i])[-top_n:][::-1]  # highest weights first
        top_words = [feature_names[j] for j in top_idx]
        top_weights = [coef[i][j] for j in top_idx]

        for w, wt in zip(top_words, top_weights):
            rows.append({"Genre": genre, "Keyword": w, "Weight": float(wt)})

    keywords_df = pd.DataFrame(rows)

    # Show as grouped tables + a chart option
    show_mode = st.radio("Display mode", ["Table", "Chart"], horizontal=True)

    if show_mode == "Table":
        st.dataframe(
            keywords_df.sort_values(["Genre", "Weight"], ascending=[True, False]),
            use_container_width=True
        )
    else:
        chosen_genre = st.selectbox("Pick a genre to visualize", list(model.classes_))
        plot_df = keywords_df[keywords_df["Genre"] == chosen_genre].sort_values("Weight", ascending=True)
        fig_kw = px.bar(
            plot_df,
            x="Weight",
            y="Keyword",
            orientation="h",
            title=f"Top {top_n} keywords pushing predictions toward {chosen_genre}"
        )
        st.plotly_chart(fig_kw, use_container_width=True)

    st.caption(
        "These keywords are the strongest signals the model uses to push a description toward each genre "
        "(higher weight = stronger influence)."
    )

except Exception as e:
    st.info(f"Could not compute keywords for interpretability: {e}")


st.subheader("Try it yourself")

st.caption(
    "Tip: Include tone, setting, stakes, or conflict details "
    "(e.g., crime, romance, supernatural, futuristic) for better predictions."
)

user_text = st.text_area(
    "Paste a movie description:",
    placeholder="A retired detective returns for one last case..."
)

if user_text.strip():
    user_vec = vectorizer.transform([user_text])

    proba = model.predict_proba(user_vec)[0]
    pred_idx = int(np.argmax(proba))
    prediction = model.classes_[pred_idx]
    confidence = float(proba[pred_idx])

    CONFIDENCE_THRESHOLD = 0.30

    if confidence < CONFIDENCE_THRESHOLD:
        st.warning(
            f"Low confidence prediction ({confidence:.1%}). "
            "The description may be too short or generic to reliably infer genre."
        )
        st.info(f"Closest match: **{prediction}**")
    else:
        st.success(f"Predicted genre: **{prediction}** (confidence: **{confidence:.1%}**)")
