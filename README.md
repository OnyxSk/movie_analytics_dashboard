# Movie Analytics Dashboard + Genre Prediction (Streamlit)

A Streamlit dashboard that explores a movie dataset and demonstrates a baseline
genre classifier using movie descriptions (TF-IDF + Logistic Regression).

Built an interactive Streamlit dashboard combining EDA, business insights, 
and a baseline NLP model to predict movie genres from descriptions, 
with interpretability and uncertainty handling for product-ready decision support.


## What this project shows
- Data exploration: filtering, KPIs, distributions, comparisons
- Business insights: actionable findings from rating, revenue, budget, and genre
- ML baseline: genre prediction from text + evaluation metrics

## Dashboard features
- Upload any CSV
- KPIs: rows, columns, missing values, duplicates
- Filtering by categorical columns (genre, country, language, etc.)
- Charts:
    - Distributions (histogram)
    - Group comparisons (bar)
    - Budget vs Box Office (scatter)
    - Movies per year (trend)
- ML:
    - Train/test split
    - TF-IDF vectorization
    - Logistic Regression classifier
    - Accuracy + confusion matrix
    - “Try it yourself” description → predicted genre

## Lessons learned

- **Text quality matters more than model complexity**  
  Short or generic descriptions lead to low-confidence predictions, even with a well-performing model. This highlights the importance of rich, descriptive input for NLP tasks.

- **Model confidence is as important as accuracy**  
  Instead of forcing a confident prediction, the application explicitly handles low-confidence cases. This mirrors real-world systems where uncertain outputs should trigger fallbacks or human review.

- **Synthetic data can introduce subtle biases**  
  While the dataset is clean and well-structured, keyword analysis revealed that some genre predictions rely on generic or templated language. This reinforces the need to inspect model behavior, not just metrics.

- **Interpretability builds trust**  
  Exposing top TF-IDF keywords per genre made model behavior transparent and easier to reason about, especially when predictions felt counter-intuitive.

- **EDA, business insight, and ML should live together**  
  Combining exploratory analysis, business-style insights, and a baseline ML model in a single interactive dashboard better reflects how data science is applied in product contexts.


## Tech stack
- Python, pandas
- Streamlit
- Plotly
- scikit-learn (TF-IDF + Logistic Regression)

## How to run locally
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py


