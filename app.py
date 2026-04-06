import streamlit as st
import pandas as pd
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression

st.title("Insurance Prediction App")

# Load file
uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    # Clean column names
    df.columns = df.columns.str.strip().str.lower()

    st.write("Columns in dataset:", df.columns)
    st.write(df.head())

    # Check required columns
    required_cols = ['age', 'affordability', 'bought_insurance']

    if all(col in df.columns for col in required_cols):

        X = df[['age', 'affordability']]
        y = df['bought_insurance']

        # Train model
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=25
        )

        model = LogisticRegression()
        model.fit(X_train, y_train)

        st.write("Accuracy:", model.score(X_test, y_test))

        # Prediction
        age = st.slider("Age", 18, 100, 30)
        affordability = st.selectbox("Affordability", [0, 1])

        if st.button("Predict"):
            result = model.predict([[age, affordability]])

            if result[0] == 1:
                st.success("Will Buy Insurance")
            else:
                st.error("Will NOT Buy Insurance")

    else:
        st.error("Dataset must contain columns: age, affordability, bought_insurance")