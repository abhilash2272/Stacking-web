import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import StackingClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Stacking Classifier App", layout="centered")

st.title("📊 Stacking Classifier Dashboard")
st.markdown("---")
st.subheader("Predict User Purchase Behavior")

st.sidebar.header("Input Features")
age = st.sidebar.slider("Age", 18, 60, 30)
salary = st.sidebar.slider("Estimated Salary", 15000, 150000, 50000)

input_data = np.array([[age, salary]])

@st.cache_data
def train_model():
    df = pd.read_csv("Social_Network_Ads.csv")
    X = df.iloc[:, [2, 3]].values
    y = df.iloc[:, -1].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    sc = StandardScaler()
    X_train = sc.fit_transform(X_train)
    X_test = sc.transform(X_test)

    base_models = [
        ('lr', LogisticRegression()),
        ('dt', DecisionTreeClassifier(max_depth=3)),
        ('knn', KNeighborsClassifier(n_neighbors=5))
    ]

    meta_model = LogisticRegression()

    model = StackingClassifier(
        estimators=base_models,
        final_estimator=meta_model,
        cv=5
    )

    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    return model, sc, acc

model, scaler, accuracy = train_model()

st.markdown("### Model Prediction")

scaled_input = scaler.transform(input_data)
prediction = model.predict(scaled_input)[0]

st.markdown("---")
st.subheader("Results")

col1, col2 = st.columns(2)

with col1:
    st.metric("Model Accuracy", f"{accuracy*100:.2f}%")

with col2:
    if prediction == 1:
        st.success("🟢 User is likely to PURCHASE")
    else:
        st.error("🔴 User is NOT likely to purchase")

st.markdown("---")
st.caption("Built using Stacking Classifier")
