import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

st.title("🏦 Loan Approval Prediction System")


uploaded_file = st.file_uploader("Upload Loan Dataset (CSV)", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📄 Dataset Preview")
    st.dataframe(df.head())


    st.subheader("⚙️ Data Preprocessing")

    label_encoder = LabelEncoder()

    for col in df.select_dtypes(include="object").columns:
        df[col] = label_encoder.fit_transform(df[col])

    X = df.drop("Loan_Status", axis=1)
    y = df["Loan_Status"]

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    
    lr = LogisticRegression(max_iter=1000)
    dt = DecisionTreeClassifier()

    lr.fit(X_train, y_train)
    dt.fit(X_train, y_train)

    
    lr_acc = accuracy_score(y_test, lr.predict(X_test))
    dt_acc = accuracy_score(y_test, dt.predict(X_test))

    st.subheader("📊 Model Accuracy")
    st.write(f"Logistic Regression Accuracy: {lr_acc:.2f}")
    st.write(f"Decision Tree Accuracy: {dt_acc:.2f}")

    best_model = lr if lr_acc > dt_acc else dt
    st.success("✅ Best model selected automatically")

    
    st.subheader("📝 Enter Applicant Details")

    user_data = {}
    for col in X.columns:
        user_data[col] = st.number_input(f"{col}", 0.0)

    user_df = pd.DataFrame([user_data])

    
    if st.button("Predict Loan Approval"):
        prediction = best_model.predict(user_df)

        if prediction[0] == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Rejected")