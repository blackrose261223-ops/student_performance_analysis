import streamlit as st
import pandas as pd, seaborn as sns, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules
st.title("Student Academic Performance Analysis")
df = pd.read_csv("students.csv"); df["StudyHours"] = df["StudyHours"].fillna(df["StudyHours"].median())
st.subheader("Data Overview"); st.dataframe(df)
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(data=df, x="Result", ax=ax[0]); sns.scatterplot(data=df, x="StudyHours", y="Attendance", hue="Result", ax=ax[1]); sns.boxplot(data=df, x="Result", y="StudyHours", ax=ax[2])
st.pyplot(fig)
X = pd.get_dummies(df[["StudyHours", "Attendance", "Internet", "Device"]]); y = df["Result"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
scaler = StandardScaler(); X_train = scaler.fit_transform(X_train); X_test = scaler.transform(X_test)
model = KNeighborsClassifier(n_neighbors=3); model.fit(X_train, y_train)
st.metric("KNN Accuracy", f"{accuracy_score(y_test, model.predict(X_test)):.2%}")
df["StudyLevel"] = pd.cut(df["StudyHours"], bins=[0, 2, 3, 6], labels=["Low", "Medium", "High"]); df["AttendanceLevel"] = pd.cut(df["Attendance"], bins=[0, 70, 85, 100], labels=["Low", "Medium", "High"])
transactions = df[["StudyLevel", "AttendanceLevel", "Internet", "Device", "Result"]].astype(str).values.tolist()
te = TransactionEncoder(); basket = pd.DataFrame(te.fit_transform(transactions), columns=te.columns_)
frequent = apriori(basket, min_support=0.15, use_colnames=True)
st.subheader("Apriori: Frequent Itemsets"); st.dataframe(frequent)
rules = association_rules(frequent, metric="confidence", min_threshold=0.6) if len(frequent) > 1 else pd.DataFrame()
st.subheader("Association Rules"); st.dataframe(rules[["antecedents", "consequents", "support", "confidence"]] if not rules.empty else rules)
