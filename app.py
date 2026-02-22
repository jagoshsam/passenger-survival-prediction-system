from flask import Flask, render_template, request
import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Create static folder if not exists
if not os.path.exists("static"):
    os.makedirs("static")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files["file"]

    if file:
        # ===============================
        # LOAD ORIGINAL DATA
        # ===============================
        df_original = pd.read_csv(file)

        # Table preview
        table = df_original.head().to_html(
    classes="table table-striped table-hover",
    index=True,
    index_names=True
)

        # ===============================
        # SUMMARY FROM ORIGINAL DATA
        # ===============================
        total_rows = df_original.shape[0]
        total_columns = df_original.shape[1]
        survival_count = df_original["Survived"].sum()
        average_age = round(df_original["Age"].mean(), 2)

        male_count = df_original[df_original["Sex"] == "male"].shape[0]
        female_count = df_original[df_original["Sex"] == "female"].shape[0]

        survival_rate = round((survival_count / total_rows) * 100, 2)
        missing_values = df_original.isnull().sum().sum()
        most_common_port = df_original["Embarked"].mode()[0]

        # ===============================
        # DATA CLEANING FOR ML
        # ===============================
        df = df_original.copy()

        df = df.drop(["PassengerId", "Name", "Ticket", "Cabin"], axis=1)

        # Handle missing values
        df["Age"] = df["Age"].fillna(df["Age"].median())
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

        # Encode categorical variables
        df["Sex"] = df["Sex"].map({"male": 0, "female": 1})
        df = pd.get_dummies(df, columns=["Embarked"], drop_first=True)

        # Final safety: remove any remaining NaN
        df = df.fillna(0)

        # ===============================
        # MACHINE LEARNING MODEL
        # ===============================
        X = df.drop("Survived", axis=1)
        y = df["Survived"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = LogisticRegression(max_iter=1000)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        accuracy = round(accuracy_score(y_test, y_pred) * 100, 2)

        # ===============================
        # CHART 1: Survival Count
        # ===============================
        plt.figure()
        df_original["Survived"].value_counts().plot(kind="bar")
        plt.title("Survival Count")
        plt.xlabel("Survived (0 = No, 1 = Yes)")
        plt.ylabel("Count")
        plt.savefig("static/survival_chart.png")
        plt.close()

        # ===============================
        # CHART 2: Gender Distribution
        # ===============================
        plt.figure()
        df_original["Sex"].value_counts().plot(kind="bar")
        plt.title("Gender Distribution")
        plt.xlabel("Gender")
        plt.ylabel("Count")
        plt.savefig("static/gender_chart.png")
        plt.close()

        # ===============================
        # RETURN TO TEMPLATE
        # ===============================
        return render_template(
            "index.html",
            table=table,
            rows=total_rows,
            columns=total_columns,
            survived=survival_count,
            avg_age=average_age,
            male=male_count,
            female=female_count,
            survival_rate=survival_rate,
            missing=missing_values,
            common_port=most_common_port,
            accuracy=accuracy,
            show_charts=True
        )

    return render_template("index.html")


if __name__ == "__main__":
    app.run(debug=True)
