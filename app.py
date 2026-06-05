from flask import Flask, request, jsonify
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib

app = Flask(__name__)

@app.route('/train', methods=['POST'])
def train():
    try:
        file = request.files['file']
        df = pd.read_csv(file)

        # काही useful columns निवडा
        cols = ['Rating', 'avg_salary', 'age', 'python_yn', 'R_yn', 'spark', 'aws', 'excel']
        X = df[cols]

        y = df['job_simp']

        encoder = LabelEncoder()
        y = encoder.fit_transform(y)

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier()
        model.fit(X_train, y_train)

        accuracy = model.score(X_test, y_test)

        joblib.dump(model, "model.pkl")

        return jsonify({
            "message": "Training Successful",
            "accuracy": round(accuracy * 100, 2)
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)