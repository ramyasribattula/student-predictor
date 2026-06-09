import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Step 1: Load data
df = pd.read_csv("student.csv")
print("=== Dataset ===")
print(df)
print(f"\nTotal students: {len(df)}")

# Step 2: Separate features and target
X = df[["StudyHours", "Attendance", "PreviousScore"]]
y = df["Pass"]

# Step 3: Split into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples : {len(X_train)}")
print(f"Testing samples  : {len(X_test)}")

# Step 4: Train the model
model = DecisionTreeClassifier()
model.fit(X_train, y_train)
print("\n✅ Model trained successfully!")

# Step 5: Test the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\n=== Model Accuracy : {accuracy * 100:.2f}% ===")
print(classification_report(y_test, y_pred))

# Step 6: Predict for a new student
print("\n=== Predict for a New Student ===")
study = float(input("Study Hours per day: "))
attendance = float(input("Attendance (%): "))
previous = float(input("Previous Score: "))

result = model.predict([[study, attendance, previous]])
if result[0] == 1:
    print("\n🎉 Prediction: PASS ✅")
else:
    print("\n❌ Prediction: FAIL")

# Step 7: Plot feature importance
importance = model.feature_importances_
features = ["Study Hours", "Attendance", "Previous Score"]

plt.bar(features, importance, color=["tomato", "steelblue", "orange"])
plt.title("Which Factor Affects Result Most?")
plt.ylabel("Importance")
plt.tight_layout()
plt.savefig("importance_chart.png")
plt.show()
print("\n✅ Chart saved as importance_chart.png")