from sklearn.datasets import load_iris

iris = load_iris()

print("Features Names:")
print(iris.feature_names)

print("\nTarget Names:")
print(iris.target_names)

print("\nFirst 5 Rows:")
print(iris.data[:5])

from sklearn.model_selection import train_test_split
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))

sample = [[5.1, 3.5, 1.4, 0.2]]
print(iris.target_names[model.predict(sample)[0]])

from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)