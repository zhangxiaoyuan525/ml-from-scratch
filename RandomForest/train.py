from sklearn.model_selection import train_test_split
from sklearn import datasets
import numpy as np

np.random.seed(42)  # reproducible bootstrap and feature sampling
from RandomForest import RandomForest

data = datasets.load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

def accuracy(y_test, y_pred):
    return np.sum(y_test == y_pred) / len(y_test)

clf = RandomForest(n_trees=18)
clf.fit(X_train, y_train)
predictions = clf.predict(X_test)


acc = accuracy(y_test, predictions)
print(f"Accuracy: {acc:.2f}")