import numpy as np

def sigmoid(x):
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))  # clip avoids overflow

class LogisticRegression():


    def __init__(self, lr=0.01, n_iters=1000, fit_intercept=True, verbose=False):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        # Initialize weights and bias
        self.weights = np.zeros(n_features)
        self.bias = 0

        # Gradient descent
        for _ in range(self.n_iters):
            linear_pred = np.dot(X, self.weights) + self.bias
            predictions = sigmoid(linear_pred)

            # Compute gradients
            dw = (1 / n_samples) * np.dot(X.T, (predictions - y))
            db = (1 / n_samples) * np.sum(predictions - y)

            # Update weights and bias
            self.weights -= self.lr * dw
            self.bias -= self.lr * db


    def predict(self, X):

        linear_pred = np.dot(X, self.weights) + self.bias
        predictions = sigmoid(linear_pred)

        # Convert probabilities to class labels (0 or 1)
        # Assuming a threshold of 0.5 for binary classification
        class_pred = [1 if i > 0.5 else 0 for i in predictions]
        return np.array(class_pred)