import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score

class Perceptron:
    def __init__(self, learning_rate=0.1, n_iters=10):
        self.lr = learning_rate
        self.n_iters = n_iters
        self.weights = None
        self.bias = None

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                linear_output = np.dot(x_i, self.weights) + self.bias
                y_predicted = self.activation(linear_output)
                update = self.lr * (y[idx] - y_predicted)
                self.weights += update * x_i
                self.bias += update

    def activation(self, x):
        return 1 if x >= 0 else 0

    def predict(self, X):
        linear_output = np.dot(X, self.weights) + self.bias
        y_predicted = np.array([self.activation(x) for x in linear_output])
        return y_predicted

# Example usage:
if __name__ == "__main__":
    iris = load_iris()
    X = iris.data
    y = iris.target
    # Select only data points where the target is 0 or 1
    X_filtered = X[y!=2]
    y_filtered = y[y!=2]
    p = Perceptron(learning_rate=0.1, n_iters=10)
    p.fit(X_filtered, y_filtered)
    predictions = p.predict(X_filtered)
    accu = accuracy_score(y_filtered,predictions)
    print("Predictions:", predictions)
    print(f"Accuracy Score: {accu*100}%")