import numpy as np
class Regression:
    def __init__(self, X, y):
        self.X = X
        self.y = y
        self.n_samples, self.n_features = X.shape
        self.weights = np.zeros(self.n_features)
        self.bias = 0

    def fit(self, learning_rate=0.01, n_iters=1000):
        for _ in range(n_iters):
            y_predicted = np.dot(self.X, self.weights) + self.bias
            dw = (1 / self.n_samples) * np.dot(self.X.T, (y_predicted - self.y))
            db = (1 / self.n_samples) * np.sum(y_predicted - self.y)
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db

    def predict(self, X):
        y_predicted = np.dot(X, self.weights) + self.bias
        return y_predicted
# Example usage:
if __name__ == "__main__":
    # Sample data
    X = np.array([[1], [2], [3], [4], [5]])
    y = np.array([2, 4, 6, 8, 10])
    
    # Create and fit the model
    model = Regression(X, y)
    model.fit()
    
    # Predict
    predictions = model.predict(X)
    print("Predictions:", predictions)
