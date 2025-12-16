import numpy as np


class logistic_regression:

    def __init__(self):
        self.w = None
        self.b = None


    def sigmoid(self, z):
        return 1 / (1+np.exp(-z))

    # Loss function for the logistic Rgression also called Binary CrossEntropy
    
    def cost_function(self, X, y, w, b):
        '''Computes the loss for the model for checking progress'''
        y = np.array(y).reshape(-1, 1) if len(y.shape) == 1 else y  # Convert y into a column vector if not already
        m = X.shape[0]
        y_i = self.predict(X, w, b)
        y_i = np.clip(y_i, 1e-15, 1-1e-15)
        loss = (-1/m) * np.sum((y * np.log(y_i)) + ((1 - y) * (np.log(1 - y_i))))
        return loss



    # Computing derivatives
    
    def compute_derivative(self, X, y, w, b):
        '''Computes the derivative of the loss fucntion w.r.t to w and b'''
        m = X.shape[0]
        y_i = self.predict(X, w, b)
        y = np.array(y).reshape(-1, 1) if len(y.shape)==1 else y
        dloss_dw = np.dot(X.T, (y_i - y)) / m
        dloss_db = (np.sum(y_i - y)) / m
        return dloss_dw, dloss_db

    # Gradient descent for logistic regression
    
    def gradient_descent(self, w, b, dloss_dw, dloss_db, alpha=0.01):
        '''Computes the values of w and b'''
        w = w - (alpha * dloss_dw)
        b = b - (alpha * dloss_db)
        return w, b

    # Model Training
    
    def train_model(self, X, y, epochs=1500):
        '''Trains the model'''
        X = np.array(X) if not isinstance(X, np.ndarray) else X  # Convert to numpy arrays if they are pandas DataFrames
        y = np.array(y) if not isinstance(y, np.ndarray) else y
        n_features = X.shape[1]
        w = np.zeros((n_features, 1))
        b = 0
        for _ in range(epochs):
            dloss_dw, dloss_db = self.compute_derivative(X, y, w, b)
            w, b = self.gradient_descent(w, b, dloss_dw, dloss_db)
        self.w = w
        self.b = b
        return w, b


    # Logitic Regression model
    def predict(self, X, w=None, b=None, classify=False):
        '''Main logistic function'''
        X = np.array(X) if not isinstance(X, np.ndarray) else X
        if w is None:
            w = self.w
        if b is None:
            b = self.b
        z = np.dot(X, w) + b
        y_pred = self.sigmoid(z)
        if classify:
            return (y_pred>=0.5).astype(int)
        return y_pred


