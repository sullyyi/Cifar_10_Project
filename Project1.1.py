#imports
from tensorflow.keras.datasets import cifar10
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPClassifier
from sklearn.base import BaseEstimator, RegressorMixin
import numpy as np
import time

#function to map output to class
def map_prediction_to_class(y_pred):
    y_class = np.zeros_like(y_pred, dtype=int)
    for i in range(10): #0 to 9
        lower = i - 0.5
        upper = i + 0.5
        if i == 0:
            y_class[y_pred < upper] = 0
        elif i == 9:
            y_class[y_pred >= lower] = 9
        else:
            y_class[(y_pred >= lower) & (y_pred < upper)] = i
    return y_class

#load and prepare data
(X_train, y_train), (X_test, y_test) = cifar10.load_data()
print("Downloading data (cifar10)...")

#normalize and flatten
X_train = X_train / 255.0
X_test = X_test / 255.0
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat = X_test.reshape(X_test.shape[0], -1)

#scale for Linear Regression
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_flat)
X_test_scaled = scaler.transform(X_test_flat)

print("Data loaded successfully.")
print(f"Training shape: {X_train_scaled.shape}")
print(f"Test shape: {X_test_scaled.shape}")

#initialize Linear Regression
linear_model = LinearRegression()

#plot linear
train_acc = []
test_acc = []
iterations = list(range(100, 1001, 100)) + [1000] #from 100 to 1001, check every 100 iterations
start_time = time.time()

for i in iterations:
    linear_model.fit(X_train_scaled, y_train.ravel()) #fit model
    y_train_pred = map_prediction_to_class(linear_model.predict(X_train_scaled)) #predict train
    y_test_pred = map_prediction_to_class(linear_model.predict(X_test_scaled)) #predict test
    train_accuracy = np.mean(y_train_pred == y_train.ravel()) #train acc
    test_accuracy = np.mean(y_test_pred == y_test.ravel()) #test acc
    train_acc.append(train_accuracy)
    test_acc.append(test_accuracy)

plt.figure(figsize=(10,6))
plt.plot(iterations, train_acc, 'b-o', label='Train')
plt.plot(iterations, test_acc, 'r-s', label='Test')
plt.xlim(0, 500)
plt.xlabel("Iterations")
plt.ylabel("Accuracy")
plt.title("Linear Regression Learning Curve")
plt.legend()
plt.grid(True)
plt.savefig('learning_curve.png')
plt.close()

linear_time = time.time() - start_time
linear_accuracy = test_acc[-1] #final test acc

#cross-validation
print("\nChecking 5-fold cross-validation...")

#wrapper for CV
class LinearRegressionClassifier(BaseEstimator, RegressorMixin):
    def __init__(self):
        self.model = LinearRegression()

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return map_prediction_to_class(self.model.predict(X))

    def score(self, X, y):
        y_pred = self.predict(X)
        return np.mean(y_pred == y)

linear_model_cv = LinearRegressionClassifier()

cv_scores = cross_val_score(
    linear_model_cv, X_train_scaled, y_train.ravel(), cv=5, n_jobs=-1
)
print(f"CV Accuracy Scores: {cv_scores}")
print(f"Mean CV Accuracy: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")

#MLP
hidden_nodes = [20, 100]
learning_rates = [0.001, 0.01, 0.1]
mlp_results = []

for nodes in hidden_nodes:
    for lr in learning_rates:
        print(f"\nTraining MLP: {nodes} nodes, LR={lr}")
        start_time = time.time()
        mlp = MLPClassifier(
            hidden_layer_sizes=(nodes,),
            learning_rate_init=lr,
            max_iter=1000,
            early_stopping=True,
            n_iter_no_change=10,
            verbose=False
        )
        mlp.fit(X_train_flat, y_train.ravel())

        best_mlp = MLPClassifier(
            hidden_layer_sizes=(100,), #best nodes
            learning_rate_init=0.001, #best LR
            max_iter=1000,
            early_stopping=True,
            n_iter_no_change=10,
            verbose=False
        )

        #5 fold cv for best mlp
        print("\nRunning 5-fold CV for best MLP (100 nodes, LR=0.001)...")
        mlp_cv_scores = cross_val_score(
            best_mlp,
            X_train_flat,
            y_train.ravel(),
            cv=5,
            n_jobs=-1
        )
        print(f"Best MLP CV Scores: {mlp_cv_scores}")
        print(f"Mean CV Accuracy: {mlp_cv_scores.mean():.4f} (±{mlp_cv_scores.std():.4f})")

        #plot loss
        plt.figure()
        plt.plot(mlp.loss_curve_)
        plt.title(f'MLP Loss Curve ({nodes} nodes, LR={lr})')
        plt.xlabel('Epochs')
        plt.ylabel('Loss')
        plt.grid(linestyle='--')
        plt.savefig(f'mlp_loss_{nodes}_{lr}.png')
        plt.close()

        accuracy = mlp.score(X_test_flat, y_test)
        train_time = time.time() - start_time
        mlp_results.append((nodes, lr, accuracy, train_time))
        print(f"Accuracy: {accuracy:.2f}, Time: {train_time:.2f}s")

#final results
print("\nFinal Results")
print(f"Linear Model - Accuracy: {linear_accuracy:.2f}, Time: {linear_time:.2f}s")
print("\nMLP Results:")
for result in mlp_results:
    print(f"{result[0]} nodes, LR={result[1]}: Accuracy={result[2]:.2f}, Time={result[3]:.2f}s")