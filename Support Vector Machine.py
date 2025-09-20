import numpy as np
from keras.datasets import cifar10
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

(X_train_raw, y_train_raw), (X_test_raw, y_test_raw) = cifar10.load_data()

X_train = X_train_raw.reshape(X_train_raw.shape[0], -1) / 255.0
X_test = X_test_raw.reshape(X_test_raw.shape[0], -1) / 255.0

subset_size = 5000
X_train_subset = X_train[:subset_size]
y_train_subset = y_train_raw[:subset_size].ravel()

print("Starting hyperparameter tuning with GridSearchCV...")
param_grid = {'C': [1, 10], 'gamma': [0.01, 0.1]}


grid_search = GridSearchCV(SVC(kernel='rbf'), param_grid, cv=3, n_jobs=-1, verbose=2)

grid_search.fit(X_train_subset, y_train_subset)

print("Grid search complete!")
print("Best parameters found:", grid_search.best_params_)
print("Best cross-validation score:", grid_search.best_score_)

print("\nTraining final model with the best parameters...")
best_model = grid_search.best_estimator_
best_model.fit(X_train, y_train_raw.ravel()) 
print("Final model training complete!")

y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test_raw, y_pred)
print(f"\nFinal Accuracy on test set: {accuracy * 100:.2f}%")
