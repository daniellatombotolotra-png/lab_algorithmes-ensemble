import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (
    BaggingClassifier, RandomForestClassifier,
    AdaBoostClassifier, VotingClassifier, StackingClassifier
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, log_loss
from xgboost import XGBClassifier


X, y = make_classification(
    n_samples=2500,
    n_features=20,
    n_informative=12,
    n_redundant=0,
    n_clusters_per_class=1,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(X_train.shape, X_test.shape)
dt = DecisionTreeClassifier(random_state=42)  
start = time.time()
dt.fit(X_train, y_train)
t_dt = time.time() - start

acc_train = accuracy_score(y_train, dt.predict(X_train))
acc_test  = accuracy_score(y_test,  dt.predict(X_test))

print(f"Arbre seul – Train: {acc_train:.4f} | Test: {acc_test:.4f} | Temps: {t_dt:.3f}s")
def bagging_manuel(X_train, y_train, X_test, B=50, random_state=42):
    rng = np.random.RandomState(random_state)
    n = X_train.shape[0]
    predictions = []

    for b in range(B):
        
        idx = rng.choice(n, size=n, replace=True)
        X_b, y_b = X_train[idx], y_train[idx]

        tree = DecisionTreeClassifier(random_state=random_state + b)
        tree.fit(X_b, y_b)
        predictions.append(tree.predict(X_test))

    # Vote majoritaire
    predictions = np.array(predictions)
    y_pred = np.apply_along_axis(
        lambda x: np.bincount(x).argmax(), axis=0, arr=predictions
    )
    return y_pred

start = time.time()
y_pred_bag = bagging_manuel(X_train, y_train, X_test, B=50)
t_bag = time.time() - start
acc_bag = accuracy_score(y_test, y_pred_bag)
print(f"Bagging manuel – Test: {acc_bag:.4f} | Temps: {t_bag:.3f}s")
rf = RandomForestClassifier(
    n_estimators=100,
    max_features='sqrt',   
    random_state=42,
    n_jobs=-1
)
start = time.time()
rf.fit(X_train, y_train)
t_rf = time.time() - start
acc_rf = accuracy_score(y_test, rf.predict(X_test))
print(f"Random Forest – Test: {acc_rf:.4f} | Temps: {t_rf:.3f}s")

# Importance des variables
importances = rf.feature_importances_
plt.figure(figsize=(10, 4))
plt.bar(range(len(importances)), importances)
plt.title("Importance des variables – Random Forest")
plt.xlabel("Feature")
plt.ylabel("Importance")
plt.show()

ada = AdaBoostClassifier(
    estimator=DecisionTreeClassifier(max_depth=1),
    n_estimators=100,
    learning_rate=0.5,       
    random_state=42
)
start = time.time()
ada.fit(X_train, y_train)
t_ada = time.time() - start
acc_ada = accuracy_score(y_test, ada.predict(X_test))
print(f"AdaBoost – Test: {acc_ada:.4f} | Temps: {t_ada:.3f}s")
xgb = XGBClassifier(
    n_estimators=200,
    learning_rate=0.1,
    max_depth=3,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

start = time.time()
xgb.fit(
    X_train, y_train,
    eval_set=[(X_train, y_train), (X_test, y_test)],
    verbose=False
)
t_xgb = time.time() - start
acc_xgb = accuracy_score(y_test, xgb.predict(X_test))
print(f"XGBoost – Test: {acc_xgb:.4f} | Temps: {t_xgb:.3f}s")

# Courbe d’apprentissage (Log-Loss)
results = xgb.evals_result()
epochs = len(results['validation_0']['logloss'])
x_axis = range(0, epochs)

plt.figure(figsize=(8, 5))
plt.plot(x_axis, results['validation_0']['logloss'], label='Train')
plt.plot(x_axis, results['validation_1']['logloss'], label='Test')
plt.legend()
plt.xlabel("Nombre d’itérations")
plt.ylabel("Log-Loss")
plt.title("Courbe d’apprentissage XGBoost")
plt.show()        

clf1 = LogisticRegression(max_iter=1000, random_state=42)
clf2 = SVC(probability=True, random_state=42)         
clf3 = RandomForestClassifier(n_estimators=50, random_state=42)
clf4 = XGBClassifier(n_estimators=50, random_state=42, eval_metric='logloss')


voting_hard = VotingClassifier(
    estimators=[('lr', clf1), ('svc', clf2), ('rf', clf3), ('xgb', clf4)],
    voting='hard'
)
start = time.time()
voting_hard.fit(X_train, y_train)
t_vh = time.time() - start
acc_vh = accuracy_score(y_test, voting_hard.predict(X_test))
print(f"Voting Hard – Test: {acc_vh:.4f} | Temps: {t_vh:.3f}s")


voting_soft = VotingClassifier(
    estimators=[('lr', clf1), ('svc', clf2), ('rf', clf3), ('xgb', clf4)],
    voting='soft'
)
start = time.time()
voting_soft.fit(X_train, y_train)
t_vs = time.time() - start
acc_vs = accuracy_score(y_test, voting_soft.predict(X_test))
print(f"Voting Soft – Test: {acc_vs:.4f} | Temps: {t_vs:.3f}s")


stack = StackingClassifier(
    estimators=[('lr', clf1), ('svc', clf2), ('rf', clf3), ('xgb', clf4)],
    final_estimator=LogisticRegression(max_iter=1000),
    cv=5,
    n_jobs=-1
)
start = time.time()
stack.fit(X_train, y_train)
t_stack = time.time() - start
acc_stack = accuracy_score(y_test, stack.predict(X_test))
print(f"Stacking – Test: {acc_stack:.4f} | Temps: {t_stack:.3f}s")
