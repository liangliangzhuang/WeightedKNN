# -*- coding: utf-8 -*-
"""
Core code for all compared methods and experimental utilities used in
"Data-Driven KNN Modeling for Mixed Data: An Optimized Weighted Distance Approach".

It includes:
- implementations of the proposed model and baseline KNN variants,
- repeated train/test evaluation functions,
- result aggregation, statistical analysis, and plotting tools.

Note that Gurobi needs to be installed in advance.
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Dict, Tuple
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import gurobipy as gp
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder
from tqdm.auto import tqdm
from scipy.stats import wilcoxon
# ============================================================
# 1) Proposed model
# ============================================================

try:
    import gurobipy as gp
    from gurobipy import GRB
    _HAS_GUROBI = True
except Exception:
    gp = None
    GRB = None
    _HAS_GUROBI = False

def gurobi_NN(X, y, k, val_size=0.1, seed=96, stratify=False):
    """
    Learn feature weights alpha using ONLY an internal split of the outer training set.
    Returns: alpha (list of length I)
    """
    X = np.asarray(X)
    y = np.asarray(y)

    X_tr, X_val, y_tr, y_val = train_test_split(
        X, y,
        test_size=val_size,
        random_state=seed,
        stratify=y if stratify else None
    )

    N, I = X_tr.shape
    M, _ = X_val.shape

    p = gp.Model("NN")

    alpha = p.addVars(I, lb=0, name="alpha", vtype=GRB.CONTINUOUS)
    e = p.addVars(M, name="e", vtype=GRB.CONTINUOUS)
    y_pred = p.addVars(M, name="y_pred", vtype=GRB.CONTINUOUS, lb=-GRB.INFINITY)
    dist = p.addVars(N, M, name="dist", vtype=GRB.CONTINUOUS)
    sqdist = p.addVars(N, M, name="sqdist", vtype=GRB.CONTINUOUS)

    for m in range(M):
        p.addConstr(
            y_pred[m] == 1/N * gp.quicksum(
                float(y_tr[n]) * (
                    1 + 1/N * 1/k * gp.quicksum(dist[n1, m] for n1 in range(N))
                ) - 1/k * dist[n, m]
                for n in range(N)
            ),
            name=f"y_pred{m}"
        )

        p.addConstr(e[m] >= float(y_val[m]) - y_pred[m], name=f"e+{m}")
        p.addConstr(e[m] >= y_pred[m] - float(y_val[m]), name=f"e-{m}")

        for n in range(N):
            p.addConstr(
                dist[n, m] == gp.quicksum(alpha[i] * (X_tr[n][i] - X_val[m][i])**2 for i in range(I))
            )
            p.addConstr(sqdist[n, m] * sqdist[n, m] == dist[n, m])

    for i in range(I):
        p.addConstr(alpha[i] >= 1e-5, name=f"alpha+{i}")
        p.addConstr(alpha[i] <= 1/2, name=f"alpha-{i}")

    p.setObjective(1/M * gp.quicksum(e[m] for m in range(M)), GRB.MINIMIZE)
    p.setParam("OutputFlag", 0)
    p.optimize()

    if p.status == GRB.Status.OPTIMAL:
        return [float(abs(alpha[i].x)) for i in range(I)]
    else:
        return [1.0 / I for _ in range(I)]

# predict with gurobi
def proposed_classification(X_train, y_train, X_test, k, seed: int = 96):
    """
    1) Learn alpha on an internal validation split within X_train/y_train (outer-train only)
    2) Predict X_test using weighted-distance KNN on the full outer training set
    """
    # stratify=True is reasonable for classification
    alpha = np.asarray(gurobi_NN(X_train, y_train, k, val_size=0.1, seed=seed, stratify=True), dtype=float)

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)

    y_pred = []
    for m in range(X_test.shape[0]):
        dist = np.sum(alpha * (X_test[m] - X_train) ** 2, axis=1)   # shape (n_train,)
        idx = np.argsort(dist)[:k]
        w = 1.0 / (1.0 + dist[idx])

        # weighted vote
        classes = np.unique(y_train[idx])
        scores = {c: float(np.sum(w[y_train[idx] == c])) for c in classes}
        y_pred.append(max(scores, key=scores.get))
    return np.asarray(y_pred)

def proposed_regression(X_train, y_train, X_test, k, seed: int = 96):
    """
    1) Learn alpha on an internal validation split within X_train/y_train (outer-train only)
    2) Predict X_test using weighted-distance KNN on the full outer training set
    """
    alpha = np.asarray(gurobi_NN(X_train, y_train, k, val_size=0.1, seed=seed, stratify=False), dtype=float)

    X_train = np.asarray(X_train, dtype=float)
    X_test = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    y_pred = []
    for m in range(X_test.shape[0]):
        dist = np.sum(alpha * (X_test[m] - X_train) ** 2, axis=1)
        idx = np.argsort(dist)[:k]
        w = 1.0 / (1.0 + dist[idx])

        denom = float(np.sum(w))
        if denom <= 0 or np.isnan(denom):
            y_pred.append(float(np.mean(y_train)))
        else:
            y_pred.append(float(np.sum(y_train[idx] * w) / denom))
    return np.asarray(y_pred)


def proposed_predict_given_alpha_classification(X_train, y_train, X_test, k, alpha):
    """Fixed-alpha prediction."""
    alpha = np.asarray(alpha, dtype=float)
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)

    y_pred = []
    for m in range(X_test.shape[0]):
        dist = np.sum(alpha * (X_test[m] - X_train) ** 2, axis=1)
        idx = np.argsort(dist)[:int(k)]
        w = 1.0 / (1.0 + dist[idx])

        classes = np.unique(y_train[idx])
        scores = {c: float(np.sum(w[y_train[idx] == c])) for c in classes}
        y_pred.append(max(scores, key=scores.get))
    return np.asarray(y_pred)


def proposed_predict_given_alpha_regression(X_train, y_train, X_test, k, alpha):
    """Fixed-alpha prediction."""
    alpha = np.asarray(alpha, dtype=float)
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train, dtype=float)

    y_pred = []
    for m in range(X_test.shape[0]):
        dist = np.sum(alpha * (X_test[m] - X_train) ** 2, axis=1)
        idx = np.argsort(dist)[:int(k)]
        w = 1.0 / (1.0 + dist[idx])
        denom = float(np.sum(w))
        if denom <= 0 or np.isnan(denom):
            y_pred.append(float(np.mean(y_train)))
        else:
            y_pred.append(float(np.sum(y_train[idx] * w) / denom))
    return np.asarray(y_pred)

# ============================================================
# 2) Traditional KNN 
# ============================================================

def traditional_regression(X_train, y_train, X_test, k):
    knn = KNeighborsRegressor(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    return y_pred

def traditional_classification(X_train, y_train, X_test, k):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train, y_train)
    y_pred = knn.predict(X_test)
    return y_pred


# ============================================================
# 3) Similarity measures methods
# ============================================================

# 3.1 Overlap KNN
def overlap_regression(X_train, y_train, X_test, k):
    I = X_train.shape[1]
    weights = [1/I for _ in range(I)]
    y_predict = []

    for x in X_test:
        similarities = []
        for i, x_train in enumerate(X_train):
            sim = 0
            for j in range(I):
                if x[j] == x_train[j]:
                    sim += weights[j]
            similarities.append((sim, y_train[i]))

        # Sort by similarity in descending order and select top k
        similarities.sort(key=lambda x: x[0], reverse=True)
        similarities = similarities[:k]

        # Calculate the predicted value as the average of the top k neighbors' values
        y_pred = sum(y for _, y in similarities) / k
        y_predict.append(y_pred)

    return y_predict

def overlap_classification(X_train, y_train, X_test, k):
    I = X_train.shape[1]
    N = X_test.shape[0]
    weights = [1/I for i in range(I)]
    y_predict = []
    for x in X_test:
        similitudes = []
        for x_train in X_train:
            sim = 0
            for i in range(I):
                if x[i] != x_train[i]:
                    s = 0
                else:
                    s = 1
                sim += s * weights[i]
            similitudes.append([sim, y_train[i]])
        similitudes.sort(key=lambda x: x[0])
        similitudes = similitudes[:k]
        labels = [x[1] for x in similitudes]
        y_predict.append(max(set(labels), key=labels.count))
    return y_predict

# 3.2 Eskin KNN
def Eskin_classification(X_train, y_train, X_test, k):
    I = X_train.shape[1]
    weights = [1/I for _ in range(I)]
    cardinality_features = [len(set(X_train[:, i])) for i in range(I)]
    y_predict = []

    for x in X_test:
        similarities = []
        for i, x_train in enumerate(X_train):
            sim = 0
            for j in range(I):
                if x[j] == x_train[j]:
                    sim += weights[j]
                else:
                    n_k = cardinality_features[j]
                    sim += n_k**2 / (n_k**2 + 2) * weights[j]
            similarities.append((sim, y_train[i]))

        # Sort by similarity in descending order and select top k
        similarities.sort(key=lambda x: x[0], reverse=True)
        similarities = similarities[:k]

        # Predict the most common class among the top k neighbors
        y_pred = max(set(y for _, y in similarities), key=[y for _, y in similarities].count)
        y_predict.append(y_pred)

    return y_predict

def Eskin_regression(X_train, y_train, X_test, k):
    I = X_train.shape[1]
    weights = [1/I for _ in range(I)]
    cardinality_features = [len(set(X_train[:, i])) for i in range(I)]
    y_predict = []

    for x in X_test:
        similarities = []
        for i, x_train in enumerate(X_train):
            sim = 0
            for j in range(I):
                if x[j] == x_train[j]:
                    sim += weights[j]
                else:
                    n_k = cardinality_features[j]
                    sim += n_k**2 / (n_k**2 + 2) * weights[j]
            similarities.append((sim, y_train[i]))

        # Sort by similarity in descending order and select top k
        similarities.sort(key=lambda x: x[0], reverse=True)
        similarities = similarities[:k]

        # Calculate the predicted value as the average of the top k neighbors' values
        y_pred = sum(y for _, y in similarities) / k
        y_predict.append(y_pred)
    return y_predict

# 3.3 OF KNN
def of_classification(X_train, y_train, X_test, k):
    I = X_train.shape[1]
    weights = [1/I for _ in range(I)]
    frequency_features = [{} for _ in range(I)]

    # Calculate the frequency of each feature value
    for i in range(I):
        for x in X_train[:, i]:
            if x in frequency_features[i]:
                frequency_features[i][x] += 1
            else:
                frequency_features[i][x] = 1

    y_predict = []

    for x in X_test:
        similarities = []
        for i, x_train in enumerate(X_train):
            sim = 0
            for j in range(I):
                if x[j] == x_train[j]:
                    sim += weights[j]
                else:
                    freq_x = frequency_features[j].get(x[j], 1)
                    freq_x_train = frequency_features[j].get(x_train[j], 1)
                    sim += (1 / (1 + np.log(freq_x) * np.log(freq_x_train))) * weights[j]
            similarities.append((sim, y_train[i]))

        # Sort by similarity in descending order and select top k
        similarities.sort(key=lambda x: x[0], reverse=True)
        similarities = similarities[:k]

        # Predict the most common class among the top k neighbors
        y_pred = max(set(y for _, y in similarities), key=[y for _, y in similarities].count)
        y_predict.append(y_pred)

    return y_predict

def of_regression(X_train, y_train, X_test, k):
    I = X_train.shape[1]
    weights = [1/I for _ in range(I)]
    frequency_features = [{} for _ in range(I)]

    # Calculate the frequency of each feature value
    for i in range(I):
        for x in X_train[:, i]:
            if x in frequency_features[i]:
                frequency_features[i][x] += 1
            else:
                frequency_features[i][x] = 1

    y_predict = []

    for x in X_test:
        similarities = []
        for i, x_train in enumerate(X_train):
            sim = 0
            for j in range(I):
                if x[j] == x_train[j]:
                    sim += weights[j]
                else:
                    freq_x = frequency_features[j].get(x[j], 1)
                    freq_x_train = frequency_features[j].get(x_train[j], 1)
                    sim += (1 / (1 + np.log(freq_x) * np.log(freq_x_train))) * weights[j]
            similarities.append((sim, y_train[i]))

        # Sort by similarity in descending order and select top k
        similarities.sort(key=lambda x: x[0], reverse=True)
        similarities = similarities[:k]

        # Calculate the predicted value as the average of the top k neighbors' values
        y_pred = sum(y for _, y in similarities) / k
        y_predict.append(y_pred)

    return y_predict

# ============================================================
# 4) Generalized Weighted KNN (GwKNN)
# ============================================================

class GeneralizedWeightedKNN:
    def __init__(self, k=3, beta=8, learning_rate=0.1, max_iter=100):
        self.k = k
        self.beta = beta
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.weights = None
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        n_samples, n_features = X_train.shape
        self.weights = np.ones((n_samples,))
        self.X_train = X_train
        self.y_train = y_train

        for iteration in range(self.max_iter):
            for i in range(n_samples):
                self._update_weights(X_train, y_train, i)

    def _update_weights(self, X, y, idx):
        distances = self._compute_distances(X, idx)
        nearest_indices = np.argsort(distances)[:self.k]

        enemy_loss = 0
        friend_loss = 0

        for neighbor_idx in nearest_indices:
            if y[neighbor_idx] != y[idx]:
                enemy_loss += 1
            else:
                friend_loss += 1

        total_loss = (enemy_loss + friend_loss) / 2
        gradient = self._compute_gradient(X, y, idx, nearest_indices, total_loss)
        self.weights[idx] -= self.learning_rate * gradient

    def _compute_distances(self, X, idx):
        distances = np.linalg.norm(X - X[idx], axis=1) / self.weights
        return distances

    def _compute_gradient(self, X, y, idx, nearest_indices, total_loss):
        gradient = 0
        for neighbor_idx in nearest_indices:
            if y[neighbor_idx] != y[idx]:
                gradient += self._sigmoid_derivative(total_loss) * (1 / self.weights[idx])
            else:
                gradient -= self._sigmoid_derivative(total_loss) * (1 / self.weights[idx])
        return gradient

    def _sigmoid_derivative(self, z):
        sigmoid = 1 / (1 + np.exp(-self.beta * (1 - z)))
        return self.beta * sigmoid * (1 - sigmoid)

    def predict(self, X_test):
        predictions = []
        for x in X_test:
            distances = np.linalg.norm(self.X_train - x, axis=1) / self.weights
            nearest_indices = np.argsort(distances)[:self.k]
            nearest_labels = self.y_train[nearest_indices]
            prediction = np.round(np.mean(nearest_labels)).astype(int)
            predictions.append(prediction)
        return np.array(predictions)
    
    def predict_regression(self, X_test):
        predictions = []
        for x in X_test:
            distances = np.linalg.norm(self.X_train - x, axis=1) / self.weights
            nearest_indices = np.argsort(distances)[:self.k]
            nearest_values = self.y_train[nearest_indices]
            prediction = np.average(nearest_values, weights=1/distances[nearest_indices])
            predictions.append(prediction)
        return np.array(predictions)

# ============================================================
# 5) Neighbor selection and weighting methods 
# ============================================================

def _rng(seed: int):
    return np.random.default_rng(int(seed))

def _majority_vote(y, rng=None):
    """
    Majority vote with optional random tie-breaking.
    Returns None if y is empty.
    """
    y = np.asarray(y)
    if y.size == 0:
        return None

    vals, cnts = np.unique(y, return_counts=True)
    maxc = np.max(cnts)
    winners = vals[cnts == maxc]

    if winners.size == 1:
        return winners[0]

    # tie -> random choose
    if rng is None:
        rng = _rng(0)
    return winners[int(rng.integers(0, winners.size))]

def _euclidean_dist2_matrix(Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
    Xa = np.asarray(Xa, dtype=float)
    Xb = np.asarray(Xb, dtype=float)
    Xa2 = np.sum(Xa * Xa, axis=1, keepdims=True).T  # (1,N)
    Xb2 = np.sum(Xb * Xb, axis=1, keepdims=True)    # (M,1)
    return Xb2 + Xa2 - 2.0 * (Xb @ Xa.T)

def _topk_idx_from_dist2(dist2_row: np.ndarray, k: int) -> np.ndarray:
    k = int(min(k, dist2_row.shape[0]))
    return np.argpartition(dist2_row, kth=k-1)[:k]

# ------------------- LMGL-FkNN -----------------
def LMGL_FkNN_classification(X_train, y_train, X_test, k):
    X_train = np.asarray(X_train, float)
    X_test  = np.asarray(X_test, float)
    y_train = np.asarray(y_train)

    classes = np.unique(y_train)

    dist2_global = _euclidean_dist2_matrix(X_train, X_test)  # shape (n_train, n_test)

    preds = []
    eps = 1e-12

    idx_by_class = {c: np.where(y_train == c)[0] for c in classes}

    for q in range(X_test.shape[0]):
        x = X_test[q]

        # ---- (B) global kNN: N_x ----
        idx_global = _topk_idx_from_dist2(dist2_global[:, q], k)  # global k neighbors indices
        Nxc = {c: idx_global[y_train[idx_global] == c] for c in classes}

        w = {}
        for c in classes:
            # ---- (A) class-wise kNN in D_c: K_c ----
            idx_c_all = idx_by_class[c]
            dist2_c = np.sum((X_train[idx_c_all] - x) ** 2, axis=1)
            idx_local_c = idx_c_all[np.argsort(dist2_c)[:k]]  # K_c

            mu_c  = X_train[idx_local_c].mean(axis=0)          # Eq.9
            d1c   = np.linalg.norm(x - mu_c)                   # Eq.10

            # global mean for this class among global neighbors: mu_gc (Eq.11)
            if len(Nxc[c]) == 0:
                # The paper does not explicitly discuss how to handle the case n_c = 0;
                # # this is an implementation detail that must be specified here.
                # # Possible strategies: skip that class (assign no weight), or use a large distance penalty.
                d2c = 1e9
            else:
                mu_gc = X_train[Nxc[c]].mean(axis=0)           # Eq.11
                d2c   = np.linalg.norm(x - mu_gc)              # Eq.12

            D = d1c + d2c + eps                                 # Eq.13 (+eps to avoid zero)
            w[c] = 1.0 / D                                      # Eq.14

        # ---- membership normalize (Eq.15) ----
        denom = sum(w.values()) + eps
        membership = {c: w[c] / denom for c in classes}

        # ---- decision (Eq.16) ----
        preds.append(max(membership, key=membership.get))

    return np.asarray(preds)

# -------------------- LIWkNN -------------------

# 1️⃣ Weight update phase (Eq.1–4)
def liwknn_update_train_weights_paper(X_train, y_train,  X_feedback, y_feedback, k, alpha=0.5):

    """
    Strict implementation of LIWkNN weight update (Eq.1–4)
    """

    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_feedback = np.asarray(X_feedback, dtype=float)
    y_feedback = np.asarray(y_feedback)

    # Eq.(1): initialize weights
    W = np.ones(X_train.shape[0], dtype=float)

    # Eq.(3): ΔW
    delta_w = 0.1 * np.tanh(0.9 * alpha)
    delta_w = float(abs(delta_w))   # ensure positive

    dist2 = _euclidean_dist2_matrix(X_train, X_feedback)

    for q in range(X_feedback.shape[0]):
        idx = _topk_idx_from_dist2(dist2[q], k)

        pred = _majority_vote(y_train[idx])

        if pred != y_feedback[q]:

            # only update neighbors whose labels ≠ true label
            wrong_mask = (y_train[idx] != y_feedback[q])
            wrong_idx = idx[wrong_mask]

            if wrong_idx.size > 0:
                # Eq.(4): W_j = W_j * W_j^{-ΔW}
                # equivalently: W_j = W_j^(1 - ΔW)
                W[wrong_idx] = np.power(
                    W[wrong_idx],
                    1.0 - delta_w
                )

    return W
# 2️⃣ Prediction phase (Eq.5–7)
def liwknn_predict_paper(X_train, y_train,X_test,k,W_train):
    """
    Strict implementation of LIWkNN prediction (Eq.5–7)
    """

    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)
    W_train = np.asarray(W_train, dtype=float)

    W_train = np.clip(W_train, 1e-12, None)

    dist2 = _euclidean_dist2_matrix(X_train, X_test)

    classes = np.unique(y_train)
    preds = []

    for q in range(X_test.shape[0]):

        idx = _topk_idx_from_dist2(dist2[q], k)

        # Step 4: weighted distance D_i = d_i / w_i
        d = np.sqrt(np.clip(dist2[q][idx], 0.0, None))
        D = d / W_train[idx]

        # sort by D
        order = np.argsort(D)
        idx = idx[order]
        D = D[order]

        D1 = float(D[0])
        Dk = float(D[-1])

        # Eq.(5)
        if Dk != D1:
            w = (Dk - D) / (Dk - D1)
        else:
            w = np.ones_like(D)

        # Eq.(6)
        score = {c: float(np.sum(w[y_train[idx] == c]))
                 for c in classes}

        # Eq.(7)
        preds.append(max(score, key=score.get))

    return np.asarray(preds)
# 3️⃣ Full LIWkNN
def LIWkNN_classification_paper(X_train, y_train,X_test, y_test_for_update,k,alpha=0.5):
    """
    Full LIWkNN (strict paper version).
    WARNING:
    This uses y_test_for_update to update weights,
    exactly as described in the original paper.
    """

    W = liwknn_update_train_weights_paper(
        X_train, y_train,
        X_test, y_test_for_update,
        k,
        alpha=alpha
    )

    return liwknn_predict_paper(
        X_train, y_train,
        X_test,
        k,
        W_train=W
    )

# ---------- WPRkNN ----------
# PR computation (paper Eq.(1)-(4) + description around Fig.3)
def _compute_class_radius(X_train, y_train):
    """
    Compute class-wise radius r_c.
    Paper describes radius as an average of pairwise distances within each class.
    (see radius equations and explanation)  [oai_citation:9‡21-Effective k-nearest neighbor models for data classification enhancement.pdf](sediment://file_00000000673071fa98fab59c16262e9c)
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)

    classes = np.unique(y_train)
    radius = {}

    for c in classes:
        Xc = X_train[y_train == c]
        nc = Xc.shape[0]
        if nc <= 1:
            radius[c] = 0.0
            continue

        # pairwise Euclidean distances within class c
        # dist matrix: (nc, nc)
        dist2_cc = _euclidean_dist2_matrix(Xc, Xc)
        dist_cc = np.sqrt(np.clip(dist2_cc, 0.0, None))
        np.fill_diagonal(dist_cc, 0.0)

        # average pairwise distance (robust/simple interpretation of paper text)
        # (paper has multiple radius expressions; this matches "mean pairwise distance")  [oai_citation:10‡21-Effective k-nearest neighbor models for data classification enhancement.pdf](sediment://file_00000000673071fa98fab59c16262e9c)
        radius[c] = float(dist_cc.sum() / (nc * (nc - 1)))

    return radius

def compute_PR_scores(X_train, y_train, k):
    """
    Compute proximal ratio PR for each training point:
    PR(t) = val / C, where:
      - val = #neighbors among kNN (within class radius) that share label with t
      - C   = #neighbors among kNN (within class radius), capped by k
    (matches paper description around Eq.(2) and the example explanation)  [oai_citation:11‡21-Effective k-nearest neighbor models for data classification enhancement.pdf](sediment://file_00000000673071fa98fab59c16262e9c)
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)

    n = X_train.shape[0]
    dist2 = _euclidean_dist2_matrix(X_train, X_train)  # (n, n) in your convention
    np.fill_diagonal(dist2, np.inf)

    radius = _compute_class_radius(X_train, y_train)
    PR = np.zeros(n, dtype=float)

    for i in range(n):
        c = y_train[i]
        r = radius[c]

        # k nearest neighbors (by raw distance)
        idx_k = _topk_idx_from_dist2(dist2[i], k)
        d_k = np.sqrt(np.clip(dist2[i][idx_k], 0.0, None))

        # neighbors within class radius
        inside = (d_k <= r) if r > 0 else np.ones_like(d_k, dtype=bool)
        idx_in = idx_k[inside]

        C = int(idx_in.size)
        if C == 0:
            PR[i] = 0.0
            continue

        val = int(np.sum(y_train[idx_in] == c))
        PR[i] = float(val / C)

    return PR
# WPRkNN (paper Eq.(9)-(15) + procedure Fig.6)

def WPRkNN_classification(X_train, y_train, X_test, k, PR_train=None, eps=1e-12):
    """
    Paper-consistent WPRkNN:
      1) compute PR for training points
      2) use PR to influence neighbor selection (paper says PR used as weights in finding kNN)
      3) for each test q:
           w1c = sum_{i in N_qc} 1 / dist_i              (Eq.12)
           w2c = N_qc / k                               (Eq.13)
           wi  = ((dk - di)/(dk - d1)) * ((dk + di)/(dk + d1))  (Eq.11)
           w3c = sum_{i in N_qc} wi                     (Eq.14)
           Wc  = w1c + w2c + w3c                        (Eq.15)
         predict argmax_c Wc (Eq.7)
     [oai_citation:12‡21-Effective k-nearest neighbor models for data classification enhancement.pdf](sediment://file_00000000673071fa98fab59c16262e9c)

    NOTE (important):
    The paper does not fully specify the exact formula for using PR during neighbor *selection*.
    Here we use an interpretable choice: effective distance = distance / (PR_i + eps).
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)

    if PR_train is None:
        PR_train = compute_PR_scores(X_train, y_train, k)
    PR_train = np.asarray(PR_train, dtype=float)

    # raw distances
    dist2 = _euclidean_dist2_matrix(X_train, X_test)  # (M, N) by your comment
    classes = np.unique(y_train)

    preds = []
    for q in range(X_test.shape[0]):
        d = np.sqrt(np.clip(dist2[q], 0.0, None))  # distances to all train points, shape (n_train,)

        # ---- Neighbor selection with PR as weight (paper text) ----
        d_eff = d / (PR_train + eps)  # smaller PR => larger effective distance
        idx = np.argsort(d_eff)[:k]

        # distances of selected neighbors (raw distances used in Eq.11/12)
        di = np.clip(d[idx], eps, None)
        d1 = float(np.min(di))
        dk = float(np.max(di))

        # ---- Eq.(11): wi ----
        if dk != d1:
            wi = ((dk - di) / (dk - d1)) * ((dk + di) / (dk + d1))
        else:
            wi = np.ones_like(di)

        # ---- Eq.(12): w1c = sum 1/dist ----
        invd = 1.0 / di

        # ---- Eq.(13): w2c = N_qc / k ----
        # ---- Eq.(14): w3c = sum wi ----
        score = {}
        for c in classes:
            mask = (y_train[idx] == c)
            Nqc = int(np.sum(mask))
            if Nqc == 0:
                score[c] = -np.inf
                continue

            w1c = float(np.sum(invd[mask]))
            w2c = float(Nqc / float(k))
            w3c = float(np.sum(wi[mask]))
            score[c] = w1c + w2c + w3c  # Eq.(15)

        preds.append(max(score, key=score.get))

    return np.asarray(preds)

# ---------- EDWkNN ----------
def EDWkNN_classification(X_train, y_train, X_test, k, eps=1e-12):
    """
    Strict EDWkNN implementation matching paper [22].

    Paper equations:
      Eq.(1)  W_j = (D_k - D_j) / (D_k - D_1)
      Eq.(2)  W_Cc = sum_{i: y_i=c} (W_i / D_i)
      Eq.(3)  predict = argmax_c W_Cc

    Notes:
      - Uses Euclidean distance (not squared)
      - No tunable parameters (consistent with paper)
    """

    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)

    # Squared Euclidean distances
    test_sq  = np.sum(X_test**2, axis=1, keepdims=True)
    train_sq = np.sum(X_train**2, axis=1, keepdims=True).T
    dist2 = test_sq + train_sq - 2 * X_test @ X_train.T
    dist2 = np.clip(dist2, 0.0, None)

    classes = np.unique(y_train)
    preds = []

    for q in range(X_test.shape[0]):

        # Step 1: find k nearest neighbors
        idx = np.argpartition(dist2[q], kth=k-1)[:k]

        # sort by true Euclidean distance
        d = np.sqrt(dist2[q][idx])
        order = np.argsort(d)
        idx = idx[order]
        d = d[order]

        D1 = float(d[0])
        Dk = float(d[-1])

        # Eq.(1): normalized distance weights
        if abs(Dk - D1) > eps:
            W = (Dk - d) / (Dk - D1)
        else:
            # all neighbors equally distant
            W = np.ones_like(d)

        # Eq.(2): class-wise aggregation
        denom = np.maximum(d, eps)
        contrib = W / denom

        score = {}
        for c in classes:
            mask = (y_train[idx] == c)
            score[c] = float(np.sum(contrib[mask])) if np.any(mask) else -np.inf

        # Eq.(3): final prediction
        preds.append(max(score, key=score.get))

    return np.asarray(preds)

# ---------- LMSL-FkNN [23] ----------
def LMSL_FkNN_classification(X_train, y_train, X_test, k, alpha=0.01):
    """
    LMSL-FkNN (paper-accurate):

    For each test point q and each class c:
      1) Take k nearest neighbors from class c only (if <k, take all)
      2) Compute local mean mu_c (Eq.1)
      3) d_c  = ||q - mu_c|| (Eq.2)
      4) dmc  = min_{x in class c} ||q - x||  (single-linkage) (Eq.3)
      5) w_c  = exp(-alpha * (d_c + dmc)) (Eq.4)
      6) membership_c = w_c / sum_j w_j (Eq.5)
      7) predict argmax membership (Eq.6)
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)

    classes = np.unique(y_train)
    preds = []

    # pre-split indices by class for speed/clarity
    class_indices = {c: np.where(y_train == c)[0] for c in classes}

    for q in range(X_test.shape[0]):
        xq = X_test[q]
        w_list = []
        c_list = []

        for c in classes:
            idx_c = class_indices[c]
            Xc = X_train[idx_c]
            if Xc.shape[0] == 0:
                # should not happen, but keep safe
                continue

            # distances to all points in class c (Euclidean, not squared)
            d_all = np.linalg.norm(Xc - xq, axis=1)

            # single-linkage min distance (Eq.3)
            dmc = float(np.min(d_all))

            # take k nearest within class (Step 2)
            kk = min(int(k), Xc.shape[0])
            nn_local_idx = np.argpartition(d_all, kk - 1)[:kk]
            Xc_knn = Xc[nn_local_idx]

            # local mean mu_c (Eq.1)
            mu_c = np.mean(Xc_knn, axis=0)

            # distance to local mean (Eq.2)
            d_c = float(np.linalg.norm(xq - mu_c))

            # weight (Eq.4)
            w_c = float(np.exp(-alpha * (d_c + dmc)))

            w_list.append(w_c)
            c_list.append(c)

        # normalize to membership (Eq.5)
        w_sum = float(np.sum(w_list))
        if w_sum <= 0 or np.isnan(w_sum):
            # safe fallback: choose smallest index class (paper tie-breaking mentions smallest index)
            preds.append(np.min(classes))
        else:
            # argmax membership == argmax weight after normalization
            best_pos = int(np.argmax(w_list))
            preds.append(c_list[best_pos])

    return np.asarray(preds)

# ---------- CMDW-FkNN ----------
def CMDW_compute_train_membership(X_train, y_train, k):
    """
    Paper-consistent (binary) membership for each training sample:
    membership(x_i) = 1 if (#same-class among its kNN in training) > k/2 else 0
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    n = X_train.shape[0]

    dist2 = _euclidean_dist2_matrix(X_train, X_train)  # shape (n, n) with your util
    np.fill_diagonal(dist2, np.inf)

    mem = np.zeros(n, dtype=float)
    k = int(k)

    for i in range(n):
        idx = _topk_idx_from_dist2(dist2[i], k)
        same = np.sum(y_train[idx] == y_train[i])
        mem[i] = 1.0 if same > (k / 2.0) else 0.0   # binary
    return mem

def _cumulative_means(X):
    """
    cumulative mean sequence:
    cm[i] = (x1 + ... + xi) / i   for i=1..K
    """
    # X shape (K, d)
    csum = np.cumsum(X, axis=0)
    denom = (np.arange(1, X.shape[0] + 1).reshape(-1, 1)).astype(float)
    return csum / denom

def CMDW_FkNN_classification(X_train, y_train, X_test, k, train_membership=None, eps=1e-12):
    """
    Paper-consistent CMDW-FkNN classification (class-wise kNN + cumulative mean distance).

    Steps (high-level):
    1) For each class c: select k nearest neighbors within class c for query x_q
    2) Build cumulative means of these neighbors
    3) Compute D_c = average distance from x_q to these cumulative means
    4) Compute W_{c,q} = (1/D_c) * (1/k) * sum( membership(neighbor_i) )
    5) Normalize {W_{c,q}} across classes; predict argmax
    """
    X_train = np.asarray(X_train, dtype=float)
    X_test  = np.asarray(X_test, dtype=float)
    y_train = np.asarray(y_train)

    k = int(k)
    classes = np.unique(y_train)

    if train_membership is None:
        train_membership = CMDW_compute_train_membership(X_train, y_train, k)
    train_membership = np.asarray(train_membership, dtype=float)

    preds = []

    # precompute distances: (n_train, n_test)
    dist2_all = _euclidean_dist2_matrix(X_train, X_test).T 
    dist_all = np.sqrt(np.clip(dist2_all, 0.0, None))

    for q in range(X_test.shape[0]):
        xq = X_test[q]

        W_cq = {}
        for c in classes:
            idx_c = np.where(y_train == c)[0]
            if idx_c.size == 0:
                continue

            # within-class distances to query
            d_c = dist_all[idx_c, q]

            # pick k nearest inside class (if <k, use all)
            kk = min(k, idx_c.size)
            sel_local = np.argpartition(d_c, kth=kk-1)[:kk]
            nn_idx = idx_c[sel_local]

            # neighbors ordered by distance (optional but stable)
            order = np.argsort(dist_all[nn_idx, q])
            nn_idx = nn_idx[order]

            X_nn = X_train[nn_idx]               # (kk, d)
            mem_nn = train_membership[nn_idx]    # (kk,)

            # cumulative means and D_c
            cm = _cumulative_means(X_nn)         # (kk, d)
            Dc = np.mean(np.linalg.norm(cm - xq, axis=1))

            # avoid division by zero
            Dc = float(max(Dc, eps))

            # W_{c,q}
            W_cq[c] = (1.0 / Dc) * float(np.mean(mem_nn))

        if len(W_cq) == 0:
            # fallback (should not happen): majority vote in training
            preds.append(_majority_vote(y_train))
            continue

        total = sum(W_cq.values())
        if total <= 0:
            # fallback: choose class with smallest Dc (equiv largest 1/Dc)
            preds.append(max(W_cq, key=W_cq.get))
        else:
            preds.append(max(W_cq, key=lambda c: W_cq[c] / total))

    return np.asarray(preds)

# ============================================================
# 6) Ensemble-based KNN Extensions
# ============================================================
 
# Utilities
def _rng(seed: int = 0):
    """Return a numpy Generator for reproducible randomness."""
    return np.random.default_rng(int(seed))

def _minkowski_dist(a, b, q=2):
    """
    Minkowski distance of order q (q>=1).
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    q = float(q)
    if q <= 0:
        raise ValueError("q must be positive.")
    return float(np.sum(np.abs(a - b) ** q) ** (1.0 / q))

# ---------- ExNRule-kNN ----------
# Tie-breaking: random (reproducible via rng)

def _extended_neighbors_path_labels(X_train, y_train, x0, k, q=2):
    """
    ExNRule neighborhood path:
    1) pick nearest to x0
    2) pick nearest to the previously chosen point
    repeat up to k steps
    return labels of chosen neighbors
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    n = X_train.shape[0]
    k = int(min(k, n))

    chosen = np.zeros(n, dtype=bool)
    labels = []
    cur = np.asarray(x0, dtype=float)

    for _ in range(k):
        best_j = None
        best_d = np.inf
        for j in range(n):
            if chosen[j]:
                continue
            d = _minkowski_dist(cur, X_train[j], q=q)
            if d < best_d:
                best_d = d
                best_j = j
        if best_j is None:
            break
        chosen[best_j] = True
        labels.append(y_train[best_j])
        cur = X_train[best_j]

    return np.asarray(labels)

def ExNRule_base_predict(X_train, y_train, X_test, k, q=2, seed=0):
    """
    Single ExNRule classifier predictions.
    """
    rng = _rng(seed)
    X_test = np.asarray(X_test, dtype=float)
    preds = []

    for x0 in X_test:
        labs = _extended_neighbors_path_labels(X_train, y_train, x0, k=k, q=q)
        pred = _majority_vote(labs, rng=rng)
        if pred is None:
            pred = _majority_vote(y_train, rng=rng)
        preds.append(pred)

    return np.asarray(preds)

def ExNRule_ensemble_classification(
    X_train, y_train, X_test,
    k,
    B=50,
    feature_ratio=None,   # if None -> sqrt(p)
    q=2,
    seed=123
):
    """
    Paper style:
      - bootstrap samples
      - random feature subsets (default sqrt(p))
      - each base model uses ExNRule (stepwise neighbor rule)
      - final vote across B base models
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test  = np.asarray(X_test, dtype=float)

    n, p = X_train.shape
    rng = _rng(seed)

    if feature_ratio is None:
        p_sub = max(1, int(np.sqrt(p)))
    else:
        p_sub = int(round(p * float(feature_ratio)))
        p_sub = max(1, min(p_sub, p))

    base_preds = np.empty((B, X_test.shape[0]), dtype=y_train.dtype)

    for b in range(B):
        boot_idx = rng.integers(0, n, size=n)                  # bootstrap
        feat_idx = rng.choice(p, size=p_sub, replace=False)    # feature subset

        Xb = X_train[boot_idx][:, feat_idx]
        yb = y_train[boot_idx]
        Xt = X_test[:, feat_idx]

        base_preds[b] = ExNRule_base_predict(
            Xb, yb, Xt, k=k, q=q,
            seed=seed + 10000 + b
        )

    y_final = []
    for j in range(X_test.shape[0]):
        y_final.append(_majority_vote(base_preds[:, j], rng=rng))
    return np.asarray(y_final)

# ---------- ORP-ExNRule-kNN ----------
def _random_projection_matrix(p, p_prime, rng):
    """
    Random projection matrix with column normalization (as in many RP implementations).
    """
    R = rng.normal(0.0, 1.0, size=(p, p_prime))
    R /= (np.linalg.norm(R, axis=0, keepdims=True) + 1e-12)
    return R


def ORP_ExNRule_ensemble_classification(
    X_train, y_train, X_test,
    k,
    B=50,            # paper uses 500 in experiments (can change)
    top_frac=0.25,    # paper uses 25%
    p_prime=None,     # default sqrt(p)
    q=2,              # paper uses Euclidean => q=2
    seed=123
):
    """
    Paper [25] ORPExNRule:
      1) draw B bootstrap samples
      2) random project each bootstrap sample to p' (default sqrt(p))
      3) build ExNRule base model on projected bootstrap
      4) compute out-of-bag (OOB) error for each base model
      5) rank by OOB error, select top B' = top_frac * B
      6) final prediction by majority vote of selected models
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    X_test  = np.asarray(X_test, dtype=float)

    n, p = X_train.shape
    rng = _rng(seed)

    if p_prime is None:
        p_prime = max(1, int(np.sqrt(p)))
    p_prime = min(int(p_prime), p)

    B_prime = max(1, int(round(B * float(top_frac))))

    # (oob_err, boot_idx, R)
    models = []

    for b in range(B):
        boot_idx = rng.integers(0, n, size=n)

        inbag = np.zeros(n, dtype=bool)
        inbag[boot_idx] = True
        oob_idx = np.where(~inbag)[0]

        R = _random_projection_matrix(p, p_prime, rng)

        Xb = (X_train[boot_idx] @ R)
        yb = y_train[boot_idx]

        # OOB error evaluation
        if oob_idx.size > 0:
            Xoob = (X_train[oob_idx] @ R)
            yoob = y_train[oob_idx]
            yhat_oob = ExNRule_base_predict(
                Xb, yb, Xoob,
                k=k, q=q,
                seed=seed + 20000 + b
            )
            oob_err = float(np.mean(yhat_oob != yoob))
        else:
            # degenerate case (rare)
            oob_err = 1.0

        models.append((oob_err, boot_idx, R))

    # rank ascending by OOB error, select top B'
    models.sort(key=lambda t: t[0])
    selected = models[:B_prime]

    # predictions from selected models
    rng_vote = _rng(seed + 999)
    base_preds = np.empty((len(selected), X_test.shape[0]), dtype=y_train.dtype)

    for r, (oob_err, boot_idx, R) in enumerate(selected):
        Xb = (X_train[boot_idx] @ R)
        yb = y_train[boot_idx]
        Xt = (X_test @ R)

        base_preds[r] = ExNRule_base_predict(
            Xb, yb, Xt,
            k=k, q=q,
            seed=seed + 30000 + r
        )

    y_final = []
    for j in range(X_test.shape[0]):
        y_final.append(_majority_vote(base_preds[:, j], rng=rng_vote))
    return np.asarray(y_final)


# ============================================================
# 7) DWkNN (Double-Weighted KNN)
# ============================================================

def dwnknn_fit_feature_weights(X_train, y_train, rho_min=0.0, eps=1e-12):
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train).astype(int)
    n, p = X.shape
    rho = np.zeros(p, dtype=float)

    idx0 = np.where(y == 0)[0]
    idx1 = np.where(y == 1)[0]

    for i in range(p):
        x0 = X[idx0, i] if idx0.size else np.array([])
        x1 = X[idx1, i] if idx1.size else np.array([])
        if x0.size < 2 or x1.size < 2:
            rho[i] = 0.0
            continue

        q1_0, q3_0 = np.percentile(x0, [25, 75])
        q1_1, q3_1 = np.percentile(x1, [25, 75])
        iqr0 = max(q3_0 - q1_0, 0.0)
        iqr1 = max(q3_1 - q1_1, 0.0)

        a0 = q1_0 - 1.5 * iqr0
        b0 = q3_0 + 1.5 * iqr0
        a1 = q1_1 - 1.5 * iqr1
        b1 = q3_1 + 1.5 * iqr1

        ov_l = max(a0, a1)
        ov_u = min(b0, b1)
        has_overlap = (ov_l <= ov_u)

        xi = X[:, i]
        in_own = np.zeros(n, dtype=bool)
        in_own[idx0] = (xi[idx0] >= a0) & (xi[idx0] <= b0)
        in_own[idx1] = (xi[idx1] >= a1) & (xi[idx1] <= b1)

        if has_overlap:
            in_overlap = (xi >= ov_l) & (xi <= ov_u)
        else:
            in_overlap = np.zeros(n, dtype=bool)

        mask = in_own & (~in_overlap)
        rho[i] = mask.mean()

    keep_idx = np.where(rho > max(rho_min, 0.0) + eps)[0]
    return rho, keep_idx

def dwnknn_predict(X_train, y_train, X_test, k, rho_full, keep_idx, eps=1e-12):
    Xtr = np.asarray(X_train, dtype=float)[:, keep_idx]
    Xte = np.asarray(X_test, dtype=float)[:, keep_idx]
    ytr = np.asarray(y_train).astype(int)
    w = rho_full[keep_idx].astype(float)

    n = Xtr.shape[0]
    k = int(min(k, n))
    preds = np.zeros(Xte.shape[0], dtype=int)

    for m in range(Xte.shape[0]):
        diff = Xtr - Xte[m]
        dw = np.sum(w * (diff * diff), axis=1)
        idx = np.argpartition(dw, kth=k-1)[:k]
        nn_dw = dw[idx]
        nn_y = ytr[idx]
        neigh_w = np.exp(-nn_dw)
        s0 = neigh_w[nn_y == 0].sum()
        s1 = neigh_w[nn_y == 1].sum()
        if abs(s1 - s0) < eps:
            preds[m] = 1 if (ytr.mean() >= 0.5) else 0
        else:
            preds[m] = 1 if (s1 > s0) else 0
    return preds

def DWkNN_classification(X_train, y_train, X_test, k, rho_min=0.0):
    rho_full, keep_idx = dwnknn_fit_feature_weights(X_train, y_train, rho_min=rho_min)
    if keep_idx.size == 0:
        keep_idx = np.arange(X_train.shape[1])
        rho_full = np.ones(X_train.shape[1], dtype=float)
    return dwnknn_predict(X_train, y_train, X_test, k, rho_full, keep_idx)



#=================================================================================
#================================= Utility =======================================
#=================================================================================

def save_tidy_data(results_obj, dataset_name, out_dir="results", metric_name="accuracy"):
    """
    Backward-compatible saver.

    Supports:
    1) Old format: results_triplet = (all_scores, all_times, all_errors)  # nested dicts
    2) New format: (rows_allk, rows_bestk) OR (df_allk, df_bestk)
       - rows_allk: list[dict] with keys like split,k,method,score,(time_sec),(error)
       - rows_bestk: list[dict] with keys like split,best_k,method,score,(time_sec),(error)
    Returns:
        df_allk (tidy table for all k, used for curves)
    """

    ds_dir = os.path.join(out_dir, dataset_name)
    os.makedirs(ds_dir, exist_ok=True)

    # -----------------------------
    # Case A: new format (tuple of length 2)
    # -----------------------------
    if isinstance(results_obj, (tuple, list)) and len(results_obj) == 2 and not isinstance(results_obj[0], dict):
        allk_obj, bestk_obj = results_obj

        df_allk = pd.DataFrame(allk_obj) if not isinstance(allk_obj, pd.DataFrame) else allk_obj.copy()
        df_bestk = pd.DataFrame(bestk_obj) if not isinstance(bestk_obj, pd.DataFrame) else bestk_obj.copy()

        # unify column name: score -> metric_name
        if "score" in df_allk.columns and metric_name not in df_allk.columns:
            df_allk = df_allk.rename(columns={"score": metric_name})
        if "score" in df_bestk.columns and metric_name not in df_bestk.columns:
            df_bestk = df_bestk.rename(columns={"score": metric_name})

        # ensure required columns exist
        if "method" not in df_allk.columns:
            df_allk["method"] = "Proposed Model"
        if "method" not in df_bestk.columns:
            df_bestk["method"] = "Proposed Model"

        # add dataset column
        df_allk.insert(0, "dataset", dataset_name)
        df_bestk.insert(0, "dataset", dataset_name)

        # optional columns
        if "time_sec" not in df_allk.columns:
            df_allk["time_sec"] = np.nan
        if "error" not in df_allk.columns:
            df_allk["error"] = ""

        if "time_sec" not in df_bestk.columns:
            df_bestk["time_sec"] = np.nan
        if "error" not in df_bestk.columns:
            df_bestk["error"] = ""

        # save
        path_allk = os.path.join(ds_dir, f"{dataset_name}_tidy_allk.csv")
        path_bestk = os.path.join(ds_dir, f"{dataset_name}_tidy_bestk.csv")
        df_allk.to_csv(path_allk, index=False)
        df_bestk.to_csv(path_bestk, index=False)

        print("Saved tidy (all-k) to:", path_allk)
        print("Saved tidy (best-k) to:", path_bestk)
        return df_allk

    # -----------------------------
    # Case B: old format (triplet nested dict)
    # -----------------------------
    all_scores, all_times, all_errors = results_obj

    rows = []
    for split, d_split in all_scores.items():
        for k, d_k in d_split.items():
            for method, score in d_k.items():
                rows.append({
                    "dataset": dataset_name,
                    "split": int(split),
                    "k": int(k),
                    "method": str(method),
                    metric_name: float(score),
                    "time_sec": float(all_times.get(split, {}).get(k, {}).get(method, np.nan)),
                    "error": str(all_errors.get(split, {}).get(k, {}).get(method, "")),
                })

    df_tidy = pd.DataFrame(rows)
    path = os.path.join(ds_dir, f"{dataset_name}_tidy.csv")
    df_tidy.to_csv(path, index=False)
    print("Saved tidy to:", path)
    return df_tidy

# =========================
# C) Wilcoxon + Wins/Ties/Losses（vs Proposed）
# =========================

def wilcoxon_wtl_vs_proposed(df_best: pd.DataFrame,
                            proposed="Proposed Model",
                            alternative="two-sided",
                            verbose_errors=True) -> pd.DataFrame:
    """
    df_best columns: split, method, best_score
    """
    df = df_best.copy()

    df["best_score"] = pd.to_numeric(df["best_score"], errors="coerce")

    piv = df.pivot(index="split", columns="method", values="best_score")

    if proposed not in piv.columns:
        raise ValueError(f"Cannot find proposed='{proposed}'. Available: {list(piv.columns)}")

    rows = []
    x_all = piv[proposed]

    for m in piv.columns:
        if m == proposed:
            continue

        pair = pd.concat([x_all, piv[m]], axis=1, keys=["x", "y"]).dropna()
        x = pair["x"].to_numpy(dtype=float)
        y = pair["y"].to_numpy(dtype=float)

        wins = int(np.sum(x > y))
        ties = int(np.sum(np.isclose(x, y)))
        losses = int(np.sum(x < y))

        diff = x - y
        n_nonzero = int(np.sum(~np.isclose(diff, 0.0)))

        pval = np.nan
        err_msg = ""

        if n_nonzero == 0:
            pval = 1.0  
        else:
            try:
                stat = wilcoxon(x, y, zero_method="pratt", alternative=alternative)
                pval = float(stat.pvalue)
            except Exception as e:
                pval = 1.0
                err_msg = repr(e)
                if verbose_errors:
                    print(f"[Wilcoxon ERROR] baseline={m}: {err_msg}")

        rows.append({
            "Baseline": m,
            "n_pairs": int(len(x)),
            "n_nonzero": n_nonzero,
            "Wins": wins,
            "Ties": ties,
            "Losses": losses,
            "p_value": pval,
            "err": err_msg
        })

    out = pd.DataFrame(rows).sort_values("p_value")
    # out["p_adj"] = holm_adjust(out["p_value"])
    out["p_adj"] = out["p_value"]
    return out

# =========================
# D) Plot：mean accuracy vs k
# =========================
def plot_mean_metric_vs_k(df_tidy: pd.DataFrame, metric="accuracy",
                          title="", only_methods=None, save_path=None):
    g = df_tidy.groupby(["method", "k"], as_index=False)[metric].mean()

    if only_methods is not None:
        g = g[g["method"].isin(only_methods)]

    plt.figure(figsize=(9, 5))
    for m, sub in g.groupby("method"):
        plt.plot(sub["k"], sub[metric], marker="o", linewidth=1, label=m)

    plt.xlabel("k")
    plt.ylabel(f"{metric} (mean over splits)")
    plt.title(title)
    plt.legend(fontsize=7, ncol=2)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=200)
        plt.close()
    else:
        plt.show()

# =========================
# E) Summary：mean / std / mean±std
# =========================
def summary_table(df_best: pd.DataFrame,
                  dataset_name: str,
                  out_dir="results",
                  metric_name="accuracy",
                  method_order=None,
                  save=True):
    """
    Input:
        df_best: split, method, best_k, best_score
    Output:
        method, mean, std
    Save:
        results/<dataset_name>/<dataset_name>_summary.csv
    """

    # 1) mean / std
    df_sum = (
        df_best.groupby("method")["best_score"]
        .agg(["mean", "std"])
        .reset_index()
    )

    # 2) Order
    if method_order is not None:
        df_sum["method"] = pd.Categorical(
            df_sum["method"],
            categories=method_order,
            ordered=True
        )
        df_sum = df_sum.sort_values("method").reset_index(drop=True)

    # 3) Save
    if save:
        ds_dir = os.path.join(out_dir, dataset_name)
        os.makedirs(ds_dir, exist_ok=True)
        out_path = os.path.join(ds_dir, f"{dataset_name}_summary.csv")
        df_sum.to_csv(out_path, index=False)
        print("Saved summary to:", out_path)

    return df_sum


def select_best_k_inner_val(
    X_train, y_train,
    model_callable,
    ks,
    class_regr=1,
    inner_val_size=0.2,
    seed=0
):
    """
    Perform a holdout operation within the outer-train, 
    and select k* using the inner validation.
    """

    # Inner division
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train,
        test_size=inner_val_size,
        random_state=seed,
        stratify=y_train if class_regr == 1 else None
    )

    best_k = None
    best_score = -np.inf  

    for k in ks:

        y_pred = model_callable(X_tr, y_tr, X_val, k)

        if class_regr == 1:
            score = float(np.mean(np.asarray(y_pred) == np.asarray(y_val)))

        else:
            # ---- regression: R² ----
            y_pred = np.asarray(y_pred, dtype=float)
            y_val_float = np.asarray(y_val, dtype=float)

            denom = np.sum((y_val_float - np.mean(y_val_float))**2)

            if denom == 0:
                score = -np.inf
            else:
                score = 1.0 - np.sum((y_val_float - y_pred)**2) / denom

        # Preventing NaN from Causing Comparison Failures
        if not np.isnan(score) and score > best_score:
            best_score = score
            best_k = int(k)

    # Preventing nan from compromising safe fallback (preventing all nan or exceptions)
    if best_k is None:
        best_k = int(list(ks)[0])

    return best_k


def _wrap_fit_predict_classifier(ModelClass, **fixed_kwargs):
    """
    Wrap the sklearn-style fit/predict model into a function that takes (Xtr, ytr, Xte, k) as input and returns y_pred. 
    fixed_kwargs: Fixed parameters for ModelClass initialization
    """
    def _fn(X_train, y_train, X_test, k):
        model = ModelClass(k=int(k), **fixed_kwargs)
        model.fit(X_train, y_train)
        return model.predict(X_test)
    return _fn


def _wrap_fit_predict_regressor(ModelClass, **fixed_kwargs):
    def _fn(X_train, y_train, X_test, k):
        model = ModelClass(k=int(k), **fixed_kwargs)
        model.fit(X_train, y_train)
        return model.predict_regression(X_test)
    return _fn


from tqdm.auto import tqdm

def multiple_splits_with_inner_selection_all_models(
    X, y,
    ks,
    class_regr=1,
    n_splits=10,
    test_size=0.2,
    inner_val_size=0.2,
    method_order=None,
    exn_B=50,
    orp_B=50,
    show_k_pbar=False,   
):
    """
    Returns
    -------
    rows_allk   : split × k × method × score (+time)
    rows_bestk  : split × method × best_k × score (+time)
    """

    # ----------------------------------------------------
    # 0) model dict
    # ----------------------------------------------------
    if class_regr == 1:
        model_dict_all = {
            "Traditional KNN": traditional_classification,
            "Overlap KNN": overlap_classification,
            "Eskin KNN": Eskin_classification,
            "OF KNN": of_classification,
            "Proposed Model": proposed_classification,  
            "Generalized Weighted KNN": _wrap_fit_predict_classifier(GeneralizedWeightedKNN),
            "LMGL-FkNN": LMGL_FkNN_classification,
            "LIWkNN": None,  
            "WPRkNN": WPRkNN_classification,
            "EDWkNN": EDWkNN_classification,
            "LMSL-FkNN": LMSL_FkNN_classification,
            "CMDW-FkNN": lambda Xtr, ytr, Xte, k: CMDW_FkNN_classification(
                Xtr, ytr, Xte, k,
                train_membership=CMDW_compute_train_membership(Xtr, ytr, k)
            ),
            "DWkNN": DWkNN_classification,
            "ExNRule-kNN": lambda Xtr, ytr, Xte, k: ExNRule_ensemble_classification(
                Xtr, ytr, Xte, k, B=exn_B, q=2, seed=123
            ),
            "ORP-ExNRule-kNN": lambda Xtr, ytr, Xte, k: ORP_ExNRule_ensemble_classification(
                Xtr, ytr, Xte, k=int(k), B=orp_B, top_frac=0.25, p_prime=None, q=2, seed=123
            ),
        }
    else:
        model_dict_all = {
            "Traditional KNN": traditional_regression,
            "Overlap KNN": overlap_regression,
            "Eskin KNN": Eskin_regression,
            "OF KNN": of_regression,
            "Proposed Model": proposed_regression,  
            "Generalized Weighted KNN": _wrap_fit_predict_regressor(GeneralizedWeightedKNN),
        }

    # ----------------------------------------------------
    # 1) filter by method_order
    # ----------------------------------------------------
    if method_order is None:
        model_items = list(model_dict_all.items())
    else:
        missing = [m for m in method_order if m not in model_dict_all]
        if missing:
            raise ValueError(f"Unknown method(s) in method_order: {missing}. Available: {list(model_dict_all.keys())}")
        model_items = [(m, model_dict_all[m]) for m in method_order]

    rows_allk, rows_bestk = [], []

    # =========================================================
    # 2) outer splits progress bar
    # =========================================================
    for split in tqdm(range(n_splits), desc="Outer splits", position=0):

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=split,
            stratify=y if class_regr == 1 else None
        )

        # split-level tqdm: models
        for model_name, model_callable in tqdm(model_items, desc=f"Split {split} | models", leave=False, position=1):


            if class_regr == 1 and model_name == "LIWkNN":
                X_tr_in, X_val_in, y_tr_in, y_val_in = train_test_split(
                    X_train, y_train,
                    test_size=inner_val_size,
                    random_state=split,
                    stratify=y_train
                )

                def model_callable_eff(_Xtr, _ytr, Xte, k, alpha=0.5):
                    W = liwknn_update_train_weights_paper(
                        X_tr_in, y_tr_in,
                        X_val_in, y_val_in,
                        k=int(k),
                        alpha=alpha
                    )
                    return liwknn_predict_paper(
                        X_tr_in, y_tr_in,
                        Xte,
                        k=int(k),
                        W_train=W
                    )

            elif model_name == "Proposed Model":

                alpha_cache = {}  # k -> alpha

                def model_callable_eff(Xtr, ytr, Xte, k):
                    k = int(k)
                    is_outer_call = (id(Xtr) == id(X_train)) and (id(Xte) == id(X_test))

                    if is_outer_call:
                        if k not in alpha_cache:
                            alpha_cache[k] = gurobi_NN(
                                X_train, y_train, k,
                                val_size=0.1,
                                seed=split * 1000 + k,
                                stratify=(class_regr == 1)
                            )

                        if class_regr == 1:
                            return proposed_predict_given_alpha_classification(X_train, y_train, X_test, k, alpha_cache[k])
                        else:
                            return proposed_predict_given_alpha_regression(X_train, y_train, X_test, k, alpha_cache[k])

                    if class_regr == 1:
                        return proposed_classification(Xtr, ytr, Xte, k, seed=split * 1000 + k)
                    else:
                        return proposed_regression(Xtr, ytr, Xte, k, seed=split * 1000 + k)

            else:
                model_callable_eff = model_callable


            if model_callable_eff is None:
                raise TypeError(f"Model '{model_name}' is None (not callable). "
                                f"Did you forget to special-case it like LIWkNN?")

            # ----------------------------------------------------
            # 1) inner-val best k
            # ----------------------------------------------------
            t0_train = time.perf_counter()
            best_k = select_best_k_inner_val(
                X_train, y_train,
                model_callable_eff,
                ks,
                class_regr=class_regr,
                inner_val_size=inner_val_size,
                seed=split
            )
            t1_train = time.perf_counter()
            train_time_inner = t1_train - t0_train

            # ----------------------------------------------------
            # 2) all k test (for curves)
            # ----------------------------------------------------
            k_iter = tqdm(list(ks), desc=f"{model_name} | k", leave=False, position=2) if show_k_pbar else ks

            for k in k_iter:
                t0_test = time.perf_counter()
                y_pred_test = model_callable_eff(X_train, y_train, X_test, k)
                t1_test = time.perf_counter()
                test_time = t1_test - t0_test

                if class_regr == 1:
                    score_test = float(np.mean(np.asarray(y_pred_test) == np.asarray(y_test)))
                else:
                    y_pred_test = np.asarray(y_pred_test, dtype=float)
                    denom = np.sum((np.asarray(y_test, dtype=float) - np.mean(y_test))**2)
                    score_test = 1.0 - np.sum((y_test - y_pred_test)**2) / denom if denom != 0 else 0.0

                rows_allk.append({
                    "split": split,
                    "method": model_name,
                    "k": int(k),
                    "score": score_test,
                    "train_time_sec": train_time_inner,
                    "test_time_sec": test_time,
                    "total_time_sec": train_time_inner + test_time,
                })

            # ----------------------------------------------------
            # 3) best-k test (for stats)
            # ----------------------------------------------------
            t0_best = time.perf_counter()
            y_pred_best = model_callable_eff(X_train, y_train, X_test, best_k)
            t1_best = time.perf_counter()
            best_test_time = t1_best - t0_best

            if class_regr == 1:
                score_best = float(np.mean(np.asarray(y_pred_best) == np.asarray(y_test)))
            else:
                y_pred_best = np.asarray(y_pred_best, dtype=float)
                denom = np.sum((np.asarray(y_test, dtype=float) - np.mean(y_test))**2)
                score_best = 1.0 - np.sum((y_test - y_pred_best)**2) / denom if denom != 0 else 0.0

            rows_bestk.append({
                "split": split,
                "method": model_name,
                "best_k": int(best_k),
                "score": score_best,
                "train_time_sec": train_time_inner,
                "test_time_sec": best_test_time,
                "total_time_sec": train_time_inner + best_test_time,
            })

    return rows_allk, rows_bestk