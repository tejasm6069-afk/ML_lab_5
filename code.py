"""
Lab 05 - 23CSE301 
"""

import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier

# ---------------------------------------------------------------
# a. Encoding (reuse from Lab 03)
# ---------------------------------------------------------------

def label_encode(series):
    categories = sorted(series.dropna().unique())
    mapping = {cat: i for i, cat in enumerate(categories)}
    return series.map(mapping), mapping


def one_hot_encode(df, column):
    return pd.get_dummies(df, columns=[column])


# ---------------------------------------------------------------
# b. Data Imputation (reuse from Lab 02)
# ---------------------------------------------------------------

def impute_column(series, method="mean"):
    if method == "mean":
        return series.fillna(series.mean())
    elif method == "median":
        return series.fillna(series.median())
    elif method == "mode":
        return series.fillna(series.mode()[0])
    raise ValueError("Unknown method")


# ---------------------------------------------------------------
# c. Distance calculation
# ---------------------------------------------------------------

def euclidean_distance(vec1, vec2):
    return float(np.sqrt(np.sum((np.array(vec1) - np.array(vec2)) ** 2)))


def manhattan_distance(vec1, vec2):
    return float(np.sum(np.abs(np.array(vec1) - np.array(vec2))))


DISTANCE_FUNCS = {"euclidean": euclidean_distance, "manhattan": manhattan_distance}


# ---------------------------------------------------------------
# d. Sorting algorithms (config-selectable)
# ---------------------------------------------------------------

def bubble_sort(items, key=lambda x: x):
    items = items[:]
    n = len(items)
    for i in range(n):
        for j in range(n - i - 1):
            if key(items[j]) > key(items[j + 1]):
                items[j], items[j + 1] = items[j + 1], items[j]
    return items


def merge_sort(items, key=lambda x: x):
    if len(items) <= 1:
        return items
    mid = len(items) // 2
    left = merge_sort(items[:mid], key)
    right = merge_sort(items[mid:], key)
    merged, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if key(left[i]) <= key(right[j]):
            merged.append(left[i]); i += 1
        else:
            merged.append(right[j]); j += 1
    merged.extend(left[i:]); merged.extend(right[j:])
    return merged


def quick_sort(items, key=lambda x: x):
    if len(items) <= 1:
        return items
    pivot = items[len(items) // 2]
    less = [x for x in items if key(x) < key(pivot)]
    equal = [x for x in items if key(x) == key(pivot)]
    greater = [x for x in items if key(x) > key(pivot)]
    return quick_sort(less, key) + equal + quick_sort(greater, key)


SORT_FUNCS = {"bubble": bubble_sort, "merge": merge_sort, "quick": quick_sort}


# ---------------------------------------------------------------
# e. Identify k-near neighbors (with tie-break)
# ---------------------------------------------------------------

def get_k_neighbors(train_X, train_y, test_point, k, distance_metric="euclidean", sort_algo="quick"):
    """Return list of (distance, label) for the k nearest neighbors.
    Tie-break: when distances are equal, the record appearing earlier
    in the training set (lower index) wins -> stable sort handles this."""
    dist_func = DISTANCE_FUNCS[distance_metric]
    distances = [(dist_func(test_point, train_X[i]), train_y[i], i) for i in range(len(train_X))]

    sort_func = SORT_FUNCS[sort_algo]
    sorted_distances = sort_func(distances, key=lambda x: (x[0], x[2]))  # tie-break on original index

    return sorted_distances[:k]


# ---------------------------------------------------------------
# f. Class evaluation (majority voting, weighted, tie-break)
# ---------------------------------------------------------------

def majority_vote(neighbors):
    """neighbors: list of (distance, label, index). Tie-break: nearest neighbor's label wins."""
    labels = [n[1] for n in neighbors]
    counts = {}
    for lbl in labels:
        counts[lbl] = counts.get(lbl, 0) + 1
    max_count = max(counts.values())
    tied_labels = [lbl for lbl, c in counts.items() if c == max_count]
    if len(tied_labels) == 1:
        return tied_labels[0]
    # tie-break: pick the label of the closest neighbor among tied labels
    for dist, lbl, idx in neighbors:
        if lbl in tied_labels:
            return lbl
    return tied_labels[0]


def weighted_vote(neighbors, epsilon=1e-5):
    """Weighted majority voting: weight = 1 / distance."""
    weights = {}
    for dist, lbl, idx in neighbors:
        w = 1 / (dist + epsilon)
        weights[lbl] = weights.get(lbl, 0) + w
    return max(weights, key=weights.get)


# ---------------------------------------------------------------
# A7: Custom kNN class with Fit / Predict / Score
# ---------------------------------------------------------------

class CustomKNN:
    def __init__(self, k=3, distance_metric="euclidean", sort_algo="quick", weighted=False):
        self.k = k
        self.distance_metric = distance_metric
        self.sort_algo = sort_algo
        self.weighted = weighted
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        self.X_train = np.array(X_train)
        self.y_train = np.array(y_train)

    def _predict_one(self, x):
        neighbors = get_k_neighbors(self.X_train, self.y_train, x, self.k,
                                     self.distance_metric, self.sort_algo)
        return weighted_vote(neighbors) if self.weighted else majority_vote(neighbors)

    def predict(self, X_test):
        return [self._predict_one(x) for x in np.array(X_test)]

    def score(self, X_test, y_test):
        preds = self.predict(X_test)
        correct = sum(1 for p, actual in zip(preds, y_test) if p == actual)
        return correct / len(y_test)


# ---------------------------------------------------------------
# A8-A9: Comparative analysis custom vs sklearn, accuracy vs k
# ---------------------------------------------------------------

def compare_custom_vs_sklearn(X_train, y_train, X_test, y_test, k_range=range(1, 12)):
    custom_acc, sklearn_acc = [], []
    for k in k_range:
        my_knn = CustomKNN(k=k)
        my_knn.fit(X_train, y_train)
        custom_acc.append(my_knn.score(X_test, y_test))

        sk_knn = KNeighborsClassifier(n_neighbors=k)
        sk_knn.fit(X_train, y_train)
        sklearn_acc.append(sk_knn.score(X_test, y_test))

    plt.plot(list(k_range), custom_acc, marker="o", label="Custom kNN")
    plt.plot(list(k_range), sklearn_acc, marker="x", label="sklearn kNN")
    plt.xlabel("k")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.title("Custom vs sklearn kNN Accuracy")
    plt.show()
    return custom_acc, sklearn_acc


# ---------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------
def main():
    # --------- CHANGE-HERE: load your project data ---------
    df = pd.read_csv("your_project_data.csv")   # CHANGE path
    feature_cols = ["feat1", "feat2", "feat3"]  # CHANGE columns
    target_col = "label"                        # CHANGE column

    # keep only two classes if multiclass (per lab note)
    classes = df[target_col].unique()[:2]       # CHANGE selection logic if needed
    df = df[df[target_col].isin(classes)]

    X = df[feature_cols].to_numpy(dtype=float)
    y = df[target_col].to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

    # A4: train k=3
    my_knn = CustomKNN(k=3)
    my_knn.fit(X_train, y_train)

    # A5: accuracy
    print("Custom kNN accuracy:", my_knn.score(X_test, y_test))

    # A6: predictions
    print("Predictions:", my_knn.predict(X_test)[:10])

    # sklearn comparison
    neigh = KNeighborsClassifier(n_neighbors=3)
    neigh.fit(X_train, y_train)
    print("sklearn accuracy:", neigh.score(X_test, y_test))

    # A8: compare across k values
    compare_custom_vs_sklearn(X_train, y_train, X_test, y_test)

    # A9: weighted kNN
    my_weighted_knn = CustomKNN(k=3, weighted=True)
    my_weighted_knn.fit(X_train, y_train)
    print("Weighted kNN accuracy:", my_weighted_knn.score(X_test, y_test))


if __name__ == "__main__":
    main()
