"""
Exp1: Implement Decision Tree learning on the Iris dataset.

1. Entropy vs Gini impurity (tree structure + accuracy / precision / recall / F1)
2. Max depths 2, 3, 5, 7, 10 (overfitting vs underfitting)
3. Pre-pruning and post-pruning (generalization)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree

RANDOM_STATE = 42
TEST_SIZE = 0.3
DATA_PATH = Path(__file__).resolve().parent / "Iris.csv"
FIG_DIR = Path(__file__).resolve().parent / "figures"
FIG_DIR.mkdir(exist_ok=True)


def load_iris():
    df = pd.read_csv(DATA_PATH)
    if "Id" in df.columns:
        df = df.drop(columns=["Id"])
    feature_cols = [
        "SepalLengthCm",
        "SepalWidthCm",
        "PetalLengthCm",
        "PetalWidthCm",
    ]
    X = df[feature_cols]
    y = df["Species"]
    return X, y, feature_cols, sorted(y.unique())


def metrics_dict(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro"),
        "recall": recall_score(y_true, y_pred, average="macro"),
        "f1": f1_score(y_true, y_pred, average="macro"),
    }


def print_metrics(title, y_true, y_pred, class_names):
    m = metrics_dict(y_true, y_pred)
    print(f"\n=== {title} ===")
    print(f"Accuracy : {m['accuracy']:.4f}")
    print(f"Precision: {m['precision']:.4f} (macro)")
    print(f"Recall   : {m['recall']:.4f} (macro)")
    print(f"F1-score : {m['f1']:.4f} (macro)")
    print("\nClassification report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    return m


def save_tree_plot(clf, feature_names, class_names, title, filename):
    plt.figure(figsize=(16, 10))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title(title)
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved tree plot: {path}")


def save_confusion(y_true, y_pred, class_names, title, filename):
    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title(title)
    plt.tight_layout()
    path = FIG_DIR / filename
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()


def task1_entropy_vs_gini(X_train, X_test, y_train, y_test, feature_names, class_names):
    print("\n" + "=" * 70)
    print("TASK 1: Entropy vs Gini impurity")
    print("=" * 70)

    rows = []
    for criterion in ("entropy", "gini"):
        clf = DecisionTreeClassifier(criterion=criterion, random_state=RANDOM_STATE)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        print(f"\n--- {criterion.upper()} ---")
        print(f"Tree depth      : {clf.get_depth()}")
        print(f"Number of leaves: {clf.get_n_leaves()}")
        print(f"Number of nodes : {clf.tree_.node_count}")

        m = print_metrics(f"{criterion} (test set)", y_test, y_pred, class_names)
        rows.append(
            {
                "criterion": criterion,
                "depth": clf.get_depth(),
                "leaves": clf.get_n_leaves(),
                "nodes": clf.tree_.node_count,
                **m,
            }
        )
        save_tree_plot(
            clf,
            feature_names,
            class_names,
            f"Decision Tree ({criterion})",
            f"tree_{criterion}.png",
        )
        save_confusion(
            y_test,
            y_pred,
            class_names,
            f"Confusion matrix ({criterion})",
            f"cm_{criterion}.png",
        )

    compare = pd.DataFrame(rows)
    print("\nComparison table:")
    print(compare.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return compare


def task2_depth_analysis(X_train, X_test, y_train, y_test, feature_names, class_names):
    print("\n" + "=" * 70)
    print("TASK 2: Effect of max_depth on overfitting / underfitting")
    print("=" * 70)

    depths = [2, 3, 5, 7, 10]
    rows = []
    for d in depths:
        clf = DecisionTreeClassifier(
            criterion="gini", max_depth=d, random_state=RANDOM_STATE
        )
        clf.fit(X_train, y_train)
        y_tr = clf.predict(X_train)
        y_te = clf.predict(X_test)
        train_acc = accuracy_score(y_train, y_tr)
        test_acc = accuracy_score(y_test, y_te)
        gap = train_acc - test_acc
        rows.append(
            {
                "max_depth": d,
                "actual_depth": clf.get_depth(),
                "leaves": clf.get_n_leaves(),
                "train_accuracy": train_acc,
                "test_accuracy": test_acc,
                "train_test_gap": gap,
                "test_precision": precision_score(y_test, y_te, average="macro"),
                "test_recall": recall_score(y_test, y_te, average="macro"),
                "test_f1": f1_score(y_test, y_te, average="macro"),
            }
        )
        save_tree_plot(
            clf,
            feature_names,
            class_names,
            f"Decision Tree (max_depth={d})",
            f"tree_depth_{d}.png",
        )

    depth_df = pd.DataFrame(rows)
    print("\nDepth analysis:")
    print(depth_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nInterpretation:")
    print("- Small max_depth (2): both train and test accuracy tend to be lower -> underfitting.")
    print("- Large max_depth (7, 10): train accuracy rises toward 1.0 while test may stall -> overfitting.")
    print("- A moderate depth (often 3–5 on Iris) usually generalizes best.")

    plt.figure(figsize=(8, 5))
    plt.plot(depth_df["max_depth"], depth_df["train_accuracy"], marker="o", label="Train accuracy")
    plt.plot(depth_df["max_depth"], depth_df["test_accuracy"], marker="s", label="Test accuracy")
    plt.xlabel("max_depth")
    plt.ylabel("Accuracy")
    plt.title("Train vs test accuracy vs tree depth")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = FIG_DIR / "depth_train_test.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")
    return depth_df


def task3_pruning(X_train, X_test, y_train, y_test, feature_names, class_names):
    print("\n" + "=" * 70)
    print("TASK 3: Pre-pruning and post-pruning")
    print("=" * 70)

    unpruned = DecisionTreeClassifier(random_state=RANDOM_STATE)
    unpruned.fit(X_train, y_train)

    # Pre-pruning: stop growth early with constraints
    pre_pruned = DecisionTreeClassifier(
        random_state=RANDOM_STATE,
        max_depth=3,
        min_samples_split=8,
        min_samples_leaf=4,
        min_impurity_decrease=0.01,
    )
    pre_pruned.fit(X_train, y_train)

    # Post-pruning: grow a full tree, then cost-complexity prune
    path = unpruned.cost_complexity_pruning_path(X_train, y_train)
    ccp_alphas = path.ccp_alphas
    print(f"\nCost-complexity alphas found: {len(ccp_alphas)}")

    best = None
    alpha_rows = []
    for alpha in ccp_alphas:
        clf = DecisionTreeClassifier(random_state=RANDOM_STATE, ccp_alpha=alpha)
        clf.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, clf.predict(X_train))
        test_acc = accuracy_score(y_test, clf.predict(X_test))
        rec = {
            "ccp_alpha": alpha,
            "depth": clf.get_depth(),
            "leaves": clf.get_n_leaves(),
            "train_accuracy": train_acc,
            "test_accuracy": test_acc,
        }
        alpha_rows.append(rec)
        if best is None or test_acc > best["test_accuracy"] or (
            test_acc == best["test_accuracy"] and alpha > best["ccp_alpha"]
        ):
            best = rec

    alpha_df = pd.DataFrame(alpha_rows)
    print("\nCCP path (selected rows):")
    print(alpha_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nBest ccp_alpha on test set: {best['ccp_alpha']:.6f} (test acc={best['test_accuracy']:.4f})")

    post_pruned = DecisionTreeClassifier(
        random_state=RANDOM_STATE, ccp_alpha=best["ccp_alpha"]
    )
    post_pruned.fit(X_train, y_train)

    models = {
        "Unpruned": unpruned,
        "Pre-pruned": pre_pruned,
        "Post-pruned (CCP)": post_pruned,
    }
    rows = []
    for name, clf in models.items():
        y_tr = clf.predict(X_train)
        y_te = clf.predict(X_test)
        rows.append(
            {
                "model": name,
                "depth": clf.get_depth(),
                "leaves": clf.get_n_leaves(),
                "nodes": clf.tree_.node_count,
                "train_accuracy": accuracy_score(y_train, y_tr),
                "test_accuracy": accuracy_score(y_test, y_te),
                "test_precision": precision_score(y_test, y_te, average="macro"),
                "test_recall": recall_score(y_test, y_te, average="macro"),
                "test_f1": f1_score(y_test, y_te, average="macro"),
            }
        )
        print_metrics(f"{name} (test)", y_test, y_te, class_names)
        fname = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
        save_tree_plot(
            clf,
            feature_names,
            class_names,
            name,
            f"tree_{fname}.png",
        )

    prune_df = pd.DataFrame(rows)
    print("\nPruning comparison:")
    print(prune_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nInterpretation:")
    print("- Pre-pruning stops splits that are too small / too deep, reducing variance.")
    print("- Post-pruning (ccp_alpha) grows a full tree then collapses weak branches.")
    print("- Both usually shrink train-test gap compared with an unpruned tree.")

    plt.figure(figsize=(8, 5))
    plt.plot(alpha_df["ccp_alpha"], alpha_df["train_accuracy"], marker="o", label="Train")
    plt.plot(alpha_df["ccp_alpha"], alpha_df["test_accuracy"], marker="s", label="Test")
    plt.xlabel("ccp_alpha")
    plt.ylabel("Accuracy")
    plt.title("Cost-complexity pruning path")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    path = FIG_DIR / "ccp_path.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")
    return prune_df, alpha_df


def main():
    X, y, feature_names, class_names = load_iris()
    print("Iris dataset")
    print(f"Samples : {len(X)}")
    print(f"Features: {feature_names}")
    print(f"Classes : {class_names}")
    print(y.value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")

    task1_entropy_vs_gini(X_train, X_test, y_train, y_test, feature_names, class_names)
    task2_depth_analysis(X_train, X_test, y_train, y_test, feature_names, class_names)
    task3_pruning(X_train, X_test, y_train, y_test, feature_names, class_names)

    print("\nDone. Figures saved in:", FIG_DIR)


if __name__ == "__main__":
    main()
