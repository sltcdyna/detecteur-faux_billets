"""Équipe : Dyna Bezzaou (82608924) et Melissa Bali (82504825).

Projet MLP manuel pour la classification des billets de banque.

L'exécution suit les parties du sujet dans l'ordre. Toutes les mesures sont
calculées à partir du fichier de données fourni; aucune métrique n'est codée en
dur. Les poids du réseau manuel sont entraînés par descente de gradient batch.
"""
from __future__ import annotations

import json
import shutil
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "00_Sources" / "data" / "data_banknote_authentication.txt"
COST_DIR = ROOT / "02_Graphiques_cout"
CONFUSION_DIR = ROOT / "03_Matrices_confusion"
TABLE_DIR = ROOT / "04_Tableau_comparatif"
REPORT_DIR = ROOT / "05_Rapport"
ANNEXES_DIR = REPORT_DIR / "Annexes"
REPORT_FIGURES_DIR = REPORT_DIR / "Figures"
PRESENTATION_DIR = ROOT / "06_Presentation_Beamer"
PRESENTATION_FIGURES_DIR = PRESENTATION_DIR / "figures"
REPORT_PATH = REPORT_DIR / "rapport_resultats.md"
FEATURES = ["variance", "skewness", "curtosis", "entropy"]
EPOCHS = 1000
SEED = 42
EXPERIMENTS = [(4, 0.01), (8, 0.01), (16, 0.01), (8, 0.1), (16, 0.1)]


def sigmoid(z: np.ndarray) -> np.ndarray:
    """Numériquement stable sigmoid."""
    z = np.clip(z, -500, 500)
    return 1.0 / (1.0 + np.exp(-z))


class ManualMLP:
    """MLP dense 4→h→1, ReLU cachée et sigmoid de sortie."""

    def __init__(self, input_units: int, hidden_units: int, seed: int = SEED):
        rng = np.random.default_rng(seed)
        # Initialisation He pour ReLU; biais nuls.
        self.W1 = rng.normal(0, np.sqrt(2 / input_units), (input_units, hidden_units))
        self.b1 = np.zeros((1, hidden_units))
        self.W2 = rng.normal(0, np.sqrt(2 / hidden_units), (hidden_units, 1))
        self.b2 = np.zeros((1, 1))

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        return np.maximum(0, z)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        Z1 = X @ self.W1 + self.b1
        H = self.relu(Z1)
        Z2 = H @ self.W2 + self.b2
        y_hat = sigmoid(Z2)
        return Z1, H, Z2, y_hat

    @staticmethod
    def binary_cross_entropy(y: np.ndarray, y_hat: np.ndarray) -> float:
        eps = 1e-12
        p = np.clip(y_hat, eps, 1 - eps)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    def fit(self, X: np.ndarray, y: np.ndarray, learning_rate: float,
            epochs: int = EPOCHS) -> list[float]:
        y = y.reshape(-1, 1).astype(float)
        m = X.shape[0]
        losses: list[float] = []
        for _ in range(epochs):
            Z1, H, _, y_hat = self.forward(X)
            losses.append(self.binary_cross_entropy(y, y_hat))
            # BCE + sigmoid: delta2 = y_hat - y, comme dans le sujet.
            delta2 = y_hat - y
            dW2 = H.T @ delta2 / m
            db2 = np.sum(delta2, axis=0, keepdims=True) / m
            delta1 = (delta2 @ self.W2.T) * (Z1 > 0)
            dW1 = X.T @ delta1 / m
            db1 = np.sum(delta1, axis=0, keepdims=True) / m
            # Toutes les dérivées sont calculées avec les mêmes paramètres,
            # puis les quatre blocs de paramètres sont mis à jour.
            self.W1 -= learning_rate * dW1
            self.b1 -= learning_rate * db1
            self.W2 -= learning_rate * dW2
            self.b2 -= learning_rate * db2
        # Inclure la perte après la dernière mise à jour pour l'analyse finale.
        losses.append(self.binary_cross_entropy(y, self.forward(X)[3]))
        return losses

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.forward(X)[3].ravel()


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "error_rate": float(np.mean(y_true != y_pred)),
    }


def load_data() -> pd.DataFrame:
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Fichier de données absent : {DATA_PATH}")
    df = pd.read_csv(DATA_PATH, header=None, names=FEATURES + ["class"])
    if df.shape[1] != 5 or df.isna().any().any():
        raise ValueError("Le fichier doit contenir cinq colonnes numériques sans valeurs manquantes.")
    if set(df["class"].unique()) != {0, 1}:
        raise ValueError("La colonne class doit contenir exactement les classes 0 et 1.")
    return df


def exploration(df: pd.DataFrame) -> dict:
    ANNEXES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df.head().to_csv(ANNEXES_DIR / "apercu_5_premieres_lignes.csv", index=False)
    df.describe().T.to_csv(ANNEXES_DIR / "statistiques_descriptives.csv")
    df["class"].value_counts().sort_index().rename_axis("class").to_csv(ANNEXES_DIR / "distribution_classes.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, col in zip(axes.flat, FEATURES):
        for label, name in [(0, "Authentique (0)"), (1, "Contrefait (1)")]:
            ax.hist(df.loc[df["class"] == label, col], bins=30, alpha=.58,
                    density=True, label=name)
        ax.set(title=col, xlabel="Valeur", ylabel="Densité")
        ax.legend()
    fig.suptitle("Distributions des variables par classe")
    fig.tight_layout()
    fig.savefig(REPORT_FIGURES_DIR / "distributions_variables.png", dpi=160)
    plt.close(fig)
    return {
        "n_observations": int(df.shape[0]), "n_variables": int(df.shape[1]),
        "features": FEATURES, "missing_values": int(df.isna().sum().sum()),
        "class_counts": {str(k): int(v) for k, v in df["class"].value_counts().sort_index().items()},
        "class_proportions": {str(k): float(v) for k, v in df["class"].value_counts(normalize=True).sort_index().items()},
        "descriptive_statistics": df[FEATURES].describe().round(6).to_dict(),
    }


def train_manual(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray,
                 y_test: np.ndarray, hidden: int, lr: float, seed: int) -> tuple[dict, list[float], np.ndarray, np.ndarray]:
    model = ManualMLP(X_train.shape[1], hidden, seed)
    start = time.perf_counter()
    losses = model.fit(X_train, y_train, lr)
    elapsed = time.perf_counter() - start
    probabilities = model.predict_proba(X_test)
    predictions = (probabilities >= .5).astype(int)
    result = metric_dict(y_test, predictions)
    result.update({"model": "MLP manuel", "hidden_units": hidden, "learning_rate": lr,
                   "epochs": EPOCHS, "train_seconds": elapsed,
                   "train_loss_initial": losses[0], "train_loss_final": losses[-1]})
    return result, losses, predictions, probabilities


def make_report(expl: dict, split: dict, rows: list[dict], best: dict) -> str:
    """Remplit le modèle Markdown avec les résultats de cette exécution."""
    c0, c1 = expl["class_counts"]["0"], expl["class_counts"]["1"]
    manual8 = next(r for r in rows if r["model"] == "MLP manuel" and r["hidden_units"] == 8 and r["learning_rate"] == .01)
    sklearn_row = next(r for r in rows if r["model"] == "Scikit-learn MLPClassifier")
    confusion = lambda m: f"[[{m[0][0]}, {m[0][1]}], [{m[1][0]}, {m[1][1]}]]"
    specificity = manual8["confusion_matrix"][0][0] / sum(manual8["confusion_matrix"][0])
    table = "| Modèle/expérience | Neurones cachés | η | Exactitude | Précision | Rappel | F1 | Erreur | Temps entraînement (s) |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for r in rows:
        h = str(r.get("hidden_units", "(8,)"))
        lr = str(r.get("learning_rate")) if r.get("learning_rate") is not None else "Adam"
        table += f"| {r['model']} | {h} | {lr} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | {r['f1']:.4f} | {r['error_rate']:.4f} | {r['train_seconds']:.6f} |\n"
    sklearn_speed = "plus rapide" if sklearn_row["train_seconds"] < manual8["train_seconds"] else "plus lent"
    values = {
        "v0": expl['n_observations'],
        "v1": expl['n_variables'],
        "v2": c0,
        "v3": expl['class_proportions']['0'],
        "v4": c1,
        "v5": expl['class_proportions']['1'],
        "v6": split['n_train'],
        "v7": split['n_test'],
        "v8": split['X_train_shape'],
        "v9": split['X_test_shape'],
        "v10": split['y_train_shape'],
        "v11": split['y_test_shape'],
        "v12": manual8['train_loss_initial'],
        "v13": manual8['train_loss_final'],
        "v14": confusion(manual8['confusion_matrix']),
        "v15": specificity,
        "v16": manual8['recall'],
        "v17": manual8['error_rate'],
        "v18": manual8['error_rate'],
        "v19": EPOCHS,
        "v20": best['hidden_units'],
        "v21": best['learning_rate'],
        "v22": best['f1'],
        "v23": best['accuracy'],
        "v24": table,
        "v25": confusion(sklearn_row['confusion_matrix']),
        "v26": manual8['train_seconds'],
        "v27": sklearn_row['train_seconds'],
        "v28": sklearn_speed,
        "table": table,
    }
    template = (REPORT_DIR / "rapport_template.md").read_text(encoding="utf-8")
    return template.format_map(values)



def main() -> None:
    for output_dir in (COST_DIR, CONFUSION_DIR, TABLE_DIR, REPORT_DIR,
                       ANNEXES_DIR, REPORT_FIGURES_DIR, PRESENTATION_FIGURES_DIR):
        output_dir.mkdir(parents=True, exist_ok=True)
    df = load_data()
    expl = exploration(df)
    X = df[FEATURES].to_numpy(dtype=float)
    y = df["class"].to_numpy(dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=.20, random_state=SEED, stratify=y)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    split = {"n_train": int(len(y_train)), "n_test": int(len(y_test)),
             "X_train_shape": list(X_train.shape), "X_test_shape": list(X_test.shape),
             "y_train_shape": list(y_train.shape), "y_test_shape": list(y_test.shape),
             "test_size": .20, "random_state": SEED,
             "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()}
    rows: list[dict] = []
    histories: list[tuple[str, list[float]]] = []
    loss_rows: list[dict] = []
    predictions_for_plot: list[tuple[str, np.ndarray]] = []
    for index, (hidden, lr) in enumerate(EXPERIMENTS, start=1):
        result, losses, preds, probabilities = train_manual(X_train, y_train, X_test, y_test,
                                                            hidden, lr, SEED + index)
        result["experiment"] = index
        rows.append(result)
        histories.append((f"Essai {index} : {hidden} neurones, η={lr}", losses))
        loss_rows.extend({"experiment": index, "hidden_units": hidden,
                          "learning_rate": lr, "epoch": epoch,
                          "train_binary_cross_entropy": loss}
                         for epoch, loss in enumerate(losses))
        predictions_for_plot.append((f"Manuel — {hidden} neurones, η={lr}", preds))
        if index == 2:
            pd.DataFrame({"y_true": y_test[:5], "probabilite_classe_1": probabilities[:5],
                          "prediction_seuil_0_5": preds[:5]}).to_csv(
                ANNEXES_DIR / "predictions_initiales.csv", index=False)
    # Le modèle sklearn est exactement celui demandé dans l'énoncé.
    sklearn_model = MLPClassifier(hidden_layer_sizes=(8,), activation="relu",
                                  solver="adam", max_iter=1000, random_state=42)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sklearn_model.fit(X_train, y_train)
    sklearn_seconds = time.perf_counter() - start
    sklearn_pred = sklearn_model.predict(X_test)
    sklearn_result = metric_dict(y_test, sklearn_pred)
    sklearn_result.update({"model": "Scikit-learn MLPClassifier", "hidden_units": 8,
                           "learning_rate": None, "epochs": int(sklearn_model.n_iter_),
                           "train_seconds": sklearn_seconds,
                           "train_loss_initial": None,
                           "train_loss_final": float(sklearn_model.loss_),
                           "convergence_warnings": [str(w.message) for w in caught]})
    # Conserver explicitement les avertissements de convergence éventuels.
    rows.append(sklearn_result)
    predictions_for_plot.append(("Scikit-learn", sklearn_pred))
    historique = pd.DataFrame(loss_rows).rename(columns={"experiment": "essai", "hidden_units": "neurones_caches", "learning_rate": "taux_apprentissage", "epoch": "epoque", "train_binary_cross_entropy": "entropie_croisee_binaire_entrainement"})
    historique.to_csv(COST_DIR / "historique_cout_par_epoque.csv", index=False)
    # Figures coût et matrices de confusion.
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, losses in histories:
        ax.plot(np.arange(len(losses)), losses, label=label, linewidth=1.5)
    ax.set(xlabel="Époque", ylabel="Entropie croisée binaire (BCE)", title="Évolution du coût — MLP manuel")
    ax.grid(alpha=.25); ax.legend(ncol=2); fig.tight_layout()
    fig.savefig(COST_DIR / "courbes_cout.png", dpi=160); plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (label, pred) in zip(axes.flat, predictions_for_plot):
        cm = confusion_matrix(y_test, pred, labels=[0, 1])
        ax.imshow(cm, cmap="Blues")
        ax.set(title=label, xlabel="Prédit", ylabel="Réel", xticks=[0, 1], yticks=[0, 1])
        for (i, j), value in np.ndenumerate(cm): ax.text(j, i, str(value), ha="center", va="center")
    axes.flat[-1].axis("off")
    fig.suptitle("Matrices de confusion — test")
    fig.tight_layout(); fig.savefig(CONFUSION_DIR / "matrices_confusion.png", dpi=160); plt.close(fig)
    metriques = pd.DataFrame([{k: v for k, v in r.items() if k != "confusion_matrix"} for r in rows]).rename(columns={"model": "modele", "hidden_units": "neurones_caches", "learning_rate": "taux_apprentissage", "accuracy": "exactitude", "precision": "precision", "recall": "rappel", "f1": "score_f1", "error_rate": "taux_erreur", "train_seconds": "duree_entrainement_s", "epochs": "epoques", "train_loss_initial": "cout_initial", "train_loss_final": "cout_final", "convergence_warnings": "avertissements_convergence", "experiment": "essai"})
    metriques.to_csv(TABLE_DIR / "metriques_comparatives.csv", index=False)
    best = max((r for r in rows if r["model"] == "MLP manuel"), key=lambda r: r["f1"])
    payload = {"authors": [{"name": "Dyna Bezzaou", "student_number": "82608924"},
                           {"name": "Melissa Bali", "student_number": "82504825"}],
               "exploration": expl, "split": split, "epochs_manual": EPOCHS,
               "experiments": EXPERIMENTS, "results": rows, "best_manual_by_test_f1": best}
    (TABLE_DIR / "resultats.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    REPORT_PATH.write_text(make_report(expl, split, rows, best), encoding="utf-8")
    presentation_assets = {
        "distributions_variables.png": REPORT_FIGURES_DIR / "distributions_variables.png",
        "courbes_cout.png": COST_DIR / "courbes_cout.png",
        "matrices_confusion.png": CONFUSION_DIR / "matrices_confusion.png",
        "logo_paris8.png": REPORT_FIGURES_DIR / "logos-projets_projet-pedagogique.png",
    }
    for asset_name, source_path in presentation_assets.items():
        shutil.copy2(source_path, PRESENTATION_FIGURES_DIR / asset_name)
    print(f"Données : {expl['n_observations']} lignes, {expl['n_variables']} colonnes, {expl['missing_values']} valeurs manquantes")
    print(f"Partition : train={split['n_train']}, test={split['n_test']}")
    print(pd.DataFrame([{k: r[k] for k in ('model','hidden_units','learning_rate','accuracy','precision','recall','f1','error_rate','train_seconds')} for r in rows]).to_string(index=False))
    print(f"\nRapport : {REPORT_PATH}")
    print(f"Livrables organisés dans : {ROOT}")


if __name__ == "__main__":
    main()
