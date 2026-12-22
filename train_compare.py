"""Compara os candidatos na validação, avalia o escolhido no teste e salva o modelo.

Uso: python train_compare.py
"""
import joblib
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from radar_common import (FEATURES, HISTORY_PATH, MODEL_PATH, RESULTS_DIR, SEED,
                          TARGET, build_preprocessor, load_orders)

# Candidatos (ambos devolvem classe e probabilidade).
CANDIDATES = {
    "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
    "random_forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=SEED, n_jobs=-1),
}


def metrics(y_true, y_pred):
    return {
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
    }


def main():
    df = load_orders(HISTORY_PATH, with_target=True)
    X, y = df[FEATURES], df[TARGET]

    # 60% treino, 20% validação, 20% teste; divisão por pedido, estratificada.
    X_rest, X_test, y_rest, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=SEED)
    X_train, X_val, y_train, y_val = train_test_split(
        X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=SEED)
    print(f"treino={len(X_train)} validação={len(X_val)} teste={len(X_test)}")

    # Referência: sempre prevê a classe mais frequente do treino.
    baseline = Pipeline([("prep", build_preprocessor()),
                         ("model", DummyClassifier(strategy="most_frequent"))])
    baseline.fit(X_train, y_train)
    rows = [{"model": "baseline_most_frequent",
             **metrics(y_val, baseline.predict(X_val))}]

    fitted = {}
    for name, estimator in CANDIDATES.items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        rows.append({"model": name, **metrics(y_val, pipe.predict(X_val))})

    comparison = pd.DataFrame(rows)
    print("\nValidação (decisão padrão, classe 1 = atraso):")
    print(comparison.round(3).to_string(index=False))

    # Escolha pelo F1 da classe atraso, só entre os candidatos.
    cand = comparison[comparison["model"].isin(CANDIDATES)]
    best_name = cand.loc[cand["f1"].idxmax(), "model"]
    best = fitted[best_name]
    print(f"\nEscolhido: {best_name}")

    # Teste: só o escolhido, com o ajuste feito no treino.
    pred_test = best.predict(X_test)
    test_metrics = {"model": best_name, **metrics(y_test, pred_test)}
    print("\nTeste:")
    print(pd.DataFrame([test_metrics]).round(3).to_string(index=False))
    tn, fp, fn, tp = confusion_matrix(y_test, pred_test, labels=[0, 1]).ravel()
    print(f"Matriz de confusão no teste: VN={tn} FP={fp} FN={fn} VP={tp}")

    RESULTS_DIR.mkdir(exist_ok=True)
    comparison.to_csv(RESULTS_DIR / "validation_comparison.csv", index=False)
    pd.DataFrame([test_metrics]).to_csv(RESULTS_DIR / "test_metrics.csv", index=False)
    joblib.dump(best, MODEL_PATH)
    print(f"\nModelo salvo em {MODEL_PATH}")


if __name__ == "__main__":
    main()
