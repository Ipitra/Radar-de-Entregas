"""Funções compartilhadas do Radar de Entregas: leitura, preparação e caminhos."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
HISTORY_PATH = ROOT / "data" / "deliveries_mixed.csv"
MODEL_PATH = ROOT / "results" / "radar_model.joblib"
RESULTS_DIR = ROOT / "results"

SEED = 42  # semente usada em divisões e modelos

# As cinco únicas entradas do modelo (conhecidas na criação do pedido).
NUMERIC_FEATURES = ["promised_minutes", "items", "weather_alert"]
DISTANCE = "distance_km"
CARRIER = "carrier"
FEATURES = [DISTANCE, "promised_minutes", "items", "weather_alert", CARRIER]
TARGET = "late_delivery"


def load_orders(path, with_target=False):
    """Lê um CSV de pedidos. Distância ou transportadora em branco viram NaN."""
    df = pd.read_csv(path, dtype={CARRIER: object})
    required = ["id"] + FEATURES + ([TARGET] if with_target else [])
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes em {path}: {missing}")
    df[DISTANCE] = pd.to_numeric(df[DISTANCE], errors="coerce")
    carrier = df[CARRIER].astype(object).where(df[CARRIER].notna(), "")
    carrier = carrier.map(lambda v: str(v).strip())
    df[CARRIER] = carrier.mask(carrier == "", np.nan).astype(object)
    return df


def build_preprocessor():
    """Preparação aprendida só no treino.

    - distância: mediana para brancos + indicador de "estava em branco";
    - transportadora: branco vira a categoria 'missing'; one-hot com
      handle_unknown='ignore', então transportadoras novas viram zeros
      em todas as colunas, sem erro.
    """
    distance = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    carrier = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("distance", distance, [DISTANCE]),
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("carrier", carrier, [CARRIER]),
    ])
