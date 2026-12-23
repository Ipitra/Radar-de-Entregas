"""Gera a fila de risco para um lote de pedidos novos.

Uso: python query.py [new_orders.csv] [--output queue.csv]
"""
import argparse
import sys

import joblib
import numpy as np
import pandas as pd

from radar_common import (EXAMPLE_ORDERS_PATH, FEATURES, MODEL_PATH, QUEUE_PATH,
                          load_orders)


def build_queue(model, orders):
    # Confere qual coluna de predict_proba corresponde à classe 1 (atraso).
    late_col = int(np.where(model.classes_ == 1)[0][0])
    risk = model.predict_proba(orders[FEATURES])[:, late_col]
    alert = model.predict(orders[FEATURES])  # decisão padrão do modelo
    queue = pd.DataFrame({"id": orders["id"], "late_risk": risk,
                          "alert": alert.astype(int)})
    # Maior risco primeiro; empate resolvido pelo id para a ordem ser estável.
    return queue.sort_values(["late_risk", "id"], ascending=[False, True],
                             kind="mergesort").reset_index(drop=True)


def main():
    parser = argparse.ArgumentParser(description="Fila de risco de atraso.")
    parser.add_argument("orders_csv", nargs="?", default=str(EXAMPLE_ORDERS_PATH),
                        help="CSV com id e as cinco características "
                             "(padrão: new_orders.csv)")
    parser.add_argument("--output", default=str(QUEUE_PATH),
                        help="onde salvar a fila (padrão: queue.csv)")
    args = parser.parse_args()

    if not MODEL_PATH.exists():
        sys.exit("Modelo não encontrado. Rode antes: python train_compare.py")
    orders = load_orders(args.orders_csv)
    if orders["id"].duplicated().any():
        sys.exit("O lote tem ids repetidos; cada pedido deve aparecer uma vez.")

    queue = build_queue(joblib.load(MODEL_PATH), orders)
    queue.to_csv(args.output, index=False)

    print(f"{'Pedido':<8}{'Risco de atraso':>17}  Alerta")
    for r in queue.itertuples():
        print(f"{r.id:<8}{r.late_risk:>16.0%}   {'Sim' if r.alert else 'Não'}")
    print(f"\nFila salva em {args.output}")


if __name__ == "__main__":
    main()
