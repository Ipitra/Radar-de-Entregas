# 📡 Radar de Entregas (`radar`)

![Python](https://img.shields.io/badge/Python-3.12+-blue?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![Interface](https://img.shields.io/badge/Interface-CLI%20%2F%20Terminal-4D4D4D?style=for-the-badge)
![Dados](https://img.shields.io/badge/Dados-CC0--1.0-brightgreen?style=for-the-badge)

Ferramenta de linha de comando em **Python** que, a cada lote de pedidos novos, coloca no topo da fila os pedidos com **maior risco de atraso**. Ela aprende com entregas já concluídas e ajuda a equipe a decidir qual pedido vale conferir primeiro.

---

## 🎯 Contexto do Problema
Dois pedidos chegam ao mesmo tempo: um tem rota longa e prazo folgado; o outro percorre menos quilômetros, mas precisa chegar bem mais cedo. Se só dá para conferir um agora, qual olhar primeiro? O Radar responde com uma **probabilidade de atraso** para cada pedido e ordena a fila do maior para o menor risco.

---

## 🚀 Principais Funcionalidades

* **Entradas do modelo:** apenas as cinco características conhecidas na criação do pedido: `distance_km`, `promised_minutes`, `items`, `weather_alert` e `carrier`.
* **Preparação robusta (`radar_common.py`):**
  * distância em branco → mediana do treino + coluna indicando que estava em branco;
  * transportadora em branco → categoria `missing`;
  * transportadora → one-hot com `handle_unknown="ignore"`, então empresas que não apareceram no treino não causam erro.
* **Comparação de candidatos (`train_compare.py`):** regressão logística e Random Forest, contra uma referência que sempre prevê a classe mais frequente do treino. A escolha é pelo **F1 da classe atraso**, com precisão e recall também calculados.
* **Divisão honesta dos dados:** 60% treino, 20% validação e 20% teste, por pedido, estratificada, com semente `42`. Preparação e modelos são ajustados só no treino, e só o candidato escolhido é avaliado no teste.
* **Fila de risco (`query.py`):** para cada pedido mostra o ID, a probabilidade da classe 1 (atraso) e o alerta da decisão padrão do modelo. A coluna da classe 1 é conferida em `model.classes_`.

---

## 📂 Estrutura do Repositório

* `radar_common.py` — leitura dos CSVs e preparação dos dados
* `train_compare.py` — divisão, comparação, escolha, teste final e modelo salvo
* `query.py` — consulta de um lote e geração da fila
* `data/deliveries_mixed.csv` — histórico de 600 entregas concluídas
* `examples/new_orders.csv` — lote pequeno para experimentar
* `examples/new_orders_shorter_deadline.csv` — o mesmo lote, com o prazo do pedido 8102 reduzido
* `requirements.txt` — dependências e versões

---

## ⚙️ Instalação

Requer Python 3.12 ou superior.

```bash
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## ▶️ Como Usar

**1. Treinar e comparar os candidatos** (gera o modelo em `results/`):

```bash
python train_compare.py
```

Os resultados ficam em `results/validation_comparison.csv` e `results/test_metrics.csv`.

**2. Consultar um lote** com o CSV de exemplo:

```bash
python query.py examples/new_orders.csv
```

A fila aparece no terminal e é salva em `results/queue.csv` (use `--output` para outro caminho).

**3. Experimento sugerido:** consulte também o mesmo lote com um prazo menor e compare risco, alerta e posição do pedido 8102:

```bash
python query.py examples/new_orders_shorter_deadline.csv
```

O risco sobe (de 7% para 14% na versão que gerei) e o alerta continua igual: o risco pode mudar sem que o alerta mude.

---

## 📄 Formatos de Arquivo

### Lote de consulta (`examples/new_orders.csv`)
CSV com cabeçalho e **sem** `late_delivery`. Distância e transportadora podem ficar em branco, e cada `id` deve aparecer uma única vez:

```text
id,distance_km,promised_minutes,items,weather_alert,carrier
8101,16,90,2,0,Transportadora A
8102,6,40,1,0,Transportadora A
8103,,45,5,1,north
```

### Fila de saída (`results/queue.csv`)

| Coluna | Significado |
|---|---|
| `id` | Identificador do pedido |
| `late_risk` | Probabilidade da classe 1 (atraso). Ordena toda a fila, do maior para o menor, inclusive pedidos sem alerta |
| `alert` | `1` se o modelo, pela decisão padrão, prevê atraso; `0` caso contrário |

> 💡 O alerta é só a decisão padrão do modelo, sem outro limiar. Por isso o risco pode mudar sem que o alerta mude.

---

## 📊 Resultados (semente 42)

| Conjunto | Modelo | F1 | Precisão | Recall |
|---|---|---|---|---|
| Validação | Referência (classe mais frequente) | 0,000 | 0,000 | 0,000 |
| Validação | Regressão logística | 0,353 | 0,429 | 0,300 |
| Validação | Random Forest | 0,286 | 0,500 | 0,200 |
| Teste | Regressão logística (escolhida) | 0,489 | 0,733 | 0,367 |

O modelo é conservador: acerta a maior parte dos alertas que dispara, mas deixa passar vários atrasos. Os números descrevem este conjunto sintético, não entregas reais.

---

## 📚 Dados

* **Fonte:** histórico sintético de 600 pedidos produzido pela Neps.
* **Licença:** [CC0-1.0](https://creativecommons.org/publicdomain/zero/1.0/).
* **Download:** *(inserir aqui o link de download informado no enunciado do projeto)*. Uma cópia está em `data/deliveries_mixed.csv`.
