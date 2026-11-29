# Projeto C318 — Crédito Consciente

Aplicação de avaliação e predição de risco de inadimplência em cartão de crédito, utilizando a base **UCI Credit Card Default**, Scikit-Learn, FastAPI e uma interface web estática.

## Estrutura

```text
Projeto_C318-main/
├── data/UCI_Credit_Card.csv
├── backend/
│   ├── main.py
│   ├── analise_e_modelagem_c318.py
│   └── modelo_credito.joblib   # Gerado ao iniciar a API
└── frontend/index.html
```

## Variáveis utilizadas

O modelo utiliza 20 variáveis preditoras relacionadas ao limite de crédito, escolaridade, histórico de pagamentos, valores das faturas e pagamentos realizados. **Sexo (`SEX`), idade (`AGE`) e estado civil (`MARRIAGE`) não são utilizados** na preparação, treinamento ou inferência. A escolaridade (`EDUCATION`) permanece como variável categórica.

## Executar localmente

Requisitos: Python 3.10+ e o arquivo `data/UCI_Credit_Card.csv`.

```bash
cd backend
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install fastapi uvicorn scikit-learn pandas numpy joblib pydantic
uvicorn main:app --reload
```

Na inicialização, a API divide os dados em treino (80%) e teste (20%), com estratificação, treina e avalia cinco algoritmos e salva a Random Forest como modelo de inferência em `modelo_credito.joblib`. O processo leva alguns segundos. Se o CSV não estiver disponível, a API inicia sem modelo e responde com erro `503` nas rotas que dependem dele. **Não existe simulador sintético/local como alternativa.**

Abra `frontend/index.html` no navegador e informe a URL da API (por padrão `http://127.0.0.1:8000`). A interface só apresenta predições e métricas quando consegue consultar a API.

## Rotas da API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/` | Estado da API e disponibilidade do modelo |
| POST | `/predict` | Predição com a Random Forest treinada na base UCI |
| GET | `/metrics` | Métricas da Random Forest, matriz de confusão e ROC-AUC |
| GET | `/model-comparison` | Comparação dos cinco algoritmos no mesmo conjunto de teste |
| GET | `/dataset-check` | Diagnóstico do CSV, variáveis utilizadas e variáveis excluídas |
| GET | `/docs` | Documentação Swagger interativa |

### Modelos avaliados

1. Regressão Logística com pesos balanceados;
2. K-Nearest Neighbors (K-NN);
3. Random Forest com pesos balanceados;
4. Árvore de Decisão com pesos balanceados;
5. Gradient Boosting.

A comparação apresenta Acurácia, Precisão, Recall, F1-Score e ROC-AUC. A Random Forest é utilizada pela rota `/predict`. Os valores exibidos na interface são obtidos em tempo real das rotas `/metrics` e `/model-comparison`, não de números fixos no HTML.

### Exemplo de requisição para `/predict`

```json
{
  "LIMIT_BAL": 150000,
  "EDUCATION": 1,
  "PAY_0": -1,
  "BILL_AMT1": 12000,
  "PAY_AMT1": 12000
}
```

Os campos dos meses anteriores (`PAY_2` a `PAY_6`, `BILL_AMT2` a `BILL_AMT6` e `PAY_AMT2` a `PAY_AMT6`) são opcionais. Quando omitidos, a API aplica o preenchimento definido no código.

## Scripts de análise

`backend/analise_e_modelagem_c318.py` contém o fluxo de análise, divisão treino/teste, treinamento dos cinco algoritmos, métricas e exportação do artefato. Execute a partir da pasta `backend` após instalar também as dependências de visualização (`matplotlib` e `seaborn`).
