# Projeto C318 — Crédito Consciente

Aplicação de avaliação e predição de risco de inadimplência em cartão de crédito, utilizando a base **UCI Credit Card Default**, Scikit-Learn, FastAPI e uma interface web estática.

## Estrutura

```text
Projeto_C318-main/
├── data/UCI_Credit_Card.csv
├── backend/
│   ├── main.py                       # API: só carrega o artefato (não treina)
│   ├── analise_e_modelagem_c318.py   # Script de treino (EDA, CV, GridSearchCV, corte, teste)
│   ├── modelo_credito.joblib         # Gerado pelo script de treino
│   ├── ARTEFATO_MODELO.md            # Especificação do artefato
│   ├── requirements*.txt             # Dependências com versões fixas
│   └── tests/                        # Testes automatizados (pytest)
├── frontend/
│   ├── index.html                    # Interface web
│   ├── app.js                        # Formatação e textos montados com os dados da API
│   └── tests/                        # Testes do front-end (node --test)
├── notebooks/analise_e_modelagem_c318.ipynb
├── resultados/                       # Tabelas e gráficos gerados pelo script de treino
├── docs/                             # Documentação por etapa do escopo da disciplina
└── documentacaoTécnica.md            # Documentação técnica e metodológica
```

## Variáveis utilizadas

O modelo utiliza 20 variáveis preditoras relacionadas ao limite de crédito, escolaridade, histórico de pagamentos, valores das faturas e pagamentos realizados. **Sexo (`SEX`), idade (`AGE`) e estado civil (`MARRIAGE`) não são utilizados** pelo modelo: o pipeline descarta essas colunas. A retirada custou apenas $0,0012$ de ROC-AUC na validação cruzada (`resultados/sensiveis_com_vs_sem.csv`). A escolaridade (`EDUCATION`) permanece como variável categórica.

## Executar localmente

Requisitos: Python 3.13 ou 3.14 e o arquivo `data/UCI_Credit_Card.csv`. A versão do `scikit-learn` precisa ser a fixada em `backend/requirements.txt` (1.9.1): o artefato `.joblib` não carrega em outras versões.

```bash
# na raiz do repositório
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r backend/requirements-dev.txt   # API + script de treino + testes
python -m uvicorn main:app --app-dir backend --reload
```

A API **apenas carrega** o artefato `backend/modelo_credito.joblib` gerado pelo script de treino; ela não treina modelos. Se o artefato estiver ausente ou inválido, a API inicia sem modelo e responde com erro `503` nas rotas que dependem dele. **Não existe simulador sintético/local como alternativa.**

Para gerar o artefato e a pasta `resultados/` de novo (leva alguns minutos):

```bash
python backend/analise_e_modelagem_c318.py
```

Abra `frontend/index.html` no navegador (ou sirva a pasta com `python -m http.server 5500 --directory frontend`) e informe a URL da API (por padrão `http://127.0.0.1:8000`). A interface só apresenta predições e métricas quando consegue consultar a API.

## Rotas da API

| Método | Rota | Descrição |
|---|---|---|
| GET | `/` | Estado da API e disponibilidade do modelo |
| POST | `/predict` | Predição com a Random Forest treinada na base UCI |
| GET | `/metrics` | Métricas no conjunto de teste, matriz de confusão, ROC-AUC, PR-AUC e corte de decisão |
| GET | `/comparacao-modelos` | Comparação dos modelos na validação cruzada (só treino), com os hiperparâmetros do GridSearchCV |
| GET | `/dataset-check` | Diagnóstico do CSV, variáveis utilizadas e variáveis excluídas |
| GET | `/docs` | Documentação Swagger interativa |

### Como o modelo é escolhido e avaliado

1. Separação estratificada treino (80%) e teste (20%) antes de qualquer análise. O teste é usado **uma única vez**, no final.
2. Cinco modelos comparados por **validação cruzada em 5 folds, só no treino**, com hiperparâmetros escolhidos pelo **`GridSearchCV`**:
   1. Chute (referência: sempre "vai pagar");
   2. Regressão Logística com pesos balanceados;
   3. K-Nearest Neighbors (K-NN);
   4. Árvore de Decisão com pesos balanceados;
   5. Random Forest com pesos balanceados (vencedor em ROC-AUC, PR-AUC e F1).
3. Ponto de corte ($0,50$) escolhido pelo menor custo dos erros, supondo que um calote não previsto custa 3 vezes mais que abordar um bom pagador (previsões *out-of-fold* do treino).
4. Importância dos atributos por permutação e avaliação final no teste.

Os valores exibidos na interface são obtidos em tempo real das rotas `/metrics` e `/comparacao-modelos`, não de números fixos no HTML.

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

Os campos dos meses anteriores (`PAY_2` a `PAY_6`, `BILL_AMT2` a `BILL_AMT6` e `PAY_AMT2` a `PAY_AMT6`) são opcionais. Quando omitidos, a API aplica o preenchimento definido no código e informa os campos estimados em `campos_preenchidos_automaticamente` e `aviso`. `SEX`, `AGE` e `MARRIAGE` também são opcionais, porque o modelo não os usa.

## Scripts de análise

`backend/analise_e_modelagem_c318.py` contém o fluxo completo: análise exploratória (só no treino), validação cruzada, `GridSearchCV`, comparação com e sem atributos sensíveis, escolha do corte pelo custo, avaliação única no teste, importância dos atributos e exportação do artefato. O notebook `notebooks/analise_e_modelagem_c318.ipynb` traz o mesmo fluxo executado, com as saídas.

## Testes

```bash
# Back-end, pipeline de ML e verificações estáticas do front-end
python -m pytest -c backend/pytest.ini backend/tests

# Lógica do front-end (requer Node.js)
node --test frontend/tests/app.test.js
```

## Documentação

* [01. Contexto e Perguntas de Negócio](docs/01_contexto_e_perguntas_de_negocio.md)
* [02. Coleta, Dados e Modelagem](docs/02_coleta_dados_e_modelagem.md)
* [03. Resultados (Técnico e Negócio)](docs/03_resultados_tecnicos_e_negocio.md)
* [04. Limitações e Próximos Passos](docs/04_limitacoes_e_proximos_passos.md)
* [Documentação Técnica e Metodológica](documentacaoTécnica.md)
* [Artefato do Modelo](backend/ARTEFATO_MODELO.md)
