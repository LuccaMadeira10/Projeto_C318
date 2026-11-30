# Crédito Consciente — C318
## Documentação Técnica e Metodológica

**Projeto:** Crédito Consciente — Predição de Inadimplência em Cartão de Crédito  
**Disciplina:** C318 — Fundamentos de Machine Learning  
**Instituição:** Inatel  
**Tecnologias:** Python, Pandas, NumPy, Scikit-Learn, FastAPI, Joblib, HTML, CSS e JavaScript.

---

# 1. Introdução

O projeto Crédito Consciente tem como objetivo desenvolver uma solução baseada em Machine Learning para identificar clientes com maior probabilidade de entrar em inadimplência no pagamento de suas faturas de cartão de crédito.

A proposta consiste em utilizar informações financeiras e históricas de pagamento para treinar algoritmos de classificação capazes de identificar padrões associados à inadimplência.

Além do treinamento e da avaliação dos modelos, o projeto disponibiliza uma aplicação web que permite realizar predições individuais, visualizar métricas de desempenho, comparar diferentes algoritmos e compreender as etapas de preparação dos dados.

O sistema foi desenvolvido com uma arquitetura dividida em três componentes:

- **Base de dados:** fornece os registros históricos utilizados no treinamento e na avaliação.
- **Backend:** o script de treino processa os dados, compara, ajusta e avalia os modelos e exporta o artefato; a API carrega esse artefato e realiza as predições.
- **Frontend:** apresenta os resultados, métricas, comparações e permite a interação com o modelo.

O objetivo não é apenas construir um classificador com boa precisão, mas também compreender quais características financeiras estão associadas ao risco de inadimplência e avaliar as limitações das previsões automatizadas.

# 2. Definição do problema

## 2.1. Problema a ser resolvido

Instituições financeiras precisam avaliar continuamente o risco associado à concessão e manutenção de crédito.

Um dos principais desafios é identificar clientes que apresentam maior probabilidade de não realizar os pagamentos de suas faturas.

Uma avaliação inadequada pode gerar dois tipos importantes de problemas:

- **Falso negativo:** um cliente que efetivamente entrará em inadimplência é classificado como adimplente.
- **Falso positivo:** um cliente que permanecerá adimplente é classificado como inadimplente.

Esses erros possuem consequências diferentes. O primeiro pode representar perdas financeiras para a instituição, enquanto o segundo pode resultar em restrições ou avaliações desnecessárias para clientes que possuem condições de pagamento.

Dessa forma, o projeto procura desenvolver um modelo capaz de identificar padrões financeiros associados à inadimplência, buscando um equilíbrio entre a identificação dos clientes de risco e a quantidade de classificações incorretas.

## 2.2. Formulação como problema de Machine Learning

O problema foi definido como uma tarefa de **classificação binária supervisionada**.

Isso significa que o algoritmo aprende utilizando registros históricos que já possuem uma classificação conhecida.

A variável-alvo utilizada é:

`default.payment.next.month`

Ela representa a ocorrência ou não de inadimplência no mês seguinte.

| Valor | Significado |
|---|---|
| 0 | Cliente não apresentou inadimplência no mês seguinte |
| 1 | Cliente apresentou inadimplência no mês seguinte |

Durante o treinamento, os algoritmos recebem informações financeiras dos clientes e aprendem a identificar padrões relacionados a essas duas classes.

Após o treinamento, o modelo pode receber um novo conjunto de informações financeiras e estimar a probabilidade de inadimplência.

## 2.3. Objetivo da solução

Os principais objetivos são:

1. Identificar padrões associados à inadimplência.
2. Comparar diferentes algoritmos de classificação.
3. Avaliar o desempenho dos modelos utilizando métricas apropriadas.
4. Selecionar um algoritmo para realizar as predições.
5. Disponibilizar os resultados por meio de uma API.
6. Apresentar os resultados em uma interface web interativa.
7. Investigar a influência das variáveis financeiras e as limitações das decisões automatizadas.

# 3. Base de dados

## 3.1. Origem dos dados

O projeto utiliza a base **UCI Credit Card Default**, disponibilizada pelo repositório UCI Machine Learning Repository.

A base contém informações históricas de 30.000 clientes de cartão de crédito, incluindo características financeiras, limites de crédito, histórico de pagamentos, valores das faturas e pagamentos realizados.

O arquivo utilizado no projeto é:

`data/UCI_Credit_Card.csv`

A base possui registros que permitem relacionar o comportamento financeiro dos clientes com a ocorrência de inadimplência no mês seguinte.

## 3.2. Organização das variáveis

As informações podem ser organizadas em quatro grupos principais.

### A. Limite de crédito

| Variável | Descrição |
|---|---|
| LIMIT_BAL | Valor do limite de crédito concedido ao cliente |

Essa variável representa o limite disponibilizado pela instituição financeira.

### B. Escolaridade

| Variável | Descrição |
|---|---|
| EDUCATION | Nível de escolaridade do cliente |

A escolaridade permanece no modelo como uma variável categórica.

Os códigos 0, 5 e 6 são agrupados na categoria 4, correspondente a outros níveis de escolaridade.

### C. Histórico de pagamentos

| Variável | Descrição |
|---|---|
| PAY_0 | Status de pagamento mais recente |
| PAY_2 | Status de pagamento de dois meses atrás |
| PAY_3 | Status de pagamento de três meses atrás |
| PAY_4 | Status de pagamento de quatro meses atrás |
| PAY_5 | Status de pagamento de cinco meses atrás |
| PAY_6 | Status de pagamento de seis meses atrás |

Essas variáveis representam o comportamento de pagamento do cliente ao longo dos últimos meses.

Os códigos indicam diferentes situações:

| Código | Interpretação |
|---|---|
| -2 | Sem consumo |
| -1 | Pagamento devidamente realizado |
| 0 | Uso de crédito rotativo |
| 1 | Atraso de um mês |
| 2 | Atraso de dois meses |
| 3 ou superior | Atrasos maiores |

O histórico de pagamentos é especialmente importante porque permite identificar comportamentos recorrentes associados ao risco de inadimplência.

### D. Valores de faturas e pagamentos

| Variáveis | Descrição |
|---|---|
| BILL_AMT1 até BILL_AMT6 | Valores das faturas dos últimos seis períodos |
| PAY_AMT1 até PAY_AMT6 | Valores pagos nos últimos seis períodos |

Essas informações permitem analisar a relação entre os valores cobrados, os pagamentos realizados e o comportamento financeiro dos clientes.

## 3.3. Variáveis excluídas

O projeto deliberadamente não utiliza três características demográficas presentes na base original:

- `SEX`: sexo.
- `AGE`: idade.
- `MARRIAGE`: estado civil.

A decisão foi tomada considerando a preocupação com a utilização de características pessoais em modelos de avaliação de risco de crédito.

A intenção é priorizar informações diretamente relacionadas ao comportamento financeiro, evitando que características demográficas sejam utilizadas diretamente na classificação.

### Justificativa técnica

O script de treino compara, com validação cruzada pareada por fold (apenas no treino), a Random Forest com e sem essas variáveis. A retirada reduz a ROC-AUC em média 0,0012 (± 0,0009 entre os folds), de 0,7857 para 0,7845, e o recall até sobe de 61,80% para 62,06% (`resultados/sensiveis_com_vs_sem.csv`). Refazendo o `GridSearchCV` sem essas colunas, os hiperparâmetros ótimos não mudam.

Essa diferença é relativamente pequena e sugere que a exclusão das variáveis pode ser realizada sem uma perda expressiva de capacidade discriminatória. A decisão é configurável no topo do script (`USAR_ATRIBUTOS_SENSIVEIS`).

### Justificativa ética

Características demográficas podem apresentar correlações estatísticas com o comportamento de crédito, mas sua utilização pode introduzir ou reforçar tratamentos desiguais entre grupos de pessoas.

Ao retirar sexo, idade e estado civil, o projeto procura reduzir a influência direta dessas características nas decisões do algoritmo.

Entretanto, essa exclusão não garante a ausência de vieses. Outras variáveis podem apresentar correlações indiretas com características demográficas.

Por esse motivo, a avaliação de equidade deve ser considerada uma etapa complementar importante.

**Resultado:** o modelo utiliza 20 variáveis preditoras, sendo 19 numéricas e uma categórica.

# 4. Análise exploratória de dados (EDA)

Antes do treinamento dos algoritmos, é necessário compreender a estrutura dos dados e investigar possíveis padrões relacionados à inadimplência.

Essa etapa é conhecida como Análise Exploratória de Dados (Exploratory Data Analysis — EDA).

O script `analise_e_modelagem_c318.py` realiza a análise exploratória **apenas no conjunto de treino** (24.000 clientes). As análises principais são:

## 4.1. Distribuição das classes

A primeira análise investiga a distribuição entre clientes adimplentes e inadimplentes.

A base apresenta aproximadamente:

- 77,88% de clientes sem inadimplência.
- 22,12% de clientes com inadimplência.

Essa diferença caracteriza um problema de desbalanceamento de classes.

O desbalanceamento é importante porque alguns algoritmos podem apresentar preferência pela classe majoritária, classificando muitos clientes como adimplentes e deixando de identificar parte dos inadimplentes.

Por exemplo, um classificador que sempre prevê a classe majoritária poderia alcançar uma acurácia aparentemente elevada, mas não seria útil para identificar clientes de risco.

Por isso, a avaliação não deve considerar somente a acurácia.

## 4.2. Relação entre PAY_0 e inadimplência

A segunda análise investiga a relação entre o status de pagamento mais recente e a ocorrência de inadimplência no mês seguinte.

O objetivo é identificar se clientes que apresentam atrasos recentes também apresentam maior frequência de inadimplência futura.

Essa investigação permite compreender a importância do histórico de pagamentos para a previsão.

Uma hipótese importante é que atrasos recentes podem representar sinais de deterioração do comportamento financeiro.

Entretanto, a relação observada é estatística e não deve ser interpretada como uma garantia de que todo cliente com atraso ficará inadimplente.

## 4.3. Relação entre limite de crédito e inadimplência

A terceira análise compara a distribuição dos limites de crédito entre clientes adimplentes e inadimplentes.

O objetivo é investigar se existem diferenças relevantes nos limites concedidos aos dois grupos.

Essa análise utiliza um gráfico de distribuição, permitindo observar diferenças entre medianas, dispersões e possíveis valores extremos.

É importante lembrar que uma diferença entre grupos não demonstra causalidade.

Um limite de crédito maior ou menor não determina isoladamente a ocorrência de inadimplência.

## 4.4. Gráficos gerados

O script salva os gráficos na pasta `resultados/`:

- `eda_resumo.png`: distribuição das classes, relação entre PAY_0 e inadimplência e comparação dos limites de crédito.
- `eda_status_pagamento.png`: taxa de inadimplência por status de pagamento.
- `eda_uso_limite.png`: taxa de inadimplência por uso do limite (fatura / limite).
- `eda_correlacao.png`: correlação entre as variáveis numéricas.
- `comparacao_modelos_cv.png`, `curva_cortes.png`, `matriz_confusao_final.png` e `importancia_atributos.png`: resultados da modelagem.

Essas visualizações ajudam a interpretar os dados e os resultados dos algoritmos.

# 5. Preparação dos dados e Pipeline

A preparação dos dados é uma etapa essencial para garantir que os algoritmos recebam informações em formatos adequados.

O projeto utiliza recursos do Scikit-Learn, especialmente:

- `Pipeline`
- `ColumnTransformer`
- `StandardScaler`
- `OneHotEncoder`

A utilização dessas ferramentas permite organizar o pré-processamento e o treinamento em um único fluxo.

## 5.1. Separação entre treinamento e teste

A base possui 30.000 registros.

O projeto utiliza a seguinte divisão:

| Conjunto | Percentual | Registros |
|---|---:|---:|
| Treinamento | 80% | 24.000 |
| Teste | 20% | 6.000 |
| Total | 100% | 30.000 |

A separação é realizada utilizando:

`train_test_split()`

Com os seguintes parâmetros:

- `test_size=0.20`
- `random_state=42`
- `stratify=y`

O parâmetro `stratify=y` mantém aproximadamente a mesma proporção de clientes adimplentes e inadimplentes nos dois conjuntos.

O `random_state=42` permite reproduzir a mesma divisão dos dados em execuções posteriores, desde que a base e o ambiente sejam equivalentes.

### Por que separar os dados antes do treinamento?

O conjunto de teste representa dados que o modelo não utiliza durante o ajuste.

Isso permite avaliar sua capacidade de generalização, ou seja, sua capacidade de classificar registros que não participaram do treinamento.

Se os dados de teste forem utilizados durante o treinamento, a avaliação pode ficar artificialmente otimista.

Esse problema está relacionado ao conceito de *Data Leakage*.

## 5.2. Padronização das variáveis numéricas

O projeto utiliza `StandardScaler` para padronizar as variáveis numéricas.

A padronização transforma os valores para uma escala baseada na média e no desvio padrão dos dados utilizados no ajuste.

A transformação é importante porque as variáveis possuem escalas muito diferentes.

Por exemplo:

- Limite de crédito: pode apresentar valores elevados.
- Status de pagamento: utiliza códigos numéricos pequenos.
- Valores das faturas: podem apresentar grandes diferenças de magnitude.

Sem padronização, algoritmos baseados em distância ou modelos sensíveis à escala podem atribuir influência desproporcional a determinadas variáveis.

O `StandardScaler` é ajustado dentro do Pipeline, utilizando apenas os dados de treinamento.

Durante a avaliação e a inferência, os mesmos parâmetros aprendidos no treinamento são reutilizados.

## 5.3. Codificação da variável categórica

A variável `EDUCATION` é categórica e não deve ser interpretada simplesmente como uma escala numérica contínua.

Para isso, o projeto utiliza `OneHotEncoder`.

Essa técnica transforma as categorias em representações binárias independentes.

Além disso, é utilizado:

`handle_unknown="ignore"`

Isso permite lidar com categorias não observadas durante o treinamento sem interromper a execução do Pipeline.

## 5.4. Estrutura do Pipeline

O fluxo de processamento pode ser representado da seguinte maneira:

**Dados financeiros**
↓
**ColumnTransformer**
↓
**StandardScaler nas variáveis numéricas**
↓
**OneHotEncoder na variável EDUCATION**
↓
**Classificador**
↓
**Predição e probabilidade estimada**

O principal benefício é garantir que o mesmo pré-processamento seja aplicado durante o treinamento e nas novas predições.

Isso reduz inconsistências entre o ambiente de treinamento e o ambiente de utilização do modelo.

# 6. Seleção e comparação dos algoritmos

Para identificar uma abordagem adequada ao problema, foram comparados cinco modelos: um modelo de referência (Chute) e quatro algoritmos de classificação.

A escolha contempla diferentes estratégias de aprendizagem, permitindo comparar modelos lineares, métodos baseados em distância e algoritmos baseados em árvores.

Cada modelo parte de uma configuração inicial e tem seus hiperparâmetros escolhidos pelo `GridSearchCV`, com validação cruzada estratificada em 5 *folds* **somente no conjunto de treino** e a ROC-AUC como critério. As grades testadas e os melhores valores estão em `resultados/melhores_hiperparametros.json` e `resultados/grid_search_resultados.csv`.

## 6.1. Regressão Logística

**Categoria:** aprendizagem baseada em modelos.

A Regressão Logística é um algoritmo utilizado em problemas de classificação binária.

Apesar do nome, trata-se de um modelo de classificação, não de regressão tradicional.

O algoritmo estima a probabilidade de ocorrência de uma classe utilizando uma função logística.

Sua principal característica é aprender uma fronteira de decisão linear no espaço das variáveis transformadas.

### Por que foi escolhida?

- É um modelo clássico para classificação binária.
- Possui interpretação relativamente simples.
- Serve como referência para comparar algoritmos mais complexos.
- Permite estimar probabilidades de classificação.

### Configuração utilizada

- `class_weight="balanced"`
- `max_iter=2000`
- `random_state=42`
- `GridSearchCV`: `C` ∈ {0,001; 0,01; 0,1; 1; 10} (melhor: `C=10`).

O parâmetro `class_weight="balanced"` ajusta os pesos das classes considerando sua frequência, ajudando a lidar com o desbalanceamento.

## 6.2. K-Nearest Neighbors (K-NN)

**Categoria:** aprendizagem baseada em instâncias.

O K-NN realiza classificações considerando a proximidade entre registros.

Quando recebe um novo cliente, o algoritmo identifica os exemplos mais próximos no conjunto de treinamento e utiliza suas classes para determinar a classificação.

No projeto, a configuração inicial foi:

- `n_neighbors=15`
- `weights="distance"`

Com essa configuração, o K-NN decorou o treino (ROC-AUC 1,000 no treino e 0,741 na validação cruzada). O `GridSearchCV` testou `n_neighbors` ∈ {35, 75, 151, 301} e `weights` ∈ {`uniform`, `distance`}; o melhor foi `n_neighbors=301` com `weights="uniform"`.

O parâmetro `n_neighbors` determina a quantidade de vizinhos considerados, e `weights="distance"` atribui maior influência aos vizinhos mais próximos. O `KNeighborsClassifier` não aceita `class_weight`, por isso é o único modelo sem ajuste de pesos das classes.

### Por que foi escolhido?

O K-NN permite investigar se clientes com comportamentos financeiros semelhantes também apresentam padrões semelhantes de inadimplência.

É um método interessante para comparação porque utiliza uma estratégia diferente da Regressão Logística e dos modelos baseados em árvores.

A padronização das variáveis é especialmente importante para esse algoritmo.

## 6.3. Random Forest

**Categoria:** aprendizagem baseada em modelos — ensemble.

A Random Forest é um algoritmo que combina diversas árvores de decisão para produzir uma classificação final.

Cada árvore é treinada utilizando subconjuntos dos dados e das variáveis, e o conjunto das árvores contribui para a decisão final.

Essa estratégia permite capturar relações não lineares e interações entre variáveis.

### Configuração utilizada

- Inicial: `n_estimators=120`, `max_depth=10`, `class_weight="balanced"`, `random_state=42`.
- `GridSearchCV`: `n_estimators` ∈ {200, 500}, `max_depth` ∈ {12, None}, `min_samples_leaf` ∈ {10, 20, 40}.
- Modelo final: `n_estimators=500`, `max_depth=None`, `min_samples_leaf=20`, `class_weight="balanced"`.

O parâmetro `n_estimators` determina a quantidade de árvores.

O parâmetro `max_depth` limita a profundidade das árvores, ajudando a controlar a complexidade do modelo.

O balanceamento de classes procura reduzir a influência desproporcional da classe majoritária.

### Por que foi escolhida?

A Random Forest é adequada para investigar padrões complexos em conjuntos de dados tabulares.

Ela permite trabalhar com diferentes tipos de relações entre variáveis e oferece mecanismos para investigar a importância dos atributos.

No projeto, venceu a comparação por validação cruzada (maior ROC-AUC, PR-AUC e F1) e foi selecionada como modelo utilizado para as predições da aplicação.

## 6.4. Árvore de Decisão

**Categoria:** aprendizagem baseada em modelos.

A Árvore de Decisão organiza as decisões em uma estrutura de perguntas e divisões sucessivas.

Cada divisão procura separar os registros de acordo com suas características, formando regiões que representam diferentes classes.

### Configuração utilizada

- Inicial: `class_weight="balanced"`, `random_state=42`, sem limite de profundidade. Assim, a árvore decorou o treino (ROC-AUC 1,000 no treino e 0,606 na validação cruzada).
- `GridSearchCV`: `max_depth` ∈ {4, 6, 8, None} e `min_samples_leaf` ∈ {50, 200, 500} (melhor: `max_depth=8`, `min_samples_leaf=500`).

### Por que foi escolhida?

É um algoritmo relativamente fácil de compreender e permite comparar uma única árvore com o conjunto de árvores utilizado pela Random Forest.

Essa comparação ajuda a investigar os benefícios de combinar múltiplos modelos em uma estrutura de ensemble.

## 6.5. Chute (modelo de referência)

**Categoria:** referência (*baseline*).

O Chute (`DummyClassifier(strategy="most_frequent")`) sempre prevê a classe majoritária: "o cliente vai pagar".

### Por que foi incluído?

Ele mostra o desempenho mínimo que qualquer modelo útil precisa superar. Como cerca de 78% dos clientes pagam em dia, o Chute tem acurácia alta, mas ROC-AUC de 0,500 e recall de 0%: não encontra nenhum inadimplente. Isso deixa claro por que a acurácia sozinha engana em uma base desbalanceada.

O Gradient Boosting (LightGBM, XGBoost) não foi avaliado neste ciclo e está listado como melhoria futura.

## 6.6. Resumo dos modelos

| Algoritmo | Estratégia | Característica principal |
|---|---|---|
| Chute | Referência | Sempre prevê a classe majoritária |
| Regressão Logística | Modelo linear | Fronteira de decisão linear |
| K-NN | Baseado em instâncias | Similaridade entre clientes |
| Árvore de Decisão | Árvore individual | Divisões sucessivas dos dados |
| Random Forest | Ensemble de árvores | Combinação de árvores de decisão |

A comparação permite avaliar diferentes estratégias sem depender de um único algoritmo.

# 7. Avaliação dos modelos

A avaliação acontece em duas etapas:

1. **Comparação dos modelos (só no treino):** validação cruzada estratificada em 5 *folds* (`StratifiedKFold(5, shuffle=True, random_state=42)`), antes e depois do `GridSearchCV`, com ROC-AUC, PR-AUC, Recall, Precisão e F1 (média e desvio-padrão entre os folds). Resultados em `resultados/comparacao_modelos_cv_inicial.csv` e `resultados/comparacao_modelos_cv.csv`.
2. **Avaliação final (teste, uma única vez):** depois de escolhidos o modelo, os hiperparâmetros e o corte, o modelo final é avaliado nos 6.000 clientes de teste. São calculadas Acurácia, Precisão, Recall, F1-Score, ROC-AUC, PR-AUC e a matriz de confusão (`resultados/avaliacao_teste.csv`).

O conjunto de teste não participa de nenhuma escolha. Um teste automatizado embaralha o conjunto de teste e confirma que o modelo vencedor, os hiperparâmetros e o corte continuam os mesmos.

## 7.1. Matriz de confusão

A matriz de confusão apresenta a quantidade de classificações corretas e incorretas.

| | Predito adimplente | Predito inadimplente |
|---|---|---|
| Real adimplente | Verdadeiro Negativo (VN) | Falso Positivo (FP) |
| Real inadimplente | Falso Negativo (FN) | Verdadeiro Positivo (VP) |

Os quatro resultados representam:

**Verdadeiro Positivo (VP):** cliente inadimplente corretamente identificado.

**Verdadeiro Negativo (VN):** cliente adimplente corretamente identificado.

**Falso Positivo (FP):** cliente adimplente classificado incorretamente como inadimplente.

**Falso Negativo (FN):** cliente inadimplente classificado incorretamente como adimplente.

No contexto do projeto, os falsos negativos merecem atenção especial porque representam clientes que apresentam risco, mas não foram identificados pelo modelo.

## 7.2. Acurácia

A acurácia representa a proporção de classificações corretas em relação ao total de registros.

Uma acurácia elevada indica que o modelo acertou uma quantidade significativa de classificações.

Entretanto, em bases desbalanceadas, essa métrica pode esconder dificuldades na identificação da classe minoritária.

Por isso, não deve ser utilizada isoladamente.

## 7.3. Precisão

A precisão responde à seguinte pergunta:

Dos clientes classificados como inadimplentes, quantos realmente eram inadimplentes?

Uma precisão elevada significa que o modelo apresenta menos falsos positivos em relação às suas previsões positivas.

## 7.4. Recall

O Recall, também chamado de sensibilidade, responde:

Dos clientes que realmente ficaram inadimplentes, quantos foram identificados pelo modelo?

Essa métrica é particularmente importante para o problema estudado.

Um Recall elevado indica que o modelo consegue identificar uma parcela maior dos clientes inadimplentes.

## 7.5. F1-Score

O F1-Score combina Precisão e Recall por meio da média harmônica.

É útil quando existe desbalanceamento entre as classes e quando se deseja equilibrar a identificação dos inadimplentes com a quantidade de falsos positivos.

Um F1-Score elevado indica um equilíbrio melhor entre essas duas métricas.

## 7.6. ROC-AUC

A ROC-AUC mede a capacidade do modelo de distinguir as duas classes considerando diferentes limiares de classificação.

Sua interpretação geral é:

| AUC | Interpretação aproximada |
|---|---|
| 0,50 | Desempenho equivalente ao acaso |
| 0,60–0,70 | Discriminação limitada |
| 0,70–0,80 | Discriminação razoável |
| 0,80–0,90 | Boa discriminação |
| Acima de 0,90 | Discriminação muito elevada |

Essas faixas são referências ilustrativas, não critérios universais de qualidade.

Uma AUC maior indica melhor capacidade de ordenação dos exemplos positivos em relação aos negativos, mas não garante probabilidades bem calibradas nem uma decisão adequada para qualquer aplicação.

## 7.7. Escolha do modelo final

O modelo final é o de maior ROC-AUC média na validação cruzada do treino, depois do `GridSearchCV`: a Random Forest (ROC-AUC 0,786 ± 0,005), que também teve a maior PR-AUC e o maior F1. A segunda colocada foi a Árvore de Decisão (0,765). O conjunto de teste não participa dessa escolha.

| Modelo | ROC-AUC | PR-AUC | Recall | Precisão | F1 |
|---|---:|---:|---:|---:|---:|
| Chute (referência) | 0,500 | 0,221 | 0,000 | 0,000 | 0,000 |
| Regressão Logística | 0,728 | 0,505 | 0,651 | 0,382 | 0,481 |
| KNN | 0,759 | 0,517 | 0,262 | 0,664 | 0,375 |
| Árvore de Decisão | 0,765 | 0,522 | 0,632 | 0,447 | 0,523 |
| **Random Forest** | **0,786** | **0,558** | **0,618** | **0,487** | **0,545** |

### Ponto de corte

A Random Forest devolve um escore entre 0 e 1. O corte que transforma esse escore em classe não foi fixado em 0,50 por padrão: ele foi escolhido pelo menor custo dos erros, `Custo = 3 · FN + 1 · FP`, supondo que deixar passar um calote custa 3 vezes mais que abordar um bom pagador. Os cortes de 0,10 a 0,90 (passo 0,05) foram avaliados com previsões *out-of-fold* do treino (`cross_val_predict`), sem usar o teste. O menor custo ficou em **0,50** (`resultados/limiar_custo.csv`). A sensibilidade a outras razões está em `resultados/limiar_sensibilidade_custo.csv`: com 5:1 o corte cairia para 0,40; com 10:1, para 0,25.

### Resultado no teste (usado uma única vez)

| Modelo | Corte | Acurácia | Precisão | Recall | F1 | ROC-AUC | PR-AUC | VP | VN | FP | FN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Chute | 0,50 | 77,88% | 0,00% | 0,00% | 0,000 | 0,500 | 0,221 | 0 | 4.673 | 0 | 1.327 |
| **Random Forest** | **0,50** | **76,80%** | **48,05%** | **60,29%** | **0,535** | **0,773** | **0,549** | **800** | **3.808** | **865** | **527** |

A análise detalhada para as equipes técnica e de negócio está em `docs/03_resultados_tecnicos_e_negocio.md`.

### Importância dos atributos

A importância por permutação (queda média da ROC-AUC no teste ao embaralhar cada variável, `resultados/importancia_atributos.csv`) mostra que o `PAY_0` (status do último mês) domina: 0,069, quase cinco vezes a segunda colocada, o `LIMIT_BAL` (0,014). Em seguida vêm `PAY_2`, `BILL_AMT1` e `PAY_3`. Variáveis antigas, como `BILL_AMT4` e `PAY_AMT5`, e a `EDUCATION` têm contribuição praticamente nula.

A aplicação permite consultar a comparação dos modelos pela rota `/comparacao-modelos`.

# 8. Treinamento e exportação do modelo

Após a avaliação, o script de treino armazena o Pipeline da Random Forest em um arquivo utilizando a biblioteca Joblib.

Arquivo gerado:

`backend/modelo_credito.joblib`

O artefato contém (especificação em `backend/ARTEFATO_MODELO.md`):

- Pipeline treinado.
- Métricas no conjunto de teste.
- Metadados: modelo, hiperparâmetros, corte de decisão, uso dos atributos sensíveis, versão do scikit-learn e data do treino.

Essa abordagem permite carregar o modelo posteriormente sem precisar executar novamente todo o processo de treinamento.

O arquivo é utilizado pela API FastAPI para realizar novas predições.

## 8.1. Compatibilidade do artefato

A API **apenas carrega** o artefato: ela não treina modelos. Durante a inicialização, verifica se o arquivo existe, se abre na versão do scikit-learn instalada (fixada em `backend/requirements.txt`) e se segue o contrato esperado.

Se o artefato estiver ausente ou incompatível, a API continua no ar, mas `/predict` e `/metrics` respondem com erro `503` explicando como gerar o modelo. Nenhum resultado é inventado.

Dessa forma, existe uma única fonte de números: o script de treino gera o artefato e a pasta `resultados/`, e a API e o site apenas os leem.

# 9. Desenvolvimento da API

O backend foi desenvolvido utilizando FastAPI.

Sua responsabilidade é disponibilizar o modelo treinado por meio de endpoints HTTP, permitindo que o frontend consulte métricas, compare algoritmos e envie dados para classificação.

## 9.1. Rota principal

### GET /

Retorna informações sobre o estado da aplicação.

Permite verificar se a API está funcionando e se o modelo foi carregado corretamente.

## 9.2. Rota de predição

### POST /predict

Recebe informações financeiras de um cliente e retorna uma classificação.

Os principais dados esperados são:

- Limite de crédito.
- Escolaridade.
- Histórico de pagamentos.
- Valores das faturas.
- Valores pagos.

As variáveis sexo, idade e estado civil são opcionais no contrato de entrada: o modelo atual não as usa (o pipeline descarta essas colunas), então podem ser omitidas.

A API valida os dados utilizando modelos do Pydantic.

Após a validação, as informações são organizadas em um DataFrame e encaminhadas ao Pipeline treinado.

O modelo retorna:

- `inadimplente_predito`: classe prevista.
- `probabilidade_atraso`: probabilidade estimada.
- `probabilidade_percentual`: representação percentual.
- `nivel_risco`: classificação do nível de risco.
- `cor_indicador`: cor utilizada pela interface.
- `recomendacao_negocio`: orientação informativa.

### Classificação do risco

A classe prevista e a faixa de risco usam a mesma regra, com o corte de decisão gravado no artefato (0,50), para que nunca se contradigam:

| Escore do modelo | Classificação | Classe prevista |
|---|---|---|
| Menor que 35% | Risco Baixo | 0 |
| De 35% até menos que o corte (50%) | Risco Moderado | 0 |
| Igual ou superior ao corte (50%) | Risco Alto | 1 |

O escore exibido é truncado para baixo (por exemplo, 0,49998 aparece como 49,9%, e não 50,0%), para ficar do mesmo lado do corte que a classe.

Além disso, os escores produzidos por `predict_proba` não foram calibrados, e o `class_weight="balanced"` tende a superestimar a chance real de inadimplência.

Portanto, devem ser interpretadas como estimativas produzidas pelo modelo, não como garantias de ocorrência.

### Tratamento de campos opcionais

A API permite omitir informações de alguns meses anteriores.

Quando isso acontece, determinados campos recebem valores substitutos definidos no código. A resposta informa quais campos foram estimados (`campos_preenchidos_automaticamente`) e traz um `aviso`, que a interface exibe.

Esse comportamento facilita a utilização da interface, mas introduz uma limitação: os valores preenchidos podem não representar o histórico real de um cliente.

Em uma aplicação financeira real, seria preferível utilizar dados históricos completos ou desenvolver uma estratégia de tratamento de valores ausentes baseada em dados e regras de negócio.

## 9.3. Rota de métricas

### GET /metrics

Retorna os indicadores de desempenho da Random Forest.

Inclui:

- Acurácia.
- Precisão.
- Recall.
- F1-Score.
- ROC-AUC e PR-AUC (e a ROC-AUC do Chute e da validação cruzada).
- Matriz de confusão.
- Quantidade de registros utilizados no teste.
- Modelo, hiperparâmetros, corte de decisão, uso dos atributos sensíveis e data do treino.

Esses valores são lidos do artefato gerado pelo script de treino.

A interface não mantém métricas sintéticas ou valores fixos como alternativa quando a API está indisponível.

## 9.4. Rota de comparação dos modelos

### GET /comparacao-modelos

Disponibiliza a comparação dos cinco modelos na validação cruzada do treino, lida de `resultados/comparacao_modelos_cv.csv` e `resultados/melhores_hiperparametros.json`.

Para cada modelo, são retornados (média e desvio-padrão entre os folds):

- ROC-AUC.
- PR-AUC.
- Recall.
- Precisão.
- F1-Score.
- Melhores hiperparâmetros e a grade testada no `GridSearchCV`.

Também informa o modelo vencedor e se ele coincide com o modelo carregado na API.

A comparação usa só os dados de treino: o conjunto de teste não participa da escolha do modelo.

## 9.5. Rota de diagnóstico do dataset

### GET /dataset-check

Permite verificar informações sobre a base utilizada.

Retorna:

- Existência do arquivo CSV.
- Quantidade de registros.
- Quantidade de colunas.
- Validade das colunas esperadas.
- Taxa de inadimplência.
- Lista de variáveis utilizadas.
- Lista de variáveis excluídas.

Essa rota facilita a verificação da estrutura dos dados antes de realizar análises ou predições.

## 9.6. Documentação Swagger

O FastAPI disponibiliza documentação interativa em:

`http://127.0.0.1:8000/docs`

Por meio dela, é possível visualizar os endpoints, consultar os formatos de entrada e saída e executar requisições diretamente pelo navegador.

# 10. Desenvolvimento do frontend

A interface foi desenvolvida utilizando HTML, CSS e JavaScript.

Sua responsabilidade é apresentar as informações disponibilizadas pelo backend de forma organizada e acessível.

A comunicação acontece por meio de requisições HTTP utilizando a API Fetch do JavaScript.

## 10.1. Tela de predição

Permite inserir informações financeiras e consultar o risco estimado de inadimplência.

Após o envio, o frontend encaminha os dados para `/predict`.

O resultado apresenta a probabilidade estimada, o nível de risco e a recomendação informativa.

## 10.2. Tela de métricas e modelos

Apresenta os resultados reais retornados pela API.

Inclui os principais indicadores da Random Forest no teste, a matriz de confusão, o corte de decisão e a tabela comparativa dos cinco modelos na validação cruzada do treino, com a justificativa da escolha montada a partir dos números da API (`frontend/app.js`).

Essa tela permite observar as diferenças de desempenho entre as estratégias de classificação.

## 10.3. Tela Pipeline e Dataset

Apresenta as principais etapas do processamento dos dados:

1. Carregamento do dataset UCI.
2. Seleção das 20 variáveis preditoras.
3. Exclusão das variáveis demográficas.
4. Separação entre treinamento e teste.
5. Padronização das variáveis numéricas.
6. Codificação da variável categórica.
7. Treinamento dos modelos.
8. Avaliação e exportação do modelo final.

A interface também informa que sexo, idade e estado civil não são utilizados pelo modelo.

## 10.4. Integração com a API

O frontend consulta os endpoints responsáveis pelas métricas e comparações.

Não existe um simulador JavaScript para substituir as predições reais.

Quando a API está indisponível ou não possui um modelo carregado, a interface apresenta uma mensagem de erro em vez de exibir resultados fictícios.

Essa decisão mantém a consistência entre os resultados apresentados e os dados efetivamente calculados pelo backend.

# 11. Como executar o projeto

## 11.1. Requisitos

- Python 3.13 ou 3.14 (testado em 3.14).
- pip.
- Navegador atualizado.
- Dataset `UCI_Credit_Card.csv`.
- Node.js (opcional, só para os testes do front-end).

## 11.2. Estrutura do projeto

```text
Projeto_C318-main/
│
├── data/
│   └── UCI_Credit_Card.csv
│
├── backend/
│   ├── main.py
│   ├── analise_e_modelagem_c318.py
│   ├── modelo_credito.joblib
│   ├── ARTEFATO_MODELO.md
│   ├── requirements.txt, requirements-treino.txt, requirements-dev.txt
│   └── tests/
│
├── frontend/
│   ├── index.html
│   ├── app.js
│   └── tests/
│
├── notebooks/
├── resultados/
├── docs/
├── .gitignore
└── README.md
```

## 11.3. Instalação do ambiente

Na raiz do projeto:

```bash
python -m venv .venv
```

Linux/macOS:

```bash
source .venv/bin/activate
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Instale as dependências (versões fixas; a do scikit-learn precisa ser a 1.9.1 para o artefato abrir):

```bash
pip install -r backend/requirements-dev.txt
```

## 11.4. Inicialização do backend

Na raiz do projeto:

```bash
python -m uvicorn main:app --app-dir backend --reload
```

Na inicialização, a API carrega o artefato `backend/modelo_credito.joblib`. Ela não treina modelos: se o artefato não existir ou for incompatível, `/predict` e `/metrics` respondem `503` até que o script de treino seja executado.

A API ficará disponível em:

`http://127.0.0.1:8000`

## 11.5. Acesso ao frontend

Abra o arquivo:

`frontend/index.html`

Informe o endereço da API:

`http://127.0.0.1:8000`

Com o backend funcionando, será possível realizar predições e consultar os resultados.

## 11.6. Executar novamente a análise e o treinamento

Para executar o processo exploratório e gerar novamente os gráficos e o modelo:

```bash
python backend/analise_e_modelagem_c318.py
```

O script gera as tabelas e os gráficos em `resultados/` e exporta um novo `backend/modelo_credito.joblib`. A execução completa leva alguns minutos, por causa da validação cruzada e do `GridSearchCV`.

A API passa a utilizar o artefato atualizado depois de reiniciada.

**Observação:** somente o script treina modelos. A API apenas carrega o artefato gerado por ele.

## 11.7. Executar os testes

```bash
# Back-end, pipeline de ML e verificações estáticas do front-end
python -m pytest -c backend/pytest.ini backend/tests

# Lógica do front-end (requer Node.js)
node --test frontend/tests/app.test.js
```

# 12. Como interpretar os resultados e extrair insights

A utilidade do projeto não está apenas em prever uma classe, mas em investigar os padrões presentes nos dados.

Algumas análises podem gerar conclusões relevantes.

## 12.1. Comportamento dos pagamentos

Uma das investigações mais importantes é observar a relação entre os atrasos recentes e a inadimplência futura.

Perguntas:

- Clientes com atrasos recentes apresentam maior frequência de inadimplência?
- O atraso de dois meses representa maior risco que o atraso de um mês?
- O histórico de pagamentos dos últimos seis meses melhora a capacidade de previsão?

Essas análises ajudam a identificar quais comportamentos financeiros estão associados ao risco.

## 12.2. Limite de crédito

Outra investigação consiste em comparar os limites concedidos aos clientes adimplentes e inadimplentes.

É possível investigar se existem diferenças relevantes entre os grupos e se o limite de crédito apresenta importância para a classificação.

Entretanto, não se deve concluir que limites elevados ou reduzidos causam inadimplência apenas com base em correlações observadas.

## 12.3. Importância das variáveis

A Random Forest permite investigar quais variáveis contribuíram mais para as decisões do modelo.

Uma análise de importância dos atributos pode ajudar a responder:

- O histórico de pagamentos é mais relevante que o limite de crédito?
- Os valores das faturas possuem influência importante?
- Os pagamentos realizados ajudam a distinguir os clientes?

O script calcula a importância por permutação (e a importância nativa da Random Forest) em `resultados/importancia_atributos.csv`. O status de pagamento do último mês (`PAY_0`) é, de longe, a variável mais importante, seguido do limite de crédito (`LIMIT_BAL`) e do status de dois meses atrás (`PAY_2`).

Uma extensão possível é utilizar SHAP para explicar predições individuais, respeitando suas limitações interpretativas.

## 12.4. Comparação dos algoritmos

A comparação dos cinco modelos permite investigar qual estratégia apresenta melhor desempenho.

É interessante observar:

- Qual modelo apresenta maior Recall?
- Qual possui maior F1-Score?
- Qual apresenta maior ROC-AUC?
- Qual gera menos falsos negativos?
- Qual apresenta menos falsos positivos?

A escolha deve considerar os objetivos da aplicação, e não somente o maior valor de uma métrica isolada.

## 12.5. Simulação de diferentes perfis financeiros

A interface permite testar diferentes combinações de informações financeiras.

É possível modificar:

- Limite de crédito.
- Histórico de pagamentos.
- Valores das faturas.
- Valores pagos.

Ao comparar as probabilidades estimadas, é possível investigar como diferentes padrões financeiros influenciam as previsões.

Esses experimentos devem ser interpretados como análises de sensibilidade do modelo, não como demonstrações de causalidade.

# 13. Limitações e cuidados metodológicos

Apesar de apresentar um fluxo completo de treinamento, avaliação e disponibilização de predições, o projeto possui limitações importantes.

## 13.1. Base histórica

O modelo foi treinado utilizando uma base histórica específica.

Os padrões identificados podem não representar adequadamente o comportamento de clientes de outras instituições, regiões ou períodos.

A aplicação em um ambiente real exigiria validação com dados atualizados e representativos.

## 13.2. Divisão de treinamento e teste e hiperparâmetros

A implementação utiliza uma divisão estratificada de 80/20 com `random_state=42` e validação cruzada estratificada em 5 *folds* dentro do treino, o que permite observar a variação das métricas entre os folds.

No teste, a ROC-AUC (0,773) ficou 0,011 abaixo da validação cruzada (0,7845), cerca de 2 desvios-padrão: dentro do esperado pela variação da amostra e pelo leve otimismo da seleção de hiperparâmetros por validação cruzada.

Alguns hiperparâmetros ótimos ficaram na borda da grade do `GridSearchCV` (por exemplo, `n_estimators=500` na Random Forest). Nessa região o desempenho quase não muda (platô), mas valores além da grade não foram testados.

## 13.3. Desbalanceamento das classes

A base possui uma proporção menor de clientes inadimplentes.

Todos os modelos que aceitam `class_weight="balanced"` o utilizam. O K-NN não aceita esse parâmetro e é o único sem ajuste de pesos das classes.

Para não prejudicar o K-NN, a comparação usa a ROC-AUC, que não depende de um corte de decisão. Ainda assim, as diferenças de desempenho devem ser interpretadas considerando essas configurações.

## 13.4. Calibração das probabilidades

O projeto utiliza `predict_proba` para apresentar probabilidades estimadas.

Entretanto, uma boa capacidade de classificação não significa necessariamente que as probabilidades estejam calibradas.

Uma evolução possível seria avaliar o modelo utilizando Brier Score, curvas de calibração e métodos como CalibratedClassifierCV.

## 13.5. Equidade algorítmica

A exclusão de sexo, idade e estado civil reduz a utilização direta dessas características.

Entretanto, não garante a ausência de discriminação.

Outras variáveis podem apresentar correlações indiretas com características demográficas.

Uma avaliação mais completa deveria comparar indicadores de desempenho entre diferentes grupos, utilizando as informações demográficas apenas para auditoria, sem necessariamente incorporá-las ao classificador.

## 13.6. Interpretação das previsões

O modelo identifica padrões estatísticos presentes nos dados.

Ele não determina com certeza o comportamento futuro de um indivíduo.

As probabilidades devem ser utilizadas como indicadores de risco, e não como decisões financeiras definitivas.

Além disso, a aplicação não deve ser considerada um sistema de concessão ou bloqueio automático de crédito.

# 14. Possíveis melhorias futuras

O projeto pode evoluir em diversas direções.

| Melhoria | Benefício |
|---|---|
| Gradient Boosting (LightGBM, XGBoost) e grade ampliada | Testar outra família de ensemble e valores além da borda da grade |
| SHAP | Explicabilidade das predições |
| Calibração de probabilidades (`CalibratedClassifierCV`) | Transformar o escore em probabilidade real |
| Custo pelo valor exposto (`BILL_AMT`) | Corte baseado no valor financeiro, e não na razão fixa 3:1 |
| Avaliação de fairness | Investigação de possíveis vieses |
| Monitoramento de dados (*data drift*) | Identificação de mudanças nos padrões financeiros e retreino |
| Histórico de experimentos | Comparação entre versões dos modelos |

# 15. Conclusão

O projeto Crédito Consciente demonstra a aplicação de técnicas de Machine Learning em um problema real de classificação: a identificação de clientes com maior probabilidade de inadimplência em cartão de crédito.

A utilização da base UCI Credit Card Default permite investigar relações entre limite de crédito, histórico de pagamentos, valores das faturas e pagamentos realizados.

A comparação entre cinco modelos, com validação cruzada e `GridSearchCV` apenas no treino, possibilita avaliar diferentes estratégias de aprendizagem e compreender como suas características influenciam o desempenho.

A escolha da Random Forest para as predições fornece uma abordagem baseada em ensemble, capaz de representar relações não lineares entre as variáveis financeiras.

A utilização de um Pipeline Scikit-Learn garante a integração entre pré-processamento e classificação, enquanto o FastAPI disponibiliza os resultados por meio de uma arquitetura de serviços.

O frontend complementa a solução ao apresentar as predições, métricas, comparações e etapas de processamento de forma acessível.

Um aspecto importante do projeto é a exclusão deliberada de sexo, idade e estado civil das variáveis utilizadas pelo classificador. Essa decisão demonstra a preocupação em avaliar não apenas o desempenho técnico, mas também os possíveis impactos da utilização de características pessoais em sistemas automatizados.

Por fim, o projeto evidencia que desenvolver um modelo de Machine Learning não significa apenas escolher um algoritmo e obter uma métrica elevada. É necessário compreender os dados, preparar corretamente as informações, avaliar diferentes abordagens, interpretar os resultados e reconhecer as limitações do sistema.

**O Crédito Consciente busca demonstrar justamente essa integração entre Ciência de Dados, Engenharia de Software e responsabilidade na utilização de modelos preditivos.**

---

# Referências

1. **UCI MACHINE LEARNING REPOSITORY.** Default of Credit Card Clients. Disponível em: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

2. **SCIKIT-LEARN.** Machine Learning in Python. Documentação oficial. Disponível em: https://scikit-learn.org/stable/

3. **SCIKIT-LEARN.** Pipeline and ColumnTransformer. Disponível em: https://scikit-learn.org/stable/modules/compose.html

4. **SCIKIT-LEARN.** Classification Metrics. Disponível em: https://scikit-learn.org/stable/modules/model_evaluation.html

5. **FASTAPI.** FastAPI Documentation. Disponível em: https://fastapi.tiangolo.com/

6. **JOBLIB.** Persistence — Joblib Documentation. Disponível em: https://joblib.readthedocs.io/

