"""API do projeto C318: avaliação e predição de inadimplência."""
import os
from typing import Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

MODEL_PATH = os.getenv("MODEL_PATH", "modelo_credito.joblib")
CSV_PATHS = ["UCI_Credit_Card.csv", "data/UCI_Credit_Card.csv", "../data/UCI_Credit_Card.csv"]
TARGET_COLUMN = "default.payment.next.month"
# SEX, AGE e MARRIAGE foram deliberadamente excluídas das variáveis preditoras.
FEATURE_COLUMNS: List[str] = [
    "LIMIT_BAL", "EDUCATION", "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6",
]

app = FastAPI(
    title="API Crédito Consciente - Projeto C318 (Inatel)",
    description="API de predição e avaliação de modelos com a base UCI Credit Card Default.",
    version="2.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])


class ClienteCreditoInput(BaseModel):
    LIMIT_BAL: float = Field(..., gt=0)
    EDUCATION: int = Field(2, ge=1, le=4)
    PAY_0: int = Field(0, ge=-2, le=9)
    PAY_2: Optional[int] = Field(None, ge=-2, le=9)
    PAY_3: Optional[int] = Field(None, ge=-2, le=9)
    PAY_4: Optional[int] = Field(None, ge=-2, le=9)
    PAY_5: Optional[int] = Field(None, ge=-2, le=9)
    PAY_6: Optional[int] = Field(None, ge=-2, le=9)
    BILL_AMT1: float
    BILL_AMT2: Optional[float] = None
    BILL_AMT3: Optional[float] = None
    BILL_AMT4: Optional[float] = None
    BILL_AMT5: Optional[float] = None
    BILL_AMT6: Optional[float] = None
    PAY_AMT1: float = Field(..., ge=0)
    PAY_AMT2: Optional[float] = Field(None, ge=0)
    PAY_AMT3: Optional[float] = Field(None, ge=0)
    PAY_AMT4: Optional[float] = Field(None, ge=0)
    PAY_AMT5: Optional[float] = Field(None, ge=0)
    PAY_AMT6: Optional[float] = Field(None, ge=0)


class PredicaoOutput(BaseModel):
    inadimplente_predito: int
    probabilidade_atraso: float
    probabilidade_percentual: str
    nivel_risco: str
    cor_indicador: str
    recomendacao_negocio: str


def localizar_csv() -> Optional[str]:
    return next((path for path in CSV_PATHS if os.path.exists(path)), None)


def limpar_categorias_uci(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    if "EDUCATION" in result:
        result["EDUCATION"] = result["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    return result


def criar_pipeline(classificador) -> Pipeline:
    preprocessador = ColumnTransformer(transformers=[
        ("num", StandardScaler(), [c for c in FEATURE_COLUMNS if c != "EDUCATION"]),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["EDUCATION"]),
    ])
    return Pipeline([("preprocessador", preprocessador), ("classificador", classificador)])


def avaliar(nome: str, modelo, X_train, X_test, y_train, y_test) -> dict:
    modelo.fit(X_train, y_train)
    pred = modelo.predict(X_test)
    prob = modelo.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "modelo": nome,
        "acuracia": round(float(accuracy_score(y_test, pred)), 5),
        "precisao": round(float(precision_score(y_test, pred, zero_division=0)), 5),
        "recall_sensibilidade": round(float(recall_score(y_test, pred, zero_division=0)), 5),
        "f1_score": round(float(f1_score(y_test, pred, zero_division=0)), 5),
        "auc": round(float(roc_auc_score(y_test, prob)), 5),
        "matriz_confusao": {"VP": int(tp), "VN": int(tn), "FP": int(fp), "FN": int(fn)},
        "total_amostras_teste": int(len(y_test)),
    }


STATE = {"pipeline": None, "origem": "não inicializado", "metricas": None, "comparacao": []}


def inicializar_modelo() -> None:
    # Reutiliza somente artefatos que declaram exatamente o conjunto atual de features.
    # Isso invalida automaticamente modelos antigos que ainda utilizavam SEX/AGE/MARRIAGE.
    if os.path.exists(MODEL_PATH):
        try:
            artefato = joblib.load(MODEL_PATH)
            if (isinstance(artefato, dict)
                    and artefato.get("features") == FEATURE_COLUMNS
                    and artefato.get("pipeline") is not None
                    and artefato.get("metricas") is not None
                    and artefato.get("comparacao")):
                STATE.update({
                    "pipeline": artefato["pipeline"],
                    "metricas": artefato["metricas"],
                    "comparacao": artefato["comparacao"],
                    "origem": f"Artefato compatível carregado de {MODEL_PATH}",
                })
                print(f"[C318] Artefato compatível carregado de '{MODEL_PATH}'.")
                return
            print("[C318] Artefato antigo/incompatível. Será treinado novamente com as variáveis atualizadas.")
        except Exception as exc:
            print(f"[C318] Não foi possível carregar o artefato existente: {exc}")

    csv_path = localizar_csv()
    if not csv_path:
        STATE["origem"] = "indisponível: dataset UCI não encontrado"
        print("[C318] Dataset UCI não encontrado. API iniciada sem modelo; não haverá fallback sintético.")
        return

    df = limpar_categorias_uci(pd.read_csv(csv_path))
    faltantes = [c for c in FEATURE_COLUMNS + [TARGET_COLUMN] if c not in df.columns]
    if faltantes:
        raise RuntimeError(f"Colunas ausentes no dataset: {faltantes}")
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    candidatos = [
        ("Regressão Logística", LogisticRegression(class_weight="balanced", max_iter=1200, random_state=42)),
        ("K-Nearest Neighbors", KNeighborsClassifier(n_neighbors=15, weights="distance", n_jobs=-1)),
        ("Random Forest", RandomForestClassifier(n_estimators=120, max_depth=10,
            class_weight="balanced", random_state=42, n_jobs=-1)),
        ("Árvore de Decisão", DecisionTreeClassifier(class_weight="balanced", max_depth=10, random_state=42)),
        ("Gradient Boosting", GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)),
    ]
    comparacao = []
    pipelines = {}
    for nome, estimador in candidatos:
        print(f"[C318] Avaliando {nome}...")
        pipe = criar_pipeline(estimador)
        comparacao.append(avaliar(nome, pipe, X_train, X_test, y_train, y_test))
        pipelines[nome] = pipe

    escolhido = "Random Forest"
    STATE.update({
        "pipeline": pipelines[escolhido],
        "origem": f"Treinado com {csv_path}; teste estratificado de 20%",
        "metricas": next(item for item in comparacao if item["modelo"] == escolhido),
        "comparacao": comparacao,
    })
    joblib.dump({"pipeline": STATE["pipeline"], "metricas": STATE["metricas"],
                 "comparacao": comparacao, "features": FEATURE_COLUMNS}, MODEL_PATH)
    print(f"[C318] Cinco modelos avaliados. Random Forest exportada para {MODEL_PATH}.")


inicializar_modelo()


@app.get("/")
def healthcheck():
    return {"status": "online", "projeto": "Crédito Consciente - C318 (Inatel)",
            "modelo_ativo": STATE["origem"], "modelo_disponivel": STATE["pipeline"] is not None,
            "rotas_disponiveis": ["/predict", "/metrics", "/model-comparison", "/dataset-check", "/docs"]}


@app.get("/dataset-check")
def verificar_dataset_uci():
    path = localizar_csv()
    if not path:
        return {"arquivo_encontrado": False, "mensagem": "UCI_Credit_Card.csv não encontrado no servidor."}
    df = pd.read_csv(path)
    return {"arquivo_encontrado": True, "caminho": path, "dataset_valido": all(
        c in df.columns for c in FEATURE_COLUMNS + [TARGET_COLUMN]),
        "total_clientes_linhas": int(df.shape[0]), "total_colunas": int(df.shape[1]),
        "taxa_inadimplencia_percentual": f"{df[TARGET_COLUMN].mean() * 100:.2f}%",
        "variaveis_excluidas": ["SEX", "AGE", "MARRIAGE"],
        "variaveis_utilizadas": FEATURE_COLUMNS}


@app.post("/predict", response_model=PredicaoOutput)
def prever_risco_credito(cliente: ClienteCreditoInput):
    if STATE["pipeline"] is None:
        raise HTTPException(status_code=503, detail="Modelo real indisponível. Verifique o dataset UCI no servidor.")
    dados = cliente.model_dump()
    status_anterior = 0 if dados["PAY_0"] <= 0 else max(0, dados["PAY_0"] - 1)
    for i in range(2, 7):
        if dados[f"PAY_{i}"] is None:
            dados[f"PAY_{i}"] = status_anterior if i <= 3 else 0
        if dados[f"BILL_AMT{i}"] is None:
            dados[f"BILL_AMT{i}"] = dados["BILL_AMT1"]
        if dados[f"PAY_AMT{i}"] is None:
            dados[f"PAY_AMT{i}"] = dados["PAY_AMT1"]
    frame = pd.DataFrame([{c: dados[c] for c in FEATURE_COLUMNS}])
    frame = limpar_categorias_uci(frame)
    try:
        classe = int(STATE["pipeline"].predict(frame)[0])
        prob = float(STATE["pipeline"].predict_proba(frame)[0][1])
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Falha na inferência: {exc}")
    if prob < 0.35:
        nivel, cor = "Risco Baixo", "green"
        recomendacao = "Cliente com menor probabilidade estimada de atraso. Manter acompanhamento regular."
    elif prob < 0.60:
        nivel, cor = "Risco Moderado", "yellow"
        recomendacao = "Atenção preventiva: monitorar pagamentos e utilização do crédito."
    else:
        nivel, cor = "Risco Alto", "red"
        recomendacao = "Maior probabilidade estimada de atraso. Avaliar medidas preventivas e renegociação."
    return PredicaoOutput(inadimplente_predito=classe, probabilidade_atraso=round(prob, 5),
        probabilidade_percentual=f"{prob * 100:.3f}%", nivel_risco=nivel, cor_indicador=cor,
        recomendacao_negocio=recomendacao)


@app.get("/metrics")
def obter_metricas_modelo():
    if STATE["metricas"] is None:
        raise HTTPException(status_code=503, detail="Métricas indisponíveis: dataset UCI não carregado.")
    return {**STATE["metricas"], "algoritmo": "RandomForestClassifier (class_weight='balanced')",
            "origem_modelo": STATE["origem"],
            "observacao_c318": "Resultados calculados no conjunto de teste isolado. SEX, AGE e MARRIAGE não são utilizadas.",
            "variaveis_excluidas": ["SEX", "AGE", "MARRIAGE"]}


@app.get("/model-comparison")
def comparar_modelos():
    if not STATE["comparacao"]:
        raise HTTPException(status_code=503, detail="Comparação indisponível: dataset UCI não carregado.")
    return {"total_amostras_teste": STATE["metricas"]["total_amostras_teste"],
            "modelos": STATE["comparacao"], "modelo_escolhido": "Random Forest",
            "observacao": "Cinco algoritmos avaliados na mesma divisão estratificada de treino e teste."}
