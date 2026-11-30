"""
Passo 3 — Verificações estáticas do front (frontend/index.html e frontend/app.js):
nenhum número do modelo escrito à mão, nenhum simulador local, campos de métricas
começando com "—" (preenchidos só com a resposta da API) e contrato entre o site e a API
(rotas e campos que o site lê existem na API; cenários iguais aos dos testes).
"""

import re

import pytest

from conftest import CENARIO_A, CENARIO_B, REPO_DIR

FRONTEND = REPO_DIR / "frontend"
INDEX = FRONTEND / "index.html"
APP_JS = FRONTEND / "app.js"

NUMEROS_ANTIGOS = [
    "79.5", "61.2", "53.8", "0.573", "3955", "698", "515", "812",
    "68.9", "64.5", "80.6", "61.8", "34.1", "0.439", "14.2",
]
TERMOS_PROIBIDOS = [
    "inferenciaCalibradaLocal", "pesos reais", "motor calibrado", "Vercel", "Random Forest (Balanced)",
]
# Elementos preenchidos só com dados da API (métricas, matriz, escore, corte e comparação)
CAMPOS_DO_MODELO = [
    "mRecall", "mAcc", "mPrec", "mF1", "mAuc",
    "mcVN", "mcFP", "mcFN", "mcVP",
    "probValue", "recText", "rodapeCorte", "legendaCorte", "comparisonNote",
]
# Rotas chamadas pelo site (fetch) que precisam existir na API
ROTAS_DO_SITE = ["/", "/predict", "/metrics", "/comparacao-modelos", "/dataset-check"]
# Campos de GET /metrics lidos pelo site (m.<campo>)
CAMPOS_METRICS_LIDOS = [
    "acuracia", "recall_sensibilidade", "precisao", "f1_score", "roc_auc",
    "matriz_confusao", "total_amostras_teste", "limiar_decisao",
]
# Rotas e campos da versão antiga do site que não existem na API
REFERENCIAS_ANTIGAS = ["/model-comparison", "modelo_disponivel", "m.auc)"]


@pytest.fixture(scope="module")
def fontes():
    return {"index.html": INDEX.read_text(encoding="utf-8"), "app.js": APP_JS.read_text(encoding="utf-8")}


@pytest.mark.parametrize("numero", NUMEROS_ANTIGOS)
def test_nenhum_numero_antigo(fontes, numero):
    for nome, texto in fontes.items():
        assert numero not in texto, f"{numero} aparece em {nome}"


@pytest.mark.parametrize("termo", TERMOS_PROIBIDOS)
def test_nenhum_termo_do_simulador(fontes, termo):
    for nome, texto in fontes.items():
        assert termo.lower() not in texto.lower(), f"'{termo}' aparece em {nome}"


@pytest.mark.parametrize("campo", CAMPOS_DO_MODELO)
def test_campos_do_modelo_comecam_com_traco(fontes, campo):
    html = fontes["index.html"]
    m = re.search(rf'<(\w+)[^>]*\bid="{campo}"[^>]*>(.*?)</\1>', html, re.S)
    assert m, f"elemento #{campo} não encontrado"
    assert m.group(2).strip() == "—", f"#{campo} começa com {m.group(2).strip()!r}"


def test_matriz_e_tabela_sem_valores_iniciais(fontes):
    html = fontes["index.html"]
    corpo = re.search(r'<tbody id="modelComparisonBody"[^>]*>(.*?)</tbody>', html, re.S).group(1)
    assert re.sub(r"<[^>]+>", "", corpo).strip() == "—"


def test_app_js_carregado_por_script_src(fontes):
    assert '<script src="app.js"></script>' in fontes["index.html"]
    assert "module.exports" in fontes["app.js"]


def test_index_nao_tem_percentuais_ou_decimais_de_modelo(fontes):
    """Fora dos textos de metodologia, nenhum percentual com casa decimal (ex.: 22.12%)."""
    html = fontes["index.html"]
    assert not re.findall(r"\d+[.,]\d+\s*%", html)


def test_aviso_dos_atributos_sensiveis(fontes):
    html = fontes["index.html"].lower()
    assert "sexo, idade e estado civil não são utilizados pelo modelo" in html


@pytest.mark.parametrize("rota", ROTAS_DO_SITE)
def test_rotas_do_site_existem_na_api(fontes, cliente, rota):
    assert f"getApiUrl()}}{rota}`" in fontes["index.html"] or rota == "/", f"site não chama {rota}"
    assert rota in cliente.get("/openapi.json").json()["paths"], f"API sem a rota {rota}"


@pytest.mark.parametrize("campo", CAMPOS_METRICS_LIDOS)
def test_campos_lidos_de_metrics_existem_na_api(fontes, cliente, campo):
    assert f"m.{campo}" in fontes["index.html"], f"site não lê m.{campo}"
    assert campo in cliente.get("/metrics").json(), f"/metrics sem o campo {campo}"


@pytest.mark.parametrize("preset, cenario", [("baixo", CENARIO_A), ("alto", CENARIO_B)])
def test_cenarios_do_site_iguais_aos_dos_testes(fontes, preset, cenario):
    """Os botões de cenário mandam os mesmos dados dos Cenários A e B usados na apresentação."""
    m = re.search(rf"{preset}: \{{([^}}]*)\}}", fontes["index.html"])
    assert m, f"preset {preset} não encontrado"
    valores = {k: float(v) for k, v in re.findall(r"(\w+): (-?[\d.]+)", m.group(1))}
    assert valores == {k: float(v) for k, v in cenario.items() if k in valores}
    assert set(valores) == {"LIMIT_BAL", "EDUCATION", "PAY_0", "BILL_AMT1", "PAY_AMT1"}


def test_site_nao_usa_rotas_ou_campos_antigos(fontes):
    for referencia in REFERENCIAS_ANTIGAS:
        assert referencia not in fontes["index.html"], f"'{referencia}' ainda aparece no site"
