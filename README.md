# Campeonato Brasileiro 2026 — Predição de Resultados (`cbp`)

Motor local-first de coleta, modelagem de xG próprio, predição de resultados (P1), placares (P2) e xG pré-jogo (P3) para o Campeonato Brasileiro Série A 2026.

Plano e contratos arquiteturais: [PLANO.md](PLANO.md) · Índice de tarefas: [docs/tasks/index.md](docs/tasks/index.md).

## Estado atual (Etapa 00 — Bootstrap reproduzível)

Entregue nesta etapa:
- Pacote Python `cbp` em layout `src/` (`src/cbp/`) para **Python 3.12** (CPU padrão).
- Configuração explícita em `cbp.config` (`load_config`, `AppConfig`, `PathsConfig`, `SourceEndpointConfig`, `SecretRedactingFilter`), sem leitura de credenciais no import.
- Lock de dependências com hashes em `requirements.lock` gerado via `pip-tools` (Windows / Python 3.12 / CPU).
- Fixtures de teste com diretórios temporários isolados (`tests/conftest.py`) e testes de configuração (`tests/test_config.py`).

### Limites desta etapa
- Ainda não há ingestão de APIs, banco SQLite, features, modelos ou TUI executáveis (entregas das etapas 01–21).
- O lock `requirements.lock` fixa dependências para **Windows x86_64 + Python 3.12 + CPU**; uso de GPU requer instalação opcional de PyTorch compatível com CUDA (ver seção abaixo).

## Instalação reproduzível (Windows PowerShell · CPU padrão)

Pré-requisito: Python **3.12** (`python --version`).

```powershell
# 1. Criar ambiente virtual na raiz do repositório
py -3.12 -m venv .venv

# 2. Instalar dependências fixadas com verificação de hash (CPU)
.venv/Scripts/python -m pip install --require-hashes -r requirements.lock

# 3. Instalar o pacote cbp em modo editável sem alterar as dependências travadas
.venv/Scripts/python -m pip install --no-deps -e ".[dev]"
```

> Os passos 2 e 3 são intencionalmente separados: o passo 2 instala todas as dependências com `--require-hashes` a partir de `requirements.lock`, e o passo 3 registra o pacote local `cbp` em modo editável com `--no-deps`.

### Instalação opcional de PyTorch com GPU (CUDA)

CPU é o modo padrão e totalmente suportado. Para habilitar GPU NVIDIA (ex.: RTX 3050 6GB), gere um lock próprio ou substitua `torch` em um ambiente separado usando o índice oficial CUDA do PyTorch após validar a versão de driver CUDA local:

```powershell
# Exemplo para CUDA 12.4 em ambiente dedicado (nao sobrescrever requirements.lock CPU)
.venv/Scripts/python -m pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu124 torch
.venv/Scripts/python -c "import torch; print(torch.__version__, 'cuda:', torch.cuda.is_available())"
```

## Bootstrap / atualização do `requirements.lock` (`pip-tools`)

O arquivo `requirements.lock` foi compilado em **Windows x86_64 · Python 3.12.6 · CPU** com **`pip-tools==7.7.0`** (`pip-compile, version 7.7.0`).

Para regerar o lock em um ambiente limpo de compilação (sem poluir a `.venv` da aplicação):

```powershell
py -3.12 -m venv "$env:TEMP\cbp-pip-tools"
& "$env:TEMP\cbp-pip-tools\Scripts\python.exe" -m pip install --upgrade pip "pip-tools==7.7.0"
& "$env:TEMP\cbp-pip-tools\Scripts\pip-compile.exe" --generate-hashes --allow-unsafe --strip-extras pyproject.toml --extra dev --output-file requirements.lock
```

> `--allow-unsafe` é necessário em Python 3.12 para incluir `setuptools` com hashes no lock (requerido por `torch` em `--require-hashes`).

## Configuração e credenciais

- Importar `cbp` ou `cbp.config` **não exige nenhuma chave de API** e não cria diretórios em disco.
- Fontes abertas (`espn`, `football_data`) e operações offline (store/artefatos locais) funcionam sem variáveis de ambiente.
- Fontes autenticadas validam credenciais **somente quando solicitadas** via `config.get_api_key(...)` / `config.require_api_key(...)`:
  - `dadosfutebol`: `DADOSFUTEBOL_API_KEY`
  - `api_futebol` (`api-futebol`): `API_FUTEBOL_API_KEY`
- Caminhos e URLs aceitam override explícito por argumento em `load_config(...)` ou por variáveis `CBP_ROOT_DIR`, `CBP_DATA_DIR`, `CBP_CACHE_DIR`, `CBP_DB_PATH`, `CBP_ARTIFACTS_DIR`, `CBP_USER_AGENT`, `CBP_ESPN_BASE_URL`, `CBP_FOOTBALL_DATA_URL`, `CBP_DADOSFUTEBOL_BASE_URL`, `CBP_API_FUTEBOL_BASE_URL`.
- Segredos nunca aparecem em `repr`, `str`, `model_dump()`, JSON ou logs (há também `config.create_log_filter()` para redação defensiva).

## Comandos de validação entregues

```powershell
.venv/Scripts/python -m pytest tests/test_config.py -v
.venv/Scripts/python -c "import cbp.config; print(cbp.config.__file__)"
python scripts/gen_tasks.py --check
python scripts/verify_plan_excerpts.py docs/tasks --plan PLANO.md
python -m unittest discover -s tests/plan_tools -v
```
