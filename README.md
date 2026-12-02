# Campeonato Brasileiro 2026 — Predição de Resultados (`cbp`)

Motor local-first de coleta, modelagem de xG próprio, predição de resultados (P1), placares (P2) e xG pré-jogo (P3) para o Campeonato Brasileiro Série A 2026.

Plano e contratos arquiteturais: [PLANO.md](PLANO.md) · Índice de tarefas: [docs/tasks/index.md](docs/tasks/index.md).

## Estado atual (Etapas 00–04)

Entregue até o momento:
- **Etapa 00 (`infra`):** Pacote Python `cbp` em layout `src/` (`src/cbp/`) para **Python 3.12** (CPU padrão), configuração explícita em `cbp.config` (`load_config`, `AppConfig`, `PathsConfig`, `SourceEndpointConfig`, `SecretRedactingFilter`), `requirements.lock` com hashes (`pip-tools==7.7.0`, Windows x86_64 / Python 3.12.6 / CPU) e fixtures isoladas (`tests/conftest.py`).
- **Etapa 01 (`domain`):** Entidades fechadas imutáveis (`src/cbp/domain/entities.py`), registry de métricas canônicas (`src/cbp/domain/metrics.py`) e teste AST de fronteira (`tests/domain/test_no_source_imports.py`):
  - 12 entidades fechadas + `PlayerAppearance` por `(player_id, match_id)` com minutos, papel (`PlayerRole | None`, preservando `None`), vínculo temporal de time, `fetched_at` UTC obrigatório e `observed_at` opcional.
  - `SourceId` como string validada extensível (sem enum fechado de provedores) e zero dependência de `cbp.sources`, `cbp.store`, `cbp.mapping`, HTTP ou bibliotecas de ML.
  - `Shot` e `MatchEvent` com ID interno, `source_event_id`, `source`, `fetched_at`, `ordem`, `validade` e `annulled_by_event_id`; `Match` com `stat_provenance` imutável por campo.
  - `MetricRegistry` indexado por `(MetricScope, key)` com `unit`, `definition`, `ValueDomain`, classificação `canonical`/`extra` e inventário `MetricCoverage` por temporada (sem contagem artificial fixa).
- **Etapa 02 (`sources` + `composition`):** Contratos de adaptadores, DTOs externos e política única de fontes fora do domínio (`src/cbp/sources/dtos.py`, `src/cbp/sources/base.py`, `src/cbp/composition/source_policy.py`):
  - DTOs carregam apenas IDs externos (`external_id`, `source`, `fetched_at` UTC); adapters não alocam IDs internos.
  - `SourceAdapter` (`@runtime_checkable Protocol` da §2.1), `SourceCapabilities` verificáveis (sem anunciar `Shot` antes do parser da etapa 08), `UnsupportedCapabilityError` e `SourceRegistry`.
  - `SourcePolicy` (política provisória da §2.5/§11 fora do domínio, injetável em ingestão e store): `merge_metrics` independe da ordem de chegada, preserva todas as observações brutas e divergências, e rejeita fallback entre unidades/definições incompatíveis (isolando-as sob chave própria e marcando ausência na métrica canônica).
- **Etapa 03 (`sources` HTTP + cache bruto):** Cliente HTTP resiliente (`src/cbp/sources/http.py`) e cache bruto local-first em gzip (`src/cbp/sources/cache.py`):
  - `HttpClient`: `User-Agent` obrigatório, timeout, autenticação opcional apenas por cabeçalho (parâmetros secretos em URL/cache são bloqueados; logs/erros sanitizados), retry limitado para erros transitórios de transporte, HTTP 429 (`Retry-After` em segundos ou HTTP-date) e HTTP 5xx com backoff exponencial; 4xx permanentes nunca retentam.
  - `OriginRateAndQuotaManager`: rate limit configurável por origem (ESPN com limite conservador padrão de `60 req/min`; `dadosfutebol` com `10 req/min`, cota diária `100` e mensal `3000`), persistência de cotas em disco e relógio/sleeper injetáveis.
  - `RawCache`: chave determinística `(source, endpoint, params não secretos)`, blobs gzip imutáveis endereçados por SHA-256 (`blobs/`), metadados imutáveis (`snapshots/`), ponteiro corrente mutável (`pointers/`) e log separado de consultas (`checks/*.jsonl`). Payloads idênticos preservam bytes e `mtime` dos blobs; snapshots finalizados não expiram por TTL.
  - **Recuperação após interrupção:** escritas usam temp file + `os.replace` atômico; ao retomar após falha, `RawCache.cleanup_orphans()` remove `.tmp` órfãos preservando todos os blobs/ponteiros já confirmados e o arquivo de estado de cotas impede estourar limites na retomada.
- **Etapa 04 (`sources/dadosfutebol`):** Adapter, mapper e CLI da fonte `dadosfutebol` (`src/cbp/sources/dadosfutebol/`):
  - Implementa **apenas endpoints comprovados no plano free** (`GET /v1/me`, `GET /v1/campeonatos`, `GET /v1/campeonatos/{id}/rodadas`); não implementa nem anuncia rotas bloqueadas com 403 (`/estatisticas`, `/finalizacoes`, `/times`, `/partidas/{id}`).
  - `map_rounds` produz DTOs externos preservando placares `None`, timestamps UTC, times embutidos e diagnósticos para status desconhecidos; rejeita divergência de temporada com `SeasonMismatchError` (nunca rotula temporada atual como histórica).
  - Classificação ponto no tempo (`build_standings_table`) reconstrói a tabela exclusivamente com partidas finalizadas anteriores ao `cutoff` UTC (sem usar tabela final atual como feature histórica).
  - CLI `python -m cbp.sources.dadosfutebol --season 2026 --check [--fixture <json>]` (validação offline sem chave ou consulta live exigindo `DADOSFUTEBOL_API_KEY`).

### Limites atuais
- Ainda não há adapter ESPN/piloto histórico integrado nesta branch, store SQLite integrado nesta branch, ingestão, parser de chutes, features, modelos ou TUI executáveis (entregas das etapas 05–21).
- A política de canonicidade em `build_default_source_policy()` é explicitamente provisória (`provisional=True`, conforme PLANO §11 #1).
- Limites comerciais/operacionais em `default_origin_limits()` são padrões conservadores configuráveis e devem ser revalidados antes de coletas em rede; para histórico ausente em `dadosfutebol`, a ingestão usa fallback explícito ESPN.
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
.venv/Scripts/python -m pytest tests/domain/ -v
.venv/Scripts/python -m pytest tests/sources/test_base.py -v
.venv/Scripts/python -m pytest tests/sources/test_http.py tests/sources/test_cache.py -v
.venv/Scripts/python -m pytest tests/sources/dadosfutebol/ -v
.venv/Scripts/python -m pytest tests/ -v
.venv/Scripts/python -m cbp.sources.dadosfutebol --season 2026 --check --fixture tests/fixtures/dadosfutebol/rodadas_serieA.json
.venv/Scripts/python -c "import cbp.config; print(cbp.config.__file__)"
python scripts/gen_tasks.py --check
python scripts/verify_plan_excerpts.py docs/tasks --plan PLANO.md
python -m unittest discover -s tests/plan_tools -v
```
