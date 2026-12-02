# Campeonato Brasileiro 2026 — Predição de Resultados (`cbp`)

Motor local-first de coleta, modelagem de xG próprio, predição de resultados (P1), placares (P2) e xG pré-jogo (P3) para o Campeonato Brasileiro Série A 2026.

Plano e contratos arquiteturais: [PLANO.md](PLANO.md) · Índice de tarefas: [docs/tasks/index.md](docs/tasks/index.md).

## Estado atual (Etapas 00–08, 11)

Entregue até o momento:
- **Etapa 00 (`infra`):** Pacote Python `cbp` em layout `src/` (`src/cbp/`) para **Python 3.12** (CUDA obrigatória para modelos), configuração explícita em `cbp.config` (`load_config`, `AppConfig`, `PathsConfig`, `SourceEndpointConfig`, `SecretRedactingFilter`), `requirements.lock` com hashes (`pip-tools==7.7.0`, Windows x86_64 / Python 3.12.6 / CPU) e fixtures isoladas (`tests/conftest.py`).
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
- **Etapa 05 (`sources/espn` + cobertura histórica):** Adapter, mapper e CLI da fonte aberta ESPN `bra.1` (`src/cbp/sources/espn/client.py`, `src/cbp/sources/espn/mapper.py`, `src/cbp/sources/espn/__main__.py`) + relatório do piloto estratificado em [docs/COBERTURA.md](docs/COBERTURA.md):
  - `EspnClient`: fonte aberta (sem API key), usa `HttpClient` + `RawCache` com `scoreboard(dates, limit)` (paginação por `page`, filtro de temporada, fallback automático de `YYYYMMDD-YYYYMMDD` para janelas `YYYYMM` quando a ESPN retorna HTTP 400, sem exigir contagem fixa), `summary(event_id)` e `team_roster(team_id)`. Satisfaz `SourceAdapter` e **não anuncia `Shot`** antes da etapa 08 (nem `MARKET_ODDS`).
  - `EspnMapper`: produz DTOs com IDs externos e `fetched_at` UTC (`MatchDTO`, `MatchDetailDTO`, `TeamStatDTO`, `PlayerStatDTO`, `PlayerDTO`, `LineupDTO`, `PlayerAppearanceDTO`, `MatchEventDTO`, `CommentaryEntryDTO`). Normaliza percentuais/razões ESPN (`passPct`, `shotPct`, `crossPct`, `longballPct`, `tacklePct` de `0..1` para `0..100` e `possessionPct` em `0..100`), preserva unidades/`definition_id` e ausências (`None`), mapeia minutos/papel (`titular`/`reserva`/`banco_nao_utilizado`) e formação quando presentes, preserva eventos duplicados com `source_event_id` + `ordem` e expõe `commentary` bruto sem parsear.
  - **Roster atual vs histórico:** `team_roster` e `enrich_match_detail_players` enriquecem apenas identidade biográfica estável (DOB, altura em `cm`, peso em `kg`, nacionalidade) de atletas já presentes na partida — nunca adicionam jogadores nem alteram `team_external_id`, escalações ou participações históricas.
  - **Piloto histórico estratificado (`2012, 2018, 2022–2025`, 2026 bloqueado):** 30 summaries + 6 scoreboards + `/teams` + `/teams/3458/roster` registrados com hashes SHA-256 em [docs/COBERTURA.md](docs/COBERTURA.md). Portão xG **bloqueado para 2012** (`0/5` commentary, sem formação, sem `interceptions`); `2018` e `2022–2025` com `25/25` commentary em inglês (`en`), `30/30` placares reconciliados entre header/details/eventos e anomalia de `totalShots=0` detectada em `2022` (`event=630772`).
- **Etapa 06 (`store`):** Persistência SQLite idempotente com schema EAV+proveniência, versionamento e exportação Parquet reproduzível (`src/cbp/store/schema.py`, `src/cbp/store/db.py`, `src/cbp/store/repository.py`):
  - Schema (`SCHEMA_VERSION = "1.0.0"`) para todas as 12 entidades fechadas do domínio + `PlayerAppearance`, `match_field_provenance`, `external_ref_overrides` (auditoria com autor/motivo/timestamp), `raw_snapshots` (revisões imutáveis por hash), `parser_versions`, `parser_runs`, `xg_model_versions` e `xg_predictions`.
  - `SQLiteDatabase` com `PRAGMA foreign_keys = ON`, `PRAGMA journal_mode = WAL`, controle transacional explícito (`BEGIN IMMEDIATE` / `SAVEPOINT`) e `match_transaction(match_id)` atômica por partida.
  - `UNIQUE (match_id, entity_id, scope, metric_key, source)` em `match_stats` (excluindo `value` e `fetched_at`): reingestão com timestamp/valor corrigido atualiza o registro corrente in-place sem duplicar; fontes e escopos distintos coexistem.
  - `match_events` e `shots` indexados por `UNIQUE (source, match_id, source_event_id)` (e helpers determinísticos incluindo `ordem`), preservando múltiplos chutes/gols no mesmo minuto; `reprocess_match_parser` remove derivações obsoletas na mesma transação atômica sem tocar em dados brutos de boxscore.
  - `xg_predictions` versionadas por `(shot_id, model_version, cutoff, is_oof, fold_id)` — previsões de ajuste final (`is_oof=False`) nunca sobrescrevem previsões históricas OOF (`is_oof=True`).
  - Consultas resolvidas recebem a `SourcePolicy` única por injeção (sem política embutida no store); exportação Parquet (PyArrow) com schemas explícitos, ordenação determinística, metadados de versão/proveniência/contagem e SHA-256 em `manifest.json`.
- **Etapa 07 (`mapping` + `sources/api_futebol` + `ingest`):** Resolução de identidade, overrides versionados, adapter mínimo `api-futebol` e orquestração transacional (`src/cbp/mapping/`, `src/cbp/sources/api_futebol/`, `src/cbp/ingest/`):
  - `PlayerIdentityResolver`: avalia na ordem `1.00` (nome normalizado + mesmo time, candidato único) → `0.95` (sobrenome/prefixo + mesmo time + atributos concordantes presentes em ambas as fontes; atributo ausente nunca conta) → `0.85` (sobrenome/prefixo + mesmo time, candidato único). Homônimos no mesmo time nunca recebem desempate arbitrário e exigem override manual (`OverrideRegistry` versionado com autor, motivo, timestamp UTC e replay idempotente). Sem par → aloca ID interno determinístico estável sem inventar equivalência cruzada.
  - `TeamAliasResolver` e `MatchIdentityResolver`: reconciliam times por `ExternalRef`/aliases normalizados e partidas por `ExternalRef` ou chave composta verificada `(competition, season, home, away, data_hora UTC)` com tolerância explícita de horário e janela de adiamento (confrontos invertidos nunca colidem; rodada isolada nunca identifica partida adiada).
  - `ApiFutebolIdentityClient` (`src/cbp/sources/api_futebol/`): restrito a identidade/esquema com `User-Agent` obrigatório; rejeita explicitamente o detalhe fixo do sandbox `test_` (`partida_id=27650` / ID divergente) com `SandboxFixedDetailError`. Sem catálogo AF válido, registra `cross_source_af_status="unavailable_d6_partial"` mantendo a ingestão ESPN + dadosfutebol 100% funcional.
  - `IngestOrchestrator` e CLI (`python -m cbp.ingest`): pipeline `coleta -> DTO -> identidade -> reconciliação de placar (preservando conflitos antes da projeção canônica via SourcePolicy) -> transação atômica por partida -> relatório de cobertura/proveniência`. Suporta `--source`, `--season`, `--competition`, `--dry-run` (sem escrita no SQLite), `--limit`, `--db-path`, `--cache-dir`, `--overrides-path`.
- **Etapa 08 (`xg` parser e reconciliação):** Parser determinístico de chutes a partir do commentary ESPN com correlação VAR e reconciliação por lado (`src/cbp/xg/patterns.py`, `src/cbp/xg/parser.py`, `src/cbp/xg/__main__.py`):
  - Extrai chutes convencionais, gols, gols contra (`Own Goal by X, Team.`), pênaltis (excluindo disputas de pênaltis pós-jogo), zonas (preservando `None` quando ausente em `ParsedShot`), `body_kind`, `assisted` e `distance_hint`, mantendo `source_event_id` e `ordem` (múltiplos eventos no mesmo minuto permanecem distintos).
  - **Correlação VAR:** vincula `GOAL OVERTURNED BY VAR` / `VAR Decision: No Goal` ao evento original anterior por ordem/jogador/time, marcando `var_overturned=True`, `validade=ANNULLED` e `annulled_by_event_id`. Decisões VAR sem vínculo seguro ou ambíguas entram em **quarentena** com motivo explícito.
  - **Gols contra:** creditados ao time beneficiário (adversário) na reconciliação de placar e excluídos da amostra de chutes ofensivos convencionais.
  - **Reconciliação por lado e quarentena:** valida gols válidos e contagem de chutes convencionais contra `boxscore.totalShots` (`tolerância <= 2`) para mandante e visitante **independentemente** (detectando erro por lado mesmo com total global correto). Falhas/ambiguidades gravam `parser_runs.status='quarantined'` e bloqueiam derivados xG (`shots=()`), preservando intactos o placar e o boxscore válidos. Integrado ao `IngestOrchestrator` e reprocessável de forma idempotente via `parse_and_persist_match` (`StoreRepository.reprocess_match_parser`).
  - CLI `python -m cbp.xg --check --sample` (opera estritamente em snapshots pré-2026; bloqueia 2026).

### Limites atuais
- Ainda não há modelo de xG por chute (etapa 09), features (etapa 10), modelos P1/P2/P3 ou TUI executáveis (entregas das etapas 09–10 e 12–21).
- Cobertura histórica mínima de treino e exclusões (ex.: 2012 bloqueado para xG por ausência de commentary, ver [docs/COBERTURA.md](docs/COBERTURA.md)) são sempre medidas pelo inventário real; nenhuma contagem fixa substitui o inventário. Para temporadas históricas sem cobertura em `dadosfutebol`, a ingestão registra fallback explícito para ESPN.
- Sem catálogo `api-futebol` válido, o mapeamento cruzado de atletas [D6] é registrado como parcial (`unavailable_d6_partial`), sem bloquear a ingestão ESPN.
- Partidas quarentenadas pelo parser de chutes (sem commentary, VAR sem vínculo ou divergência de gols/chutes por lado) ficam bloqueadas para o treino/derivação de xG (etapa 09), sem apagar placares válidos.
- A política de canonicidade em `build_default_source_policy()` é explicitamente provisória (`provisional=True`, conforme PLANO §11 #1).
- Limites comerciais/operacionais em `default_origin_limits()` são padrões conservadores configuráveis e devem ser revalidados antes de coletas em rede; para histórico ausente em `dadosfutebol`, a ingestão usa fallback explícito ESPN.
- O lock `requirements.lock` fixa dependências para **Windows x86_64 + Python 3.12 + CPU**; testes de modelos/pipeline e treinos exigem a variante CUDA (ver seção abaixo).

## Instalação reproduzível (Windows PowerShell · lock base + variante CUDA)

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

### Instalação obrigatória CUDA para testes de modelos e treinos

O lock base permanece reproduzível para bootstrap/importação. A política vigente exige CUDA
em todos os testes de modelos/pipeline, treinos e inferência dos bundles. Não há fallback CPU.
Windows x86_64 / Python 3.12: instalar o lock base acima e aplicar a variante abaixo:

```powershell
.venv/Scripts/python -m pip install --require-hashes --no-deps -r requirements-gpu.lock
.venv/Scripts/python -m pip check
.venv/Scripts/python -c "import torch; assert torch.cuda.is_available(), 'CUDA indisponivel'; print(torch.__version__, torch.cuda.get_device_name(0))"
.venv/Scripts/python -m pytest tests/ -v
```

Variante verificada: PyTorch 2.11.0+cu130, runtime CUDA 13.0, setuptools 81.0.0,
XGBoost 3.4.1, RTX 3050 Laptop 6GB, driver 621.24. O wheel inclui runtime;
não requer instalar toolkit no sistema. Índice oficial: https://download.pytorch.org/whl/cu130/torch/.
A instalação precisa de espaço para wheel, extração e rollback; reservar pelo menos 8 GB livres.
O wheel cu128 inicialmente tentou extrair sem espaço; cu130 foi instalado de cache oficial por
hardlink sem apagar cache. Hash validado contra o índice oficial. CPU no lock base não autoriza
treinos/testes de modelos em CPU.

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

## Store SQLite, idempotência, exportação Parquet e reconstrução do banco

- **Schema e integridade (`cbp.store.schema`, `cbp.store.db`):**
  - Toda conexão ativa `PRAGMA foreign_keys = ON` e `PRAGMA journal_mode = WAL` (em disco), com `match_transaction(match_id)` atômica por partida (qualquer falha parcial faz rollback completo).
  - IDs internos devem estar resolvidos antes da gravação; `ExternalRef` e overrides manuais validam a existência da entidade interna alvo antes de persistir (`UnresolvedEntityError`).
- **Idempotência e proveniência (`cbp.store.repository`):**
  - `match_stats` usa `UNIQUE (match_id, entity_id, scope, metric_key, source)` — `value` e `fetched_at` ficam fora da chave e são atualizados in-place em reingestões, enquanto fontes e escopos distintos coexistem.
  - `raw_snapshots` preserva todas as revisões por `(source, endpoint, resource_key, content_hash)` com `revision` monotônica; hashes idênticos apenas atualizam `last_checked_at`.
  - `match_events` e `shots` usam `UNIQUE (source, match_id, source_event_id)` (com helpers determinísticos incluindo `ordem`), nunca apenas `(match_id, minuto, player_id)`.
  - `reprocess_match_parser(...)` reprocessa chutes/estatísticas/eventos derivados (`derivation_kind='parser'`) em uma única transação atômica, removendo derivações obsoletas (e previsões xG ligadas a chutes removidos) sem alterar observações brutas de boxscore.
  - `xg_predictions` usa `UNIQUE (shot_id, model_version, cutoff, is_oof, fold_id)`, garantindo que previsões de ajuste final (`is_oof=False`) jamais sobrescrevam previsões OOF (`is_oof=True`).
- **Exportação Parquet reproduzível:**
  - `repo.export_table_to_parquet(table_name, output_path)`, `repo.export_resolved_stats_to_parquet(...)` (com `SourcePolicy` injetada) e `repo.export_all_parquet(output_dir)` usam schemas PyArrow explícitos (`int64`, `double`, `bool`, `timestamp[us, tz=UTC]`, `date32`, `list<string>`), ordenação determinística, metadados de versão/proveniência/contagem no arquivo Parquet e `manifest.json` com SHA-256.
- **Reconstrução do banco a partir de snapshots brutos (dev/replay):**
  - Em desenvolvimento, `db.recreate()` remove apenas os arquivos SQLite (`.sqlite`, `-wal`, `-shm`) e reaplica o schema limpo sem apagar os snapshots brutos em disco (`data/cache/`).
  - Para reconstruir o banco completo: recriar o SQLite com `db.recreate()` (ou apagar o arquivo SQLite) e reexecutar o replay da ingestão/parser sobre os snapshots brutos preservados (etapas 07–08) e os overrides versionados de `ExternalRef`, seguido de `repo.export_all_parquet(...)` para regenerar os Parquets determinísticos.

## CLI da fonte ESPN (`python -m cbp.sources.espn`)

```powershell
# Validar plano sem rede ou escrita em disco
.venv/Scripts/python -m cbp.sources.espn --pilot --dry-run

# Consultar scoreboard de uma temporada (local-first via RawCache)
.venv/Scripts/python -m cbp.sources.espn --season 2025 --limit 500

# Consultar summary de uma partida ou roster atual de um clube
.venv/Scripts/python -m cbp.sources.espn --event-id 732792
.venv/Scripts/python -m cbp.sources.espn --team-id 3458

# Executar piloto histórico estratificado (2012, 2018 e 2022-2025; bloqueia 2026)
.venv/Scripts/python -m cbp.sources.espn --pilot --samples-per-season 5 --output-dir artifacts/espn_pilot
```

## CLI de ingestão orquestrada (`python -m cbp.ingest`)

```powershell
# Simulação dry-run (não cria nem escreve no SQLite)
.venv/Scripts/python -m cbp.ingest --source espn --season 2025 --dry-run --limit 5

# Ingestão transacional idempotente (ex.: amostra da temporada de desenvolvimento 2025)
.venv/Scripts/python -m cbp.ingest --source espn --season 2025 --limit 5 --db-path data/cbp.sqlite --cache-dir cache
```

## Odds de mercado (`football_data`) e harness temporal (`cbp.eval`, etapa 11)

- **Fonte `football_data`** (`src/cbp/sources/football_data/`): baixa/carrega `BRA.csv` (`FootballDataClient`), valida odds decimais `> 1.0`, distingue abertura (`OddsType.OPENING`) vs. fechamento (`OddsType.CLOSING`) e vincula com segurança a partidas já existentes no SQLite via `TeamAliasResolver` e chave composta verificada (`FootballDataIngestor`), sem fabricar partidas nem presumir cobertura fixa. O `BRA.csv` padrão não possui timestamp verificável de abertura (`observed_at=None`) e alimenta exclusivamente o benchmark retrospectivo de fechamento.
- **Particionamento versionado** (`config/temporal_splits.json` + `cbp.eval.walk_forward`): desenvolvimento `2022–2025` (warmup opcional `2012–2021` para xG auxiliar), últimos `20%` ordenados de `2025` reservados à calibração P1 sem dividir horários simultâneos, teste `2026` congelado e excluído de OOF/tuning/calibração. Dobras externas (OOF) e internas (tuning) ordenam por `kickoff_utc` real (nunca por `rodada`), aplicam gap padrão de `7` dias e expõem `train_cutoff_utc`, `auxiliary_xg_cutoff_utc` e `preprocessor_train_ids`.
- **Métricas, baselines e auditoria de vazamento** (`cbp.eval.metrics`, `cbp.eval.leakage`): Log-Loss multiclasse (`H/D/A`), Brier multiclasse (`sum_c (p_c - y_c)^2`, uniforme = `2/3`), Top-label ECE com 10 bins fixos uniformes em `[0, 1]`, acurácia e recall por classe (`D`). Normaliza `1/odds` removendo overround (vetor bruto `1/odds` é rejeitado pelas métricas e serve apenas para auditoria de margem). Reporta universo global + interseção pareada com odds, cobertura e aviso de horizonte retrospectivo. Inclui baseline de frequências do treino, baseline neutro de médias de gols (Poisson) compartilhado com P2, testes de invariância temporal (mutação do futuro e do resultado atual), `FitCutoffAuditor` e controle auxiliar de permutação do alvo.

## Modelo de xG realizado por chute (`cbp.xg`, etapa 09)

- **Features estritamente pré-desfecho (`src/cbp/xg/features.py`):** `build_shot_features(...)` extrai exclusivamente descritores disponíveis antes do chute (`zone` one-hot, `body_kind` one-hot, `distance_bucket`, `is_first_half`, `minuto_missing`, `score_state` reconstruído estritamente de eventos válidos anteriores na `ordem` real — inclusive no mesmo minuto —, `is_penalty` e `is_header`). Proíbe colunas pós-desfecho (`result`, `xg_shot`, `var_overturned`, `is_big_chance`, `placar_m`, `placar_v`, `raw_text`). `audit_optional_shot_descriptors(...)` audita `assisted` exclusivamente no treino e descarta o campo se houver presença condicionada ao rótulo.
- **Modelo, calibração e agregação (`src/cbp/xg/model.py`):** `ShotXGModel` usa XGBoost binário (`binary:logistic`, `eval_metric="logloss"`) sobre chutes ofensivos válidos (excluindo gols contra, chutes anulados por VAR e partidas em quarentena), com calibração pós-hoc (`isotonic` ou `temperature`) ajustada em bloco temporal anterior separado do treino base e do bloco previsto. `aggregate_match_xg(...)` agrega `xg_team` (= soma exata de probabilidades em `[0, n_valid_shots]`), `xg_diff` (`home - away`) e `xg_chain` acumulado por temporada, com comparação contra `TrainGoalRateBaseline` (Log-Loss/Brier/ECE por chute) e `TrainTeamGoalAverageBaseline` (MAE agregado por time-partida). Bundles são serializados sem pickle (`xgb_booster.ubj` + `model_state.json` + `bundle_manifest.json`).
- **Treino OOF temporal, regimes congelados (§14) e CLI (`src/cbp/xg/train.py`):**
  - `generate_temporal_oof_xg(...)` usa `WalkForwardHarness` (etapa 11), bloqueia `2026` no modo de desenvolvimento, aplica gates operacionais por split (ambas as classes em treino base e calibração, cobertura mínima configurável) e marca/exclui períodos sem aquecimento suficiente sem jamais preencher com previsões in-sample.
  - `train_frozen_xg_bundle(...)` gera os dois regimes congelados da §14 (`pre_p1_calibration`, estritamente anterior ao bloco reservado de calibração P1; e `full_dev_2025`, até o fim de 2025 sem tocar 2026). A persistência no SQLite mantém `is_oof=True` e `is_oof=False` em linhas separadas sem sobrescrever o histórico OOF.

```powershell
# Treino OOF temporal de desenvolvimento e exportacao dos bundles congelados (bloqueia 2026)
.venv/Scripts/python -m cbp.xg.train --db-path data/cbp.db --artifacts-dir artifacts/xg --calibration-method isotonic --persist
```

## Pipeline de features com disponibilidade temporal (`cbp.features`, etapa 10)

- **Cutoff T-24h e política de disponibilidade (`src/cbp/features/elo.py`):** toda previsão usa `cutoff_utc = kickoff_utc - 24h` (timezone-aware UTC). Partidas são ordenadas por `kickoff_utc` real (nunca por `rodada`), mantendo horários simultâneos isolados. Para resultados/boxscores históricos sem timestamp de publicação verificável, aplica-se a hipótese conservadora declarada `kickoff_utc + 3h + 24h` (`availability_mode="assumed"`, margem configurável para sensibilidade); `fetched_at` nunca prova disponibilidade passada.
- **Elo incremental e janelas móveis defasadas (`src/cbp/features/elo.py`, `src/cbp/features/rolling.py`):** `compute_pre_match_elo(...)`, `compute_team_rolling_features(...)` (janelas `5, 10, 20, 40` selecionáveis apenas no desenvolvimento interno) e `compute_point_in_time_standings_pressure(...)` filtram estritamente por `available_at <= cutoff_utc` e `match_id != target_match_id`. Valores ausentes no primeiro jogo ou em métricas faltantes são preservados como `NaN` (nunca fabricados como `0`).
- **Escalações, odds e representações tabular/sequencial (`src/cbp/features/tabular.py`, `src/cbp/features/sequential.py`):** escalações oficiais com `observed_at > cutoff_utc` ou `observed_at=None` são excluídas (`official_lineup_available=0.0`); odds de fechamento (`OddsType.CLOSING`) nunca entram como feature; odds de abertura (`OddsType.OPENING`) só entram se houver `observed_at <= cutoff_utc` verificável. `TabularFeaturePreprocessor` ajusta mediana/padronização apenas no treino com indicadores `<col>__is_missing`. `build_sequential_features(...)` gera tensores `(n_matches, k, 2 * F)` (`[home || away]` em ordem cronológica, right-padded) e `SequentialFeatureScaler` ignora estritamente posições de padding no `fit()`.
- **Feature store unificado (`src/cbp/features/store.py`):** `FeatureStore` (`from_repository` ou em memória) expõe a mesma API as-of (`build_tabular`, `build_sequences`, `build_all`) para snapshots históricos e partidas futuras sem placar/resultado, preservando `cutoff_hours`, `xg_model_version`, `schema_version` e `schema_hash` SHA-256 determinístico.

## Modelo tabular XGBoost e tuning temporal aninhado (`cbp.models`, etapa 12)

- **Contrato base (`src/cbp/models/base.py`):** `BaseMatchModel` (`fit`, `predict_proba`, `save`, `load`) impõe ordem canônica `("H", "D", "A")`, validação de probabilidades somando `1.0` e `ModelArtifactMetadata` com `feature_schema`, `schema_hash`, `model_version`, `cutoff_utc`, `cutoff_hours`, `xg_model_version` e `preprocessor_state`.
- **XGBoost multiclasse (`src/cbp/models/xgboost_model.py`):** `XGBoostMatchModel` (`objective="multi:softprob"`, `num_class=3`, `eval_metric="mlogloss"`) ajusta `TabularFeaturePreprocessor` estritamente no treino e persiste sem pickle (`xgb_booster.ubj` + `model_manifest.json`).
- **DNN tabular PyTorch (`src/cbp/models/dnn_model.py`, etapa 13):** `TabularDNNModel` implementa MLP de `2–4` camadas ocultas (`Linear -> BatchNorm1d -> ReLU -> Dropout`, L2 `weight_decay` via `AdamW`), retornando `logits` brutos no `forward()` para `CrossEntropyLoss` e aplicando `softmax` somente em `predict_proba()` sob `eval()` + `torch.no_grad()`. Ajusta imputador de mediana + `StandardScaler` (`TabularFeaturePreprocessor(standardize=True)`) exclusivamente no treino e serializa pesos (`dnn_weights.pt`, `weights_only=True`) + manifesto JSON com o estado do preprocessador. Early stopping usa apenas a cauda interna do split de treino. CUDA é obrigatória (`device="cuda"` padrão, sem fallback CPU); reproducibilidade em CUDA com seed fixada tem tolerância documentada `DNN_REPRODUCIBILITY_ATOL = 1e-5` (sem exigir igualdade bit a bit entre CPU e GPU).
- **LSTM sequencial PyTorch (`src/cbp/models/lstm_model.py`, etapa 14):** `SequenceLSTMModel` (`SequenceLSTMNet`, `nn.LSTM` puro com `1–2` camadas, `batch_first=True`, `dropout` inter-camadas apenas quando `num_layers > 1`, sem argumentos Keras) processa tensores `(n_matches, k, 2 * F)` com `pack_padded_sequence` para selecionar o último timestep válido e vetor explícito de cobertura `[home_len / k, away_len / k]` (suportando `length == 0` sem inventar jogos). `SequentialFeatureScaler` ignora estritamente padding no `fit()` e é serializado junto aos pesos (`lstm_weights.pt`, `weights_only=True`, `LSTM_REPRODUCIBILITY_ATOL = 1e-5`). Inclui ablação de ordem (`ablate_sequence_order`, `run_lstm_order_ablation`) comparando LSTM ordenada vs. sem ordem vs. XGBoost nas mesmas dobras walk-forward.
- **Tuning Bayesiano aninhado (`src/cbp/models/tuning.py`):** `tune_on_inner_folds(...)` e `run_nested_temporal_oof(...)` fornecem interface comum Optuna (orçamento inicial `20` trials com tempo decorrido registrado) reutilizável por XGBoost, DNN e LSTM. A busca executa exclusivamente nas dobras internas estritamente anteriores a cada bloco OOF externo, sem consultar rótulos OOF, bloco reservado de calibração P1 ou teste final `2026`.

- **Predições OOF temporais aninhadas (`src/cbp/models/oof.py`, etapa 15):** `generate_oof(...)` instancia um modelo fresco por dobra externa e por trial interno para cada especificação em `model_specs` (`XGBoost`, `DNN`, `LSTM`), executa o tuning interno estritamente no passado, audita cortes de treino, tuning e xG auxiliar via `FitCutoffAuditor`, e exclui estritamente aquecimento (`warmup`), bloco reservado de calibração P1 (`calibration_p1`) e teste final `2026`. `OOFBundle` persiste `oof_predictions.parquet` + `oof_manifest.json` (sem pickle) com hashes SHA-256 de proveniência (`oof_match_ids_sha256`, `train_ids_sha256`, `tuning_ids_sha256`, `aux_xg_ids_sha256`, exclusões) e validação de integridade no `load()`.
- **Stacking e artefato de inferência P1 (`src/cbp/models/stacking.py`, `src/cbp/models/bundle.py`, etapa 16):** `StackedEnsemble` (regressão logística multinomial) recebe exclusivamente probabilidades OOF (`3 * n_models` colunas em ordem `H/D/A`, rejeitando features brutas), seleciona `C` em validação temporal interna pré-calibração e expõe coeficientes `(3, 3 * n_models)` com nota explícita de não causalidade. `compare_stacking_baselines_oof(...)` compara fora da amostra `train_frequency_baseline`, `xgboost`, `simple_average`, `weighted_average` e `stacked_logistic`, preservando interseção pareada de mercado. `P1EnsembleBundle` persiste sem pickle os modelos base finais, preprocessadores, meta-aprendiz, `schema_hash`, `cutoff_hours` e `xg_model_version`, permitindo `predict_future_matches(...)` sem retreinamento e bloqueando divergência de contrato (`BundleCompatibilityError`).

```powershell
# Treino OOF aninhado por modelo individual (bloqueia 2026)
.venv/Scripts/python -m cbp.models.tuning --model xgboost --develop --trials 20 --db-path data/cbp.db --xg-model-version xg_xgb_v1_oof
.venv/Scripts/python -m cbp.models.tuning --model dnn --device cuda --develop --trials 20 --db-path data/cbp.db --xg-model-version xg_xgb_v1_oof
.venv/Scripts/python -m cbp.models.tuning --model lstm --device cuda --develop --trials 20 --db-path data/cbp.db --xg-model-version xg_xgb_v1_oof

# Geracao da matriz OOF alinhada (XGBoost + DNN + LSTM) para stacking (bloqueia 2026)
.venv/Scripts/python -m cbp.models.oof --develop --trials 20 --output-dir artifacts/oof --db-path data/cbp.db --xg-model-version xg_xgb_v1_oof
```

## Calibração pós-hoc e avaliação sem fit (`cbp.models.calibration`, `cbp.models.evaluation`, etapa 17)

- **Calibradores multiclasse (`src/cbp/models/calibration.py`):** `TemperatureScaling` (padrão) opera sobre log-probabilidades clipadas com `T > 0` e garante identidade exata para `T == 1.0`; `MulticlassIsotonicCalibrator` (opcional) aplica PAVA por classe em CUDA com renormalização, fallback explícito quando a soma degenera e nota de que **não** preserva argmax/ranking. Ambos serializam em JSON puro (sem pickle) e, uma vez congelados, recusam qualquer `fit` posterior (`RuntimeError`).
- **Seleção estritamente anterior ao bloco reservado:** `select_calibration_method_internal(...)` compara `temperature` / `isotonic` / `none` por Log-Loss médio em splits temporais internos construídos sobre a matriz OOF **anterior** ao bloco reservado de 2025, usando `build_meta_temporal_splits`. Rejeita `2026`, IDs proibidos, kickoff `>= calibration_cutoff_utc`, temporadas fora de `2022–2025`, duplicatas e kickoffs fora de ordem; registra `selection_ids_sha256` e `selection_end_utc` como prova de que a seleção não tocou o bloco reservado.
- **Ajuste exclusivo no bloco reservado e congelamento (§14, R17):** `fit_and_freeze_calibrated_bundle(...)` exige que os modelos base e o meta-aprendiz tenham sido ajustados **antes** do cutoff `T-24h` do bloco reservado (hashes de IDs de treino e de OOF conferidos contra o manifesto), que o auxiliar de xG do bundle seja o regime `pre_p1_calibration` com hashes de arquivos íntegros e que `calibration_cutoff_utc` do auxiliar coincida com o artefato efetivo. O bundle resultante é congelado (`frozen=True`), o calibrador é aplicado em `predict_proba_from_snapshot(...)` e qualquer `fit` posterior — inclusive via `bundle.base_models[...]` — é recusado.
- **Portão de classes ausentes:** se o bloco reservado não contiver as três classes `H/D/A`, o bundle é congelado **sem** calibrador e com estado explícito (`calibration_status="uncalibrated_missing_class"`); com `block_on_missing_class=True` a publicação é bloqueada. Nada é calibrado silenciosamente.
- **Avaliação sem fit (`src/cbp/models/evaluation.py`):** `evaluate_ensemble(...)` mede Log-Loss, Brier, ECE, acurácia e recall por classe, bins de confiabilidade (`reliability_bins`) e intervalos de incerteza percentuais por **blocos temporais** (`temporal_block_bootstrap`, reamostragem de blocos-calendário inteiros, não iid). Compara o mercado de forma **pareada**, preservando a cobertura global (partidas sem odds não são excluídas da avaliação global) e expondo explicitamente que o benchmark de fechamento tem horizonte distinto de `T-24h`. `season` e `kickoff_utc` são conferidos como canais independentes: uma partida de 2026 rotulada como 2025 é rejeitada.
- **Portão do teste reservado:** `mode="final_test_2026"` exige os três bundles `p1`/`p2`/`p3` presentes e **congelados** (`assert_frozen_bundles`) e aceita exclusivamente partidas de 2026; qualquer bundle não congelado bloqueia a avaliação final.

```powershell
# Testes da etapa 17 (executam em GPU; falham explicitamente sem CUDA)
.venv/Scripts/python -m pytest tests/models/test_calibration.py tests/models/test_evaluation.py -v
```

## Modelo P3: xG pré-jogo (`cbp.models.prematch_xg`, etapa 18)

- **Regressor dual-output não negativo (`src/cbp/models/prematch_xg.py`):** `PreMatchXGRegressor` ajusta dois regressores XGBoost (mandante e visitante) com `TabularFeaturePreprocessor` ajustado estritamente no treino, emitindo duas saídas estritamente não negativas (`xg_home_pred >= 0`, `xg_away_pred >= 0`) exclusivamente a partir de features pré-jogo em `T-24h` (`FeatureStore`). Colunas pós-jogo, alvos realizados, odds de fechamento e xG previsto circular são rejeitados (`PreMatchXGSchemaError`).
- **Alvos OOF versionados e portão de viabilidade (`src/cbp/models/train_prematch_xg.py`):** o alvo supervisionado (`PreMatchXGTarget`) exige estritamente `is_oof=True` e proveniência válida (`xg_model_version`, `xg_cutoff <= kickoff_utc`) gerada pela etapa 09. Partidas sem alvo OOF válido ou quarentenadas pelo parser são excluídas e contabilizadas em `TargetCoverageReport` — nunca preenchidas com xG in-sample. Sem alvos OOF suficientes ou sem splits walk-forward viáveis, o treino é bloqueado (`PreMatchXGFeasibilityError`). A temporada `2026` (`final_test_seasons`) é estritamente bloqueada no modo de desenvolvimento (`FinalTestLeakageError`).
- **Walk-forward interno, baselines e estratificação:** `run_prematch_xg_walk_forward(...)` executa seleção interna temporal de hiperparâmetros estritamente dentro do treino de cada dobra externa (`<= 2025`), comparando MAE e RMSE por lado (mandante e visitante) contra `TrainHistoricalXGBaseline` ajustado apenas no treino, estratificado por cobertura do alvo (`both_sides_with_shots`, `single_side_with_shots`, `zero_valid_shots`) e por temporada.
- **Bundle congelado sem pickle e inferência futura:** `save_prematch_xg_bundle(...)` / `load_prematch_xg_bundle(...)` persistem `home_booster.ubj`, `away_booster.ubj`, `preprocessor_state.json`, `model_state.json` e `bundle_manifest.json` (`feature_schema_hash`, `cutoff_hours`, `xg_target_model_version`, `frozen`, versões). `predict_with_p3_bundle(...)` aceita partidas futuras sem chutes, escalação oficial ou resultado (`TargetMatchSpec`) e valida `cutoff_hours` e `feature_schema_hash`.
- **Diagnósticos separados (R18, PLANO §4.1.3):**
  1. **Criação de chances (`compute_chance_creation_diagnostics`):** `xg_pred - xg_realized` (desvio entre expectativa pré-jogo de P3 e xG realizado pós-jogo).
  2. **Conversão (`compute_conversion_diagnostics`):** `goals - xg_realized` (diferença entre gols marcados e xG realizado, mantido estritamente separado da criação de chances e sem inferência causal).
- **Limites P3:** a qualidade do alvo P3 depende diretamente da cobertura e calibração do modelo auxiliar de xG por chute (etapa 09); partidas sem alvo OOF válido permanecem fora do treino até que haja cobertura OOF histórica.

```powershell
# Validar cobertura OOF sem treinar (dry-run, bloqueia 2026)
.venv/Scripts/python -m cbp.models.train_prematch_xg --db-path data/cbp.db --xg-model-version xg_v1 --dry-run

# Treino walk-forward dev (<= 2025) e exportacao do bundle congelado P3 + dev_manifest.json
.venv/Scripts/python -m cbp.models.train_prematch_xg --db-path data/cbp.db --artifacts-dir artifacts/p3_prematch_xg --xg-model-version xg_v1
```

## P2: distribuição de placares e avaliação final coordenada (`cbp.models.score_distribution`, `cbp.models.final_evaluation`, etapa 19)

- **Distribuição conjunta de placares (`src/cbp/models/score_distribution.py`):** as taxas de xG previstas por P3 são convertidas em lambdas estritamente positivos (`lambdas_from_xg_rates`) e corrigidas pela tabela canônica de Dixon-Coles (1997, JRSS-C 46(2):265-280), que ajusta **apenas** as quatro células de baixa pontuação: `τ(0,0)=1-λμρ`, `τ(0,1)=1+λρ`, `τ(1,0)=1+μρ`, `τ(1,1)=1-ρ`. Essa tabela preserva as marginais Poisson, logo a massa total do modelo é exatamente 1 **sem renormalização** — renormalizar o grid zeraria a cauda e viraria truncamento silencioso, que R19 proíbe.
- **Restrição de positividade por partida:** `dixon_coles_factors(...)` impõe o intervalo canônico `max(-1/λ, -1/μ) ≤ ρ ≤ min(1/(λμ), 1)` e **rejeita** qualquer `ρ` que tornaria um fator negativo (o limite depende dos lambdas; não é uma constante global). O erro é explícito, com o intervalo válido na mensagem.
- **Grid adaptativo com cauda contabilizada:** `build_adaptive_score_distribution(...)` cresce o grid até a massa de cauda cair abaixo de `tail_tolerance`; a cauda remanescente é reportada em `tail_prob` e nunca escondida. A massa total (grid + cauda) é sempre 1, verificada a cada construção.
- **Derivação de mercados:** `prob_exact_score` (placar exato dentro do grid; categoria agregada de cauda para placares fora dele), `over_2_5_prob`, `btts_prob` (soma no grid) e `hda_probs` (H/D/A derivado de P2, renormalizado no grid — contrato herdado de `cbp.eval.metrics.ScoreDistribution`).
- **Ajuste temporal de escala e `ρ`:** `fit_dixon_coles_params(...)` seleciona o par (escala, ρ) por Log-Loss do placar exato na **validação** temporal, exige validação estritamente posterior ao treino, e **recusa amostras de 2026**.
- **Bundle congelado sem pickle:** `save_score_distribution_bundle(...)` / `load_score_distribution_bundle(...)` persistem apenas `bundle_manifest.json`; `predict(...)` aplica os parâmetros congelados sem qualquer refit.
- **Comparação com baseline:** `compare_against_poisson_baseline(...)` usa o Poisson de médias de gols **do treino** como referência; a janela avaliada jamais alimenta o baseline.
- **P1 e P2 são saídas distintas:** o H/D/A do classificador (P1) e o H/D/A derivado da distribuição de placares (P2) são medidos e reportados separadamente. Não são multiplicados nem harmonizados, e nenhuma consistência entre eles é prometida.

A implementação está entregue; o treino real dos bundles e a avaliação final de 2026 permanecem pendentes. Os testes usam dados sintéticos. O runner ainda precisa implementar o portão persistente antes de ler desfechos e completar as métricas P3/baselines. O índice só considera a tarefa concluída após esses passos.

### Avaliação final de 2026 (`src/cbp/models/final_evaluation.py`)

- **Portão de congelamento:** `run_final_evaluation(...)` exige os três bundles (P1, P2, P3) com `frozen=True`; bundle não congelado bloqueia a avaliação (`TemporalSplitError`).
- **Janela exclusiva de 2026:** toda partida precisa ter `season=2026` **e** `kickoff_utc` em 2026, e o rótulo precisa ser coerente com o placar. Partida de 2025 é rejeitada.
- **Sem `fit` nem tuning:** a avaliação apenas mede as saídas já congeladas; o caminho de inferência não chama `fit` (verificado por teste).
- **Mercado preservado:** a comparação com odds é *pareada* e mantém o universo global — partidas sem odds nunca são excluídas da avaliação global; a taxa de cobertura é reportada.
- **Persistência:** `save_final_evaluation(...)` grava `report.json` e `manifest.json` sem sobrescrever uma avaliação existente; `load_final_evaluation(...)` confere o SHA-256 antes do carregamento, incluindo as impressões digitais dos três bundles e a limitação de que resultados de 2026 já foram inspecionados durante a investigação inicial — essa exposição é registrada, sem ajuste de modelo.

```powershell
# Testes da etapa 19 (P2 e avaliação final)
.venv/Scripts/python -m pytest tests/models/test_score_distribution.py tests/models/test_final_evaluation.py -v
```

## Comandos de validação entregues

```powershell
.venv/Scripts/python -m pytest tests/test_config.py -v
.venv/Scripts/python -m pytest tests/domain/ -v
.venv/Scripts/python -m pytest tests/sources/test_base.py -v
.venv/Scripts/python -m pytest tests/sources/test_http.py tests/sources/test_cache.py -v
.venv/Scripts/python -m pytest tests/sources/dadosfutebol/ -v
.venv/Scripts/python -m pytest tests/sources/espn/ -v
.venv/Scripts/python -m pytest tests/store/ -v
.venv/Scripts/python -m pytest tests/mapping/ tests/ingest/ tests/sources/api_futebol/ -v
.venv/Scripts/python -m pytest tests/xg/ -v
.venv/Scripts/python -m pytest tests/features/ -v
.venv/Scripts/python -m pytest tests/models/test_xgboost.py -v
.venv/Scripts/python -m pytest tests/models/test_dnn.py -v
.venv/Scripts/python -m pytest tests/models/test_lstm.py -v
.venv/Scripts/python -m pytest tests/models/test_oof.py -v
.venv/Scripts/python -m pytest tests/models/test_stacking.py -v
.venv/Scripts/python -m pytest tests/eval/ tests/sources/football_data/ -v
.venv/Scripts/python -m pytest tests/models/test_prematch_xg.py -v
.venv/Scripts/python -m pytest tests/ -v
.venv/Scripts/python -m cbp.xg --check --sample
.venv/Scripts/python -m cbp.sources.dadosfutebol --season 2026 --check --fixture tests/fixtures/dadosfutebol/rodadas_serieA.json
.venv/Scripts/python -c "import cbp.config; print(cbp.config.__file__)"
python scripts/gen_tasks.py --check
python scripts/verify_plan_excerpts.py docs/tasks --plan PLANO.md
python -m unittest discover -s tests/plan_tools -v
```

### Backend LSTM no Windows

Na combinacao local PyTorch 2.11.0+cu130/Windows, `nn.LSTM` com duas camadas e dropout apresentou encerramento nativo `0xC0000409` depois de um backward CUDA bem-sucedido. `SequenceLSTMNet` usa kernels ATen CUDA nesse caso, tanto no treino quanto na inferencia; os parametros e tensores permanecem na GPU. O teste `tests/models/test_gpu_policy.py::test_multilayer_lstm_cuda_backward_exits_cleanly` verifica tambem o codigo real de saida do subprocesso.

Validação do setup CUDA em 2026-12-02: `pytest tests/ -v`: **200 passed**,
66,76 s, exit 0; `tests/plan_tools`: **20 passed**; geração e excerpts OK.
Evidência local: `artifacts/setup/cuda-smoke.json`, `pytest-step0-final.log`.
Smoke reproduzível: `.venv/Scripts/python scripts/verify_cuda.py`.

Validação da implementação da etapa 19 (2026-12-02): **257 testes passaram**,
129,77 s, exit 0 em CUDA; 20/20 ferramentas do plano, geração e excerpts aprovados.
Log local: `artifacts/setup/pytest-etapa19-review.log`. Os bundles reais e a avaliação
final continuam pendentes; nenhuma métrica final real é declarada por esses testes.

### Runner real de desenvolvimento e portão final

```powershell
# Antes de iniciar o portão final: reaproveita o OOF já medido, validando sua proveniência.
.venv/Scripts/python -m cbp.models.train_bundles --db-path data/cbp.db --artifacts-dir artifacts --reuse-oof artifacts/oof_probe
# Alternativa de regeneração: omitir --reuse-oof; --trials 20 é o padrão.
# Somente depois dos três bundles congelados e de todos os checks: uma execução final.
.venv/Scripts/python -m cbp.models.run_final --db-path data/cbp.db --artifacts-dir artifacts --bootstrap 500
```

Treino concluído: P1/P3/P2 em `artifacts/{p1,p3,p2}/`; manifests de desenvolvimento
em cada pasta e `artifacts/training_manifest.json`. P1 e P3 incluem seus auxiliares
congelados em `bundle/auxiliary_xg/`. OOF é usado no treino; calibração/inferência P1
usa `pre_p1_calibration`, e P3 usa `full_dev_2025` na inferência. Essa mudança de regime
é identificada nos manifests. P1 selecionou `none` na validação interna e foi
congelado sem calibrador aplicado; não se presume benefício de temperatura.

O teste cria `artifacts/final_eval_2026/.started.json` antes de ler os desfechos,
registra hashes de modelos/baselines/SQLite e usa uma transação somente leitura.
Esse marcador persiste inclusive após falha; não o remova para reavaliar 2026.
Treino/refit de desenvolvimento fica bloqueado após abrir o portão final. Os testes
sintéticos isolados não retreinam os bundles reais. O piso positivo de P2 é `1e-6`,
aplicado tanto no desenvolvimento quanto na inferência de taxas P3 nulas.

Execução real concluída em 2026-12-02: treino P1/P3/P2 em 343,05 s e avaliação
coordenada única de 370 jogos de 2026, exit 0. Relatório: `artifacts/final_eval_2026/report.json`;
proveniência: `manifest.json` e `.started.json`. Odds pareadas: 333 jogos (fechamento,
horizonte distinto de T-24h); alvos xG: 326. P1 Log-Loss global 1,008286; P2
Log-Loss placar/cauda 2,815361; P3 MAE combinado 0,520323. Recall de empate P1 é zero.
A exposição prévia a 2026 limita a independência do teste. Os parágrafos anteriores
que descrevem execução pendente registram o estado anterior; a execução acima os encerra.

## TUI offline (`python -m cbp.tui`, etapa 20)

```powershell
.venv/Scripts/python -m cbp.tui --help
.venv/Scripts/python -m cbp.tui --db-path data/cbp.db --artifacts-dir artifacts proximas --limit 3
.venv/Scripts/python -m cbp.tui --db-path data/cbp.db --artifacts-dir artifacts partida ID_DA_PARTIDA
.venv/Scripts/python -m cbp.tui --db-path data/cbp.db --artifacts-dir artifacts xgol ID_DA_PARTIDA
.venv/Scripts/python -m cbp.tui --db-path data/cbp.db tabela --temporada 2026 --cutoff 2026-12-02T21:00:00Z
```

`proximas` lista os IDs locais; `--apos` aceita ISO 8601 com timezone. A TUI
abre SQLite somente leitura, nunca coleta nem treina. Mostra P1, P2 (H/D/A
condicional ao grid), P3, versões e cutoff, ausências de odds/escalação e
diagnósticos separados de criação/conversão. A tabela usa resultados disponíveis
pelo corte histórico presumido de 27h após kickoff; seu desempate local é declarado.
Limiares de baixa confiança (<50%) e discrepância (10 pp) são provisórios.
Odds de fechamento não geram sinal de valor em T-24h. Estados ausentes/incompatíveis
produzem erro útil; previsões que antecedem os cortes de treino são recusadas.
