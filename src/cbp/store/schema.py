"""Schema SQLite da camada de persistencia idempotente (PLANO §2.2, §2.3 e R06).

Principios estruturais:
- Todas as 12 entidades fechadas do dominio + PlayerAppearance + snapshots brutos
  (com historico de revisoes) + versoes de parser/modelo xG + previsoes xG versionadas.
- IDs internos sao resolvidos antes da gravacao; chaves estrangeiras (PRAGMA foreign_keys = ON)
  garantem integridade referencial.
- UNIQUE de estatisticas EAV em `match_stats`:
  `(match_id, entity_id, scope, metric_key, source)` — EXCLUINDO `value` e `fetched_at`,
  permitindo corrigir valores/timestamps in-place sem duplicar e preservando multiplas fontes.
- `external_refs` usa `UNIQUE(entity_type, source, external_id)` com confianca/metodo
  e tabela separada `external_ref_overrides` para auditoria de overrides manuais.
- `match_events` e `shots` usam `UNIQUE(source, match_id, source_event_id)` (e helper
  deterministico incluindo `ordem`), nunca apenas `(match_id, minuto, player_id)`.
- `xg_predictions` e versionada por `(shot_id, model_version, cutoff, is_oof, fold_id)`,
  impedindo que previsoes de ajuste final (`is_oof=0`) sobrescrevam OOF (`is_oof=1`).
"""

from __future__ import annotations

import hashlib

from cbp.domain import EntityType, SourceId, validate_source_id

SCHEMA_VERSION = "1.0.0"

ENTITY_TYPE_TABLES: dict[EntityType, tuple[str, str]] = {
    EntityType.COMPETITION: ("competitions", "id"),
    EntityType.TEAM: ("teams", "id"),
    EntityType.MATCH: ("matches", "id"),
    EntityType.PLAYER: ("players", "id"),
    EntityType.EVENT: ("match_events", "id"),
    EntityType.SHOT: ("shots", "shot_id"),
}

DDL_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS schema_metadata (
        key TEXT PRIMARY KEY CHECK (length(trim(key)) > 0),
        value TEXT NOT NULL,
        updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) > 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS competitions (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        nome TEXT NOT NULL CHECK (length(trim(nome)) > 0),
        temporada INTEGER NOT NULL CHECK (temporada >= 1900),
        tipo TEXT NOT NULL CHECK (
            tipo IN ('pontos_corridos', 'mata_mata', 'misto', 'desconhecido')
        ),
        status TEXT NOT NULL CHECK (
            status IN ('agendado', 'em_andamento', 'encerrado', 'cancelado', 'desconhecido')
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS teams (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        nome TEXT NOT NULL CHECK (length(trim(nome)) > 0),
        nome_popular TEXT,
        sigla TEXT,
        escudo TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS matches (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        competition_id TEXT NOT NULL REFERENCES competitions(id),
        season INTEGER NOT NULL CHECK (season >= 1900),
        rodada INTEGER CHECK (rodada IS NULL OR rodada >= 1),
        data_hora TEXT,
        mandante_id TEXT NOT NULL REFERENCES teams(id),
        visitante_id TEXT NOT NULL REFERENCES teams(id),
        placar_m INTEGER CHECK (placar_m IS NULL OR placar_m >= 0),
        placar_v INTEGER CHECK (placar_v IS NULL OR placar_v >= 0),
        status TEXT NOT NULL CHECK (
            status IN (
                'agendado', 'em_andamento', 'finalizado',
                'adiado', 'cancelado', 'suspenso', 'desconhecido'
            )
        ),
        mando TEXT NOT NULL CHECK (
            mando IN ('mandante_normal', 'neutro', 'invertido', 'desconhecido')
        ),
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        CHECK (mandante_id != visitante_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS match_field_provenance (
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        field_name TEXT NOT NULL CHECK (length(trim(field_name)) > 0),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        observed_at TEXT,
        PRIMARY KEY (match_id, field_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS players (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        nome TEXT NOT NULL CHECK (length(trim(nome)) > 0),
        nome_popular TEXT,
        data_nascimento TEXT,
        altura REAL CHECK (altura IS NULL OR altura > 0),
        peso REAL CHECK (peso IS NULL OR peso > 0),
        nacionalidade TEXT,
        posicao TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS parser_versions (
        version TEXT PRIMARY KEY CHECK (length(trim(version)) > 0),
        description TEXT,
        code_hash TEXT,
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS xg_model_versions (
        model_version TEXT PRIMARY KEY CHECK (length(trim(model_version)) > 0),
        parser_version TEXT REFERENCES parser_versions(version),
        training_cutoff TEXT NOT NULL CHECK (length(trim(training_cutoff)) > 0),
        calibration_method TEXT,
        artifact_path TEXT,
        metadata_json TEXT,
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS match_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        entity_id TEXT NOT NULL CHECK (length(trim(entity_id)) > 0),
        team_id TEXT REFERENCES teams(id),
        player_id TEXT REFERENCES players(id),
        scope TEXT NOT NULL CHECK (scope IN ('team', 'player', 'match')),
        side TEXT CHECK (side IS NULL OR side IN ('home', 'away')),
        metric_key TEXT NOT NULL CHECK (length(trim(metric_key)) > 0),
        value REAL NOT NULL,
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        observed_at TEXT,
        unit TEXT,
        definition_id TEXT,
        derivation_kind TEXT,
        parser_version TEXT REFERENCES parser_versions(version),
        UNIQUE (match_id, entity_id, scope, metric_key, source),
        CHECK (
            (scope = 'team' AND team_id IS NOT NULL AND player_id IS NULL AND entity_id = team_id AND side IS NOT NULL)
            OR (scope = 'player' AND player_id IS NOT NULL AND team_id IS NULL AND entity_id = player_id AND side IS NULL)
            OR (scope = 'match' AND team_id IS NULL AND player_id IS NULL AND entity_id = match_id AND side IS NULL)
        )
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS match_events (
        id TEXT PRIMARY KEY CHECK (length(trim(id)) > 0),
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        source_event_id TEXT NOT NULL CHECK (length(trim(source_event_id)) > 0),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        ordem INTEGER NOT NULL CHECK (ordem >= 0),
        minuto INTEGER CHECK (minuto IS NULL OR minuto >= 0),
        acrescimo INTEGER CHECK (acrescimo IS NULL OR acrescimo >= 0),
        tipo TEXT NOT NULL CHECK (
            tipo IN (
                'gol', 'gol_contra', 'gol_penalti', 'cartao_amarelo',
                'cartao_vermelho', 'segundo_amarelo', 'substituicao',
                'decisao_var', 'outro'
            )
        ),
        player_id TEXT REFERENCES players(id),
        team_id TEXT REFERENCES teams(id),
        descricao TEXT,
        validade TEXT NOT NULL CHECK (
            validade IN ('valido', 'anulado', 'quarentena', 'desconhecido')
        ),
        annulled_by_event_id TEXT,
        derivation_kind TEXT,
        parser_version TEXT REFERENCES parser_versions(version),
        UNIQUE (source, match_id, source_event_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS shots (
        shot_id TEXT PRIMARY KEY CHECK (length(trim(shot_id)) > 0),
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        source_event_id TEXT NOT NULL CHECK (length(trim(source_event_id)) > 0),
        ordem INTEGER NOT NULL CHECK (ordem >= 0),
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        team_id TEXT NOT NULL REFERENCES teams(id),
        player_id TEXT REFERENCES players(id),
        minuto INTEGER CHECK (minuto IS NULL OR minuto >= 0),
        acrescimo INTEGER CHECK (acrescimo IS NULL OR acrescimo >= 0),
        result TEXT NOT NULL CHECK (
            result IN ('gol', 'errado', 'defendido', 'bloqueado', 'contra')
        ),
        zone TEXT NOT NULL CHECK (
            zone IN (
                'muito_perto', 'pequena_area', 'centro_area', 'lateral_area',
                'area_penalti', 'entrada_area', 'fora_area', 'desconhecida'
            )
        ),
        body_kind TEXT NOT NULL CHECK (
            body_kind IN (
                'pe_direito', 'pe_esquerdo', 'cabeceio', 'falta',
                'penalti', 'voleio', 'outro', 'desconhecido'
            )
        ),
        assisted INTEGER CHECK (assisted IS NULL OR assisted IN (0, 1)),
        is_penalty INTEGER NOT NULL DEFAULT 0 CHECK (is_penalty IN (0, 1)),
        var_overturned INTEGER NOT NULL DEFAULT 0 CHECK (var_overturned IN (0, 1)),
        xg_shot REAL CHECK (xg_shot IS NULL OR (xg_shot >= 0.0 AND xg_shot <= 1.0)),
        validade TEXT NOT NULL CHECK (
            validade IN ('valido', 'anulado', 'quarentena', 'desconhecido')
        ),
        annulled_by_event_id TEXT,
        distance_hint TEXT,
        parser_version TEXT REFERENCES parser_versions(version),
        UNIQUE (source, match_id, source_event_id),
        CHECK (NOT (var_overturned = 1 AND validade = 'valido'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS team_aliases (
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        alias_normalizado TEXT NOT NULL CHECK (length(trim(alias_normalizado)) > 0),
        team_id TEXT NOT NULL REFERENCES teams(id) ON DELETE CASCADE,
        PRIMARY KEY (source, alias_normalizado)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lineups (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        team_id TEXT NOT NULL REFERENCES teams(id),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        formacao TEXT,
        tecnico TEXT,
        observed_at TEXT,
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        UNIQUE (match_id, team_id, source)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lineup_players (
        lineup_id INTEGER NOT NULL REFERENCES lineups(id) ON DELETE CASCADE,
        player_id TEXT NOT NULL REFERENCES players(id),
        slot_role TEXT NOT NULL CHECK (slot_role IN ('starter', 'substitute')),
        position_order INTEGER NOT NULL CHECK (position_order >= 0),
        PRIMARY KEY (lineup_id, player_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS player_appearances (
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        player_id TEXT NOT NULL REFERENCES players(id),
        team_id TEXT NOT NULL REFERENCES teams(id),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        minutos INTEGER CHECK (minutos IS NULL OR (minutos >= 0 AND minutos <= 150)),
        papel TEXT CHECK (
            papel IS NULL OR papel IN ('titular', 'reserva', 'banco_nao_utilizado', 'desconhecido')
        ),
        observed_at TEXT,
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        validade TEXT NOT NULL CHECK (
            validade IN ('valido', 'anulado', 'quarentena', 'desconhecido')
        ),
        PRIMARY KEY (match_id, player_id, source)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS market_odds (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        bookmaker TEXT NOT NULL CHECK (length(trim(bookmaker)) > 0),
        tipo TEXT NOT NULL CHECK (tipo IN ('abertura', 'fechamento')),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        home REAL NOT NULL CHECK (home > 1.0),
        draw REAL NOT NULL CHECK (draw > 1.0),
        away REAL NOT NULL CHECK (away > 1.0),
        observed_at TEXT,
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        UNIQUE (match_id, bookmaker, tipo, source)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS external_refs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        entity_type TEXT NOT NULL CHECK (
            entity_type IN ('competition', 'team', 'match', 'player', 'event', 'shot')
        ),
        entity_id TEXT NOT NULL CHECK (length(trim(entity_id)) > 0),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        external_id TEXT NOT NULL CHECK (length(trim(external_id)) > 0),
        metodo TEXT NOT NULL CHECK (
            metodo IN (
                'id_externo', 'nome_exato_time', 'sobrenome_time_atributos',
                'sobrenome_time', 'chave_composta', 'override_manual'
            )
        ),
        confianca REAL NOT NULL CHECK (confianca >= 0.0 AND confianca <= 1.0),
        updated_at TEXT NOT NULL CHECK (length(trim(updated_at)) > 0),
        UNIQUE (entity_type, source, external_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS external_ref_overrides (
        override_id INTEGER PRIMARY KEY AUTOINCREMENT,
        entity_type TEXT NOT NULL CHECK (
            entity_type IN ('competition', 'team', 'match', 'player', 'event', 'shot')
        ),
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        external_id TEXT NOT NULL CHECK (length(trim(external_id)) > 0),
        previous_entity_id TEXT,
        new_entity_id TEXT NOT NULL CHECK (length(trim(new_entity_id)) > 0),
        author TEXT NOT NULL CHECK (length(trim(author)) > 0),
        reason TEXT NOT NULL CHECK (length(trim(reason)) > 0),
        created_at TEXT NOT NULL CHECK (length(trim(created_at)) > 0)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS raw_snapshots (
        snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        endpoint TEXT NOT NULL CHECK (length(trim(endpoint)) > 0),
        resource_key TEXT NOT NULL CHECK (length(trim(resource_key)) > 0),
        revision INTEGER NOT NULL CHECK (revision >= 1),
        content_hash TEXT NOT NULL CHECK (length(trim(content_hash)) > 0),
        storage_path TEXT NOT NULL CHECK (length(trim(storage_path)) > 0),
        http_status INTEGER CHECK (http_status IS NULL OR (http_status >= 100 AND http_status <= 599)),
        match_id TEXT REFERENCES matches(id) ON DELETE SET NULL,
        fetched_at TEXT NOT NULL CHECK (length(trim(fetched_at)) > 0),
        last_checked_at TEXT NOT NULL CHECK (length(trim(last_checked_at)) > 0),
        payload_bytes INTEGER CHECK (payload_bytes IS NULL OR payload_bytes >= 0),
        metadata_json TEXT,
        UNIQUE (source, endpoint, resource_key, revision),
        UNIQUE (source, endpoint, resource_key, content_hash)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS xg_predictions (
        prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
        shot_id TEXT NOT NULL REFERENCES shots(shot_id) ON DELETE CASCADE,
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        model_version TEXT NOT NULL REFERENCES xg_model_versions(model_version),
        cutoff TEXT NOT NULL CHECK (length(trim(cutoff)) > 0),
        is_oof INTEGER NOT NULL CHECK (is_oof IN (0, 1)),
        fold_id TEXT NOT NULL DEFAULT '',
        xg_prob REAL NOT NULL CHECK (xg_prob >= 0.0 AND xg_prob <= 1.0),
        raw_score REAL,
        predicted_at TEXT NOT NULL CHECK (length(trim(predicted_at)) > 0),
        UNIQUE (shot_id, model_version, cutoff, is_oof, fold_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS parser_runs (
        run_id INTEGER PRIMARY KEY AUTOINCREMENT,
        match_id TEXT NOT NULL REFERENCES matches(id) ON DELETE CASCADE,
        source TEXT NOT NULL CHECK (length(trim(source)) > 0),
        parser_version TEXT NOT NULL REFERENCES parser_versions(version),
        raw_snapshot_id INTEGER REFERENCES raw_snapshots(snapshot_id) ON DELETE SET NULL,
        shots_count INTEGER NOT NULL CHECK (shots_count >= 0),
        derived_stats_count INTEGER NOT NULL CHECK (derived_stats_count >= 0),
        status TEXT NOT NULL CHECK (status IN ('ok', 'quarantined', 'failed')),
        notes TEXT,
        processed_at TEXT NOT NULL CHECK (length(trim(processed_at)) > 0)
    )
    """,
)

INDEX_STATEMENTS: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_matches_season_comp ON matches(season, competition_id, data_hora)",
    "CREATE INDEX IF NOT EXISTS idx_match_stats_lookup ON match_stats(match_id, scope, metric_key, source)",
    "CREATE INDEX IF NOT EXISTS idx_match_stats_entity ON match_stats(entity_id, scope, metric_key)",
    "CREATE INDEX IF NOT EXISTS idx_match_stats_derivation ON match_stats(match_id, source, derivation_kind)",
    "CREATE INDEX IF NOT EXISTS idx_match_events_match_ordem ON match_events(match_id, ordem)",
    "CREATE INDEX IF NOT EXISTS idx_shots_match_ordem ON shots(match_id, ordem)",
    "CREATE INDEX IF NOT EXISTS idx_shots_match_source ON shots(match_id, source)",
    "CREATE INDEX IF NOT EXISTS idx_player_appearances_player ON player_appearances(player_id, match_id)",
    "CREATE INDEX IF NOT EXISTS idx_market_odds_match_tipo ON market_odds(match_id, tipo, source)",
    "CREATE INDEX IF NOT EXISTS idx_external_refs_entity ON external_refs(entity_type, entity_id)",
    "CREATE INDEX IF NOT EXISTS idx_external_ref_overrides_lookup ON external_ref_overrides(entity_type, source, external_id)",
    "CREATE INDEX IF NOT EXISTS idx_raw_snapshots_lookup ON raw_snapshots(source, endpoint, resource_key, revision)",
    "CREATE INDEX IF NOT EXISTS idx_raw_snapshots_match ON raw_snapshots(match_id)",
    "CREATE INDEX IF NOT EXISTS idx_xg_predictions_match_model ON xg_predictions(match_id, model_version, cutoff, is_oof)",
    "CREATE INDEX IF NOT EXISTS idx_xg_predictions_shot ON xg_predictions(shot_id, model_version, is_oof)",
    "CREATE INDEX IF NOT EXISTS idx_parser_runs_match ON parser_runs(match_id, source, processed_at)",
)

VIEW_STATEMENTS: tuple[str, ...] = (
    """
    CREATE VIEW IF NOT EXISTS v_team_match_stats AS
    SELECT
        id, match_id, team_id, side, metric_key, value, source, fetched_at,
        observed_at, unit, definition_id, derivation_kind, parser_version
    FROM match_stats
    WHERE scope = 'team'
    """,
    """
    CREATE VIEW IF NOT EXISTS v_player_match_stats AS
    SELECT
        id, match_id, player_id, metric_key, value, source, fetched_at,
        observed_at, unit, definition_id, derivation_kind, parser_version
    FROM match_stats
    WHERE scope = 'player'
    """,
)


def make_deterministic_source_event_id(
    source: str | SourceId,
    match_id: str,
    ordem: int,
    discriminator: str = "",
) -> str:
    """Constroi `source_event_id` deterministico incluindo `ordem` (nunca apenas minuto).

    Usado quando a fonte nao entrega ID nativo unico por evento ou quando um evento
    composto gera subeventos ordenados.
    """
    src = validate_source_id(source)
    norm_match = match_id.strip()
    if not norm_match:
        raise ValueError("match_id nao pode ser vazio.")
    if isinstance(ordem, bool) or not isinstance(ordem, int) or ordem < 0:
        raise ValueError(f"ordem deve ser inteiro >= 0, recebido {ordem!r}.")
    disc = discriminator.strip()
    payload = f"{src}|{norm_match}|ord:{ordem}|{disc}"
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    return f"det_{src}_{ordem}_{digest}"


def make_deterministic_event_id(
    source: str | SourceId,
    match_id: str,
    source_event_id: str,
    ordem: int,
) -> str:
    """Constroi ID interno deterministico para `MatchEvent` a partir de (source, match_id, source_event_id, ordem)."""
    src = validate_source_id(source)
    norm_match = match_id.strip()
    norm_src_ev = source_event_id.strip()
    if not norm_match or not norm_src_ev:
        raise ValueError("match_id e source_event_id nao podem ser vazios.")
    if isinstance(ordem, bool) or not isinstance(ordem, int) or ordem < 0:
        raise ValueError(f"ordem deve ser inteiro >= 0, recebido {ordem!r}.")
    digest = hashlib.sha256(
        f"event|{src}|{norm_match}|{norm_src_ev}|{ordem}".encode("utf-8")
    ).hexdigest()[:24]
    return f"ev_{digest}"


def make_deterministic_shot_id(
    source: str | SourceId,
    match_id: str,
    source_event_id: str,
    ordem: int,
) -> str:
    """Constroi `shot_id` interno deterministico a partir de (source, match_id, source_event_id, ordem)."""
    src = validate_source_id(source)
    norm_match = match_id.strip()
    norm_src_ev = source_event_id.strip()
    if not norm_match or not norm_src_ev:
        raise ValueError("match_id e source_event_id nao podem ser vazios.")
    if isinstance(ordem, bool) or not isinstance(ordem, int) or ordem < 0:
        raise ValueError(f"ordem deve ser inteiro >= 0, recebido {ordem!r}.")
    digest = hashlib.sha256(
        f"shot|{src}|{norm_match}|{norm_src_ev}|{ordem}".encode("utf-8")
    ).hexdigest()[:24]
    return f"shot_{digest}"


__all__ = [
    "DDL_STATEMENTS",
    "ENTITY_TYPE_TABLES",
    "INDEX_STATEMENTS",
    "SCHEMA_VERSION",
    "VIEW_STATEMENTS",
    "make_deterministic_event_id",
    "make_deterministic_shot_id",
    "make_deterministic_source_event_id",
]
