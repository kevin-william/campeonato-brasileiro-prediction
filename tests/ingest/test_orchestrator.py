"""Testes do IngestOrchestrator e CLI (dry-run, transacao, reconciliacao e idempotencia, R07)."""

from __future__ import annotations

import json
from collections.abc import Iterable
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from cbp.composition.source_policy import build_default_source_policy
from cbp.domain import (
    CompetitionStatus,
    CompetitionType,
    MatchStatus,
    MatchVenueMode,
    SourceId,
)
from cbp.ingest import IngestOrchestrator
from cbp.sources.base import Capability, SourceCapabilities, SourceRegistry
from cbp.sources.dadosfutebol import SeasonMismatchError
from cbp.sources.dtos import (
    CompetitionDTO,
    MatchDetailDTO,
    MatchDTO,
    PlayerDTO,
    SourceMatchKey,
    TeamDTO,
)
from cbp.sources.espn.client import ESPN_CAPABILITIES
from cbp.sources.espn.mapper import EspnMapper
from cbp.store.db import SQLiteDatabase
from cbp.store.repository import StoreRepository

FIXTURES_ESPN = Path(__file__).resolve().parents[1] / "fixtures" / "espn"
UTC_NOW = datetime(2026, 2, 1, 20, 0, tzinfo=timezone.utc)


class FixtureEspnAdapter:
    """Adapter ESPN 100% offline alimentado pelas fixtures reais da etapa 05."""

    name: str = "espn"
    capabilities: SourceCapabilities = ESPN_CAPABILITIES

    def __init__(self) -> None:
        self._mapper = EspnMapper()
        self._summary_raw = json.loads(
            (FIXTURES_ESPN / "summary_exemplo.json").read_text(encoding="utf-8")
        )
        self._detail = self._mapper.map_summary(self._summary_raw, fetched_at=UTC_NOW)

    def competitions(self, season: int) -> Iterable[CompetitionDTO]:
        return (
            CompetitionDTO(
                source=SourceId("espn"),
                external_id="bra.1",
                nome="Brasileirão Série A",
                temporada=season,
                tipo=CompetitionType.PONTOS_CORRIDOS,
                status=CompetitionStatus.ENCERRADO,
                fetched_at=UTC_NOW,
            ),
        )

    def teams(self, competition_id: str) -> Iterable[TeamDTO]:
        m = self._detail.match
        return (
            TeamDTO(
                source=SourceId("espn"),
                external_id=m.home_team_external_id,
                nome=m.home_team_name or "Home",
                fetched_at=UTC_NOW,
            ),
            TeamDTO(
                source=SourceId("espn"),
                external_id=m.away_team_external_id,
                nome=m.away_team_name or "Away",
                fetched_at=UTC_NOW,
            ),
        )

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]:
        return (self._detail.match,)

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        return self._detail


class FakeDadosFutebolConflictAdapter:
    """Adapter fake dadosfutebol com placar divergente para testar reconciliacao canonica."""

    name: str = "dadosfutebol"
    capabilities: SourceCapabilities = SourceCapabilities(
        operations=frozenset({Capability.COMPETITIONS, Capability.TEAMS, Capability.MATCHES})
    )

    def __init__(self, target_match: MatchDTO, *, alt_home_score: int, alt_away_score: int) -> None:
        self._target = target_match
        self._alt_home = alt_home_score
        self._alt_away = alt_away_score

    def competitions(self, season: int) -> Iterable[CompetitionDTO]:
        if season != self._target.season:
            raise SeasonMismatchError(season, (2026,))
        return (
            CompetitionDTO(
                source=SourceId("dadosfutebol"),
                external_id="3",
                nome="Brasileirão Série A",
                temporada=season,
                tipo=CompetitionType.PONTOS_CORRIDOS,
                status=CompetitionStatus.ENCERRADO,
                fetched_at=UTC_NOW + timedelta(minutes=5),
            ),
        )

    def teams(self, competition_id: str) -> Iterable[TeamDTO]:
        return (
            TeamDTO(
                source=SourceId("dadosfutebol"),
                external_id="df_h",
                nome=self._target.home_team_name or "Home",
                fetched_at=UTC_NOW + timedelta(minutes=5),
            ),
            TeamDTO(
                source=SourceId("dadosfutebol"),
                external_id="df_a",
                nome=self._target.away_team_name or "Away",
                fetched_at=UTC_NOW + timedelta(minutes=5),
            ),
        )

    def matches(self, competition_id: str, season: int) -> Iterable[MatchDTO]:
        if season != self._target.season:
            raise SeasonMismatchError(season, (2026,))
        return (
            MatchDTO(
                source=SourceId("dadosfutebol"),
                external_id="df_match_9001",
                external_competition_id="3",
                season=season,
                rodada=12,
                data_hora=(self._target.data_hora + timedelta(hours=1))
                if self._target.data_hora
                else None,
                home_team_external_id="df_h",
                away_team_external_id="df_a",
                home_team_name=self._target.home_team_name,
                away_team_name=self._target.away_team_name,
                placar_m=self._alt_home,
                placar_v=self._alt_away,
                status=MatchStatus.FINALIZADO,
                mando=MatchVenueMode.MANDANTE_NORMAL,
                fetched_at=UTC_NOW + timedelta(minutes=5),
            ),
        )

    def match_detail(self, match_key: SourceMatchKey) -> MatchDetailDTO:
        raise AssertionError("not supported")


def test_dry_run_writes_nothing_and_real_ingest_is_idempotent_without_af_catalog(
    tmp_path: Path,
) -> None:
    """Dry-run nao escreve no SQLite; ingestao real funciona sem catalogo AF e replay e idempotente."""
    db = SQLiteDatabase(tmp_path / "ingest.sqlite")
    policy = build_default_source_policy()
    repo = StoreRepository(db, source_policy=policy)
    try:
        espn_adapter = FixtureEspnAdapter()
        registry = SourceRegistry([espn_adapter])
        orchestrator = IngestOrchestrator(
            registry=registry,
            repository=repo,
            source_policy=policy,
        )

        # 1. Dry-run: observa 1 partida mas escreve ZERO registros no SQLite
        dry_report = orchestrator.ingest_season("espn", 2025, dry_run=True)
        assert dry_report.dry_run is True
        assert dry_report.matches_seen == 1
        assert dry_report.matches_persisted == 0
        assert dry_report.cross_source_af_status == "unavailable_d6_partial"
        assert repo.list_matches() == []
        assert repo.list_teams() == []
        assert repo.list_players() == []

        # 2. Ingestao real: persiste partida, times, aliases, jogadores, appearances, lineups, stats e eventos
        run1 = orchestrator.ingest_season("espn", 2025, dry_run=False)
        assert run1.dry_run is False
        assert run1.matches_persisted == 1
        assert run1.teams_persisted == 2
        assert run1.aliases_persisted >= 2
        assert run1.players_persisted > 0
        assert run1.appearances_persisted > 0
        assert run1.team_stats_persisted > 0
        assert run1.events_persisted > 0
        assert run1.cross_source_af_status == "unavailable_d6_partial"

        counts_after_run1 = (
            len(repo.list_matches()),
            len(repo.list_teams()),
            len(repo.list_players()),
            len(repo.list_player_appearances()),
            len(repo.list_team_stats()),
            len(repo.list_player_stats()),
            len(repo.list_match_events(repo.list_matches()[0].id)),
        )

        # 3. Replay idempotente nao duplica nenhum registro
        orchestrator_replay = IngestOrchestrator(
            registry=registry,
            repository=repo,
            source_policy=policy,
        )
        orchestrator_replay.ingest_season("espn", 2025, dry_run=False)
        counts_after_run2 = (
            len(repo.list_matches()),
            len(repo.list_teams()),
            len(repo.list_players()),
            len(repo.list_player_appearances()),
            len(repo.list_team_stats()),
            len(repo.list_player_stats()),
            len(repo.list_match_events(repo.list_matches()[0].id)),
        )
        assert counts_after_run2 == counts_after_run1
    finally:
        db.close()


def test_cross_source_score_reconciliation_conflict_and_historical_fallback(
    tmp_path: Path,
) -> None:
    """Reconcilia ESPN + dadosfutebol sem duplicar, registra conflito e aplica SourcePolicy."""
    db = SQLiteDatabase(tmp_path / "reconcile.sqlite")
    policy = build_default_source_policy()
    repo = StoreRepository(db, source_policy=policy)
    try:
        espn_adapter = FixtureEspnAdapter()
        espn_match = next(iter(espn_adapter.matches("bra.1", 2025)))
        alt_home = (espn_match.placar_m or 0) + 1
        alt_away = espn_match.placar_v or 0
        df_adapter = FakeDadosFutebolConflictAdapter(
            espn_match,
            alt_home_score=alt_home,
            alt_away_score=alt_away,
        )

        registry = SourceRegistry([espn_adapter, df_adapter])
        orchestrator = IngestOrchestrator(
            registry=registry,
            repository=repo,
            source_policy=policy,
        )

        # Ingere ESPN primeiro (placar original + stats + eventos)
        orchestrator.ingest_season("espn", espn_match.season)
        assert len(repo.list_matches()) == 1
        orig_match = repo.list_matches()[0]
        orig_stats_count = len(repo.list_team_stats(match_id=orig_match.id))

        # Ingere dadosfutebol com external_id diferente, horario deslocado 1h e placar divergente
        df_report = orchestrator.ingest_season("dadosfutebol", espn_match.season)
        assert len(repo.list_matches()) == 1  # reconciliou sem duplicar!
        assert len(df_report.score_conflicts) == 1
        conflict = df_report.score_conflicts[0]
        assert conflict.match_id == orig_match.id
        assert conflict.existing_source == SourceId("espn")
        assert conflict.incoming_source == SourceId("dadosfutebol")
        assert conflict.chosen_source == SourceId("dadosfutebol")

        # Placar canonico projetado pela SourcePolicy = dadosfutebol, mantendo stats ESPN intactas
        updated = repo.get_match(orig_match.id)
        assert updated is not None
        assert (updated.placar_m, updated.placar_v) == (alt_home, alt_away)
        assert updated.stat_provenance["placar_m"].source == SourceId("dadosfutebol")
        assert len(repo.list_team_stats(match_id=orig_match.id)) == orig_stats_count

        # Temporada historica sem cobertura em dadosfutebol registra nota de fallback ESPN sem falhar
        hist_report = orchestrator.ingest_season("dadosfutebol", 2022)
        assert hist_report.matches_persisted == 0
        assert any("ESPN" in note for note in hist_report.fallback_notes)

        # Reconciliacao cruzada de atleta quando catalogo externo valido esta disponivel
        sample_player = repo.list_players()[0]
        sample_app = repo.list_player_appearances(player_id=sample_player.id)[0]
        resolutions = orchestrator.reconcile_cross_source_athletes(
            [
                PlayerDTO(
                    source=SourceId("api_futebol"),
                    external_id="af_matched_1",
                    nome=sample_player.nome,
                    team_external_id="af_team_1",
                    fetched_at=UTC_NOW,
                )
            ],
            team_id_by_external={"af_team_1": sample_app.team_id},
        )
        assert len(resolutions) == 1
        assert resolutions[0].entity_id == sample_player.id
        assert resolutions[0].confidence == 1.0
    finally:
        db.close()


def test_match_transaction_rolls_back_completely_on_mid_match_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Falha no meio da persistencia de uma partida reverte toda a transacao da partida."""
    db = SQLiteDatabase(tmp_path / "rollback.sqlite")
    policy = build_default_source_policy()
    repo = StoreRepository(db, source_policy=policy)
    try:
        espn_adapter = FixtureEspnAdapter()
        registry = SourceRegistry([espn_adapter])
        orchestrator = IngestOrchestrator(
            registry=registry,
            repository=repo,
            source_policy=policy,
        )

        def fail_on_team_stat(*args, **kwargs):
            raise RuntimeError("falha simulada no meio da transacao")

        monkeypatch.setattr(repo, "upsert_team_stat", fail_on_team_stat)

        with pytest.raises(RuntimeError, match="falha simulada"):
            orchestrator.ingest_season("espn", 2025)

        assert repo.list_matches() == []
        assert repo.list_teams() == []
        assert repo.list_players() == []
        assert repo.list_team_stats() == []
    finally:
        db.close()
