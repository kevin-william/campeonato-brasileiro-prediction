"""O filtro temporal deve proteger o carregamento, antes de fetchall()."""

from datetime import datetime, timezone
from types import SimpleNamespace

from cbp.domain import Competition, CompetitionStatus, CompetitionType, Match, MatchStatus, MatchVenueMode, Team
from cbp.features.store import FeatureStore
from cbp.models.train_prematch_xg import load_oof_xg_targets_from_repository
from cbp.store import SQLiteDatabase, StoreRepository
from cbp.xg.train import load_dataset_from_store


def test_development_filters_test_rows_before_loading(tmp_path):
    repo = StoreRepository(SQLiteDatabase(tmp_path / "guard.db", auto_initialize=True))
    repo.upsert_competition(Competition(id="c", nome="Synthetic", temporada=2026,
        tipo=CompetitionType.PONTOS_CORRIDOS, status=CompetitionStatus.EM_ANDAMENTO))
    for tid in ("h", "a"):
        repo.upsert_team(Team(id=tid, nome=tid))
    now = datetime(2026, 4, 1, tzinfo=timezone.utc)
    repo.upsert_match(Match(id="heldout", competition_id="c", season=2026,
        data_hora=now, mandante_id="h", visitante_id="a", status=MatchStatus.FINALIZADO,
        placar_m=1, placar_v=0, fetched_at=now, rodada=1,
        mando=MatchVenueMode.MANDANTE_NORMAL))
    conn = repo.db.connect()

    class Cursor:
        def __init__(self, cursor):
            self.cursor = cursor

        def fetchall(self):
            rows = self.cursor.fetchall()
            for row in rows:
                if "season" in row.keys() and row["season"] == 2026:
                    raise AssertionError("Desenvolvimento carregou linha de teste final")
            return rows

    guarded = SimpleNamespace(db=SimpleNamespace(connect=lambda: SimpleNamespace(
        execute=lambda *args: Cursor(conn.execute(*args)))))
    # A versao antiga filtrava depois de fetchall e falha no cursor acima.
    FeatureStore.from_repository(guarded, allowed_seasons=(2022, 2023, 2024, 2025))
    load_oof_xg_targets_from_repository(guarded, xg_model_version="synthetic_oof")
    matches, shots, _ = load_dataset_from_store(guarded, exclude_seasons=(2026,))
    assert matches == shots == []
