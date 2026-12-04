"""TUI interativa: navegacao headless, selecao de partida e de time, sem rede.

Os testes usam bundles pequenos treinados localmente em CUDA e banco
sintetico; nenhum artefato real do projeto e alterado.
"""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
from pathlib import Path
import shutil
import socket
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from cbp.features.store import FeatureStoreConfig
from cbp.features.tabular import TargetMatchSpec
from cbp.gpu import assert_xgb_cuda
from cbp.models.bundle import P1EnsembleBundle
from cbp.models.dnn_model import TabularDNNModel
from cbp.models.lstm_model import SequenceLSTMModel
from cbp.models.oof import hash_match_ids
from cbp.models.pipeline import build_auxiliary_feature_store
from cbp.models.prematch_xg import PreMatchXGRegressor, build_p3_bundle_metadata, save_prematch_xg_bundle
from cbp.models.score_distribution import ScoreDistributionBundle, ScoreFitSample, fit_dixon_coles_params, save_score_distribution_bundle
from cbp.models.stacking import StackedEnsemble
from cbp.models.xgboost_model import XGBoostMatchModel
from cbp.store import SQLiteDatabase, StoreRepository
from cbp.tui import team_stats
from cbp.tui.cli import main
from cbp.tui.team_colors import team_label
from cbp.tui.panels import local_kickoff, readable_date
from cbp.tui.interactive import (
    CbpApp,
    DashboardScreen,
    MatchScreen,
    TeamListScreen,
    TeamScreen,
)
from cbp.xg.model import ShotXGModel, XGModelBundleMetadata, save_xg_bundle

UTC = timezone.utc


def text_console():
    stream = StringIO()
    return Console(file=stream, width=150, color_system=None, force_terminal=False), stream


def rendered(widget) -> str:
    """Texto efetivamente exibido por um Static com renderable Rich.

    ``Static.content`` devolve o renderable, nao o texto ja desenhado; o texto
    so existe depois que o Rich o renderiza no console.
    """
    console, stream = text_console()
    console.print(widget.content)
    return stream.getvalue()


@pytest.fixture(scope='module')
def tiny_gpu_workspace(tmp_path_factory):
    """Bundles pequenos treinados em CUDA com dados sinteticos de 2024 e 2027."""
    root = tmp_path_factory.mktemp('tui_interactive_gpu')
    database = SQLiteDatabase(root / 'synthetic.db')
    repo = StoreRepository(database)
    conn = database.connect()
    for year in (2024, 2027):
        conn.execute('INSERT INTO competitions VALUES (?,?,?,?,?)',
                     (f'competition_{year}', 'Competicao sintetica', year, 'pontos_corridos', 'agendado'))
    conn.execute("INSERT INTO teams(id,nome,nome_popular) VALUES ('h','Casa sintetica','Casa')")
    conn.execute("INSERT INTO teams(id,nome,nome_popular) VALUES ('a','Visitante sintetico','Visitante')")
    train = []
    labels = []
    base = datetime(2024, 1, 1, 19, tzinfo=UTC)
    goals = ((2, 0), (1, 1), (0, 1))
    for index in range(18):
        kickoff = base + timedelta(days=index * 8)
        hg, ag = goals[index % 3]
        mid = f'synthetic_train_{index:02d}'
        conn.execute('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                    (mid, 'competition_2024', 2024, index + 1, kickoff.isoformat(), 'h', 'a', hg, ag,
                     'finalizado', 'mandante_normal', kickoff.isoformat()))
        train.append(TargetMatchSpec(mid, 2024, kickoff, 'h', 'a', rodada=index + 1))
        labels.append(('H', 'D', 'A')[index % 3])
    future = datetime(2027, 4, 1, 19, tzinfo=UTC)
    conn.execute('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
                 ('synthetic_future', 'competition_2027', 2027, 1, future.isoformat(), 'h', 'a', None, None,
                  'agendado', 'mandante_normal', base.isoformat()))
    # Estatisticas de lado sinteticas para a tela de time.
    for index, (hg, ag) in enumerate(goals * 6):
        mid = f'synthetic_train_{index:02d}'
        for team, shots, possession in (('h', 12.0 + index, 55.0), ('a', 8.0 + index, 45.0)):
            for metric, value in (('shots_total', shots), ('possession_pct', possession)):
                conn.execute(
                    'INSERT INTO match_stats (match_id, entity_id, team_id, player_id, scope, side, '
                    'metric_key, value, source, fetched_at, observed_at, unit, definition_id, '
                    'derivation_kind, parser_version) VALUES (?,?,?,NULL,?,?,?,?,?,?,?,?,?,?,?)',
                    (mid, team, team, 'team', 'home' if team == 'h' else 'away', metric, value,
                     'synthetic', base.isoformat(), None, None, None, None, None))
    artifacts = root / 'artifacts'
    rng = np.random.default_rng(9)
    shots_x = pd.DataFrame({'synthetic_pre_shot_descriptor': rng.normal(size=30)})
    shots_y = np.arange(30) % 2
    aux = ShotXGModel(calibration_method='temperature',
                      xgb_params={'n_estimators': 4, 'max_depth': 2, 'min_child_weight': 1})
    aux.fit_base(shots_x.iloc[:20], shots_y[:20]).fit_calibrator(shots_x[20:], shots_y[20:])
    assert_xgb_cuda(aux._clf)
    aux_paths = {}
    for regime in ('pre_p1_calibration', 'full_dev_2025'):
        version = f'synthetic_xg_{regime}'
        path = root / regime
        metadata = XGModelBundleMetadata(version, regime, '2024-07-01T00:00:00+00:00',
            '2024-08-01T00:00:00+00:00', 'temperature', False, tuple(shots_x.columns), None,
            '2024-09-01T00:00:00+00:00', 20, 10, {'fixture': 'synthetic only'})
        save_xg_bundle(path, aux, metadata)
        aux_paths[regime] = path
    store1 = build_auxiliary_feature_store(repo, aux_paths['pre_p1_calibration'],
        allowed_seasons=(2024,), config=FeatureStoreConfig(sequence_length=10))
    snap = store1.build_all(train)
    xgb = XGBoostMatchModel(hyperparameters={'n_estimators': 4, 'max_depth': 2, 'min_child_weight': 1}).fit(
        snap.tabular, labels, cutoff_utc='2024-09-01T00:00:00+00:00',
        xg_model_version='synthetic_xg_pre_p1_calibration')
    dnn = TabularDNNModel(hyperparameters={'n_layers': 2, 'hidden_dim': 8, 'max_epochs': 2, 'patience': 1,
                                           'batch_size': 8}).fit(snap.tabular, labels,
                                                               cutoff_utc='2024-09-01T00:00:00+00:00')
    lstm = SequenceLSTMModel(hyperparameters={'sequence_length': 10, 'hidden_size': 8, 'num_layers': 1,
        'max_epochs': 2, 'patience': 1, 'batch_size': 8}).fit(snap.sequential, labels,
                                                               cutoff_utc='2024-09-01T00:00:00+00:00')
    assert_xgb_cuda(xgb._clf)
    assert dnn.device.type == lstm.device.type == 'cuda'
    oof = pd.DataFrame({'match_id': [t.match_id for t in train], 'season': [2024] * len(train),
        'kickoff_utc': [t.kickoff_utc.isoformat() for t in train], 'y_true': labels})
    for name in ('xgboost', 'dnn', 'lstm'):
        oof[[f'{name}_p_{c}' for c in ('H', 'D', 'A')]] = rng.dirichlet([2, 2, 2], size=len(train))
    meta = StackedEnsemble(model_names=('xgboost', 'dnn', 'lstm'), c_grid=(1.,), min_train_rows=6,
                           n_temporal_splits=1).fit(oof)
    p1 = P1EnsembleBundle.create(base_models={'xgboost': xgb, 'dnn': dnn, 'lstm': lstm}, meta_learner=meta,
        bundle_version='synthetic_p1', tabular_feature_schema=snap.metadata.tabular_columns,
        sequence_feature_names=snap.metadata.sequence_feature_names, sequence_length=10,
        feature_schema_hash=snap.metadata.schema_hash, cutoff_utc='2024-09-01T00:00:00+00:00', cutoff_hours=24,
        pre_calibration_train_ids_sha256=hash_match_ids(t.match_id for t in train),
        meta_oof_ids_sha256=hash_match_ids(oof.match_id), auxiliary_xg_cutoff_utc='2024-08-01T00:00:00+00:00',
        xg_model_version='synthetic_xg_pre_p1_calibration', auxiliary_xg_bundle_dir=aux_paths['pre_p1_calibration'],
        frozen=True)
    p1.save(artifacts / 'p1/bundle')
    store3 = build_auxiliary_feature_store(repo, aux_paths['full_dev_2025'], allowed_seasons=(2024,))
    tab3, feat_meta = store3.build_tabular(train)
    p3 = PreMatchXGRegressor(xgb_params={'n_estimators': 4, 'max_depth': 2, 'min_child_weight': 1}).fit(
        tab3, np.linspace(1., 1.8, len(train)), np.linspace(.7, 1.2, len(train)))
    assert_xgb_cuda(p3._home_model)
    assert_xgb_cuda(p3._away_model)
    meta3 = build_p3_bundle_metadata(model_version='synthetic_p3', feature_meta=feat_meta,
        xg_target_model_version='synthetic_oof_targets', training_cutoff_utc='2024-09-01T00:00:00+00:00',
        dev_seasons=(2024,), n_train_matches=len(train), n_excluded_no_target=0, target_coverage_rate=1.,
        split_config_version='synthetic', selected_hyperparams=p3.xgb_params, frozen=True)
    save_prematch_xg_bundle(artifacts / 'p3/bundle', p3, meta3)
    shutil.copytree(aux_paths['full_dev_2025'], artifacts / 'p3/bundle/auxiliary_xg')
    samples = [ScoreFitSample(t.match_id, t.kickoff_utc, 1.2 + index * .02, .9 + index * .01, *goals[index % 3])
               for index, t in enumerate(train)]
    selected = fit_dixon_coles_params(train=samples[:12], valid=samples[12:], scale_grid=(.9, 1.),
                                      rho_grid=(-.05, 0., .05), max_goals=8)
    p2 = ScoreDistributionBundle('1.0.0', 'synthetic_p2', '2024-09-01T00:00:00+00:00', True,
        selected['scale'], selected['rho'], 8, 1e-8, '2024-09-01T00:00:00+00:00', (2024,), len(train),
        'synthetic_oof_targets', feat_meta.schema_hash, selected, {'fixture': 'synthetic only'})
    save_score_distribution_bundle(p2, artifacts / 'p2')
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    database.close()
    return root, root / 'synthetic.db', artifacts


def file_hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file()}


async def _test_dashboard_navigation(tiny_gpu_workspace, monkeypatch):
    root, db, artifacts = tiny_gpu_workspace
    before = file_hashes(artifacts)
    db_hash = hashlib.sha256(db.read_bytes()).hexdigest()

    def blocked(*args, **kwargs):
        raise AssertionError('Rede/retreino proibido na TUI')

    monkeypatch.setattr(socket, 'create_connection', blocked)
    monkeypatch.setattr(socket.socket, 'connect', blocked)

    app = CbpApp(db_path=db, artifacts_dir=artifacts)
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        assert isinstance(app.screen, DashboardScreen)
        table = app.screen.query_one('#partidas')
        assert table.row_count == 1
        # A previa apresenta resultados legiveis e preserva o corte temporal.
        previa = rendered(app.screen.query_one('#previa'))
        assert 'P1' in previa and 'Dados usados até:' in previa
        assert 'Quem pode vencer?' in previa and 'H/D/A' not in previa
        assert '(Brasília)' in previa and 'UTC' not in previa
        assert app.screen.query_one('#lateral').size.width > app.screen.query_one('#painel').size.width
        assert str(table.get_row_at(0)[0]).startswith('■■■■ Casa')
        await pilot.press('p', 'end')
        await pilot.pause()
        preview_scroll = app.screen.query_one('#rolagem-previa')
        assert app.screen.focused is preview_scroll
        assert preview_scroll.scroll_y > 0
        await pilot.press('escape')

        await pilot.press('enter')
        await pilot.pause()
        assert isinstance(app.screen, MatchScreen)
        detalhe = rendered(app.screen.query_one('#detalhe'))
        assert 'P1' in detalhe and 'Dados usados até:' in detalhe
        assert 'Criação:' in detalhe and 'Conversão:' in detalhe

        await pilot.press('escape')
        await pilot.pause()
        assert isinstance(app.screen, DashboardScreen)

        await pilot.press('t')
        await pilot.pause()
        assert isinstance(app.screen, TeamListScreen)
        times = app.screen.query_one('#times')
        assert times.row_count == 2

        await pilot.press('enter')
        await pilot.pause()
        assert isinstance(app.screen, TeamScreen)
        cabecalho = rendered(app.screen.query_one('#cabecalho'))
        stats_panel = rendered(app.screen.query_one('#stats'))
        xg_panel = rendered(app.screen.query_one('#xg'))
        assert 'Temporada' in cabecalho
        assert 'Posse de bola' in stats_panel
        assert 'xG estimado' in xg_panel

        await pilot.press('escape')
        await pilot.pause()
        await pilot.press('escape')
        await pilot.pause()
        assert isinstance(app.screen, DashboardScreen)

    assert file_hashes(artifacts) == before
    assert hashlib.sha256(db.read_bytes()).hexdigest() == db_hash


async def _test_dashboard_filter(tiny_gpu_workspace):
    _, db, artifacts = tiny_gpu_workspace
    app = CbpApp(db_path=db, artifacts_dir=artifacts)
    async with app.run_test(size=(140, 45)) as pilot:
        await pilot.pause()
        table = app.screen.query_one('#partidas')
        assert table.row_count == 1
        app.screen.apply_filter('inexistente')
        await pilot.pause()
        assert table.row_count == 0
        assert 'Nenhuma partida' in rendered(app.screen.query_one('#previa'))
        app.screen.apply_filter('Casa')
        await pilot.pause()
        assert table.row_count == 1
        await pilot.press('/')
        await pilot.press(*'inexistente')
        await pilot.pause()
        assert table.row_count == 0
        await pilot.press('escape')
        await pilot.pause()
        assert table.row_count == 1
        assert not app.screen.query_one('#busca').display
        assert app.screen.focused is table
        assert 'Dados usados até:' in rendered(app.screen.query_one('#previa'))
        await pilot.resize_terminal(90, 40)
        await pilot.pause()
        assert app.screen.has_class('estreita')
        assert app.screen.query_one('#lateral').region.y > table.region.y
        assert app.screen.query_one('#lateral').region.width == app.screen.size.width
        await pilot.resize_terminal(170, 50)
        await pilot.pause()
        assert not app.screen.has_class('estreita')
        assert app.screen.query_one('#lateral').size.width > app.screen.query_one('#painel').size.width
        app.screen.apply_filter('')
        await pilot.pause()
        assert table.row_count == 1


def test_dashboard_lists_matches_and_opens_match_and_team_screens(tiny_gpu_workspace, monkeypatch):
    """A TUI e testada em modo headless, sem plugin async adicional."""
    asyncio.run(_test_dashboard_navigation(tiny_gpu_workspace, monkeypatch))


def test_dashboard_filter_narrows_matches_by_team_name(tiny_gpu_workspace):
    asyncio.run(_test_dashboard_filter(tiny_gpu_workspace))


def test_team_colors_use_four_squares_and_handle_accents_aliases_and_unknowns():
    sao_paulo = team_label('São Paulo')
    assert sao_paulo.plain == '■■■■ São Paulo'
    assert len(sao_paulo.spans) == 4
    assert [span.style for span in sao_paulo.spans] == [
        '#ef4444 on #cbd5e1', '#ffffff on #cbd5e1',
        '#111111 on #cbd5e1', '#ffffff on #cbd5e1']
    assert team_label('Vasco da Gama').spans == team_label('Vasco').spans
    assert team_label('Clube desconhecido').plain == '■■■■ Clube desconhecido'
    assert len({span.style for span in team_label('Clube desconhecido').spans}) == 1


@pytest.mark.parametrize('numbered_round', [True, False])
def test_dashboard_selects_latest_schedule_without_old_postponements(
        tiny_gpu_workspace, tmp_path, monkeypatch, numbered_round):
    _, source_db, artifacts = tiny_gpu_workspace
    target_db = tmp_path / 'schedule.db'
    with sqlite3.connect(source_db) as source, sqlite3.connect(target_db) as target:
        source.backup(target)
    app = CbpApp(db_path=target_db, artifacts_dir=artifacts)
    # Populate only an isolated copy; frozen real files are never opened writable.
    with sqlite3.connect(target_db) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute('UPDATE matches SET rodada=? WHERE id=?',
                     (38 if numbered_round else None, 'synthetic_future'))
        original = dict(conn.execute("SELECT * FROM matches WHERE id='synthetic_future'").fetchone())
        for mid, kickoff, status, round_number in (
            ('other_final_game', '2027-04-02T19:00:00+00:00' if numbered_round else
             '2027-04-01T20:00:00+00:00', 'agendado', 38),
            ('older_round', '2027-04-03T19:00:00+00:00' if numbered_round else
             '2027-03-25T19:00:00+00:00', 'agendado', 37),
            ('old_postponement', '2027-05-01T19:00:00+00:00', 'adiado', 39),
        ):
            row = dict(original, id=mid, data_hora=kickoff, status=status,
                       rodada=round_number if numbered_round else None)
            conn.execute(f"INSERT INTO matches ({','.join(row)}) VALUES ({','.join('?' for _ in row)})",
                         tuple(row.values()))
    monkeypatch.setattr(app.offline, '_predict',
                        lambda rows: [{'match_id': str(row['id'])} for row in rows])
    try:
        assert {view['match_id'] for view in app.load_matches()} == {
            'synthetic_future', 'other_final_game'}
        assert ('Rodada 38' if numbered_round else 'Rodada não informada') in app.schedule_description
        assert local_kickoff('2026-12-03T00:30:00+00:00') == '02/12 21:30'
        assert readable_date('2026-12-03T00:30:00+00:00') == '02/12/2026 às 21:30 (Brasília)'
    finally:
        app.offline.close()


def test_team_search_filters_rows_and_opens_selected_team(tiny_gpu_workspace):
    async def navigate():
        _, db, artifacts = tiny_gpu_workspace
        app = CbpApp(db_path=db, artifacts_dir=artifacts)
        async with app.run_test(size=(140, 45)) as pilot:
            await pilot.press('t', '/')
            await pilot.pause()
            assert app.screen.focused is app.screen.query_one('#busca-time')
            await pilot.press(*'inexistente')
            await pilot.pause()
            assert app.screen.query_one('#times').row_count == 0
            app.screen.query_one('#busca-time').value = 'Visitante'
            await pilot.pause()
            assert app.screen.query_one('#times').row_count == 1
            await pilot.press('enter', 'enter')
            await pilot.pause()
            assert isinstance(app.screen, TeamScreen)
            assert app.screen.team_id == 'a'
            await pilot.press('escape', 'escape', 't')
            await pilot.pause()
            assert app.screen.query_one('#times').row_count == 2

    asyncio.run(navigate())


@pytest.mark.parametrize('before_command', [True, False])
def test_dashboard_cli_preserves_explicit_paths(monkeypatch, tmp_path, before_command):
    received = {}

    def launch(**kwargs):
        received.update(kwargs)
        return 0

    monkeypatch.setattr('cbp.tui.interactive.run', launch)
    db, artifacts = tmp_path / 'custom.db', tmp_path / 'bundles'
    options = ['--db-path', str(db), '--artifacts-dir', str(artifacts)]
    args = options + ['dashboard'] if before_command else ['dashboard'] + options
    assert main(args) == 0
    assert received == {'db_path': db, 'artifacts_dir': artifacts}


def test_team_statistics_reports_coverage_and_keeps_conversion_separate(tiny_gpu_workspace):
    _, db, artifacts = tiny_gpu_workspace
    app = CbpApp(db_path=db, artifacts_dir=artifacts)
    data = app.team_statistics('h', season=2024)
    assert data['name'] == 'Casa'
    assert data['summary']['played'] == 18
    assert data['summary']['goals_for'] == sum(2 if index % 3 == 0 else (1 if index % 3 == 1 else 0)
                                              for index in range(18))
    metrics = {metric['key']: metric for metric in data['stats']['metrics']}
    assert metrics['shots_total']['average'] is not None
    assert metrics['shots_total']['matches'] == 18
    # xG do auxiliar e estimativa com cobertura declarada, nunca verdade observada.
    assert data['xg']['available'] is True
    assert data['xg']['model_version'] == 'synthetic_xg_full_dev_2025'
    assert data['xg']['covered_matches'] <= data['xg']['matches']
    # Conversao (gols - xG) e diagnostico separado do desvio de criacao.
    assert 'conversion_gap' in data['xg'] and 'creation_deviation' not in data['xg']
    # Sem cobertura do auxiliar nao ha conversao a afirmar.
    assert data['xg']['covered_matches'] == 0
    assert data['xg']['conversion_gap'] is None
    app.offline.close()


def test_team_xg_conversion_uses_only_covered_matches(tiny_gpu_workspace):
    """A conversao compara os mesmos jogos: cobertos pelo auxiliar, nao todos."""
    _, db, _ = tiny_gpu_workspace
    conn = SQLiteDatabase(db).connect()
    rows = conn.execute(
        "SELECT id, placar_m, placar_v FROM matches WHERE season=2024 "
        "AND status='finalizado' ORDER BY data_hora, id").fetchall()
    # Duas partidas cobertas com xG 1.0 e 1.5; o time fez 2 e 1 gols.
    covered = {str(rows[0]['id']): 1.0, str(rows[1]['id']): 1.5}
    auxiliary = SimpleNamespace(
        xg_by_match_team={(mid, 'h'): value for mid, value in covered.items()},
        metadata=SimpleNamespace(model_version='stub_xg'))
    result = team_stats.team_xg(conn, 'h', 2024, auxiliary=auxiliary)
    assert result['matches'] == 18
    assert result['covered_matches'] == 2
    assert result['coverage_fraction'] == pytest.approx(2 / 18)
    assert result['xg_total'] == pytest.approx(2.5)
    # Gols das 18 partidas (2+1+0 repetido 6x) e nao os das 2 cobertas.
    assert result['goals'] == 18
    assert result['conversion_gap'] == pytest.approx(3.0 - 2.5)
    assert result['conversion_per_game'] == pytest.approx((3.0 - 2.5) / 2)
    conn.close()


def test_team_statistics_rejects_team_without_matches(tiny_gpu_workspace):
    _, db, artifacts = tiny_gpu_workspace
    app = CbpApp(db_path=db, artifacts_dir=artifacts)
    with pytest.raises(ValueError, match='sem partidas finalizadas'):
        app.team_statistics('inexistente')
    app.offline.close()
