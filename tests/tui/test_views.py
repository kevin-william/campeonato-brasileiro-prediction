"""TUI offline: fixtures sinteticas e pequenos modelos treinados em CUDA, nunca metricas reais."""
from datetime import datetime, timedelta, timezone
import hashlib
from io import StringIO
import json
from pathlib import Path
import shutil
import socket

import numpy as np
import pandas as pd
import pytest
from rich.console import Console
import torch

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
from cbp.tui.app import OfflineApp, market_comparison
from cbp.tui.cli import main
from cbp.tui.views import prediction_panel, render_predictions, render_xg
from cbp.xg.model import ShotXGModel, XGModelBundleMetadata, save_xg_bundle

UTC = timezone.utc


def text_console():
    stream = StringIO()
    return Console(file=stream, width=150, color_system=None, force_terminal=False), stream


def synthetic_view():
    return {'match_id':'synthetic_future','home':'Casa','away':'Visitante',
        'kickoff_utc':'2027-04-01T19:00:00+00:00','cutoff_utc':'2027-03-31T19:00:00+00:00',
        'p1':(.44,.31,.25),'p2_hda':(.46,.28,.26), 'p2_scores':[(1,0,.15),(1,1,.13)],
        'tail_prob':.00001,'over_2_5':.53,'btts':.48,'xg_pred':(1.4,1.0),'xg_realized':(1.1,.9),
        'creation_deviation':(.3,.1),'conversion_deviation':(.9,-.9),'low_confidence':True,
        'calibration_status':'uncalibrated_selected_none',
        'versions':{'P1':'synthetic_p1','P2':'synthetic_p2','P3':'synthetic_p3',
                    'xG auxiliar P1':'synthetic_pre_p1_calibration','xG auxiliar P3/P2':'synthetic_full_dev_2025'},
        'coverage':{'feature_finite_fraction':.7,'history_home':12,'history_away':10,
                    'lineup_home':False,'lineup_away':False,'realized_sides':2,'auxiliary_quarantined_matches':1},
        'market':market_comparison([],datetime(2027,3,31,19,tzinfo=UTC),(.44,.31,.25))}


def test_views_separate_products_cutoff_versions_creation_and_conversion():
    console, stream=text_console()
    view=synthetic_view()
    console.print(prediction_panel(view))
    output=stream.getvalue()
    for expected in ('P1 — classificador','P2 — H/D/A condicional ao grid','P3 — xG pré-jogo',
                     'Cutoff T-24h UTC','Cauda fora do grid','Criação:','Conversão:',
                     'Baixa confiança','não aplicada; opção escolhida na validação interna','synthetic_pre_p1_calibration',
                     'synthetic_full_dev_2025','Escalação no cutoff','Odds ausentes','Sem sinal de valor'):
        assert expected in output
    assert '+0.300' in output and '+0.900' in output
    assert 'não foram multiplicados' in output
    console2, stream2=text_console()
    render_xg(view,console2)
    assert 'diagnósticos separados' in stream2.getvalue()
    console3,stream3=text_console()
    render_predictions([],console3)
    assert 'Nenhuma próxima partida' in stream3.getvalue()


@pytest.mark.parametrize('tipo,observed', [('fechamento','2025-06-01T18:00:00+00:00'),
    ('abertura',None),('abertura','2025-06-03T18:00:00+00:00')])
def test_absent_late_and_closing_odds_never_produce_a_value_flag(tipo,observed):
    cutoff=datetime(2025,6,2,18,tzinfo=UTC)
    result=market_comparison([{'tipo':tipo,'observed_at':observed,'bookmaker':'synthetic',
                             'home':2.,'draw':3.5,'away':4.}],cutoff,(.8,.1,.1))
    assert result['comparable'] is False
    assert result['differences'] is None and not result['highlight_classes']
    assert market_comparison([],cutoff,(.8,.1,.1))['comparable'] is False


def test_verified_opening_odds_only_compare_in_same_cutoff_and_show_provisional_threshold():
    cutoff=datetime(2025,6,2,18,tzinfo=UTC)
    result=market_comparison([{'tipo':'abertura','observed_at':'2025-06-01T18:00:00+00:00',
        'bookmaker':'synthetic_opening','home':2.,'draw':3.5,'away':4.},
        {'tipo':'fechamento','observed_at':'2025-06-02T17:00:00+00:00',
        'bookmaker':'synthetic_closing','home':1.1,'draw':8.,'away':9.}],cutoff,(.8,.1,.1))
    assert result['comparable'] and result['bookmaker']=='synthetic_opening'
    assert result['highlight_classes'] and result['threshold']==.1
    view=synthetic_view()
    view['market']=result
    console,stream=text_console()
    console.print(prediction_panel(view))
    assert 'Comparação descritiva' in stream.getvalue() and 'limiar provisório' in stream.getvalue()


def file_hashes(root):
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
            for p in Path(root).rglob('*') if p.is_file()}


@pytest.fixture(scope='module')
def tiny_gpu_workspace(tmp_path_factory):
    """Todos os fits usam dados sinteticos 2024 em GPU; nenhum artefato do projeto e alterado."""
    root=tmp_path_factory.mktemp('tui_synthetic_gpu')
    database=SQLiteDatabase(root/'synthetic.db')
    repo=StoreRepository(database)
    conn=database.connect()
    for year in (2024,2027):
        conn.execute('INSERT INTO competitions VALUES (?,?,?,?,?)',
                     (f'competition_{year}','Competicao sintetica',year,'pontos_corridos','agendado'))
    conn.execute("INSERT INTO teams(id,nome,nome_popular) VALUES ('h','Casa sintetica','Casa')")
    conn.execute("INSERT INTO teams(id,nome,nome_popular) VALUES ('a','Visitante sintetico','Visitante')")
    train=[]
    labels=[]
    base=datetime(2024,1,1,19,tzinfo=UTC)
    goals=((2,0),(1,1),(0,1))
    for index in range(18):
        kickoff=base+timedelta(days=index*8)
        hg,ag=goals[index%3]
        mid=f'synthetic_train_{index:02d}'
        conn.execute('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
            (mid,'competition_2024',2024,index+1,kickoff.isoformat(),'h','a',hg,ag,'finalizado',
             'mandante_normal',kickoff.isoformat()))
        train.append(TargetMatchSpec(mid,2024,kickoff,'h','a',rodada=index+1))
        labels.append(('H','D','A')[index%3])
    future=datetime(2027,4,1,19,tzinfo=UTC)
    conn.execute('INSERT INTO matches VALUES (?,?,?,?,?,?,?,?,?,?,?,?)',
        ('synthetic_future','competition_2027',2027,1,future.isoformat(),'h','a',None,None,
         'agendado','mandante_normal',base.isoformat()))
    artifacts=root/'artifacts'
    # Modelo de chute real pequeno; nao ha chutes no banco sintetico, por isso
    # o auxiliar carregado produz historico ausente, nunca xG in-sample inventado.
    rng=np.random.default_rng(9)
    shots_x=pd.DataFrame({'synthetic_pre_shot_descriptor':rng.normal(size=30)})
    shots_y=np.arange(30)%2
    aux=ShotXGModel(calibration_method='temperature',xgb_params={'n_estimators':4,'max_depth':2,'min_child_weight':1})
    aux.fit_base(shots_x.iloc[:20],shots_y[:20]).fit_calibrator(shots_x.iloc[20:],shots_y[20:])
    assert_xgb_cuda(aux._clf)
    aux_paths={}
    for regime in ('pre_p1_calibration','full_dev_2025'):
        version=f'synthetic_xg_{regime}'
        path=root/regime
        metadata=XGModelBundleMetadata(version,regime,'2024-07-01T00:00:00+00:00',
            '2024-08-01T00:00:00+00:00','temperature',False,tuple(shots_x.columns),None,
            '2024-09-01T00:00:00+00:00',20,10,{'fixture':'synthetic only'})
        save_xg_bundle(path,aux,metadata)
        aux_paths[regime]=path
    store1=build_auxiliary_feature_store(repo,aux_paths['pre_p1_calibration'],allowed_seasons=(2024,),
        config=FeatureStoreConfig(sequence_length=10))
    snap=store1.build_all(train)
    xgb=XGBoostMatchModel(hyperparameters={'n_estimators':4,'max_depth':2,'min_child_weight':1}).fit(
        snap.tabular,labels,cutoff_utc='2024-09-01T00:00:00+00:00',
        xg_model_version='synthetic_xg_pre_p1_calibration')
    dnn=TabularDNNModel(hyperparameters={'n_layers':2,'hidden_dim':8,'max_epochs':2,'patience':1,'batch_size':8}).fit(
        snap.tabular,labels,cutoff_utc='2024-09-01T00:00:00+00:00')
    lstm=SequenceLSTMModel(hyperparameters={'sequence_length':10,'hidden_size':8,'num_layers':1,
        'max_epochs':2,'patience':1,'batch_size':8}).fit(snap.sequential,labels,cutoff_utc='2024-09-01T00:00:00+00:00')
    assert_xgb_cuda(xgb._clf)
    assert dnn.device.type==lstm.device.type=='cuda'
    assert next(dnn._net.parameters()).device.type==next(lstm._net.parameters()).device.type=='cuda'
    # Probabilidades OOF sinteticas exercitam a interface do stacking; nao sao
    # apresentadas como resultados OOF de jogos reais ou evidencia de acuracia.
    oof=pd.DataFrame({'match_id':[t.match_id for t in train],'season':[2024]*len(train),
        'kickoff_utc':[t.kickoff_utc.isoformat() for t in train],'y_true':labels})
    for name in ('xgboost','dnn','lstm'):
        oof[[f'{name}_p_{c}' for c in ('H','D','A')]]=rng.dirichlet([2,2,2],size=len(train))
    meta=StackedEnsemble(model_names=('xgboost','dnn','lstm'),c_grid=(1.,),min_train_rows=6,n_temporal_splits=1).fit(oof)
    p1=P1EnsembleBundle.create(base_models={'xgboost':xgb,'dnn':dnn,'lstm':lstm},meta_learner=meta,
        bundle_version='synthetic_p1',tabular_feature_schema=snap.metadata.tabular_columns,
        sequence_feature_names=snap.metadata.sequence_feature_names,sequence_length=10,
        feature_schema_hash=snap.metadata.schema_hash,cutoff_utc='2024-09-01T00:00:00+00:00',cutoff_hours=24,
        pre_calibration_train_ids_sha256=hash_match_ids(t.match_id for t in train),
        meta_oof_ids_sha256=hash_match_ids(oof.match_id),auxiliary_xg_cutoff_utc='2024-08-01T00:00:00+00:00',
        xg_model_version='synthetic_xg_pre_p1_calibration',auxiliary_xg_bundle_dir=aux_paths['pre_p1_calibration'],frozen=True)
    p1.save(artifacts/'p1/bundle')
    store3=build_auxiliary_feature_store(repo,aux_paths['full_dev_2025'],allowed_seasons=(2024,))
    tab3,feat_meta=store3.build_tabular(train)
    p3=PreMatchXGRegressor(xgb_params={'n_estimators':4,'max_depth':2,'min_child_weight':1}).fit(
        tab3,np.linspace(1.,1.8,len(train)),np.linspace(.7,1.2,len(train)))
    assert_xgb_cuda(p3._home_model)
    assert_xgb_cuda(p3._away_model)
    meta3=build_p3_bundle_metadata(model_version='synthetic_p3',feature_meta=feat_meta,
        xg_target_model_version='synthetic_oof_targets',training_cutoff_utc='2024-09-01T00:00:00+00:00',
        dev_seasons=(2024,),n_train_matches=len(train),n_excluded_no_target=0,target_coverage_rate=1.,
        split_config_version='synthetic',selected_hyperparams=p3.xgb_params,frozen=True)
    save_prematch_xg_bundle(artifacts/'p3/bundle',p3,meta3)
    shutil.copytree(aux_paths['full_dev_2025'],artifacts/'p3/bundle/auxiliary_xg')
    samples=[ScoreFitSample(t.match_id,t.kickoff_utc,1.2+index*.02,.9+index*.01,*goals[index%3])
             for index,t in enumerate(train)]
    selected=fit_dixon_coles_params(train=samples[:12],valid=samples[12:],scale_grid=(.9,1.),rho_grid=(-.05,0.,.05),max_goals=8)
    p2=ScoreDistributionBundle('1.0.0','synthetic_p2','2024-09-01T00:00:00+00:00',True,
        selected['scale'],selected['rho'],8,1e-8,'2024-09-01T00:00:00+00:00',(2024,),len(train),
        'synthetic_oof_targets',feat_meta.schema_hash,selected,{'fixture':'synthetic only, trained on CUDA'})
    save_score_distribution_bundle(p2,artifacts/'p2')
    conn.execute('PRAGMA wal_checkpoint(TRUNCATE)')
    database.close()
    return root,root/'synthetic.db',artifacts,base,future


def test_tiny_gpu_bundles_predict_future_unlabeled_match_offline_without_refit(tiny_gpu_workspace,monkeypatch):
    root,db,artifacts,base,future=tiny_gpu_workspace
    before=file_hashes(artifacts)
    db_hash=hashlib.sha256(db.read_bytes()).hexdigest()
    def blocked(*args,**kwargs):
        raise AssertionError('Rede/retreino proibido na TUI')
    monkeypatch.setattr(socket,'create_connection',blocked)
    monkeypatch.setattr(socket.socket,'connect',blocked)
    for cls,method in ((XGBoostMatchModel,'fit'),(TabularDNNModel,'fit'),(SequenceLSTMModel,'fit'),
        (StackedEnsemble,'fit'),(PreMatchXGRegressor,'fit'),(ShotXGModel,'fit_base'),(ShotXGModel,'fit_calibrator')):
        monkeypatch.setattr(cls,method,blocked)
    monkeypatch.setattr('cbp.models.score_distribution.fit_dixon_coles_params',blocked)
    with OfflineApp(db_path=db,artifacts_dir=artifacts) as app:
        assert app.conn.execute('PRAGMA query_only').fetchone()[0]==1
        view=app.match('synthetic_future')
        assert np.isclose(sum(view['p1']),1.) and np.isclose(sum(view['p2_hda']),1.)
        assert all(value>=0 for value in view['xg_pred'])
        assert view['goals']==view['xg_realized']==(None,None)
        assert view['creation_deviation']==view['conversion_deviation']==(None,None)
        assert view['cutoff_utc']==(future-timedelta(hours=24)).isoformat()
        assert view['versions']['xG auxiliar P1']=='synthetic_xg_pre_p1_calibration'
        assert view['versions']['xG auxiliar P3/P2']=='synthetic_xg_full_dev_2025'
        assert not view['coverage']['lineup_home'] and not view['coverage']['lineup_away']
        assert not view['market']['comparable'] and not view['market']['highlight_classes']
        upcoming=app.upcoming(after=future-timedelta(days=1),limit=1)
        assert [item['match_id'] for item in upcoming]==['synthetic_future']
        assert app.upcoming(after=future+timedelta(days=1))==[]
        with pytest.raises(ValueError,match='nao encontrada'):
            app.match('absent')
        with pytest.raises(ValueError,match='anterior ao congelamento'):
            app.match('synthetic_train_00')
        from dataclasses import replace
        original_manifest=app.predictor.p1.manifest
        app.predictor.p1._manifest=replace(original_manifest,calibration_end_utc='2027-04-02T00:00:00+00:00')
        with pytest.raises(ValueError,match='anterior ao congelamento'):
            app.match('synthetic_future')
        app.predictor.p1._manifest=original_manifest
    assert file_hashes(artifacts)==before
    assert hashlib.sha256(db.read_bytes()).hexdigest()==db_hash
    for command in (['partida','synthetic_future'],['xgol','synthetic_future'],
                    ['proximas','--apos','2027-03-30T00:00:00+00:00','--limit','1']):
        console,stream=text_console()
        code=main(['--db-path',str(db),'--artifacts-dir',str(artifacts),*command],console=console)
        assert code==0 and 'Cutoff T-24h UTC' in stream.getvalue()
        assert 'indisponível' in stream.getvalue()
    assert file_hashes(artifacts)==before


def test_standings_reconstruct_only_available_results_and_cli_empty_model_states(tiny_gpu_workspace,tmp_path):
    _,db,artifacts,base,_=tiny_gpu_workspace
    with OfflineApp(db_path=db,artifacts_dir=artifacts) as app:
        before=app.standings(season=2024,cutoff=base+timedelta(hours=26))
        at=app.standings(season=2024,cutoff=base+timedelta(hours=27))
        assert sum(row['played'] for row in before)==0
        assert sum(row['played'] for row in at)==2
        assert at[0]['team']=='Casa' and at[0]['points']==3
        assert app.standings(season=2030)==[]
    console,stream=text_console()
    assert main(['--db-path',str(db),'tabela','--temporada','2024','--cutoff',
                 (base+timedelta(hours=27)).isoformat()],console=console)==0
    assert (base+timedelta(hours=27)).isoformat() in stream.getvalue()
    assert 'Disponibilidade histórica presumida' in stream.getvalue()
    console,stream=text_console()
    assert main(['--db-path',str(db),'--artifacts-dir',str(tmp_path/'missing'),'partida','synthetic_future'],console=console)==2
    assert 'Bundles locais P1/P2/P3 ausentes' in stream.getvalue()
    console,stream=text_console()
    assert main(['--db-path',str(tmp_path/'missing.db'),'tabela'],console=console)==2
    assert 'Banco local ausente' in stream.getvalue()


def test_incompatible_schema_has_clear_offline_cli_error(tiny_gpu_workspace,tmp_path):
    _,db,artifacts,_,_=tiny_gpu_workspace
    copied=tmp_path/'incompatible'
    shutil.copytree(artifacts,copied)
    manifest_path=copied/'p1/bundle/bundle_manifest.json'
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['tabular_feature_schema']=['nonexistent_schema_column']
    manifest_path.write_text(json.dumps(manifest),encoding='utf-8')
    console,stream=text_console()
    assert main(['--db-path',str(db),'--artifacts-dir',str(copied),'partida','synthetic_future'],console=console)==2
    assert 'schema' in stream.getvalue()


def test_views_math_text_is_safe_on_native_cp1252_stdout():
    """Rich adapta as bordas; o texto deve caber no encoding nativo do PowerShell."""
    from io import BytesIO, TextIOWrapper
    from rich import box
    view=synthetic_view()
    view['market']=market_comparison([{'tipo':'abertura','observed_at':'2027-03-30T00:00:00+00:00',
        'bookmaker':'synthetic','home':2.,'draw':3.5,'away':4.}],
        datetime(2027,3,31,19,tzinfo=UTC),(.8,.1,.1))
    # Executa a view inteira sobre stdout cp1252; bordas ASCII reproduzem
    # a adaptacao do renderer Windows sem depender de um console interativo.
    panel=prediction_panel(view)
    panel.box=box.ASCII
    for renderable in panel.renderable.renderables:
        if hasattr(renderable,'box'):
            renderable.box=box.ASCII
    raw=BytesIO()
    writer=TextIOWrapper(raw,encoding='cp1252',write_through=True)
    console=Console(file=writer,width=150,force_terminal=False,legacy_windows=False)
    console.print(panel)
    output=raw.getvalue().decode('cp1252')
    assert 'P1' in output and 'P2' in output and 'P3' in output
    assert 'Criação: xG previsto - xG realizado' in output
    assert 'Conversão: gols - xG realizado' in output
    assert 'discrepância >= 10 pp' in output
