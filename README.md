# Campeonato Brasileiro 2026 — cbp

Pipeline local de coleta ESPN/football-data, xG próprio, resultado P1,
distribuição de placares P2 e xG pré-jogo P3, com TUI offline.
**22/22 tarefas concluídas.** Bundles reais congelados; avaliação coordenada de
2026 executada uma única vez, sem retreino posterior.

[Plano](PLANO.md) · [Tarefas](docs/tasks/index.md) ·
[Arquitetura](docs/ARQUITETURA.md) · [Operação](docs/OPERACAO.md) ·
[Relatório com métricas e proveniência](docs/Relatorio.md) ·
[Cobertura histórica](docs/COBERTURA.md)

## Instalação GPU — Windows PowerShell

Python 3.12 x86_64 e GPU NVIDIA compatível. Ambiente validado: RTX 3050 Laptop
6 GB, driver 621.24, torch 2.11.0+cu130, CUDA 13.0 e XGBoost 3.4.1.
Reservar espaço para download/extração/rollback; ver operação.

```powershell
Set-Location C:\workspace\python\campeonato-brasileiro-prediction
py -3.12 -m venv .venv
.venv/Scripts/python -m pip install --require-hashes -r requirements.lock
.venv/Scripts/python -m pip install --require-hashes --no-deps -r requirements-gpu.lock
.venv/Scripts/python -m pip install --no-deps -e ".[dev]"
.venv/Scripts/python -m pip check
.venv/Scripts/python -c "import torch; assert torch.cuda.is_available(), 'CUDA indisponivel'; print(torch.cuda.get_device_name(0))"
.venv/Scripts/python scripts/verify_cuda.py
```

O lock base preserva R00; o lock GPU substitui torch/setuptools com hashes.
Treinos e testes de modelos/pipeline exigem CUDA e falham sem GPU. Executar
jobs GPU sequencialmente. Preprocessamento e serialização podem usar CPU.

## TUI offline

Dados e bundles são locais/gitignored: um clone não inclui `data/cbp.db`,
`cache/` ou `artifacts/`. Os defaults da TUI apontam para o banco real `.db`.

```powershell
.venv/Scripts/python -m cbp.tui --help
.venv/Scripts/python -m cbp.tui proximas --limit 3
.venv/Scripts/python -m cbp.tui partida ID_DA_PARTIDA
.venv/Scripts/python -m cbp.tui xgol ID_DA_PARTIDA
.venv/Scripts/python -m cbp.tui tabela --temporada 2026 --cutoff 2026-12-02T21:00:00Z
```

A TUI lê bundles congelados e SQLite, sem rede/refit. Exibe cutoff T-24h UTC,
versões, cobertura/ausências, P1, P2 e seu H/D/A separado, P3 e diagnósticos de
criação/conversão. Odds ausentes ou de horizonte distinto não sinalizam valor.
Backcasts anteriores ao corte de treino são recusados. Limiares visuais e
critérios locais de desempate são provisórios e declarados.

## Treino e avaliação realizados

2021 é aquecimento; desenvolvimento 2022–2025 com OOF e gaps temporais. P1 usa
auxiliar `pre_p1_calibration`; P3/P2 usam `full_dev_2025` na inferência, mantendo
OOF histórico separado. Seleção interna escolheu calibração `none`.

Comandos executados antes/depois do congelamento, respectivamente:

```powershell
.venv/Scripts/python -m cbp.models.train_bundles --db-path data/cbp.db --artifacts-dir artifacts --reuse-oof artifacts/oof_probe
.venv/Scripts/python -m cbp.models.run_final --db-path data/cbp.db --artifacts-dir artifacts --bootstrap 500
```

**Não repetir esses comandos nesta entrega.** O treino está bloqueado após a
avaliação e o coordenador recusa segunda execução. Preservar marcadores e
snapshots. Coleta/reconstrução em árvore separada, seeds, versões, locks e
comandos completos estão em [OPERACAO.md](docs/OPERACAO.md).

## Resultados medidos

Origem: `artifacts/final_eval_2026/report.json` e `manifest.json`.
370 jogos elegíveis de 383 registros; odds em 333 e alvo xG reconciliado em 326.

| Produto/universo | Resultado | Referência no mesmo universo |
|---|---|---|
| P1, 370 jogos | Log-Loss 1,008286; Brier 0,603727; ECE 0,058585; acurácia 49,46% | Baselines e IC por blocos no relatório |
| P1 vs mercado, 333 jogos | Log-Loss P1 1,012553 | Mercado de fechamento 0,988197; fechamento != T-24h |
| P2, 370 jogos | Log-Loss de categoria de placar 2,815361 | Poisson 2,855381 |
| P3, 326 jogos | MAE combinado 0,520323 | Média por equipe/lado 0,535461 |

Recall de empate P1 foi **zero**; P1 não superou o mercado pareado. H/D/A P2 é
condicional ao grid, BTTS soma o grid e placares externos são categoria de cauda
agregada, sem PMF individual externa. A cauda é registrada, sem renormalização.
P3 é avaliado contra xG estimado, não verdade observada.

Exposição prévia a 2026 na investigação inicial limita a independência do teste.
Há 251 quarentenas dev e 44 exclusões de alvo xG no teste, disponibilidade
histórica presumida, D6 parcial e lacuna de vínculo `raw_snapshots` no banco
fornecido. Incerteza, custos/tempos medidos e limites de reconstrução estão no
[relatório](docs/Relatorio.md). Nenhuma API paga foi contratada ou push realizado.

## Validação

Rodar em sequência, conferindo exit code nativo:

```powershell
.venv/Scripts/python -m pytest tests/ -v
.venv/Scripts/python scripts/gen_tasks.py --check
.venv/Scripts/python scripts/verify_plan_excerpts.py docs/tasks --plan PLANO.md
.venv/Scripts/python -m unittest discover -s tests/plan_tools -v
```

A suíte inclui testes CUDA de modelos, bloqueios temporais/freeze, coordenador
sintético e integração offline TUI com pequenos bundles GPU. Os testes não
refazem a avaliação real de 2026. Evidências finais constam da tarefa 21 e de
`artifacts/setup/pytest-final.log`; incidentes nativos e contenções estão em
[Operação](docs/OPERACAO.md).
