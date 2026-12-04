# Campeonato Brasileiro 2026 — cbp

Pipeline local de coleta ESPN/football-data, xG próprio, resultado P1,
distribuição de placares P2 e xG pré-jogo P3, com TUI offline.
Bundles reais congelados; avaliação coordenada de
2026 executada uma única vez, sem retreino posterior.

## Como a aplicação funciona

A ideia do projeto é reunir o histórico do Brasileirão e usar esse histórico
para estimar o que pode acontecer em uma partida. Separei isso em três saídas:
**P1** estima as chances de vitória do mandante, empate e vitória do visitante;
**P2** calcula uma distribuição de placares; e **P3** estima os gols esperados
de cada lado antes do jogo. Quando falo em xG, estou falando de gols esperados:
uma medida da qualidade das chances, que pode ter valores como 1,4 ou 0,8.

O caminho dos dados até a tela é este:

```mermaid
flowchart TD
    A[ESPN: partidas, estatísticas e comentários] --> C[Cache e normalização dos dados]
    B[football-data: resultados e odds] --> C
    C --> D[SQLite: histórico local]
    D --> E[Parser dos chutes e xG histórico]
    D --> F[Histórico disponível até 24h antes do jogo]
    E --> F
    F --> G[P1: XGBoost + DNN + LSTM e stacking]
    F --> H[P3: xG pré-jogo de cada time]
    H --> I[P2: Poisson com ajuste Dixon-Coles]
    G --> J[Modelos congelados e versionados]
    H --> J
    I --> J
    J --> K[TUI: consulta local e previsão sem retreino]
    D --> K
```

1. **Coleta e organização.** A ESPN fornece partidas, estatísticas e comentários
   dos lances. O CSV do football-data complementa resultados e odds. As respostas
   ficam em cache, e os adaptadores traduzem os formatos de cada fonte para o
   formato interno. Nomes diferentes de um mesmo clube precisam ser conciliados
   antes de juntar os registros. DadosFutebol e api-futebol também têm adaptadores,
   mas são fontes opcionais com autenticação.
2. **Histórico local.** O SQLite reúne partidas, times, métricas, eventos e
   previsões. A ingestão trata a repetição de registros, e as ambiguidades de
   identificação ficam explícitas para não misturar jogos ou equipes.
3. **Reconstrução dos chutes e do xG.** O parser interpreta os comentários,
   identifica finalizações e considera correções de VAR. Os chutes passam por
   reconciliação antes de alimentar o modelo de xG; casos inconsistentes ficam
   em quarentena. O xG do time é a soma das probabilidades dos chutes válidos.
4. **Preparação dos dados de entrada.** A aplicação monta médias móveis, Elo,
   descanso, desempenho por mando e sequências de jogos. Cada previsão tem um
   corte em **24 horas antes do início da partida**: só entra o histórico
   considerado disponível até aquele instante. Isso evita usar o próprio
   resultado ou uma informação posterior para tentar prever o jogo.
5. **Treino e validação.** Os modelos aprendem com blocos anteriores e são
   validados em blocos posteriores. As previsões fora da amostra alimentam o
   stacking e a seleção dos modelos. Depois, pesos, preprocessadores e versões
   são salvos em bundles, que são os pacotes carregados pela aplicação.
6. **Consulta.** No uso diário, a TUI lê o banco e esses bundles para montar as
   previsões. Ela não consulta APIs nem treina ao abrir uma partida. Por isso,
   funciona offline, mas depende dos dados e modelos já presentes na máquina.

Usei 2021 como aquecimento do histórico e 2022–2025 no desenvolvimento. Os
modelos desta entrega já estão congelados, e a avaliação final de 2026 já foi
executada. Os comandos de treino mais abaixo documentam o trabalho realizado;
não fazem parte da rotina de consulta.

## Tecnologias da pipeline e por que usei cada uma

Mantive a aplicação local porque queria conseguir acompanhar o caminho entre
os dados coletados e a previsão exibida. Isso também permite consultar o
histórico sem depender da disponibilidade de uma API a cada abertura da tela.

| Tecnologia | Onde entra e motivo da escolha |
| --- | --- |
| **Python 3.12** | Une coleta, tratamento dos dados, modelos e interface no mesmo projeto. Escolhi pela integração com as bibliotecas de análise e aprendizado de máquina usadas aqui. |
| **HTTPX** | Faz as requisições às fontes. Dá a base para controlar timeout, tentativas, espera entre chamadas e cache na camada HTTP, sem espalhar essa lógica pela aplicação. |
| **Pydantic** | Valida configurações e estruturas de dados na entrada. Ajuda a detectar formatos inválidos e manter contratos claros entre as fontes e o domínio. |
| **SQLite** | Guarda o histórico em um arquivo local, com transações e consultas SQL. Atende ao uso em uma máquina sem exigir um servidor de banco separado. |
| **NumPy e pandas** | Organizam matrizes, tabelas e cálculos do histórico. Facilitam transformar os registros em entradas tabulares e sequenciais para os modelos. |
| **PyArrow e Parquet** | Persistem tabelas de previsões e snapshots da avaliação. Usei Parquet para guardar dados tabulares com tipos definidos e leitura posterior para auditoria. |
| **scikit-learn** | Faz parte do ambiente de aprendizado de máquina, e sua versão é registrada nos bundles para rastreabilidade. Na implementação atual, os preprocessadores e as métricas têm código próprio; o stacking e a calibração usam PyTorch/CUDA. |
| **XGBoost** | Implementa as árvores de boosting usadas no resultado, no xG por chute e no xG pré-jogo. Escolhi para trabalhar com dados tabulares e relações não lineares, com controle de complexidade. |
| **PyTorch e CUDA** | Implementam as redes neurais e os cálculos GPU de combinação, calibração e placares. PyTorch permite controlar arquitetura, treino e persistência dos pesos; CUDA usa a GPU NVIDIA. Nesta implementação, os modelos exigem GPU, inclusive na inferência. |
| **Optuna** | Organiza a busca de hiperparâmetros com o amostrador TPE. Permite limitar o orçamento de tentativas e comparar configurações pela validação temporal. |
| **Typer e argparse** | Expõem os comandos de terminal. Typer aparece na coleta e nos fluxos de desenvolvimento; argparse atende a CLI de consulta da TUI. Assim, cada etapa pode ser chamada diretamente. |
| **Rich e Textual** | Rich formata tabelas e painéis; Textual fornece a navegação interativa. Escolhi uma interface no terminal para consultar partidas e times no próprio ambiente local. |
| **pytest** | Verifica regras de disponibilidade temporal, modelos, persistência e interface. Esses testes ajudam a detectar mudanças que fariam a previsão usar informação indevida ou perder compatibilidade com os bundles. |

### Modelos, redes neurais e algoritmos

**XGBoost para o xG por chute.** Aqui o problema é binário: estimar a
probabilidade de uma finalização virar gol. O modelo usa características
extraídas do lance, como zona, faixa de distância, tipo de finalização e
indicação de pênalti. A implementação oferece calibração isotônica e por
temperatura em um bloco temporal separado. Essa etapa permite construir meu
próprio histórico de xG, com a cobertura e as limitações dos comentários
disponíveis.

**Três modelos para o resultado da partida (P1).** Usei representações
diferentes do histórico para testar se elas trazem informação complementar:

- **XGBoost multiclasse:** recebe a tabela de atributos de cada partida e
  devolve probabilidades para os três resultados. As árvores aprendem relações
  entre forma recente, mando, força dos times e outras medidas do histórico.
- **DNN, uma rede MLP:** recebe os atributos tabulares padronizados. A
  arquitetura permite de duas a quatro camadas ocultas, com ReLU, BatchNorm e
  Dropout. O objetivo é aprender combinações não lineares entre os atributos;
  Dropout e regularização ajudam a controlar o sobreajuste.
- **LSTM:** recebe a sequência de atuações anteriores de cada time, preservando
  a ordem dos jogos. A arquitetura permite uma ou duas camadas recorrentes e
  trata históricos incompletos com máscaras e comprimentos válidos. Escolhi
  essa rede para testar a contribuição da trajetória recente, além das médias
  usadas pelos modelos tabulares.

As duas redes usam AdamW e perda de entropia cruzada no treino, com parada
antecipada baseada em um trecho temporal interno. Na previsão, softmax
transforma as três saídas em probabilidades. Ter redes diferentes é uma
hipótese de modelagem; o ganho precisa aparecer na validação.

**Stacking com regressão logística multinomial.** A combinação final de P1
recebe somente as probabilidades dos três modelos base. Escolhi uma combinação
mais simples e regularizada para aprender os pesos sem acrescentar outra rede
complexa. Ela é implementada em PyTorch/CUDA e aprende com previsões OOF
(*out-of-fold*): cada jogo é previsto por modelos que não o usaram no treino.
Isso reduz o risco de a combinação aprender com respostas já decoradas.

**Calibração de P1.** A pipeline compara ajuste por temperatura, ajuste
isotônico e ausência de ajuste. A intenção é aproximar a confiança declarada
da frequência observada dos resultados. Nesta entrega, a seleção temporal
escolheu **`none`**, ou seja, P1 ficou sem calibração adicional. Essa escolha é
separada da calibração do modelo de xG por chute.

**XGBoost regressor para o xG pré-jogo (P3).** São dois regressores, um para o
mandante e outro para o visitante, com saídas não negativas. Eles usam o
histórico disponível antes da partida para estimar quanto cada lado pode
criar. O alvo de treino é o xG histórico estimado pelo modelo de chutes. Por
isso, o erro de P3 mede a aproximação desse alvo, com suas limitações.

**Poisson com ajuste Dixon-Coles para os placares (P2).** P2 parte das duas
estimativas de P3 para calcular probabilidades de placar. Poisson relaciona
uma taxa esperada de gols às contagens possíveis; Dixon-Coles corrige as
probabilidades de 0–0, 0–1, 1–0 e 1–1. A escala e o parâmetro da correção são
escolhidos em validação temporal. A aplicação mantém explícita a probabilidade
que fica fora da grade de placares. As chances de casa/empate/visitante
derivadas dessa grade são condicionais à grade e aparecem separadas de P1.

**Elo, médias móveis e validação temporal.** Elo resume a força relativa dos
times; as médias móveis usam janelas de 5, 10, 20 e 40 jogos; a representação
sequencial parte de históricos de até 10 partidas. O walk-forward avança no
tempo e usa intervalos de separação entre os blocos. Preferi esse desenho
porque a aplicação precisa prever jogos futuros com o passado disponível.
Imputação e padronização também são ajustadas apenas no treino.

Para avaliar, acompanho Log-Loss, Brier e ECE nas probabilidades, além de MAE
e RMSE no xG. Comparo com referências simples, como frequência de resultados,
médias históricas e Poisson, e com o mercado quando há odds no universo
comparável. Os resultados e as limitações medidos estão mais abaixo.

## Instalação GPU — Windows PowerShell

Python 3.12 x86_64 e GPU NVIDIA compatível. Ambiente validado: RTX 3050 Laptop
6 GB, driver 621.24, torch 2.11.0+cu130, CUDA 13.0 e XGBoost 3.4.1.
Reserve pelo menos 8 GB livres para download, extração e eventual rollback.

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

## Como usar a aplicação

### 1. Preparar o ambiente e os arquivos locais

Comece pela instalação da seção anterior e execute os comandos a partir da
raiz do projeto. Os exemplos usam o Python da `.venv` diretamente, então não é
necessário ativar o ambiente no PowerShell.

Dados e bundles são locais/gitignored: um clone não inclui `data/cbp.db`,
`cache/` ou `artifacts/`. Os defaults da TUI apontam para o banco real `.db`.

Para consultar previsões, você precisa do banco `data/cbp.db` e do conjunto
completo de artefatos: `artifacts/p1/bundle`, `artifacts/p3/bundle` e
`artifacts/p2`, incluindo os auxiliares de xG que acompanham os bundles.
Se estiver preparando outra máquina, copie o banco e os artefatos da mesma
entrega para manter a compatibilidade. O cache bruto serve à coleta e à
reconstrução; a consulta da TUI usa o banco e os bundles.

### 2. Abrir a consulta no terminal

Para começar pela interface interativa, execute:

```powershell
.venv/Scripts/python -m cbp.tui dashboard
```

Também dá para fazer consultas pontuais, sem abrir o dashboard:

```powershell
.venv/Scripts/python -m cbp.tui --help
.venv/Scripts/python -m cbp.tui proximas --limit 3
```

`proximas` lista os jogos agendados no banco local a partir do horário atual
e mostra o ID de cada partida. Copie um desses IDs e substitua
`ID_DA_PARTIDA` nos comandos abaixo:

```powershell
.venv/Scripts/python -m cbp.tui partida ID_DA_PARTIDA
.venv/Scripts/python -m cbp.tui xgol ID_DA_PARTIDA
```

`partida` mostra a previsão completa, com P1, P2, P3, corte dos dados,
versões e cobertura. `xgol` concentra a consulta nos gols esperados e nos
diagnósticos de criação e conversão.

Para consultar os agendamentos de um snapshot antigo, informe uma data inicial
com fuso horário. Isso muda o filtro da listagem, sem mudar o corte dos modelos:

```powershell
.venv/Scripts/python -m cbp.tui proximas --limit 3 --apos 2026-12-01T00:00:00-03:00
```

Para reconstruir a classificação com os resultados disponíveis até uma data:

```powershell
.venv/Scripts/python -m cbp.tui tabela --temporada 2026 --cutoff 2026-12-02T21:00:00Z
```

`Z` indica UTC; nesse exemplo, o corte corresponde a 18h de Brasília.
A classificação segue os critérios locais de desempate declarados na tela.

Se os arquivos estiverem em outro lugar, informe os caminhos antes do comando:

```powershell
.venv/Scripts/python -m cbp.tui --db-path "C:\dados\cbp.db" --artifacts-dir "C:\dados\artifacts" dashboard
```

Troque esses caminhos pelos diretórios da sua máquina. Para `proximas`,
`partida`, `xgol` e `tabela`, use as opções globais nessa mesma posição.

### 3. Navegar pelo dashboard

`python -m cbp.tui dashboard` abre a TUI interativa (Textual): o dashboard é o
menu principal, com a lista de partidas à esquerda e a prévia da previsão
à direita.

A lista abre na última rodada agendada salva; quando o banco não informa a
rodada, usa a última data agendada e avisa essa limitação. Adiamentos antigos
não aparecem nessa seleção. Todos os horários exibidos são de Brasília,
inclusive o corte dos dados e o histórico do time. Cada clube traz
quatro quadradinhos com suas cores. A prévia ocupa 60% da largura; em terminais
menores que 110 colunas, fica abaixo da lista.

| Tecla | Ação |
| --- | --- |
| `↑`/`↓` | mover a seleção (a prévia acompanha) |
| `enter` | abrir a partida selecionada: P1, P2, P3, cutoff, cobertura, versões |
| `t` | abrir a lista de times |
| `p` | focar a prévia; setas e Page Down permitem ler o painel |
| `/` | filtrar por nome de time |
| `r` | recarregar a partir do snapshot local |
| `esc` | voltar |
| `q` | sair |

Na lista de times, `enter` abre as estatísticas do clube: campanha da
temporada, forma recente, médias por jogo do time e do adversário, xG
estimado pelo auxiliar congelado (com a cobertura declarada) e líderes.
Os resultados aparecem com os nomes dos clubes e “Empate”, sem exigir conhecer
H/D/A (casa/empate/visitante). xG é explicado como gols esperados.

A primeira carga reconstrói os feature stores e leva ~30 s; depois disso a
previsão de cada partida responde em ~0,1 s. O cache vive na camada da TUI:
os bundles congelados não são retreinados nem reescritos.

A TUI lê bundles congelados e SQLite, sem rede/refit. Exibe cutoff T-24h UTC,
versões, cobertura/ausências, P1, P2 e seu H/D/A separado, P3 e diagnósticos de
criação/conversão. Odds ausentes ou de horizonte distinto não sinalizam valor.
Backcasts anteriores ao corte de treino são recusados. Limiares visuais e
critérios locais de desempate são provisórios e declarados.

### 4. Interpretar a previsão e resolver problemas comuns

Leia P1 como a chance de cada resultado e P3 como uma estimativa de criação
de chances por time. Um xG de 1,4 não significa que o time vai marcar exatamente
um ou dois gols. P2 mostra como a estimativa se distribui entre os placares;
suas probabilidades de resultado podem diferir de P1, pois vêm de outro modelo.
Confira também a cobertura: um histórico incompleto limita a interpretação
da previsão e dos diagnósticos.

- **Banco ausente:** confira se está na raiz do projeto e se `data/cbp.db`
  existe. Se estiver em outro diretório, use `--db-path`. A TUI não baixa o banco.
- **Bundles ausentes ou incompatíveis:** confira o caminho de `artifacts/` e
  restaure o conjunto completo da mesma entrega, incluindo os auxiliares de xG.
- **CUDA indisponível:** confira o ambiente da instalação e execute
  `scripts/verify_cuda.py` com o Python da `.venv`. A inferência dos modelos
  exige GPU NVIDIA compatível; esta versão não oferece execução dos modelos em CPU.
- **Nenhuma próxima partida:** a lista depende dos agendamentos salvos e do
  filtro de data. Use `--apos` para consultar outro período do snapshot. A tecla
  `r` relê os dados locais; não busca novos jogos na internet.
- **Previsão histórica recusada:** o corte da partida pode ser anterior ao
  treino ou à calibração dos modelos congelados. A aplicação bloqueia essa
  consulta para não apresentar uma previsão feita com conhecimento do futuro.

Coleta e reconstrução devem usar uma árvore e um banco separados. O banco e os
artefatos da avaliação concluída devem ser preservados. A consulta offline não
precisa de credenciais; fontes autenticadas opcionais leem
`DADOSFUTEBOL_API_KEY` e `API_FUTEBOL_API_KEY` do ambiente. O arquivo `.env`
não é carregado automaticamente.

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
snapshots. A reconstrução deve usar outra árvore e outro banco, preservando
os locks de dependências e a seed de treino (padrão: 42).

Os testes de navegação e estatísticas em `tests/tui/test_interactive.py` e as
regressões da busca de times e dos caminhos da CLI usam dados sintéticos e
bundles temporários; não repetem o treino nem a avaliação dos artefatos reais.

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
fornecido. O relatório local em `artifacts/final_eval_2026/report.json` registra
as métricas e os intervalos de confiança; o manifest que o acompanha registra
a proveniência. Nenhuma API paga foi contratada.

## Validação

Rodar em sequência, conferindo exit code nativo:

```powershell
.venv/Scripts/python -m pytest tests/ -v
```

A suíte inclui testes CUDA de modelos, bloqueios temporais/freeze, coordenador
sintético e integração offline TUI com pequenos bundles GPU. Os testes não
refazem a avaliação real de 2026. O log da validação original está em
`artifacts/setup/pytest-final.log`. Execute os processos GPU em sequência e
confira o código de saída, além do resumo dos testes.
