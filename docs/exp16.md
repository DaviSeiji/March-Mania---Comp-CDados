# Experimento 16 — Filtros e ensemble H2O + TabPFN

[Notebook](../notebooks/features_incrementais/exp16_filtros_ensemble.ipynb),
[implementação](../src/exp16.py) e [testes](../tests/test_exp16.py).

O notebook está configurado para executar auditoria, piloto, Etapas 1/2,
ensembles e cinco submissions, em sequência. A implementação não executa os
treinamentos reais. Os experimentos anteriores e seus resultados são preservados.

## Features e fontes

São **29 features**, todas já implementadas: as 26 do Exp. 13, Elo do Exp. 5
e WinRate dos últimos 5/15 jogos do Exp. 3. O inventário completo, com definições,
está abaixo e é exibido por `inventario_features()` antes de qualquer treinamento.

`preparar_dados` reutiliza integralmente o preparo do Exp. 13: mesmo histórico
M:2003–2025 e W:2010–2025, mesmas partidas, mesmas estatísticas detalhadas,
eficiência e forma recente. Não imputa, não descarta partidas para completar
features e não altera fórmulas existentes. Exige dados regulares pré-NCAA e
DayNum < 134 em 2026; verifica sobreposição com os resultados NCAA, finitude,
duplicatas, cobertura, TeamA < TeamB e Target = ScoreA − ScoreB.

Elo preserva inicial 1500 por temporada, K=20, escala 400, sem mando ou margem.
Atualizações seguem Season/DayNum, com o desempate original do Exp. 5.
As janelas usam a mesma taxa vitórias/jogos do Exp. 3, com todos os jogos
disponíveis se houver menos de N. A ordenação usa OpponentID para desempatar
DayNum, como no Exp. 13. A janela 10 é conferida contra RecentWinRate10Diff e
não é adicionada novamente. Diferenças frente ao desempate antigo do Exp. 3 são
registradas por temporada/time na contagem de divergências, sem duplicar a feature.

Não foram encontradas outras entradas de modelo distintas além dessas 29.
Colunas intermediárias A/B, contagens de jogos, identificadores, clipping e
alterações do Target não entram no inventário. A auditoria também mostra colunas
exatamente iguais no histórico. Identidades algébricas, como NetRating e margem
recente, continuam no conjunto para preservar as features do Exp. 13.

O cache de construção guarda apenas tabelas preparadas e auditorias, não copia
os CSVs brutos. Sua identidade inclui SHA-256 dos onze arquivos de entrada,
versões e revisão. Pickles são checkpoints locais gerados pelo próprio projeto.

## Catálogo inicial congelado

Arquivos obrigatórios:

- `checkpoints/exp13/catalogo.json`
- `checkpoints/exp13/recente26_rankings.json`
- `checkpoints/exp13/registro.json`

Também são lidos, quando os três arquivos estão disponíveis, `catalogo_busca.json`,
`ranking.json` e `registro.json` em `checkpoints/exp14/busca_independente/` e
`checkpoints/exp15/busca_independente/`. Pesos, anos, seed e folds precisam
corresponder ao protocolo. Scores ponderados são recalculados a partir dos anuais.
Candidatos sem três cortes válidos são excluídos do catálogo de referência;
parâmetros conflitantes para o mesmo ID interrompem a execução. Faltas são
informadas com caminhos explícitos, sem gerar configurações substitutas.

Escolhemos 10 H2O e cinco TabPFN por categoria, deduplicando configurações efetivas.
Reservamos BestOfFamily e AllModels; os outros oito são individuais. A seleção dos individuais começa pela menor LB histórica. Considera famílias competitivas
diferentes e distância entre parâmetros dentro de uma faixa de 20% acima da
melhor LB, com penalização/benefício de diversidade explícito de 0,20 no índice
`LB / melhor_LB − 0,20 × menor_distância`. Se faltar diversidade nessa faixa,
completa por score e registra o motivo. Não há cotas fixas entre as famílias individuais, amostragem
ou busca de hiperparâmetros. A diversidade é de configuração; não se presume que
isso garanta previsões diferentes. A coluna `Motivo` documenta cada escolha.

O catálogo contém oito individuais competitivos, um StackedEnsemble_BestOfFamily
e um StackedEnsemble_AllModels por categoria. Receitas/dependências vêm do Exp. 13
e usam a reconstrução já validada em exp12_h2o.SessaoH2O. DeepLearning e XGBoost
H2O não entram. Os ensembles competem normalmente por LB ponderada e avançam
aos filtros e misturas TabPFN se ficarem entre os dois melhores H2O.
TabPFN mantém versão, inferência, random_state e CUDA originais, com limite
inicial de 32 estimadores. Configurações de 64 ficam fora para controlar GPU;
não reduzimos silenciosamente o n_estimators de candidatos existentes.

O catálogo planejado está listado abaixo. Sua configuração completa, origem,
referência histórica, motivo e SHA dos arquivos de origem aparecem no notebook
antes do primeiro fit e em `checkpoints/exp16/catalogo_inicial.json`.
As referências anteriores podem vir de subconjuntos diferentes e são apenas
uma triagem; todos os candidatos são reavaliados com as mesmas 29 features.

## Protocolo, seleção e custo

Mantém os pesos de similaridade do Exp. 13, sem recalculá-los. Para cada categoria,
treina Season < 2023/2024/2025 e valida no respectivo ano. Parâmetros e seed ficam
fixos; cada corte ajusta um estimador novo. Não existe AutoML, Optuna, GA ou GRASP.

| Etapa | Plano | Cortes externos novos |
| --- | --- | ---: |
| 1 | 15 candidatos × 2 categorias × 3 anos, com 29 features | 90 |
| 2 | 4 finalistas × 6 filtros × 2 categorias × 3 anos | 144 |
| Total | Piloto e controles reaproveitados | **234** |
| Ensembles | 4 pares × 3 pesos × 7 estratégias × 2 categorias | **0 fits** |

O piloto usa um H2O individual, BestOfFamily, AllModels e um TabPFN de cada
categoria nos três anos: 24 cortes,
incluídos nos 90 da Etapa 1. Seleciona os dois melhores modelos de cada abordagem
e categoria por LB ponderada, depois RMSE ponderado e ID. A Etapa 2 exige todos
os candidatos da Etapa 1 completos. Ensembles exigem todos os cortes da Etapa 2.
Falhas são salvas e mostradas; não são substituídas por valores artificiais.

Durante o piloto, individuais que já foram treinados como dependências também
têm suas previsões de validação registradas, sem novo fit. Isso evita reconstruir
essas bases na Etapa 1 completa. Esses controles pertencem aos mesmos 90 cortes
planejados, sem acrescentar candidatos ou ampliar o orçamento.


H2O reutiliza `exp12_h2o.SessaoH2O`: uma sessão por categoria/corte/features,
com cache de bases OOF para BestOfFamily e AllModels. Apenas bases necessárias
ao stacking recebem CV; os cinco folds agrupam temporadas exclusivamente do
treino. As bases são reajustadas por corte e por conjunto de features; não há
reuso de OOF de outro ano, categoria ou subconjunto. Metalearners usam somente
OOF do treino. Não se aprende o metalearner nos anos externos de validação.

Antes do piloto, a tabela mostra IDs, parâmetros e famílias de cada base,
metalearner, quantidade de bases, folds e o limite que já existia na receita
AllModels histórica (20 bases). Não há novo truncamento ou composição.
Uma receita ausente/incompatível interrompe a seleção e é registrada em
`catalogo_erro.json`; nunca é trocada por um individual silenciosamente.

Uma receita com N bases custa, sem reuso, N × (1 + 5 CV) + 1 metalearner.
No catálogo atual BestOfFamily usa 4 bases: 25 ajustes; AllModels usa 20: 121.
Os pares compartilham bases: o custo real depende da união, exibida na tabela.
Dependências auxiliares não são candidatos externos e não aumentam o orçamento
de 90 + 144 cortes. Os 132 cortes H2O e 102 TabPFN continuam planejados; os
treinamentos internos H2O são maiores e são contados separadamente por ajustes
novos, CV e metalearners, sem somar repetidamente bases compartilhadas.
Custos de sessões e falhas parciais também ficam registrados em `sessoes/`.
Uma falha durante o treinamento pode ter custo parcial desconhecido, explicitado
no corte; os totais não inventam contagens para ajustes interrompidos.
O reuso de OOF é dentro da sessão ativa. Na retomada, novas receitas pendentes
podem exigir reconstrução das bases porque modelos/OOF binários não são salvos.

Depois do piloto, `estimar_custo_piloto` mostra os tempos marginais medidos,
uma estimativa sem reuso e projeção dos 18 cortes filtrados por candidato caso
avance. Esse tempo é uma referência nas 29 features, não garantia de duração
nos subconjuntos. `LIMITE_SEGUNDOS_MEDIOS_STACKING=None` mantém todos concorrendo;
um limite explícito bloqueia a etapa completa se excedido e grava o diagnóstico,
sem substituir candidatos. A etapa completa exige piloto de stacking concluído.

Os checkpoints antigos de TabPFN e individuais sem CV continuam compatíveis.
Bases que agora exigem OOF e os Stacked Ensembles incluem modo de treinamento,
cinco folds e parâmetros completos das dependências na identidade. Somente
esses ajustes precisam de novos checkpoints. Arquivos anteriores são preservados.

## Filtros e prevenção de leakage

Cada filtro é ajustado separadamente no treino de cada categoria/ano:

- `SelectKBest(f_regression, k=10/15/20)` com scores finitos.
- `SelectKBest(mutual_info_regression, k=10/15/20)` com random_state=42.
- Controle com todas as 29 features, reutilizado da Etapa 1.

Constantes ficam inelegíveis nos filtros, com score zero e sinalização explícita.
K superior à quantidade elegível gera erro. Scores não finitos de atributos
elegíveis geram erro. Empates seguem o índice estável do SelectKBest, priorizando
os últimos da ordem canônica; a ordem da entrada do modelo permanece canônica.
Nenhuma estatística de validação ou Target futuro entra no filtro.

Os conjuntos podem mudar por ano. Todos os modelos de uma categoria/estratégia
usam o mesmo filtro e as mesmas features naquele ano. Em 2026 o filtro é
reajustado com todo o histórico até 2025. Cada checkpoint contém a lista efetiva
e o ranking de atributos; o notebook mostra frequências e os principais scores.

## Ensembles e interpretação

Para os dois H2O e dois TabPFN selecionados, testa os quatro pares em todas as
sete estratégias e pesos H2O 0,25/0,50/0,75. Usa exclusivamente previsões salvas:

`Pred = peso_h2o × Pred_H2O + (1 − peso_h2o) × Pred_TabPFN`

Alinha por Season/TeamA/TeamB com exatamente os mesmos Targets e conjunto de
partidas. Ordem diferente é corrigida por chave; partidas ausentes, extras,
duplicadas ou Targets divergentes geram erro, sem inner join que esconda perdas.
Mantém margens A−B e usa `src/metrics.py:logistic_brier` sem alterar sua definição.

São 84 ensembles por categoria. Ordena por LB ponderada, RMSE ponderado e ID,
deduplicando previsões históricas exatamente iguais. Mantém todas as linhas com
`DuplicadoDe`, mas somente os únicos recebem posição. Menos de cinco únicos
em qualquer categoria interrompe a geração final com mensagem explícita.

Tabelas mostram os melhores controles, individuais com filtros e ensembles,
além das diferenças pareadas por configuração e o ganho frente ao melhor
componente da mesma estratégia. Não se afirma melhora quando o individual é
superior. Gráficos mostram frequências de features, pesos, controles/filtros e
LB/RMSE. Os anos 2023–2025 são usados na seleção e não são uma avaliação
independente de generalização. Kaggle 2026 não participa da seleção.

## Execução e retomada

Abra o notebook e execute do início ao fim, no ambiente já usado pelos Exp. 13–15.
Todas as flags vêm `True`, atendendo à execução completa solicitada. A autenticação
usa `.env.tabpfn`, a GPU é exigida e o H2O inicia uma única vez, com 4G e duas
threads por padrão. Não criamos `.venv` nem há novas dependências além das já
utilizadas: sklearn/scipy/numpy/pandas/matplotlib, H2O, PyTorch CUDA, TabPFN e psutil.

Para rodar etapas separadas, mantenha `RODAR_AUDITORIA=True` e configure:

| Modo | Flags de execução True |
| --- | --- |
| Auditoria/catálogo | Nenhuma das cinco flags de treinamento/ensembles/submissions |
| Piloto | `RODAR_PILOTO` |
| Etapa 1 | `RODAR_ETAPA1` |
| Etapa 2, após Etapa 1 completa | `RODAR_ETAPA2` |
| Ensembles, após Etapa 2 completa | `RODAR_ENSEMBLES` |
| Finais, após cortes históricos completos | `GERAR_SUBMISSIONS` |

Na geração final, os ensembles são reconstruídos a partir das previsões históricas
em cache caso necessário; isso não treina novamente os cortes históricos.
Flags `False` leem resultados já existentes; dependências incompletas bloqueiam
a próxima etapa. Após corrigir a causa de uma falha, use `REPETIR_FALHAS=True`.
Sem essa opção, falhas são preservadas sem repetir fits automaticamente.

Checkpoints ficam exclusivamente em `checkpoints/exp16/`, ignorados pelo Git:
`features/`, `filtros/`, `individuais/`, `sessoes/`, `ensembles/`, `rankings/`, `final/`,
catálogo, ambiente, registro e estado. Identidades incluem dados, categoria,
candidato, parâmetros, features, filtro, ano, seed e versões. Artefatos antigos
não são escritos. Modelos binários finais não são persistidos: as previsões e
configurações permitem retomar e reconstruir.

## Submissions

Gera em `submissions/` os arquivos
`submission_exp16_ensemble_lb_top{1,2,3,4,5}_2026.csv`, pareando a mesma posição
M/W. Cada componente é reajustado até 2025 e compartilhado por modelo/subconjunto
quando repetido entre ensembles. Máximo de 20 componentes finais distintos;
na prática pode haver menos. O registro final mostra listas, quantidades e
features retiradas por categoria/Top, modelos e pesos.

Sem sigmoid, clipping ou calibração: Pred é margem bruta. Fallback zero para
pares sem duas seeds. Confere finitude, IDs, ordem e quantidade com o sample,
inclusive após reler o CSV. Não envia arquivos ao Kaggle.

## Avisos e saída do notebook

`avisos_esperados` usa contexto local e mensagens específicas: conversão H2O
para pandas em uma thread (H2ODependencyWarning), parâmetros de stopping
ignorados quando stopping_rounds=0, aviso benigno sobre fold_column/nfolds e
o parâmetro obsoleto conhecido do TabPFN. Não ignora globalmente warnings.
Avisos de CUDA, memória, incompatibilidade e problemas numéricos continuam
visíveis, assim como erros reais. O output anterior foi arquivado em
`checkpoints/exp16/notebook_antes_stacking.ipynb` antes de limpar a saída antiga.

## Verificação sem treinamento real

`python -B -m unittest discover -s tests -p test_exp16.py -v`

Os testes usam filtros sklearn reais e modelos/recursos simulados. Cobrem Elo,
janelas, inventário, seleção histórica, cortes por categoria, filtros só no
treino, constantes/empates, checkpoints, erros, alinhamento, métricas, orçamento
de 234 cortes, ensembles sem novos fits, Top 5, cinco CSVs e execução completa
do notebook em dados de teste. Esses valores simulados não são resultados reais.

## Inventário completo

| Feature | Origem | Definição por time (diferença A − B) |
| --- | --- | --- |
| SeedDif | Exp. 1 | Seed numérica NCAA |
| WinRateDiff | Exp. 2 | Vitórias / jogos da temporada regular inteira |
| AvgPointsForDiff | Exp. 4 | Pontos marcados / jogos |
| AvgPointsAgainstDiff | Exp. 4 | Pontos sofridos / jogos |
| OppWinRateDiff | Exp. 4 | Média do WinRate sazonal dos adversários, por jogo |
| FGPercentageDiff | Exp. 7 | FGM / FGA acumulados |
| ThreePointPercentageDiff | Exp. 7 | FGM3 / FGA3 acumulados |
| FTPercentageDiff | Exp. 7 | FTM / FTA acumulados |
| AssistsPerGameDiff | Exp. 7 | Assistências / jogos |
| OffensiveReboundsPerGameDiff | Exp. 7 | Rebotes ofensivos / jogos |
| DefensiveReboundsPerGameDiff | Exp. 7 | Rebotes defensivos / jogos |
| TurnoversPerGameDiff | Exp. 7 | Turnovers / jogos |
| StealsPerGameDiff | Exp. 7 | Roubos / jogos |
| BlocksPerGameDiff | Exp. 7 | Bloqueios / jogos |
| OffensiveRatingDiff | Exp. 12 | 100 × pontos feitos / posses próprias acumuladas |
| DefensiveRatingDiff | Exp. 12 | 100 × pontos sofridos / posses adversárias acumuladas |
| NetRatingDiff | Exp. 12 | OffensiveRating − DefensiveRating |
| PossessionsPerGameDiff | Exp. 12 | Média por jogo das posses próprias/adversárias |
| EffectiveFGPercentageDiff | Exp. 12 | (FGM + 0.5 × FGM3) / FGA |
| TurnoverRateDiff | Exp. 12 | TO / (FGA + 0.44 × FTA + TO) |
| OffensiveReboundRateDiff | Exp. 12 | OR / (OR + DR adversário) |
| FreeThrowRateDiff | Exp. 12 | FTA / FGA |
| RecentWinRate10Diff | Exp. 13 / janela 10 do Exp. 3 | Vitórias / últimos 10 jogos |
| RecentAvgMargin10Diff | Exp. 13 | Margem média dos últimos 10 jogos |
| RecentAvgPointsFor10Diff | Exp. 13 | Pontos feitos médios nos últimos 10 jogos |
| RecentAvgPointsAgainst10Diff | Exp. 13 | Pontos sofridos médios nos últimos 10 jogos |
| EloDiff | Exp. 5 | Elo final pré-NCAA; inicial 1500, K=20, escala 400 |
| RecentWinRate5Diff | Exp. 3 | Vitórias / últimos 5 jogos |
| RecentWinRate15Diff | Exp. 3 | Vitórias / últimos 15 jogos |

## Catálogo planejado nesta implementação

| Categoria | Abordagem | Candidato | Família / estimadores | LB histórica | Origem |
| --- | --- | --- | --- | ---: | --- |
| M | h2o | M_h2o_50723b006219492c | gbm | 0.070308 | Exp. 13 |
| M | h2o | M_h2o_0c6c991e59254b1a | glm | 0.074465 | Exp. 13 |
| M | h2o | M_h2o_7d071e820b7ec3c2 | drf | 0.076686 | Exp. 13 |
| M | h2o | M_h2o_fc40e7411bff63e1 | gbm | 0.071730 | Exp. 13 |
| M | h2o | M_h2o_c0081fade8d8497a | gbm | 0.071771 | Exp. 13 |
| M | h2o | M_h2o_33a0beca4ca48929 | gbm | 0.071490 | Exp. 13 |
| M | h2o | M_h2o_27010643ee30835d | gbm | 0.071147 | Exp. 13 |
| M | h2o | M_h2o_aad146d974c1cdd1 | gbm | 0.071222 | Exp. 13 |
| M | h2o | M_stack_BestOfFamily_3c8d1fae695eb07b | StackedEnsemble_BestOfFamily | 0.073974 | Exp. 13 |
| M | h2o | M_stack_AllModels_e131d28a175eeea9 | StackedEnsemble_AllModels | 0.073620 | Exp. 13 |
| M | tabpfn | M_tabpfn12_d6018f884da8d843 | V3_5 / 16 | 0.069245 | Exp. 15 |
| M | tabpfn | M_tabpfn12_2ccb9a971c426ab1 | V3_5_FAST / 4 | 0.071428 | Exp. 15 |
| M | tabpfn | M_tabpfn12_2f47f428bc93c998 | V3_5 / 4 | 0.070619 | Exp. 15 |
| M | tabpfn | M_tabpfn12_06feabfa5be15ec3 | V3_5_FAST / 32 | 0.071110 | Exp. 15 |
| M | tabpfn | M_tabpfn12_0861c6c07c2f35c4 | V3_5 / 8 | 0.069365 | Exp. 15 |
| W | h2o | W_h2o_42e94fae4cd9b904 | gbm | 0.051494 | Exp. 13 |
| W | h2o | W_h2o_2f1eaf68e91ceb17 | glm | 0.051757 | Exp. 13 |
| W | h2o | W_h2o_36dbbd037531a266 | drf | 0.057807 | Exp. 13 |
| W | h2o | W_h2o_563055546d59c840 | gbm | 0.051551 | Exp. 13 |
| W | h2o | W_h2o_9d6e3ba232f2d26c | gbm | 0.051502 | Exp. 13 |
| W | h2o | W_h2o_e84391e7c461fa3c | gbm | 0.052363 | Exp. 13 |
| W | h2o | W_h2o_0ca85cb4a76a7099 | gbm | 0.051905 | Exp. 13 |
| W | h2o | W_h2o_f8b02106b779c936 | gbm | 0.052882 | Exp. 13 |
| W | h2o | W_stack_BestOfFamily_dde758149487bfe9 | StackedEnsemble_BestOfFamily | 0.051126 | Exp. 13 |
| W | h2o | W_stack_AllModels_4e2af0b87a6035bf | StackedEnsemble_AllModels | 0.051627 | Exp. 13 |
| W | tabpfn | W_tabpfn12_d6018f884da8d843 | V3_5 / 16 | 0.048352 | Exp. 15 |
| W | tabpfn | W_tabpfn12_2ccb9a971c426ab1 | V3_5_FAST / 4 | 0.048942 | Exp. 15 |
| W | tabpfn | W_tabpfn12_2f47f428bc93c998 | V3_5 / 4 | 0.048495 | Exp. 15 |
| W | tabpfn | W_tabpfn12_06feabfa5be15ec3 | V3_5_FAST / 32 | 0.048892 | Exp. 15 |
| W | tabpfn | W_tabpfn12_e5ca5d3fef7485fb | V3_5 / 32 | 0.048731 | Exp. 15 |

### Custo estrutural das receitas atuais

| Categoria | Receita | Bases | Folds | Ajustes frios | Bases únicas do par | Ajustes do par com reuso |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| M | StackedEnsemble_BestOfFamily | 4 | 5 | 25 | 21 | 128 |
| M | StackedEnsemble_AllModels | 20 | 5 | 121 | 21 | 128 |
| W | StackedEnsemble_BestOfFamily | 4 | 5 | 25 | 22 | 134 |
| W | StackedEnsemble_AllModels | 20 | 5 | 121 | 22 | 134 |
