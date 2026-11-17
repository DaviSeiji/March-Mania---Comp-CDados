# Resultados Kaggle — March Mania 2026

[Tabela CSV para análise](kaggle_results.csv) · [Repositório](../README.md)

Resultados transcritos da lista fornecida pelo autor. São **63 submissions válidas**,
dos Experimentos 1–16, todas com status `Complete (after deadline)`.
**Quanto menor o score, melhor.** Os valores preservam as cinco casas decimais
informadas pelo Kaggle; não foram recalculados localmente.

## Tratamento do Experimento 14

Somente as cinco entradas identificadas como **“Exp. 14 correto”** são consideradas.
Os cinco registros da execução anterior, incluindo repetições, foram excluídos
do CSV, do ranking e dos resumos. O nome do arquivo, sozinho, não diferenciava
essas execuções; a descrição fornecida foi usada para identificá-las.

## Como interpretar

- `Top` é a posição escolhida pela validação histórica do respectivo experimento,
  não a posição do score Kaggle. Critérios diferentes ficam em `RankingHistorico`
  quando RMSE ou Logistic Brier estão explícitos no nome do arquivo.
- “Melhor” abaixo significa o menor score Kaggle entre os arquivos informados.
  Este é um resumo posterior para registro e comparação; não substitui a seleção
  temporal nem deve alimentar novas escolhas de hiperparâmetros ou features.
- `Modelo` identifica a abordagem da submission. H2O e AutoGluon podem combinar
  modelos diferentes para masculino e feminino; a família exata não é inferida
  apenas do nome do CSV.
- As datas relativas da cópia (“6d ago”, “1mo ago”) não foram convertidas em datas
  exatas. Não foram fornecidos IDs das submissions nem a divisão public/private
  dos scores; essas informações não são presumidas.

## Melhor resultado informado por experimento

| Experimento | Submissions | Abordagem / ranking histórico | Top | Melhor score Kaggle |
| --- | ---: | --- | ---: | ---: |
| 1 — Baseline | 1 | Regressão Linear | — | 0.05441 |
| 2 | 3 | Regressão Linear | — | 0.05765 |
| 3 | 3 | Regressão Linear | — | 0.05765 |
| 4 | 3 | Regressão Linear | — | 0.05010 |
| 5 | 3 | Regressão Linear | — | 0.05110 |
| 6 | 1 | Regressão Linear | — | 0.05110 |
| 7 | 3 | Regressão Linear | — | 0.04805 |
| 8 | 3 | H2O | 2 | 0.04783 |
| 9 | 3 | AutoGluon | 2 | 0.05094 |
| 10 | 3 | H2O | 2 | 0.05038 |
| 11 | 12 | H2O / RMSE | 1 | 0.04817 |
| 12 | 4 | TabPFN / Logistic Brier | 1 | 0.04793 |
| 13 | 6 | TabPFN / RMSE | 3 | 0.04753 |
| 14 — corrigido | 5 | TabPFN / RMSE | 3 | 0.04786 |
| 15 | 5 | TabPFN / RMSE | 3 | 0.04995 |
| 16 | 5 | H2O + TabPFN / Logistic Brier | 5 | 0.04863 |

Melhor score entre os resultados válidos recebidos: **0.04753**, Exp. 13, TabPFN / RMSE, Top 3.

## Ranking completo por score Kaggle

| Posição nesta tabela | Experimento | Abordagem / ranking histórico | Top | Score Kaggle | Arquivo |
| ---: | --- | --- | ---: | ---: | --- |
| 1 | 13 | TabPFN / RMSE | 3 | 0.04753 | [submission_exp13_tabpfn_rmse_top3_2026.csv](../submissions/submission_exp13_tabpfn_rmse_top3_2026.csv) |
| 2 | 13 | TabPFN / RMSE | 1 | 0.04774 | [submission_exp13_tabpfn_rmse_top1_2026.csv](../submissions/submission_exp13_tabpfn_rmse_top1_2026.csv) |
| 3 | 13 | TabPFN / RMSE | 2 | 0.04779 | [submission_exp13_tabpfn_rmse_top2_2026.csv](../submissions/submission_exp13_tabpfn_rmse_top2_2026.csv) |
| 4 | 8 | H2O | 2 | 0.04783 | [submission_exp8_h2o_automl_top2_2026.csv](../submissions/submission_exp8_h2o_automl_top2_2026.csv) |
| 5 | 14 (corrigido) | TabPFN / RMSE | 3 | 0.04786 | [submission_exp14_tabpfn_rmse_top3_2026.csv](../submissions/submission_exp14_tabpfn_rmse_top3_2026.csv) |
| 6 | 12 | TabPFN / Logistic Brier | 1 | 0.04793 | [submission_exp12_tabpfn_lb_top1_2026.csv](../submissions/submission_exp12_tabpfn_lb_top1_2026.csv) |
| 7 | 14 (corrigido) | TabPFN / RMSE | 4 | 0.04793 | [submission_exp14_tabpfn_rmse_top4_2026.csv](../submissions/submission_exp14_tabpfn_rmse_top4_2026.csv) |
| 8 | 12 | TabPFN / RMSE | 1 | 0.04794 | [submission_exp12_tabpfn_rmse_top1_2026.csv](../submissions/submission_exp12_tabpfn_rmse_top1_2026.csv) |
| 9 | 13 | H2O / RMSE | 3 | 0.04799 | [submission_exp13_h2o_rmse_top3_2026.csv](../submissions/submission_exp13_h2o_rmse_top3_2026.csv) |
| 10 | 7 | Regressão Linear | — | 0.04805 | [submission_exp7_features_detalhadas_linear_2026.csv](../submissions/submission_exp7_features_detalhadas_linear_2026.csv) |
| 11 | 14 (corrigido) | TabPFN / RMSE | 2 | 0.04812 | [submission_exp14_tabpfn_rmse_top2_2026.csv](../submissions/submission_exp14_tabpfn_rmse_top2_2026.csv) |
| 12 | 8 | H2O | 1 | 0.04816 | [submission_exp8_h2o_automl_top1_2026.csv](../submissions/submission_exp8_h2o_automl_top1_2026.csv) |
| 13 | 11 | H2O / RMSE | 1 | 0.04817 | [submission_exp11_h2o_rmse_top1_2026.csv](../submissions/submission_exp11_h2o_rmse_top1_2026.csv) |
| 14 | 12 | H2O / RMSE | 1 | 0.04848 | [submission_exp12_h2o_rmse_top1_2026.csv](../submissions/submission_exp12_h2o_rmse_top1_2026.csv) |
| 15 | 14 (corrigido) | TabPFN / RMSE | 5 | 0.04849 | [submission_exp14_tabpfn_rmse_top5_2026.csv](../submissions/submission_exp14_tabpfn_rmse_top5_2026.csv) |
| 16 | 13 | H2O / RMSE | 2 | 0.04863 | [submission_exp13_h2o_rmse_top2_2026.csv](../submissions/submission_exp13_h2o_rmse_top2_2026.csv) |
| 17 | 16 | H2O + TabPFN / Logistic Brier | 5 | 0.04863 | [submission_exp16_ensemble_lb_top5_2026.csv](../submissions/submission_exp16_ensemble_lb_top5_2026.csv) |
| 18 | 14 (corrigido) | TabPFN / RMSE | 1 | 0.04864 | [submission_exp14_tabpfn_rmse_top1_2026.csv](../submissions/submission_exp14_tabpfn_rmse_top1_2026.csv) |
| 19 | 8 | H2O | 3 | 0.04874 | [submission_exp8_h2o_automl_top3_2026.csv](../submissions/submission_exp8_h2o_automl_top3_2026.csv) |
| 20 | 11 | TabPFN / Logistic Brier | 1 | 0.04884 | [submission_exp11_tabpfn_lb_top1_2026.csv](../submissions/submission_exp11_tabpfn_lb_top1_2026.csv) |
| 21 | 11 | TabPFN / Logistic Brier | 2 | 0.04892 | [submission_exp11_tabpfn_lb_top2_2026.csv](../submissions/submission_exp11_tabpfn_lb_top2_2026.csv) |
| 22 | 11 | TabPFN / RMSE | 2 | 0.04897 | [submission_exp11_tabpfn_rmse_top2_2026.csv](../submissions/submission_exp11_tabpfn_rmse_top2_2026.csv) |
| 23 | 11 | TabPFN / RMSE | 1 | 0.04900 | [submission_exp11_tabpfn_rmse_top1_2026.csv](../submissions/submission_exp11_tabpfn_rmse_top1_2026.csv) |
| 24 | 11 | TabPFN / Logistic Brier | 3 | 0.04902 | [submission_exp11_tabpfn_lb_top3_2026.csv](../submissions/submission_exp11_tabpfn_lb_top3_2026.csv) |
| 25 | 11 | TabPFN / RMSE | 3 | 0.04906 | [submission_exp11_tabpfn_rmse_top3_2026.csv](../submissions/submission_exp11_tabpfn_rmse_top3_2026.csv) |
| 26 | 13 | H2O / RMSE | 1 | 0.04911 | [submission_exp13_h2o_rmse_top1_2026.csv](../submissions/submission_exp13_h2o_rmse_top1_2026.csv) |
| 27 | 16 | H2O + TabPFN / Logistic Brier | 2 | 0.04922 | [submission_exp16_ensemble_lb_top2_2026.csv](../submissions/submission_exp16_ensemble_lb_top2_2026.csv) |
| 28 | 16 | H2O + TabPFN / Logistic Brier | 4 | 0.04976 | [submission_exp16_ensemble_lb_top4_2026.csv](../submissions/submission_exp16_ensemble_lb_top4_2026.csv) |
| 29 | 16 | H2O + TabPFN / Logistic Brier | 1 | 0.04985 | [submission_exp16_ensemble_lb_top1_2026.csv](../submissions/submission_exp16_ensemble_lb_top1_2026.csv) |
| 30 | 11 | H2O / Logistic Brier | 1 | 0.04989 | [submission_exp11_h2o_lb_top1_2026.csv](../submissions/submission_exp11_h2o_lb_top1_2026.csv) |
| 31 | 15 | TabPFN / RMSE | 3 | 0.04995 | [submission_exp15_tabpfn_rmse_top3_2026.csv](../submissions/submission_exp15_tabpfn_rmse_top3_2026.csv) |
| 32 | 16 | H2O + TabPFN / Logistic Brier | 3 | 0.05007 | [submission_exp16_ensemble_lb_top3_2026.csv](../submissions/submission_exp16_ensemble_lb_top3_2026.csv) |
| 33 | 4 | Regressão Linear | — | 0.05010 | [submission_exp4_features_linear_2026.csv](../submissions/submission_exp4_features_linear_2026.csv) |
| 34 | 10 | H2O | 2 | 0.05038 | [submission_exp10_h2o_similarity_top2_2026.csv](../submissions/submission_exp10_h2o_similarity_top2_2026.csv) |
| 35 | 15 | TabPFN / RMSE | 5 | 0.05040 | [submission_exp15_tabpfn_rmse_top5_2026.csv](../submissions/submission_exp15_tabpfn_rmse_top5_2026.csv) |
| 36 | 15 | TabPFN / RMSE | 2 | 0.05056 | [submission_exp15_tabpfn_rmse_top2_2026.csv](../submissions/submission_exp15_tabpfn_rmse_top2_2026.csv) |
| 37 | 9 | AutoGluon | 2 | 0.05094 | [submission_exp9_autogluon_top2_2026.csv](../submissions/submission_exp9_autogluon_top2_2026.csv) |
| 38 | 5 | Regressão Linear | — | 0.05110 | [submission_exp5_elo_linear_2026.csv](../submissions/submission_exp5_elo_linear_2026.csv) |
| 39 | 6 | Regressão Linear | — | 0.05110 | [submission_exp6_limite_margem_linear_2026.csv](../submissions/submission_exp6_limite_margem_linear_2026.csv) |
| 40 | 11 | H2O / Logistic Brier | 2 | 0.05177 | [submission_exp11_h2o_lb_top2_2026.csv](../submissions/submission_exp11_h2o_lb_top2_2026.csv) |
| 41 | 15 | TabPFN / RMSE | 4 | 0.05179 | [submission_exp15_tabpfn_rmse_top4_2026.csv](../submissions/submission_exp15_tabpfn_rmse_top4_2026.csv) |
| 42 | 9 | AutoGluon | 1 | 0.05189 | [submission_exp9_autogluon_top1_2026.csv](../submissions/submission_exp9_autogluon_top1_2026.csv) |
| 43 | 9 | AutoGluon | 3 | 0.05211 | [submission_exp9_autogluon_top3_2026.csv](../submissions/submission_exp9_autogluon_top3_2026.csv) |
| 44 | 12 | H2O / Logistic Brier | 1 | 0.05217 | [submission_exp12_h2o_lb_top1_2026.csv](../submissions/submission_exp12_h2o_lb_top1_2026.csv) |
| 45 | 11 | H2O / RMSE | 3 | 0.05253 | [submission_exp11_h2o_rmse_top3_2026.csv](../submissions/submission_exp11_h2o_rmse_top3_2026.csv) |
| 46 | 15 | TabPFN / RMSE | 1 | 0.05265 | [submission_exp15_tabpfn_rmse_top1_2026.csv](../submissions/submission_exp15_tabpfn_rmse_top1_2026.csv) |
| 47 | 10 | H2O | 1 | 0.05335 | [submission_exp10_h2o_similarity_top1_2026.csv](../submissions/submission_exp10_h2o_similarity_top1_2026.csv) |
| 48 | 11 | H2O / Logistic Brier | 3 | 0.05346 | [submission_exp11_h2o_lb_top3_2026.csv](../submissions/submission_exp11_h2o_lb_top3_2026.csv) |
| 49 | 1 | Regressão Linear | — | 0.05441 | [submission_baseline_linear_2026.csv](../submissions/submission_baseline_linear_2026.csv) |
| 50 | 10 | H2O | 3 | 0.05479 | [submission_exp10_h2o_similarity_top3_2026.csv](../submissions/submission_exp10_h2o_similarity_top3_2026.csv) |
| 51 | 11 | H2O / RMSE | 2 | 0.05556 | [submission_exp11_h2o_rmse_top2_2026.csv](../submissions/submission_exp11_h2o_rmse_top2_2026.csv) |
| 52 | 4 | Random Forest | — | 0.05586 | [submission_exp4_features_random_forest_2026.csv](../submissions/submission_exp4_features_random_forest_2026.csv) |
| 53 | 5 | Random Forest | — | 0.05677 | [submission_exp5_elo_random_forest_2026.csv](../submissions/submission_exp5_elo_random_forest_2026.csv) |
| 54 | 4 | XGBoost | — | 0.05681 | [submission_exp4_features_xgboost_2026.csv](../submissions/submission_exp4_features_xgboost_2026.csv) |
| 55 | 7 | Random Forest | — | 0.05731 | [submission_exp7_features_detalhadas_random_forest_2026.csv](../submissions/submission_exp7_features_detalhadas_random_forest_2026.csv) |
| 56 | 7 | XGBoost | — | 0.05746 | [submission_exp7_features_detalhadas_xgboost_2026.csv](../submissions/submission_exp7_features_detalhadas_xgboost_2026.csv) |
| 57 | 2 | Regressão Linear | — | 0.05765 | [submission_seed_winrate_optuna_linear_2026.csv](../submissions/submission_seed_winrate_optuna_linear_2026.csv) |
| 58 | 3 | Regressão Linear | — | 0.05765 | [submission_exp3_winrate_todos_linear_2026.csv](../submissions/submission_exp3_winrate_todos_linear_2026.csv) |
| 59 | 5 | XGBoost | — | 0.05886 | [submission_exp5_elo_xgboost_2026.csv](../submissions/submission_exp5_elo_xgboost_2026.csv) |
| 60 | 3 | Random Forest | — | 0.05901 | [submission_exp3_winrate_15_random_forest_2026.csv](../submissions/submission_exp3_winrate_15_random_forest_2026.csv) |
| 61 | 2 | XGBoost | — | 0.06095 | [submission_seed_winrate_optuna_xgboost_2026.csv](../submissions/submission_seed_winrate_optuna_xgboost_2026.csv) |
| 62 | 2 | Random Forest | — | 0.06246 | [submission_seed_winrate_optuna_random_forest_2026.csv](../submissions/submission_seed_winrate_optuna_random_forest_2026.csv) |
| 63 | 3 | XGBoost | — | 0.06268 | [submission_exp3_winrate_10_xgboost_2026.csv](../submissions/submission_exp3_winrate_10_xgboost_2026.csv) |

## Campos do CSV

`Experimento`, `Modelo`, `RankingHistorico`, `Top`, `ScoreKaggle`, `Arquivo`,
`DescricaoKaggle`, `StatusKaggle` e `Execucao`. Campos vazios indicam que o Top ou
o critério não está explícito no nome; a descrição original continua preservada.
As linhas do CSV estão agrupadas por experimento, abordagem, critério e Top.
Empates no ranking Markdown são ordenados por experimento e arquivo, sem atribuir
significância a diferenças que o score publicado não mostra.

Esta pasta contém somente o registro leve dos scores e a documentação. A execução
dos notebooks continua salvando seus checkpoints e submissions nos locais existentes.
