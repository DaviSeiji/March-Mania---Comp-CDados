"""Exp. 16: filtros aprendidos no treino e mistura de margens H2O/TabPFN."""

from contextlib import contextmanager, ExitStack
from copy import deepcopy
from functools import partial
from hashlib import sha256
from importlib.metadata import version
from numbers import Integral
from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

from . import exp11 as comum, exp12, exp13
from .features import (calcular_elo, adicionar_elo, calcular_winrate,
                       adicionar_winrate, _participacoes_pre_torneio)
from .metrics import logistic_brier
from .submission import salvar_submission

REVISAO = 1
ANOS = list(comum.ANOS)
FEATURES = [*exp13.FEATURES, 'EloDiff', 'RecentWinRate5Diff', 'RecentWinRate15Diff']
CHAVES = ['Season', 'TeamA', 'TeamB']
FAMILIAS_STACKING = ['StackedEnsemble_BestOfFamily','StackedEnsemble_AllModels']


def _stack(c):
    return c['Familia'] in FAMILIAS_STACKING


@contextmanager
def avisos_esperados():
    """Filtra só mensagens benignas conhecidas durante as chamadas dos backends."""
    with warnings.catch_warnings():
        comum.configurar_avisos_h2o()
        warnings.filterwarnings('ignore',category=Warning,
            message=r'^Converting H2O frame to pandas dataframe using single-thread\.',module=r'^h2o\.frame$')
        warnings.filterwarnings('ignore',category=RuntimeWarning,
            message=r'^Fold column .* will be used for cross-validation\. nfolds parameter will be ignored\.$',
            module=r'^h2o\.estimators\.estimator_base$')
        warnings.filterwarnings('ignore',category=FutureWarning,
            message=r'^auto_scale_n_estimators is deprecated and will be removed in v9\.(?: |$)',module=r'^tabpfn(?:\.|$)')
        yield


def _expandir_h2o(candidatos,banco):
    """Fecha as receitas sem promover dependências a candidatos externos."""
    mapa = {c['Candidato']:c for c in banco}
    saida,ativos = {},set()
    def visitar(c):
        ident = c['Candidato']
        if ident in ativos:
            raise ValueError(f'Receita H2O cíclica: {ident}.')
        if ident in saida:
            return
        if c['Abordagem']!='h2o':
            raise ValueError('Dependência de stacking deve ser H2O.')
        ativos.add(ident)
        if _stack(c):
            bases = c['Parametros']['Bases']
            if len(bases)<2 or len(bases)!=len(set(bases)):
                raise ValueError(f'Receita sem pelo menos duas bases distintas: {ident}.')
            for i in bases:
                if i not in mapa:
                    raise ValueError(f'Base ausente na receita {ident}: {i}. Sem substituição automática.')
                base = mapa[i]
                if base['Categoria']!=c['Categoria'] or _stack(base) or base['Familia'] not in ['glm','gbm','drf']:
                    raise ValueError(f'Base incompatível na receita {ident}: {i}.')
                visitar(base)
        elif c['Familia'] not in ['glm','gbm','drf']:
            raise ValueError(f'Família H2O incompatível: {c["Familia"]}.')
        ativos.remove(ident)
        saida[ident] = deepcopy(c)
    for c in candidatos:
        visitar(c)
    return list(saida.values())


def _versoes():
    return {**comum.versoes(),'scipy':version('scipy')}


def _ler(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _hash_arquivo(path):
    digest = sha256()
    with Path(path).open('rb') as arquivo:
        for bloco in iter(lambda: arquivo.read(2**20), b''):
            digest.update(bloco)
    return digest.hexdigest()


def registros(tabela):
    """Converte tabelas para JSON estrito, inclusive tabelas vazias/diagnósticos."""
    return tabela.astype(object).where(tabela.notna(), None).to_dict('records')


def inventario_features():
    """As 29 características existentes; todas as diferenças seguem A − B."""
    definicoes = [
        ('SeedDif', 'Exp. 1', 'Seed numérica NCAA'),
        ('WinRateDiff', 'Exp. 2', 'Vitórias / jogos da temporada regular inteira'),
        ('AvgPointsForDiff', 'Exp. 4', 'Pontos marcados / jogos'),
        ('AvgPointsAgainstDiff', 'Exp. 4', 'Pontos sofridos / jogos'),
        ('OppWinRateDiff', 'Exp. 4', 'Média do WinRate sazonal dos adversários, por jogo'),
        ('FGPercentageDiff', 'Exp. 7', 'FGM / FGA acumulados'),
        ('ThreePointPercentageDiff', 'Exp. 7', 'FGM3 / FGA3 acumulados'),
        ('FTPercentageDiff', 'Exp. 7', 'FTM / FTA acumulados'),
        ('AssistsPerGameDiff', 'Exp. 7', 'Assistências / jogos'),
        ('OffensiveReboundsPerGameDiff', 'Exp. 7', 'Rebotes ofensivos / jogos'),
        ('DefensiveReboundsPerGameDiff', 'Exp. 7', 'Rebotes defensivos / jogos'),
        ('TurnoversPerGameDiff', 'Exp. 7', 'Turnovers / jogos'),
        ('StealsPerGameDiff', 'Exp. 7', 'Roubos / jogos'),
        ('BlocksPerGameDiff', 'Exp. 7', 'Bloqueios / jogos'),
        ('OffensiveRatingDiff', 'Exp. 12', '100 × pontos feitos / posses próprias acumuladas'),
        ('DefensiveRatingDiff', 'Exp. 12', '100 × pontos sofridos / posses adversárias acumuladas'),
        ('NetRatingDiff', 'Exp. 12', 'OffensiveRating − DefensiveRating'),
        ('PossessionsPerGameDiff', 'Exp. 12', 'Média por jogo das posses próprias/adversárias'),
        ('EffectiveFGPercentageDiff', 'Exp. 12', '(FGM + 0.5 × FGM3) / FGA'),
        ('TurnoverRateDiff', 'Exp. 12', 'TO / (FGA + 0.44 × FTA + TO)'),
        ('OffensiveReboundRateDiff', 'Exp. 12', 'OR / (OR + DR adversário)'),
        ('FreeThrowRateDiff', 'Exp. 12', 'FTA / FGA'),
        ('RecentWinRate10Diff', 'Exp. 13 / janela 10 do Exp. 3', 'Vitórias / últimos 10 jogos'),
        ('RecentAvgMargin10Diff', 'Exp. 13', 'Margem média dos últimos 10 jogos'),
        ('RecentAvgPointsFor10Diff', 'Exp. 13', 'Pontos feitos médios nos últimos 10 jogos'),
        ('RecentAvgPointsAgainst10Diff', 'Exp. 13', 'Pontos sofridos médios nos últimos 10 jogos'),
        ('EloDiff', 'Exp. 5', 'Elo final pré-NCAA; inicial 1500, K=20, escala 400'),
        ('RecentWinRate5Diff', 'Exp. 3', 'Vitórias / últimos 5 jogos'),
        ('RecentWinRate15Diff', 'Exp. 3', 'Vitórias / últimos 15 jogos'),
    ]
    tabela = pd.DataFrame(definicoes, columns=['Feature', 'Origem', 'DefinicaoPorTime'])
    assert tabela.Feature.tolist() == FEATURES and tabela.Feature.is_unique
    tabela['Orientacao'] = 'TeamA - TeamB'
    return tabela


def _janela(regulares, janela):
    # O Exp. 3 só desempata DayNum pela ordem W/L. Mantemos sua fórmula e usamos
    # OpponentID para tornar a ordenação equivalente ao Exp. 13, inclusive empates.
    jogos = regulares.copy()
    participacoes = _participacoes_pre_torneio(jogos, {a: int(g.DayNum.max())+1 for a,g in jogos.groupby('Season')})
    participacoes = participacoes.sort_values(['Season','TeamID','DayNum','OpponentID'], kind='stable')
    esperado = participacoes.groupby(['Season','TeamID'], sort=False).tail(janela).groupby(
        ['Season','TeamID'], as_index=False).agg(WinRate=('Vitoria','mean'))
    antigo = calcular_winrate(jogos, janela=janela)
    comparacao = antigo.merge(esperado, on=['Season','TeamID'], validate='one_to_one', suffixes=('_antigo',''))
    divergentes = int((~np.isclose(comparacao.WinRate_antigo, comparacao.WinRate)).sum())
    return esperado, divergentes


def preparar_dados(pasta, *, checkpoint=None):
    """Reutiliza o Exp. 13 e recupera Elo/janelas sem reduzir seu histórico."""
    pasta = Path(pasta)
    arquivos = [pasta/f'{cat}{nome}.csv' for cat in ['M','W'] for nome in
        ['NCAATourneySeeds','NCAATourneyCompactResults','Teams',
         'RegularSeasonCompactResults','RegularSeasonDetailedResults']]
    arquivos.append(pasta/'SampleSubmissionStage2.csv')
    config = {'revisao':REVISAO, 'features':FEATURES, 'versoes':_versoes(),
              'fontes':{p.name:_hash_arquivo(p) for p in arquivos}}
    destino = Path(checkpoint) if checkpoint else None
    if destino:
        caminho = destino/f'features_{comum.identidade(config)[:20]}.pkl'
        manifesto = caminho.with_suffix('.json')
        if caminho.exists() and manifesto.exists():
            salvo = _ler(manifesto)
            if salvo['config'] != config or salvo['sha256'] != _hash_arquivo(caminho):
                raise ValueError('Checkpoint de features inconsistente.')
            resultado = pd.read_pickle(caminho)
            comum.validar_historico(resultado['jogos'], FEATURES)
            return resultado
    base = exp13.preparar_dados(pasta)
    jogos, novas, auditoria = {}, {}, []
    for cat, tabela in base['jogos'].items():
        raw = base['dados'][cat]['temporada_regular']
        regular = raw.loc[raw.Season.isin(base['limites'][cat]) & raw.Season.ge(tabela.Season.min())].copy()
        _participacoes_pre_torneio(regular, base['limites'][cat])
        ncaa = base['dados'][cat]['resultados']
        if not regular.merge(ncaa[['Season','DayNum','WTeamID','LTeamID']],
                             on=['Season','DayNum','WTeamID','LTeamID']).empty:
            raise ValueError('Fonte de features contém partidas NCAA.')
        elos = calcular_elo(regular, limites_daynum=base['limites'][cat], k=20, elo_inicial=1500)
        resultado = adicionar_elo(tabela, elos)
        tabelas = [('elo', elos)]
        for janela in [5,10,15]:
            taxas, divergentes = _janela(regular, janela)
            nome = f'RecentWinRate{janela}Diff'
            calculado = adicionar_winrate(tabela, taxas)['WinRateDiff']
            if janela == 10:
                np.testing.assert_allclose(calculado, tabela[nome])
            else:
                resultado[nome] = calculado.to_numpy()
                tabelas.append((nome, taxas))
            auditoria.append({'Categoria':cat,'Janela':janela,'DivergenciasEmpateExp3':divergentes,
                'FormulaEquivalente':True,'Desempate':'OpponentID (Exp. 13)',
                'JogosHistoricos':len(tabela),'PrimeiroAno':int(tabela.Season.min()),
                'UltimoAno':int(tabela.Season.max()),'SemNCAA':True,'Limite2026':134})
        pd.testing.assert_frame_equal(resultado[tabela.columns], tabela)
        if resultado.duplicated(CHAVES).any():
            raise ValueError('Confrontos históricos duplicados.')
        jogos[cat], novas[cat] = resultado, tabelas
    confrontos = base['confrontos'].copy()
    for nome in ['elo','RecentWinRate5Diff','RecentWinRate15Diff']:
        atuais = pd.concat([dict(t)[nome].loc[dict(t)[nome].Season.eq(2026)] for t in novas.values()], ignore_index=True)
        if nome == 'elo':
            confrontos = adicionar_elo(confrontos, atuais, permitir_ausentes=True)
        else:
            confrontos[nome] = adicionar_winrate(confrontos, atuais, permitir_ausentes=True)['WinRateDiff'].to_numpy()
    comum.validar_historico(jogos, FEATURES)
    assert confrontos.ID.tolist() == base['sample'].ID.tolist()
    assert np.isfinite(confrontos.loc[confrontos.TemDuasSeeds, FEATURES].to_numpy()).all()
    resultado = {**{k:base[k] for k in ['sample','auditoria','limites']},
        'jogos':jogos,'confrontos':confrontos,'auditoria_exp16':pd.DataFrame(auditoria)}
    if destino:
        destino.mkdir(parents=True, exist_ok=True)
        temporario = caminho.with_suffix('.tmp')
        pd.to_pickle(resultado, temporario)
        temporario.replace(caminho)
        comum.salvar_json(manifesto, {'config':config,'sha256':_hash_arquivo(caminho),
            'inventario':registros(inventario_features()),'auditoria':auditoria})
    return resultado


def _parametros(c):
    return exp12._parametros_tabpfn(c['Parametros']) if c['Abordagem']=='tabpfn' else c['Parametros']


def _assinatura(c):
    return comum.identidade({'Categoria':c['Categoria'],'Abordagem':c['Abordagem'],
                            'Familia':c['Familia'],'Parametros':_parametros(c)})


def _distancia(c, outro):
    a,b = _parametros(c), _parametros(outro)
    if c['Abordagem']=='tabpfn':
        chaves = ['version','n_estimators','inference_config','softmax_temperature']
    else:
        chaves = ['ntrees','max_depth','learn_rate','sample_rate','col_sample_rate',
                  'col_sample_rate_per_tree','histogram_type','min_rows','alpha','lambda_']
    valores = [float(c['Familia']!=outro['Familia'])]
    for k in chaves:
        x,y = a.get(k),b.get(k)
        if isinstance(x,(int,float)) and isinstance(y,(int,float)):
            valores.append(abs(x-y)/max(abs(x),abs(y),1e-12))
        else:
            valores.append(float(x!=y))
    return float(np.mean(valores))


def carregar_catalogo(raiz, *, top_h2o=10, top_tabpfn=5, max_estimadores=32, tolerancia_lb=.20):
    """Congela configurações existentes, com referência histórica e diversidade.

    Usa o Exp. 13 e os resultados independentes 14/15 disponíveis. Nenhuma busca
    ou amostragem: escolhe configurações efetivamente avaliadas em três anos.
    """
    for n in [top_h2o,top_tabpfn,max_estimadores]:
        if isinstance(n,bool) or not isinstance(n,Integral) or n<1:
            raise ValueError('Quantidades devem ser inteiros positivos.')
    if top_h2o<3:
        raise ValueError('O catálogo deve reservar BestOfFamily, AllModels e ao menos um individual.')
    if not np.isfinite(tolerancia_lb) or tolerancia_lb<0:
        raise ValueError('Tolerância LB inválida.')
    raiz = Path(raiz)
    origem = raiz/'checkpoints'/'exp13'
    obrigatorios = [origem/n for n in ['catalogo.json','recente26_rankings.json','registro.json']]
    faltam = [str(p) for p in obrigatorios if not p.is_file()]
    if faltam:
        raise FileNotFoundError('Faltam artefatos históricos: '+'; '.join(faltam))
    catalogo,historico,registro = map(_ler, obrigatorios)
    if (registro['features']!=exp13.FEATURES or registro['anos']!=ANOS or
            registro['seed']!=42 or registro['n_folds']!=5):
        raise ValueError('Protocolo histórico incompatível.')
    refs = pd.DataFrame(registro['pesos'])
    comum.rankings([dict(Categoria='M',Abordagem='h2o',Candidato='pesos',Season=a,
        status='ok',RMSE=1.,LB=.1) for a in ANOS],refs)
    fontes = list(obrigatorios)
    bancos = [('Exp. 13',catalogo['candidatos'],historico['scores'])]
    for numero in [14,15]:
        pasta = raiz/'checkpoints'/f'exp{numero}'/'busca_independente'
        paths = [pasta/'catalogo_busca.json',pasta/'ranking.json',pasta/'registro.json']
        if not all(p.is_file() for p in paths):
            continue
        cat,rank,reg = map(_ler,paths)
        if reg.get('anos')!=ANOS or reg.get('seed')!=42 or reg.get('n_folds')!=5:
            raise ValueError(f'Protocolo do Exp. {numero} incompatível.')
        pesos = pd.DataFrame(reg['pesos']).set_index('Season').Peso.sort_index()
        np.testing.assert_allclose(pesos,refs.set_index('Season').Peso.sort_index())
        bancos.append((f'Exp. {numero}',cat['candidatos'],rank))
        fontes.extend(paths)
    por_assinatura, por_id = {}, {}
    for nome,banco,scores in bancos:
        mapa = {c['Candidato']:c for c in banco}
        for r in scores:
            ident = r.get('Configuracao',r['Candidato'])
            if ident not in mapa:
                raise ValueError(f'Parâmetros ausentes em {nome}: {ident}')
            c = deepcopy(mapa[ident])
            if r['Categoria']!=c['Categoria'] or r['Abordagem']!=c['Abordagem']:
                raise ValueError('Categoria/abordagem histórica não corresponde ao candidato.')
            if c['Abordagem']=='h2o' and c['Familia'] not in ['glm','gbm','drf',*FAMILIAS_STACKING]:
                continue
            if c['Abordagem']=='tabpfn':
                p = _parametros(c)
                if not p.get('device','').startswith('cuda') or p['n_estimators']>max_estimadores:
                    continue
            campos = [f'{m}_{a}' for m in ['RMSE','LB'] for a in ANOS]
            if not all(k in r and r[k] is not None and np.isfinite(r[k]) and r[k]>=0 for k in campos):
                continue
            if any(r[f'LB_{a}']>1 for a in ANOS):
                raise ValueError('LB histórica inválida.')
            rmse = sum(float(r[f'RMSE_{a}'])*float(refs.set_index('Season').loc[a,'Peso']) for a in ANOS)
            lb = sum(float(r[f'LB_{a}'])*float(refs.set_index('Season').loc[a,'Peso']) for a in ANOS)
            if not np.isclose(lb,r['LB_pond']) or not np.isclose(rmse,r['RMSE_pond']):
                raise ValueError('Pesos ou scores históricos inconsistentes.')
            assinatura = _assinatura(c)
            if ident in por_id and por_id[ident]!=assinatura:
                raise ValueError(f'Configurações conflitantes para {ident}.')
            por_id[ident] = assinatura
            linha = {'candidato':c,'ExperimentoOrigem':nome,'LB_referencia':lb,'RMSE_referencia':rmse,
                     'FeaturesReferencia':r.get('Features',list(exp13.FEATURES)),
                     'AvaliacaoReferencia':r['Candidato'],'AssinaturaEfetiva':assinatura}
            antigo = por_assinatura.get(assinatura)
            if antigo is None or (lb,rmse,ident)<(antigo['LB_referencia'],antigo['RMSE_referencia'],antigo['candidato']['Candidato']):
                por_assinatura[assinatura] = linha
    escolhidos, tabela,dependencias = [], [],{}
    for categoria in ['M','W']:
        for abordagem,n in [('h2o',top_h2o),('tabpfn',top_tabpfn)]:
            pool = sorted([r for r in por_assinatura.values() if r['candidato']['Categoria']==categoria
                and r['candidato']['Abordagem']==abordagem], key=lambda r:(r['LB_referencia'],r['RMSE_referencia'],r['candidato']['Candidato']))
            stacks = []
            if abordagem=='h2o':
                for familia in FAMILIAS_STACKING:
                    opcoes = [r for r in pool if r['candidato']['Familia']==familia]
                    if not opcoes:
                        raise ValueError(f'Falta receita histórica válida {categoria}/{familia}. Sem substituição automática.')
                    stacks.append(opcoes[0])
                pool = [r for r in pool if not _stack(r['candidato'])]
                n -= len(stacks)
            if len(pool)<n:
                raise ValueError(f'Apenas {len(pool)}/{n} configurações históricas válidas para {categoria}/{abordagem}; '
                                 'verifique catalogo.json, recente26_rankings.json e catálogos/rankings opcionais dos Exp. 14/15.')
            selecionadas = [pool[0]]
            motivos = ['Menor Logistic Brier histórica entre configurações elegíveis']
            while len(selecionadas)<n:
                restante = [r for r in pool if r not in selecionadas]
                competitivas = [r for r in restante if r['LB_referencia']<=pool[0]['LB_referencia']*(1+tolerancia_lb)]
                if competitivas:
                    familias = {r['candidato']['Familia'] for r in selecionadas}
                    novas = [r for r in competitivas if r['candidato']['Familia'] not in familias]
                    opcoes = novas or competitivas
                    escolhido = min(opcoes,key=lambda r:(
                        r['LB_referencia']/max(pool[0]['LB_referencia'],1e-12)
                        -.20*min(_distancia(r['candidato'],s['candidato']) for s in selecionadas),
                        r['RMSE_referencia'],r['candidato']['Candidato']))
                    motivo = 'Diversidade de família competitiva' if novas else 'Equilíbrio entre LB histórica e diversidade de parâmetros'
                else:
                    escolhido,motivo = restante[0],'Completar catálogo por LB histórica; fora da faixa competitiva'
                selecionadas.append(escolhido); motivos.append(motivo)
            selecionadas.extend(stacks)
            motivos.extend(['Stacked Ensemble solicitado; receita histórica congelada, competição por LB sem prioridade especial']*len(stacks))
            for ordem,(r,motivo) in enumerate(zip(selecionadas,motivos),1):
                c = r['candidato']; escolhidos.append(deepcopy(c))
                if _stack(c):
                    for dep in _expandir_h2o([c],catalogo['candidatos']):
                        if dep['Candidato']!=c['Candidato']:
                            dependencias[dep['Candidato']] = dep
                nb = len(c['Parametros']['Bases']) if _stack(c) else 0
                tabela.append({**{k:c[k] for k in ['Candidato','Categoria','Abordagem','Familia','Parametros']},
                    **{k:v for k,v in r.items() if k!='candidato'},'OrdemInicial':ordem,'Motivo':motivo,
                    'EnsembleH2O':_stack(c),'NBases':nb,'FoldsInternos':5 if nb else 0,
                    'CustoInternoPorCorte':nb*6+1 if nb else 1})
    return {'candidatos':escolhidos,'dependencias_h2o':list(dependencias.values()),
        'referencias':registros(refs),'tabela':tabela,
        'config_selecao':{'top_h2o':top_h2o,'top_tabpfn':top_tabpfn,'max_estimadores':max_estimadores,
            'tolerancia_lb':tolerancia_lb,'stacking_obrigatorio':FAMILIAS_STACKING,
            'diversidade':'parâmetros; sem pressupor diversidade de previsões'},
        'fontes':{str(p.relative_to(raiz)):_hash_arquivo(p) for p in fontes},
        'nota':'Scores anteriores, com features diferentes, são referência de catálogo; não são comparação controlada nem teste independente.'}


def auditar_stacking(manifesto):
    """Composição e custo frio antes dos treinos; união explicita o reuso OOF."""
    banco = [*manifesto['candidatos'],*manifesto.get('dependencias_h2o',[])]
    mapa = {c['Candidato']:c for c in banco}
    linhas = []
    for cat in ['M','W']:
        stacks = [c for c in manifesto['candidatos'] if c['Categoria']==cat and _stack(c)]
        uniao = {i for c in stacks for i in c['Parametros']['Bases']}
        individuais = {c['Candidato'] for c in manifesto['candidatos']
                       if c['Categoria']==cat and c['Abordagem']=='h2o' and not _stack(c)}
        for c in stacks:
            _expandir_h2o([c],banco)
            bases = c['Parametros']['Bases']
            linhas.append({'Categoria':cat,'Candidato':c['Candidato'],'Familia':c['Familia'],
                'NBases':len(bases),'Bases':[{'Candidato':i,'Familia':mapa[i]['Familia'],
                    'Parametros':mapa[i]['Parametros']} for i in bases],
                'Metalearner':c['Parametros']['Metalearner'],'FoldsInternos':5,
                'Agrupamento':'Season; apenas temporadas anteriores ao corte',
                'AjustesBaseSemReuso':len(bases),'AjustesCVSemReuso':5*len(bases),
                'MetalearnersSemReuso':1,'AjustesTotaisSemReuso':6*len(bases)+1,
                'BasesUnicasDoPar':len(uniao),'AjustesParComReuso':6*len(uniao)+len(stacks),
                'IndividuaisForaDaUniao':len(individuais-uniao),
                'AjustesLoteH2OFrio':6*len(uniao)+len(stacks)+len(individuais-uniao),
                'Reconstrucao':c['Parametros'].get('Reconstrucao','receita congelada'),
                'BasesExcluidasNaReceitaOriginal':c.get('BasesExcluidasPeloLimite',[]),
                'EstimativaTempo':'aguarda piloto; contagens não são segundos'})
    return pd.DataFrame(linhas)


def estrategias(k_features=(10,15,20)):
    ks = list(k_features)
    if len(set(ks))!=len(ks) or any(isinstance(k,bool) or not isinstance(k,Integral) or not 0<k<len(FEATURES) for k in ks):
        raise ValueError('K deve conter inteiros distintos entre 1 e 28.')
    return [{'Metodo':'todas','K':len(FEATURES),'Estrategia':'todas'}, *[
        {'Metodo':metodo,'K':int(k),'Estrategia':f'{metodo}_{k}'} for metodo in ['f_test','mi'] for k in ks]]


def selecionar_features(treino, estrategia, *, ano, seed=42):
    """SelectKBest ajustado exclusivamente no treino; constantes ficam inelegíveis."""
    if treino.empty or not treino.Season.lt(ano).all() or not treino.Season.lt(2026).all():
        raise ValueError('Seleção de features exige somente temporadas anteriores ao corte.')
    X,y = treino[FEATURES],treino.Target
    if not np.isfinite(X.to_numpy()).all() or not np.isfinite(y).all():
        raise ValueError('Não há imputação: features e Target devem ser finitos.')
    if estrategia['Metodo']=='todas':
        return {'Features':list(FEATURES),'Ranking':[],'Constantes':X.columns[X.nunique()<=1].tolist()}
    constantes = X.columns[X.nunique()<=1].tolist()
    elegiveis = [f for f in FEATURES if f not in constantes]
    k = estrategia['K']
    if isinstance(k,bool) or not isinstance(k,Integral) or not 1<=k<=len(elegiveis):
        raise ValueError(f'K={k} incompatível com {len(elegiveis)} features não constantes.')
    funcs = {'f_test':partial(f_regression,force_finite=True),
             'mi':partial(mutual_info_regression,random_state=seed)}
    if estrategia['Metodo'] not in funcs:
        raise ValueError('Filtro desconhecido.')
    seletor = SelectKBest(score_func=funcs[estrategia['Metodo']],k=int(k)).fit(X[elegiveis],y)
    if not np.isfinite(seletor.scores_).all():
        raise ValueError('Filtro produziu scores inválidos em atributos não constantes.')
    # SelectKBest resolve empates pelo índice estável, priorizando as últimas
    # colunas da ordem canônica. A saída para o modelo mantém a ordem canônica.
    escolhidas = set(np.asarray(elegiveis)[seletor.get_support()])
    scores = dict(zip(elegiveis,map(float,seletor.scores_)))
    ranking = [{'Feature':f,'Score':scores.get(f,0.),'Constante':f in constantes,
                'Selecionada':f in escolhidas,'OrdemCanonica':i} for i,f in enumerate(FEATURES)]
    ranking.sort(key=lambda r:(r['Constante'],-r['Score'],-r['OrdemCanonica']))
    return {'Features':[f for f in FEATURES if f in escolhidas],'Ranking':ranking,'Constantes':constantes}


@contextmanager
def _modelo(treino,candidato,features,ano,*,sessao=None,catalogo=None):
    """Sessão compartilhada por categoria/features/corte, com bases OOF em cache."""
    with avisos_esperados(),ExitStack() as pilha:
        if candidato['Abordagem']=='h2o':
            sessao = sessao() if callable(sessao) else sessao
            if sessao is None:
                banco = catalogo or _expandir_h2o([candidato],[candidato])
                sessao = pilha.enter_context(exp12.SessaoH2O(treino,banco,features=features,ano=ano,n_folds=5,seed=42))
            antes_b = len(sessao.audit['BasesTreinadas'])
            antes_e = len(sessao.audit['EnsemblesTreinados'])
            inicio = time.perf_counter()
            modelo = pilha.enter_context(sessao.adaptador(candidato))
            novos_b = sessao.audit['BasesTreinadas'][antes_b:]
            novos_e = sessao.audit['EnsemblesTreinados'][antes_e:]
            cv = 5*sum(bool(b['OOF']) for b in novos_b)
            custo = time.perf_counter()-inicio
            if _stack(candidato):
                novos_ids = {b['Candidato'] for b in novos_b}
                custo += sum(sessao.custos[i] for i in candidato['Parametros']['Bases'] if i not in novos_ids)
            else:
                custo = sessao.custos.get(candidato['Candidato'],custo)
            audit = deepcopy(sessao.audit)
            audit.update(CustoSemReusoEstimado=custo,
                AjustesMarginais={'Bases':len(novos_b),'CV':cv,'Metalearners':len(novos_e),
                    'Total':len(novos_b)+cv+len(novos_e)})
            yield modelo,audit
        else:
            with exp12._modelo_individual(treino,candidato,features,ano) as modelo:
                yield modelo,{}


def _contagens(audit):
    c = audit.get('AjustesMarginais',{'Bases':1,'CV':0,'Metalearners':0,'Total':1})
    return {'TreinamentosInternos':c['Total'],'TreinamentosCV':c['CV'],
            'ModelosBaseNovos':c['Bases'],'MetalearnersNovos':c['Metalearners']}


def _identidade_h2o(c,plano):
    """Mantém checkpoints antigos de individuais sem CV quando equivalentes."""
    bases_oof = {i for modelo in plano if _stack(modelo) for i in modelo['Parametros']['Bases']}
    if not _stack(c) and c['Candidato'] not in bases_oof:
        return {}
    deps = _expandir_h2o([c],plano) if _stack(c) else [c]
    return {'stacking_exp16':1,'n_folds_h2o':5,'h2o_oof':c['Candidato'] in bases_oof,
            'dependencias_h2o':deps}


def estimar_custo_piloto(avaliador,cortes):
    """Tempos medidos, sem reuso e marginais; filtros são projeção, não garantia."""
    linhas = []
    for c in avaliador.candidatos.values():
        if not _stack(c):
            continue
        grupo = [r for r in cortes if r.get('Candidato')==c['Candidato']]
        bons = [r for r in grupo if r['status']=='ok']
        completo = len(bons)==len(ANOS) and {r['Season'] for r in bons}==set(ANOS)
        tempo = float(np.mean([r.get('SegundosTreinoSemReusoEstimado',r['SegundosTreino']) for r in bons])) if completo else None
        linhas.append({'Categoria':c['Categoria'],'Candidato':c['Candidato'],
            'Familia':c['Familia'],'NBases':len(c['Parametros']['Bases']),'FoldsInternos':5,
            'status':'ok' if completo else 'incompleto','CortesConcluidos':len(bons),
            'MediaSegundosMarginais':float(np.mean([r['SegundosTreino'] for r in bons])) if completo else None,
            'MediaSegundosSemReusoEstimada':tempo,
            'EstimativaSeAvancar18CortesFiltros':18*tempo if completo else None,
            'Erros':[r.get('erro') for r in grupo if r['status']=='falha'],
            'Nota':'Estimativa pelo piloto nas 29 features; cache e subconjuntos alteram o custo.'})
    tabela = pd.DataFrame(linhas)
    comum.salvar_json(avaliador.pasta/'piloto_custo_stacking.json',registros(tabela))
    return tabela


def _medidas(target,pred):
    pred = np.asarray(pred,dtype=float)
    target = np.asarray(target,dtype=float)
    if pred.shape!=target.shape or not len(target) or not np.isfinite(pred).all():
        raise ValueError('Previsões inválidas.')
    return {'RMSE':float(np.sqrt(np.mean((target-pred)**2))),'LB':logistic_brier(target,pred)}


class Avaliador:
    """234 cortes planejados, checkpoints por filtro/candidato/corte e sem AutoML."""

    def __init__(self,dados,manifesto,*,pasta,k_features=(10,15,20),seed=42,
                 top_h2o_filtros=2,top_tabpfn_filtros=2,repetir_falhas=False,verbose=False):
        if seed!=42:
            raise ValueError('O protocolo preserva seed=42.')
        self.dados = {cat:df.copy() for cat,df in dados.items()}
        comum.validar_historico(self.dados,FEATURES)
        for df in self.dados.values():
            if df.duplicated(CHAVES).any() or not set(ANOS)<=set(df.Season):
                raise ValueError('Histórico duplicado ou sem os três anos de validação.')
        self.candidatos = {c['Candidato']:deepcopy(c) for c in manifesto['candidatos']}
        if len(self.candidatos)!=len(manifesto['candidatos']):
            raise ValueError('Candidatos duplicados.')
        self.banco_h2o = {c['Candidato']:deepcopy(c) for c in manifesto.get('dependencias_h2o',[])}
        for c in self.candidatos.values():
            if c['Categoria'] not in ['M','W'] or c['Abordagem'] not in ['h2o','tabpfn']:
                raise ValueError('Categoria/abordagem inválida.')
            if c['Abordagem']=='h2o':
                if c['Candidato'] in self.banco_h2o and _assinatura(c)!=_assinatura(self.banco_h2o[c['Candidato']]):
                    raise ValueError('Base com parâmetros conflitantes.')
                self.banco_h2o[c['Candidato']] = deepcopy(c)
            if c['Abordagem']=='tabpfn':
                _parametros(c)
        _expandir_h2o(list(self.banco_h2o.values()),list(self.banco_h2o.values()))
        for n in [top_h2o_filtros,top_tabpfn_filtros]:
            if isinstance(n,bool) or not isinstance(n,Integral) or n<1:
                raise ValueError('Quantidade de finalistas inválida.')
        self.tops = {'h2o':top_h2o_filtros,'tabpfn':top_tabpfn_filtros}
        self.referencias = pd.DataFrame(manifesto['referencias'])
        comum.rankings([dict(Categoria='M',Abordagem='h2o',Candidato='pesos',Season=a,
            status='ok',RMSE=1.,LB=.1) for a in ANOS],self.referencias)
        self.pesos = self.referencias.set_index('Season').Peso.to_dict()
        self.estrategias = {e['Estrategia']:e for e in estrategias(k_features)}
        self.versoes,self.seed,self.verbose = _versoes(),seed,verbose
        self.pasta = Path(pasta).resolve()
        self.pasta.mkdir(parents=True,exist_ok=True)
        self.repetir_falhas = repetir_falhas
        self.assinaturas = {cat:comum.assinatura_dados(df,FEATURES) for cat,df in self.dados.items()}
        self.contexto = {'revisao':REVISAO,'dados':self.assinaturas,'candidatos':list(self.candidatos.values()),
            'features':FEATURES,'estrategias':list(self.estrategias.values()),'anos':ANOS,'seed':seed,
            'pesos':manifesto['referencias'],'top_filtros':self.tops,'versoes':self.versoes}
        if any(_stack(c) for c in self.candidatos.values()):
            self.contexto['dependencias_h2o'] = list(self.banco_h2o.values())
        self.estado = self.pasta/f'estado_{comum.identidade(self.contexto)[:20]}.json'
        self.avaliacoes = {}
        if self.estado.exists():
            salvo = _ler(self.estado)
            if salvo['contexto']!=self.contexto:
                raise ValueError('Estado de avaliações incompatível.')
            self.avaliacoes = salvo['avaliacoes']
        self._selecoes = {}

    def _salvar(self):
        comum.salvar_json(self.estado,{'contexto':self.contexto,'avaliacoes':self.avaliacoes})

    def selecao(self,cat,estrategia,ano):
        if cat not in self.dados or estrategia not in self.estrategias or ano not in [*ANOS,2026]:
            raise ValueError('Categoria, filtro ou corte inválido.')
        chave = (cat,estrategia,ano)
        if chave in self._selecoes:
            return deepcopy(self._selecoes[chave])
        treino = self.dados[cat].loc[self.dados[cat].Season.lt(ano)]
        config = {'revisao':REVISAO,'treino':comum.assinatura_dados(treino,FEATURES),
            'categoria':cat,'ano':ano,'estrategia':self.estrategias[estrategia],
            'features':FEATURES,'seed':self.seed,'versoes':self.versoes}
        path = self.pasta/'filtros'/f'filtro_{comum.identidade(config)[:24]}.json'
        if path.exists():
            salvo = _ler(path)
            if salvo['config']!=config:
                raise ValueError('Checkpoint de filtro incompatível.')
        else:
            inicio = time.perf_counter()
            salvo = {'config':config,**selecionar_features(treino,self.estrategias[estrategia],ano=ano,seed=self.seed),
                'SegundosFiltro':time.perf_counter()-inicio,'UltimoAnoTreino':int(treino.Season.max())}
            comum.salvar_json(path,salvo)
        self._selecoes[chave] = salvo
        return deepcopy(salvo)

    def _plano_h2o(self,cat,estrategia):
        if estrategia=='todas':
            candidatos = [c for c in self.candidatos.values() if c['Categoria']==cat and c['Abordagem']=='h2o']
        else:
            finalistas = self.escolher_finalistas()
            candidatos = [self.candidatos[i] for i in finalistas.loc[
                finalistas.Categoria.eq(cat)&finalistas.Abordagem.eq('h2o'),'Candidato']]
        return _expandir_h2o(candidatos,list(self.banco_h2o.values()))

    def corte(self,ident,estrategia,ano,*,executar=True,sessao=None,plano_h2o=None):
        c = self.candidatos[ident]
        if ano not in ANOS:
            raise ValueError('Avaliação externa somente em 2023–2025.')
        selecao = self.selecao(c['Categoria'],estrategia,ano)
        features = selecao['Features']
        config = {'revisao':REVISAO,'candidato':c,'categoria':c['Categoria'],'ano':ano,
            'dados':self.assinaturas[c['Categoria']],'features_disponiveis':FEATURES,
            'features':features,'filtro':selecao['config'],'seed':self.seed,'versoes':self.versoes}
        plano = (plano_h2o if plano_h2o is not None else self._plano_h2o(c['Categoria'],estrategia)) if c['Abordagem']=='h2o' else []
        config.update(_identidade_h2o(c,plano) if plano else {})
        digest = comum.identidade(config)
        path = self.pasta/'individuais'/f'corte_{digest}.json'
        chave = f'{ident}__{estrategia}__{ano}'
        if path.exists():
            salvo = _ler(path)
            if salvo['config']!=config:
                raise ValueError('Checkpoint individual incompatível.')
            if salvo['status']=='ok' or not self.repetir_falhas or not executar:
                self.avaliacoes[chave] = salvo
                return deepcopy(salvo)
        if not executar:
            return {'status':'pendente','Candidato':ident,'Estrategia':estrategia,'Season':ano}
        tabela = self.dados[c['Categoria']]
        treino,validacao = tabela.loc[tabela.Season.lt(ano)],tabela.loc[tabela.Season.eq(ano)]
        resultado = {'config':config,'Categoria':c['Categoria'],'Abordagem':c['Abordagem'],
            'Candidato':ident,'Familia':c['Familia'],'Estrategia':estrategia,'Season':ano,
            'Features':features,'NFeatures':len(features),'UltimoAnoTreino':int(treino.Season.max()),
            'JogosTreino':len(treino),'JogosValidacao':len(validacao),
            'TentativasAjuste':1,'TreinamentosInternos':None,'TreinamentosCV':0}
        try:
            inicio = time.perf_counter()
            with comum.medir_recursos(cuda=c['Abordagem']=='tabpfn') as recursos:
                with _modelo(treino,c,features,ano,sessao=sessao,catalogo=plano) as (modelo,audit):
                    ajuste = time.perf_counter()-inicio
                    antes_pred = time.perf_counter()
                    pred = np.asarray(modelo.predict(validacao[features]),dtype=float)
                    inferencia = time.perf_counter()-antes_pred
                resultado.update(**_medidas(validacao.Target,pred),status='ok',
                    SegundosTreino=ajuste,SegundosInferencia=inferencia,
                    **_contagens(audit),AuditoriaH2O=deepcopy(audit),
                    SegundosTreinoSemReusoEstimado=audit.get('CustoSemReusoEstimado',ajuste),
                    previsoes=registros(validacao[[*CHAVES,'Target']].assign(Pred=pred)))
            resultado['recursos'] = recursos
        except Exception as exc:
            resultado.update(status='falha',erro=f'{type(exc).__name__}: {exc}')
            if c['Abordagem']=='h2o':
                resultado.update(TreinamentosCV=None,CustoParcialDesconhecido=True)
        comum.salvar_json(path,resultado)
        self.avaliacoes[chave] = resultado
        self._salvar()
        if self.verbose:
            print(c['Categoria'],ident,estrategia,ano,resultado['status'],
                  f"LB={resultado['LB']:.6f}" if resultado['status']=='ok' else resultado['erro'])
        return deepcopy(resultado)

    def _avaliar_lote(self,candidatos,estrategias,*,executar):
        cortes = []
        for cat in ['M','W']:
            grupo = [c for c in candidatos if c['Categoria']==cat]
            for estrategia in estrategias:
                plano = self._plano_h2o(cat,estrategia)
                for ano in ANOS:
                    with ExitStack() as pilha:
                        sessao = None
                        def obter_sessao():
                            nonlocal sessao
                            if sessao is None:
                                treino = self.dados[cat].loc[self.dados[cat].Season.lt(ano)]
                                features = self.selecao(cat,estrategia,ano)['Features']
                                with avisos_esperados():
                                    sessao = pilha.enter_context(exp12.SessaoH2O(treino,plano,
                                        features=features,ano=ano,n_folds=5,seed=42))
                            return sessao
                        try:
                            for c in grupo:
                                cortes.append(self.corte(c['Candidato'],estrategia,ano,executar=executar,
                                    sessao=obter_sessao,plano_h2o=plano))
                            if executar and estrategia=='todas' and sessao is not None:
                                # O piloto já ajustou algumas bases que também são
                                # candidatos externos. Salva suas previsões agora,
                                # evitando retreinar essas bases na etapa completa.
                                pedidos = {c['Candidato'] for c in grupo}
                                for c in self.candidatos.values():
                                    if (c['Categoria']==cat and c['Candidato'] not in pedidos
                                            and c['Candidato'] in sessao.modelos):
                                        self.corte(c['Candidato'],estrategia,ano,executar=True,
                                            sessao=obter_sessao,plano_h2o=plano)
                        finally:
                            if sessao is not None:
                                comum.salvar_json(self.pasta/'sessoes'/f'sessao_{time.time_ns()}.json',{
                                    'Categoria':cat,'Estrategia':estrategia,'Season':ano,
                                    'Auditoria':sessao.audit,'CustosModelosSegundos':sessao.custos})
        self._salvar()
        return cortes

    def avaliar_etapa1(self,*,executar=True,piloto=False):
        candidatos = list(self.candidatos.values())
        if piloto:
            primeiros = [next(c for c in candidatos if c['Categoria']==cat and c['Abordagem']==ab and not _stack(c))
                         for cat in ['M','W'] for ab in ['h2o','tabpfn']]
            candidatos = [*primeiros,*[c for c in candidatos if _stack(c)]]
        return self._avaliar_lote(candidatos,['todas'],executar=executar)

    def escolher_finalistas(self,*,exigir_completa=True):
        cortes = self.avaliar_etapa1(executar=False)
        if exigir_completa and any(r['status']!='ok' for r in cortes):
            raise RuntimeError('Etapa 1 incompleta: conclua os cortes e verifique falhas antes de selecionar modelos.')
        ranking = self.ranking_individuais(cortes)
        grupos = []
        for cat in ['M','W']:
            for ab,n in self.tops.items():
                grupo = ranking.loc[ranking.Categoria.eq(cat)&ranking.Abordagem.eq(ab)].head(n)
                if len(grupo)!=n:
                    raise RuntimeError(f'Faltam {n} candidatos completos para {cat}/{ab}.')
                grupos.append(grupo)
        return pd.concat(grupos,ignore_index=True)

    def avaliar_etapa2(self,*,executar=True):
        finalistas = self.escolher_finalistas()
        candidatos = [self.candidatos[i] for i in finalistas.Candidato]
        controle = [self.corte(c['Candidato'],'todas',a,executar=False) for c in candidatos for a in ANOS]
        return [*controle,*self._avaliar_lote(candidatos,[e for e in self.estrategias if e!='todas'],executar=executar)]

    def ranking_individuais(self,cortes=None):
        cortes = list(self.avaliacoes.values()) if cortes is None else cortes
        grupos = {}
        for r in cortes:
            if r['status']=='ok':
                grupos.setdefault((r['Candidato'],r['Estrategia']),[]).append(r)
        linhas = []
        for (ident,estrategia),grupo in grupos.items():
            if len(grupo)!=len(ANOS) or {r['Season'] for r in grupo}!=set(ANOS):
                continue
            c = self.candidatos[ident]
            linhas.append({'Candidato':ident,'Categoria':c['Categoria'],'Abordagem':c['Abordagem'],
                'Familia':c['Familia'],'Estrategia':estrategia,'NFeatures':self.estrategias[estrategia]['K'],
                'FeaturesPorAno':{str(r['Season']):r['Features'] for r in grupo},
                'SegundosTreino':sum(r['SegundosTreino'] for r in grupo),
                'SegundosInferencia':sum(r['SegundosInferencia'] for r in grupo),
                **_agregar(grupo,self.pesos)})
        if not linhas:
            return pd.DataFrame(columns=['Candidato','Categoria','Abordagem','Estrategia','LB_pond','RMSE_pond'])
        ranking = pd.DataFrame(linhas).sort_values(['Categoria','Abordagem','LB_pond','RMSE_pond','Candidato','Estrategia'],kind='stable')
        ranking['Posicao'] = ranking.groupby(['Categoria','Abordagem']).cumcount()+1
        return ranking.reset_index(drop=True)

    def tabela_filtros(self):
        linhas = []
        for cat in ['M','W']:
            for estrategia in self.estrategias:
                for ano in ANOS:
                    s = self.selecao(cat,estrategia,ano)
                    linhas.extend({'Categoria':cat,'Estrategia':estrategia,'Season':ano,
                        'UltimoAnoTreino':s['UltimoAnoTreino'],**r} for r in s['Ranking'])
        return pd.DataFrame(linhas)


def _agregar(cortes,pesos):
    if len(cortes)!=len(ANOS) or {r['Season'] for r in cortes}!=set(ANOS):
        raise ValueError('São necessários exatamente três cortes completos.')
    return {**{f'{m}_{r["Season"]}':r[m] for r in cortes for m in ['RMSE','LB']},
            **{m+'_pond':float(sum(r[m]*pesos[r['Season']] for r in cortes)) for m in ['RMSE','LB']}}


def alinhar_previsoes(h2o,tabpfn):
    """Alinha por identidade exata da partida; nunca elimina linhas para casar."""
    tabelas = [pd.DataFrame(p) for p in [h2o,tabpfn]]
    for t in tabelas:
        if t.empty or t.duplicated(CHAVES).any() or not set([*CHAVES,'Target','Pred'])<=set(t):
            raise ValueError('Previsões sem identidade única das partidas.')
        if not np.isfinite(t[[*CHAVES,'Target','Pred']].to_numpy(dtype=float)).all() or not t.TeamA.lt(t.TeamB).all():
            raise ValueError('Previsões históricas com chaves ou valores inválidos.')
    a,b = [t.sort_values(CHAVES,kind='stable').reset_index(drop=True) for t in tabelas]
    if not a[CHAVES].equals(b[CHAVES]) or not np.array_equal(a.Target,b.Target):
        raise ValueError('Ensemble exige exatamente os mesmos jogos e Targets.')
    return a,b


def avaliar_ensembles(avaliador,*,pesos_h2o=(.25,.50,.75)):
    pesos_h2o = list(pesos_h2o)
    if len(set(pesos_h2o))!=len(pesos_h2o) or not pesos_h2o or any(not np.isfinite(w) or not 0<w<1 for w in pesos_h2o):
        raise ValueError('Pesos distintos estritamente entre zero e um.')
    finalistas = avaliador.escolher_finalistas()
    cortes = avaliador.avaliar_etapa2(executar=False)
    if any(r['status']!='ok' for r in cortes):
        raise RuntimeError('Etapa 2 incompleta: ensembles dependem de todos os cortes individuais.')
    mapa = {(r['Candidato'],r['Estrategia'],r['Season']):r for r in cortes}
    linhas = []
    for cat in ['M','W']:
        grupo = finalistas.loc[finalistas.Categoria.eq(cat)]
        for h in grupo.loc[grupo.Abordagem.eq('h2o'),'Candidato']:
            for t in grupo.loc[grupo.Abordagem.eq('tabpfn'),'Candidato']:
                for estrategia in avaliador.estrategias:
                    for peso in pesos_h2o:
                        pares = [(mapa[h,estrategia,a],mapa[t,estrategia,a]) for a in ANOS]
                        config = {'revisao':REVISAO,'h2o':avaliador.candidatos[h],
                            'tabpfn':avaliador.candidatos[t],'categoria':cat,'estrategia':estrategia,
                            'peso_h2o':peso,'pesos_temporais':avaliador.pesos,
                            'previsoes_origem':comum.identidade([r for par in pares for r in par]),
                            'versoes':avaliador.versoes}
                        ident = f'{cat}_ensemble16_{comum.identidade(config)[:24]}'
                        path = avaliador.pasta/'ensembles'/f'{ident}.json'
                        if path.exists():
                            resultado = _ler(path)
                            if resultado['config']!=json.loads(json.dumps(config)):
                                raise ValueError('Checkpoint de ensemble incompatível.')
                        else:
                            anuais,previsoes,features = [],[],{}
                            for ano,(rh,rt) in zip(ANOS,pares):
                                if rh['Features']!=rt['Features']:
                                    raise ValueError('Componentes usam features diferentes.')
                                a,b = alinhar_previsoes(rh['previsoes'],rt['previsoes'])
                                if not a.Season.eq(ano).all():
                                    raise ValueError('Previsões fora do corte esperado.')
                                pred = peso*a.Pred.to_numpy()+(1-peso)*b.Pred.to_numpy()
                                anuais.append({'Season':ano,**_medidas(a.Target,pred)})
                                previsoes.extend(registros(a[[*CHAVES,'Target']].assign(Pred=pred)))
                                features[str(ano)] = rh['Features']
                            resultado = {'config':config,'Candidato':ident,'Categoria':cat,'ModeloH2O':h,
                                'FamiliaH2O':avaliador.candidatos[h]['Familia'],'ModeloTabPFN':t,
                                'ParametrosTabPFN':avaliador.candidatos[t]['Parametros'],
                                'Estrategia':estrategia,'NFeatures':avaliador.estrategias[estrategia]['K'],
                                'FeaturesPorAno':features,'PesoH2O':peso,'PesoTabPFN':1-peso,
                                'previsoes':previsoes,'HashPrevisoes':comum.identidade(previsoes),
                                **_agregar(anuais,avaliador.pesos)}
                            comum.salvar_json(path,resultado)
                        linhas.append({k:v for k,v in resultado.items() if k not in ['config','previsoes']})
    ranking = pd.DataFrame(linhas).sort_values(['Categoria','LB_pond','RMSE_pond','Candidato'],kind='stable')
    ranking['DuplicadoDe'] = None
    for cat,grupo in ranking.groupby('Categoria'):
        vistos = {}
        for i,r in grupo.iterrows():
            ranking.at[i,'DuplicadoDe'] = vistos.get(r.HashPrevisoes)
            vistos.setdefault(r.HashPrevisoes,r.Candidato)
    ranking['Unico'] = ranking.DuplicadoDe.isna()
    ranking['Posicao'] = pd.Series(pd.NA,index=ranking.index,dtype='Int64')
    unicos = ranking.loc[ranking.Unico]
    ranking.loc[unicos.index,'Posicao'] = unicos.groupby('Categoria').cumcount()+1
    comum.salvar_json(avaliador.pasta/'rankings'/'ensembles.json',registros(ranking))
    return ranking.reset_index(drop=True)


def top_ensembles(ranking,*,top_k=5):
    if isinstance(top_k,bool) or not isinstance(top_k,Integral) or top_k<1:
        raise ValueError('Top K inválido.')
    top = ranking.loc[ranking.Unico & ranking.Posicao.le(top_k).fillna(False)].copy()
    esperado = {(cat,p) for cat in ['M','W'] for p in range(1,top_k+1)}
    if len(top)!=2*top_k or set(map(tuple,top[['Categoria','Posicao']].to_numpy()))!=esperado:
        raise RuntimeError(f'Faltam {top_k} ensembles válidos e distintos por categoria.')
    return top


def comparar_resultados(avaliador,ranking):
    """Individuais, controle versus filtros e ganho da mistura no mesmo protocolo."""
    individuais = avaliador.ranking_individuais()
    controle = individuais.loc[individuais.Estrategia.eq('todas'),
        ['Categoria','Candidato','LB_pond','RMSE_pond']].rename(columns={m+'_pond':m+'_controle' for m in ['LB','RMSE']})
    pareado = individuais.merge(controle,on=['Categoria','Candidato'],validate='many_to_one')
    for m in ['LB','RMSE']:
        pareado['Delta_'+m] = pareado[m+'_pond']-pareado[m+'_controle']
    melhores = []
    for cat in ['M','W']:
        for ab in ['h2o','tabpfn']:
            for so_controle in [False,True]:
                pool = pareado.loc[pareado.Categoria.eq(cat)&pareado.Abordagem.eq(ab)]
                if so_controle:
                    pool = pool.loc[pool.Estrategia.eq('todas')]
                r = pool.sort_values(['LB_pond','RMSE_pond','Candidato','Estrategia']).iloc[0]
                melhores.append({'Categoria':cat,'Tipo':ab+(' (controle 29)' if so_controle else ' (melhor candidato)'),
                    **{k:r[k] for k in ['Candidato','Estrategia','NFeatures','LB_pond','RMSE_pond']}})
        r = top_ensembles(ranking,top_k=1).set_index('Categoria').loc[cat]
        melhores.append({'Categoria':cat,'Tipo':'ensemble misto',
            **{k:r[k] for k in ['Candidato','Estrategia','NFeatures','LB_pond','RMSE_pond']}})
    componentes = ranking.merge(individuais.rename(columns={'Candidato':'ModeloH2O','LB_pond':'LB_H2O','RMSE_pond':'RMSE_H2O'})[
        ['Categoria','ModeloH2O','Estrategia','LB_H2O','RMSE_H2O']],on=['Categoria','ModeloH2O','Estrategia'],validate='many_to_one')
    componentes = componentes.merge(individuais.rename(columns={'Candidato':'ModeloTabPFN','LB_pond':'LB_TabPFN','RMSE_pond':'RMSE_TabPFN'})[
        ['Categoria','ModeloTabPFN','Estrategia','LB_TabPFN','RMSE_TabPFN']],on=['Categoria','ModeloTabPFN','Estrategia'],validate='many_to_one')
    componentes['Delta_LB_melhor_componente'] = componentes.LB_pond-componentes[['LB_H2O','LB_TabPFN']].min(axis=1)
    return {'melhores':pd.DataFrame(melhores),'filtros_pareados':pareado,'ensembles_componentes':componentes}


def gerar_submissions(avaliador,ranking,confrontos,sample,*,destino,top_k=5):
    with ExitStack() as pilha:
        return _gerar_submissions(avaliador,ranking,confrontos,sample,destino=destino,top_k=top_k,pilha=pilha)


def _gerar_submissions(avaliador,ranking,confrontos,sample,*,destino,top_k,pilha):
    """Top K M/W, filtro reajustado até 2025 e cache por componente/subconjunto."""
    top = top_ensembles(ranking,top_k=top_k)
    if (not confrontos.ID.equals(sample.ID) or not confrontos.ID.is_unique or
            not confrontos.TeamA.lt(confrontos.TeamB).all() or not confrontos.Season.eq(2026).all()):
        raise ValueError('Confrontos finais incompatíveis com o sample ou a temporada.')
    if not np.isfinite(confrontos.loc[confrontos.TemDuasSeeds,FEATURES].to_numpy()).all():
        raise ValueError('Participantes sem features finais finitas.')
    if not confrontos.TemDuasSeeds.eq(confrontos[['SeedA','SeedB']].notna().all(axis=1)).all():
        raise ValueError('Fallback inconsistente com seeds.')
    if not confrontos.loc[confrontos.TemDuasSeeds,'Categoria'].isin(['Masculino','Feminino']).all():
        raise ValueError('Participantes com categoria final desconhecida.')
    preds,detalhes,sessoes,planos = {},{},{},{}
    for r in top.to_dict('records'):
        features = tuple(avaliador.selecao(r['Categoria'],r['Estrategia'],2026)['Features'])
        chave = (r['Categoria'],features)
        planos.setdefault(chave,{})[r['ModeloH2O']] = avaliador.candidatos[r['ModeloH2O']]
    planos = {chave:_expandir_h2o(list(modelos.values()),list(avaliador.banco_h2o.values()))
              for chave,modelos in planos.items()}
    grupo_pilha = pilha.enter_context(ExitStack())
    grupo_atual = None
    linhas_top = sorted(top.to_dict('records'),key=lambda r:(r['Categoria'],
        tuple(avaliador.selecao(r['Categoria'],r['Estrategia'],2026)['Features'])))
    for r in linhas_top:
        oficial = _ler(avaliador.pasta/'ensembles'/f'{r["Candidato"]}.json')
        for campo in ['ModeloH2O','ModeloTabPFN','PesoH2O','PesoTabPFN','Estrategia','Categoria']:
            if oficial[campo]!=r[campo]:
                raise ValueError('Ensemble alterado após a validação.')
        cat = r['Categoria']; nome = {'M':'Masculino','W':'Feminino'}[cat]
        mascara = confrontos.Categoria.eq(nome)&confrontos.TemDuasSeeds
        pares = confrontos.loc[mascara]
        treino = avaliador.dados[cat]
        filtro = avaliador.selecao(cat,r['Estrategia'],2026)
        features = filtro['Features']
        if grupo_atual!=(cat,tuple(features)):
            grupo_pilha.close()
            sessoes.clear()
            grupo_atual = (cat,tuple(features))
        for ident in [r['ModeloH2O'],r['ModeloTabPFN']]:
            chave = (ident,tuple(features))
            if chave in preds:
                continue
            c = avaliador.candidatos[ident]
            if c['Categoria']!=cat:
                raise ValueError('Treinamento mistura categorias.')
            config = {'revisao':REVISAO,'ano':2026,'categoria':cat,'candidato':c,'features':features,
                'features_disponiveis':FEATURES,'treino':avaliador.assinaturas[cat],
                'sample':comum.assinatura_dados(pares,features,target=False),
                'seed':avaliador.seed,'versoes':avaliador.versoes}
            plano = planos[cat,tuple(features)] if c['Abordagem']=='h2o' else []
            config.update(_identidade_h2o(c,plano) if plano else {})
            def obter_sessao():
                chave_sessao = (cat,tuple(features))
                if chave_sessao not in sessoes:
                    with avisos_esperados():
                        sessoes[chave_sessao] = grupo_pilha.enter_context(exp12.SessaoH2O(treino,plano,
                            features=features,ano=2026,n_folds=5,seed=42))
                return sessoes[chave_sessao]
            path = avaliador.pasta/'final'/f'componente_{comum.identidade(config)}.json'
            if path.exists():
                salvo = _ler(path)
                if salvo['config']!=config:
                    raise ValueError('Checkpoint final incompatível.')
            else:
                try:
                    inicio = time.perf_counter()
                    with _modelo(treino,c,features,2026,sessao=obter_sessao,catalogo=plano) as (modelo,audit):
                        ajuste = time.perf_counter()-inicio
                        inicio_pred = time.perf_counter()
                        pred = np.asarray(modelo.predict(pares[features]),dtype=float)
                        inferencia = time.perf_counter()-inicio_pred
                    if pred.shape!=(len(pares),) or not np.isfinite(pred).all():
                        raise ValueError('Previsões finais inválidas.')
                    salvo = {'config':config,'status':'ok','ID':pares.ID.tolist(),'Pred':pred.tolist(),
                        'SegundosTreino':ajuste,'SegundosInferencia':inferencia,'AuditoriaH2O':deepcopy(audit),
                        **_contagens(audit)}
                    comum.salvar_json(path,salvo)
                except Exception as exc:
                    comum.salvar_json(path.with_suffix('.falha.json'),
                        {'config':config,'status':'falha','erro':f'{type(exc).__name__}: {exc}'})
                    raise
            if salvo['ID']!=pares.ID.tolist() or np.asarray(salvo['Pred']).shape!=(len(pares),) or not np.isfinite(salvo['Pred']).all():
                raise ValueError('IDs ou previsões finais inconsistentes.')
            preds[chave] = (mascara,np.asarray(salvo['Pred']))
        detalhes[r['Candidato']] = {'Categoria':cat,'Features':features,'NFeatures':len(features),
            'Removidas':[f for f in FEATURES if f not in features],
            'ModeloH2O':r['ModeloH2O'],'ModeloTabPFN':r['ModeloTabPFN'],
            'PesoH2O':r['PesoH2O'],'PesoTabPFN':r['PesoTabPFN'],'Estrategia':r['Estrategia']}
    saidas = []
    for pos in range(1,top_k+1):
        csv = confrontos[['ID']].copy().assign(Pred=0.)
        grupo = top.loc[top.Posicao.eq(pos)]
        for r in grupo.to_dict('records'):
            features = tuple(detalhes[r['Candidato']]['Features'])
            mascara,h = preds[r['ModeloH2O'],features]
            mascara_t,t = preds[r['ModeloTabPFN'],features]
            if not mascara.equals(mascara_t):
                raise ValueError('Máscaras finais desalinhadas.')
            csv.loc[mascara,'Pred'] = r['PesoH2O']*h+r['PesoTabPFN']*t
        assert csv.loc[~confrontos.TemDuasSeeds,'Pred'].eq(0).all()
        nome = f'submission_exp16_ensemble_lb_top{pos}_2026.csv'
        salvar_submission(csv,sample,Path(destino)/nome)
        saidas.append({'Posicao':pos,'Arquivo':nome,'Linhas':len(csv),
            **{cat:detalhes[r.Candidato] for cat in ['M','W'] for r in grupo.loc[grupo.Categoria.eq(cat)].itertuples()}})
    comum.salvar_json(avaliador.pasta/'final'/'submissions.json',{'submissions':saidas,'ComponentesUnicos':len(preds)})
    return saidas
