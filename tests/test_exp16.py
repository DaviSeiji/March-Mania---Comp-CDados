"""Verificações do Exp. 16 com filtros reais e estimadores simulados."""

from contextlib import contextmanager, ExitStack
from copy import deepcopy
import io
import json
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import exp16 as e
from src.features import calcular_elo, calcular_winrate, adicionar_elo
from src.recent_features import calcular_forma_recente

REFS = [{'Season':2023,'Distancia':3.,'Peso':.2},
        {'Season':2024,'Distancia':2.,'Peso':.3},
        {'Season':2025,'Distancia':1.,'Peso':.5}]
MODELO_REAL = e._modelo


def candidatos():
    saida = []
    for cat in ['M','W']:
        for i in range(8):
            fam = ['glm','drf',*['gbm']*6][i]
            saida.append(dict(Candidato=f'{cat}_h{i}',Categoria=cat,Abordagem='h2o',Familia=fam,
                Parametros={'seed':42,'ntrees':10+i,'max_depth':i+1}))
        for i,familia,bases in [(8,'BestOfFamily',[f'{cat}_h0',f'{cat}_h1']),
                                (9,'AllModels',[f'{cat}_h0',f'{cat}_h1',f'{cat}_aux0'])]:
            saida.append(dict(Candidato=f'{cat}_h{i}',Categoria=cat,Abordagem='h2o',
                Familia='StackedEnsemble_'+familia,Parametros={'Bases':bases,
                    'Metalearner':{'non_negative':True,'lambda':[0.],'alpha':[0.],'family':'gaussian'},'seed':42}))
        for i in range(5):
            versao = 'V3_5' if i%2 else 'V3_5_FAST'
            saida.append(dict(Candidato=f'{cat}_t{i}',Categoria=cat,Abordagem='tabpfn',Familia=versao,
                Parametros={'version':versao,'n_estimators':[4,8,16,32,4][i],
                    'random_state':42,'device':'cuda:0','softmax_temperature':1.-i/10,
                    'inference_config':{'FEATURE_SHIFT_METHOD':'rotate' if i%2 else None}}))
    return saida


def dependencias():
    return [dict(Candidato=f'{cat}_aux0',Categoria=cat,Abordagem='h2o',Familia='gbm',
        Parametros={'seed':42,'ntrees':25,'max_depth':4}) for cat in ['M','W']]


def manifesto():
    return {'candidatos':candidatos(),'referencias':deepcopy(REFS),'dependencias_h2o':dependencias()}


def dados():
    rng = np.random.default_rng(42)
    saida = {}
    for cat,base in [('M',1000),('W',3000)]:
        linhas = []
        for ano in range(2010,2026):
            for i in range(4):
                x = rng.normal(size=len(e.FEATURES))
                target = 3*x[0]-2*x[1]+.7*x[4]+rng.normal()
                linhas.append(dict(Season=ano,TeamA=base,TeamB=base+i+1,Target=target,
                                   **dict(zip(e.FEATURES,x))))
        saida[cat] = pd.DataFrame(linhas)
    return saida


def pares():
    return pd.DataFrame([dict(ID=f'2026_{b}_{b+i+1}',Season=2026,TeamA=b,TeamB=b+i+1,
        Categoria=nome,TemDuasSeeds=i<2,SeedA=1. if i<2 else np.nan,SeedB=2. if i<2 else np.nan,
        **{f:(i+1)*(j+1)/30 for j,f in enumerate(e.FEATURES)})
        for b,nome in [(1000,'Masculino'),(3000,'Feminino')] for i in range(3)])


def deslocamento(c):
    if e._stack(c):
        return -2.+(0.05 if c['Candidato'].endswith('8') else .25)
    return int(c['Candidato'][-1])*.13+(0.1 if c['Abordagem']=='h2o' else .27)


class RegressorSimulado:
    def __init__(self,c,features):self.c,self.features=c,features
    def predict(self,X):
        assert X.columns.tolist()==self.features
        return 2.+.4*X.iloc[:,0].to_numpy()+.3*X.iloc[:,-1].to_numpy()+deslocamento(self.c)


@contextmanager
def modelo(treino,c,features,ano,**kwargs):
    assert treino.Season.lt(ano).all()
    assert treino.TeamA.lt(2000).all() if c['Categoria']=='M' else treino.TeamA.gt(2000).all()
    yield RegressorSimulado(c,features),{}


class SessaoSimulada:
    registros=[]
    def __init__(self,treino,candidatos,*,features,ano,n_folds,seed):
        assert treino.Season.lt(ano).all() and n_folds==5 and seed==42
        self.catalogo={c['Candidato']:c for c in candidatos};self.features=features
        self.modelos,self.custos={},{}
        self.necessarios={i for c in candidatos if e._stack(c) for i in c['Parametros']['Bases']}
        assert self.necessarios<=self.catalogo.keys()
        self.audit={'BasesTreinadas':[],'EnsemblesTreinados':[],
            'UltimoAnoTreino':int(treino.Season.max()),'Ano':ano,
            'Folds':[{'Season':int(a),'Fold':i%5} for i,a in enumerate(sorted(treino.Season.unique()))]}
        self.registros.append(self)
    def __enter__(self):return self
    def __exit__(self,*args):self.modelos.clear()
    def obter(self,c):
        ident=c['Candidato']
        if ident not in self.modelos:
            if e._stack(c):
                for i in c['Parametros']['Bases']:self.obter(self.catalogo[i])
                self.audit['EnsemblesTreinados'].append({'Candidato':ident,'Bases':c['Parametros']['Bases']})
            else:
                self.audit['BasesTreinadas'].append({'Candidato':ident,'OOF':ident in self.necessarios})
            self.modelos[ident]=RegressorSimulado(c,self.features)
            self.custos[ident]=.001
        return self.modelos[ident]
    @contextmanager
    def adaptador(self,c):yield self.obter(c)


@contextmanager
def recursos(**kwargs):
    yield {'segundos':.001}


def fonte(raiz):
    pasta = Path(raiz)/'checkpoints'/'exp13'
    banco = [*candidatos(),*dependencias()]
    e.comum.salvar_json(pasta/'catalogo.json',{'candidatos':banco,'referencias':REFS})
    e.comum.salvar_json(pasta/'registro.json',dict(features=e.exp13.FEATURES,anos=e.ANOS,seed=42,n_folds=5,pesos=REFS))
    scores = []
    for i,c in enumerate(banco):
        lb,rmse = .05+i/10000,10.+i/100
        scores.append({**{k:c[k] for k in ['Candidato','Categoria','Abordagem']},
            'LB_pond':lb,'RMSE_pond':rmse,
            **{f'{m}_{a}':v for m,v in [('LB',lb),('RMSE',rmse)] for a in e.ANOS}})
    e.comum.salvar_json(pasta/'recente26_rankings.json',{'scores':scores})


class Exp16Test(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.dados = dados()
        self.fit = patch.object(e,'_modelo',side_effect=modelo).start()
        patch.object(e.comum,'medir_recursos',side_effect=recursos).start()
        self.addCleanup(patch.stopall)

    def avaliador(self,**kwargs):
        return e.Avaliador(self.dados,manifesto(),pasta=self.root/'checkpoints'/'exp16',**kwargs)

    def test_inventario_29_sem_alias_dez_e_elo_recuperado(self):
        inventario = e.inventario_features()
        self.assertEqual(len(inventario),29)
        self.assertTrue(inventario.Feature.is_unique)
        self.assertEqual([f for f in e.FEATURES if 'WinRate10' in f],['RecentWinRate10Diff'])
        regular = pd.DataFrame([dict(Season=2023,DayNum=d,WTeamID=w,LTeamID=l,WScore=80,LScore=70)
            for d,w,l in [(1,1000,1001),(2,1000,1001),(3,1001,1000)]])
        elos = calcular_elo(regular,limites_daynum={2023:10})
        primeiro = calcular_elo(regular.iloc[:1],limites_daynum={2023:10}).set_index('TeamID').Elo
        self.assertEqual(primeiro.loc[1000],1510.)
        self.assertEqual(primeiro.loc[1001],1490.)
        jogo = pd.DataFrame([dict(Season=2023,TeamA=1000,TeamB=1001)])
        resultado = adicionar_elo(jogo,elos)
        self.assertAlmostEqual(resultado.EloDiff.iloc[0],elos.set_index('TeamID').Elo.loc[1000]-elos.set_index('TeamID').Elo.loc[1001])
        with self.assertRaises(ValueError):calcular_elo(regular,limites_daynum={2023:3})

    def test_janelas_equivalentes_e_desempate_deterministico(self):
        regular = pd.DataFrame([dict(Season=a,DayNum=d,WTeamID=1000 if d%3 else 1001,
            LTeamID=1001 if d%3 else 1000,WScore=80,LScore=70) for a in [2023,2024] for d in range(1,21)])
        copia = regular.copy(deep=True)
        for n in [5,10,15]:
            atual,div = e._janela(regular,n)
            antigo = calcular_winrate(regular,janela=n)
            np.testing.assert_allclose(atual.WinRate,antigo.WinRate)
            self.assertEqual(div,0)
            embaralhado,_ = e._janela(regular.sample(frac=1,random_state=4),n)
            pd.testing.assert_frame_equal(atual,embaralhado)
        recente = calcular_forma_recente(regular,limites_daynum={2023:30,2024:30})
        dez,_ = e._janela(regular,10)
        np.testing.assert_allclose(dez.WinRate,recente.RecentWinRate10)
        pd.testing.assert_frame_equal(regular,copia)

    def test_catalogo_historico_10_5_diverso_sem_busca_nem_mutacao(self):
        fonte(self.root)
        paths = list((self.root/'checkpoints'/'exp13').glob('*.json'))
        antes = {p:p.read_bytes() for p in paths}
        m = e.carregar_catalogo(self.root)
        self.assertEqual(len(m['candidatos']),30)
        tabela = pd.DataFrame(m['tabela'])
        self.assertEqual(tabela.groupby(['Categoria','Abordagem']).size().to_dict(),
            {('M','h2o'):10,('M','tabpfn'):5,('W','h2o'):10,('W','tabpfn'):5})
        for cat in ['M','W']:
            self.assertEqual(set(tabela.loc[tabela.Categoria.eq(cat)&tabela.Abordagem.eq('h2o')].Familia),{'gbm','glm','drf',*e.FAMILIAS_STACKING})
            self.assertEqual(tabela.loc[tabela.Categoria.eq(cat),'EnsembleH2O'].sum(),2)
        self.assertEqual(m,e.carregar_catalogo(self.root))
        for p,b in antes.items():self.assertEqual(p.read_bytes(),b)
        self.fit.assert_not_called()

    def test_catalogo_faltante_ou_scores_incompativeis_falha(self):
        with self.assertRaisesRegex(FileNotFoundError,'catalogo.json'):
            e.carregar_catalogo(self.root)
        fonte(self.root)
        path = self.root/'checkpoints'/'exp13'/'recente26_rankings.json'
        r = e._ler(path);r['scores'][0]['LB_pond'] = .9;e.comum.salvar_json(path,r)
        with self.assertRaisesRegex(ValueError,'inconsistentes'):e.carregar_catalogo(self.root)

    def test_receitas_dependencias_e_custo_pre_treino_sem_substituicao(self):
        fonte(self.root)
        m=e.carregar_catalogo(self.root)
        tabela=e.auditar_stacking(m)
        self.assertEqual(len(tabela),4)
        self.assertEqual(set(tabela.FoldsInternos),{5})
        self.assertEqual(set(tabela.AjustesTotaisSemReuso),{13,19})
        self.assertEqual(set(tabela.AjustesParComReuso),{20})
        self.assertEqual(len(m['candidatos']),30)
        self.assertTrue(any(c['Candidato'].endswith('aux0') for c in m['dependencias_h2o']))
        path=self.root/'checkpoints/exp13/catalogo.json'
        salvo=e._ler(path)
        salvo['candidatos']=[c for c in salvo['candidatos'] if c['Candidato']!='M_aux0']
        e.comum.salvar_json(path,salvo)
        with self.assertRaisesRegex(ValueError,'M_aux0|Parâmetros ausentes'):e.carregar_catalogo(self.root)
        self.fit.assert_not_called()

    def test_avisos_benignos_filtrados_sem_ocultar_cuda_memoria_ou_numericos(self):
        benigno='Converting H2O frame to pandas dataframe using single-thread.  For faster conversion using multi-thread'
        with warnings.catch_warnings(record=True) as capturados:
            warnings.simplefilter('always')
            with e.avisos_esperados():
                warnings.warn_explicit(benigno,UserWarning,'frame.py',1,module='h2o.frame')
                warnings.warn_explicit('CUDA warning: incompatible device',RuntimeWarning,'cuda.py',1,module='torch.cuda')
                warnings.warn_explicit('Memory low',RuntimeWarning,'frame.py',1,module='h2o.frame')
                warnings.warn_explicit('Numerical instability',RuntimeWarning,'model.py',1,module='tabpfn.model')
            warnings.warn_explicit(benigno,UserWarning,'frame.py',1,module='h2o.frame')
        self.assertEqual(len(capturados),4)
        self.assertTrue(any('CUDA' in str(w.message) for w in capturados))
        self.assertTrue(any('Memory' in str(w.message) for w in capturados))
        self.assertTrue(any('Numerical' in str(w.message) for w in capturados))

    def test_sessoes_compartilham_bases_oof_e_stacks_avancam_ate_csvs(self):
        for t in self.dados.values():t.Target=0.
        SessaoSimulada.registros=[]
        @contextmanager
        def tab_fake(treino,c,features,ano):
            assert treino.Season.lt(ano).all()
            yield RegressorSimulado(c,features)
        with patch.object(e,'_modelo',side_effect=MODELO_REAL), \
             patch.object(e.exp12,'SessaoH2O',SessaoSimulada), \
             patch.object(e.exp12,'_modelo_individual',side_effect=tab_fake):
            av=self.avaliador()
            piloto=av.avaliar_etapa1(piloto=True)
            self.assertEqual(len(piloto),24)
            custos=e.estimar_custo_piloto(av,piloto)
            self.assertTrue(custos.status.eq('ok').all())
            self.assertTrue(custos.EstimativaSeAvancar18CortesFiltros.ge(0).all())
            bases_oof_piloto=sum(b['OOF'] for sessao in SessaoSimulada.registros for b in sessao.audit['BasesTreinadas'])
            av.avaliar_etapa1()
            self.assertEqual(bases_oof_piloto,
                sum(b['OOF'] for sessao in SessaoSimulada.registros for b in sessao.audit['BasesTreinadas']))
            # O piloto é um lote anterior: na retomada só os individuais pendentes
            # podem exigir bases novamente; cada sessão continua deduplicando OOF.
            for sessao in SessaoSimulada.registros:
                ids=[b['Candidato'] for b in sessao.audit['BasesTreinadas']]
                self.assertEqual(len(ids),len(set(ids)))
                self.assertTrue(sessao.audit['UltimoAnoTreino']<sessao.audit['Ano'])
            finalistas=av.escolher_finalistas()
            self.assertTrue(finalistas.loc[finalistas.Abordagem.eq('h2o'),'Familia'].isin(e.FAMILIAS_STACKING).all())
            av.avaliar_etapa2()
            ranking=e.avaliar_ensembles(av)
            self.assertTrue(ranking.FamiliaH2O.isin(e.FAMILIAS_STACKING).all())
            for cat in ['M','W']:
                r=av.corte(f'{cat}_h9','mi_10',2023,executar=False)
                self.assertEqual(r['MetalearnersNovos'],1)
                # BestOfFamily já deixou h0/h1 em cache; AllModels só treina aux0.
                self.assertEqual(r['ModelosBaseNovos'],1)
                self.assertEqual(r['TreinamentosCV'],5)
                self.assertEqual(r['TreinamentosInternos'],7)
            p=pares()
            saidas=e.gerar_submissions(av,ranking,p,p[['ID']].assign(Pred=0.),destino=self.root/'stack_csv')
            self.assertEqual(len(saidas),5)
            self.assertTrue(all(e._stack(av.candidatos[r[cat]['ModeloH2O']]) for r in saidas for cat in ['M','W']))

    def test_filtros_top_k_so_treino_constantes_empates(self):
        treino = self.dados['M'].loc[self.dados['M'].Season.lt(2024)].copy()
        original = treino.copy(deep=True)
        for estrategia in e.estrategias():
            s = e.selecionar_features(treino,estrategia,ano=2024)
            self.assertEqual(len(s['Features']),estrategia['K'])
            self.assertEqual(s['Features'],[f for f in e.FEATURES if f in s['Features']])
            self.assertEqual(s,e.selecionar_features(treino,estrategia,ano=2024))
        pd.testing.assert_frame_equal(treino,original)
        with self.assertRaises(ValueError):e.selecionar_features(self.dados['M'],e.estrategias()[1],ano=2024)
        treino[e.FEATURES[-1]] = 1.
        s = e.selecionar_features(treino,e.estrategias()[1],ano=2024)
        self.assertIn(e.FEATURES[-1],s['Constantes'])
        self.assertNotIn(e.FEATURES[-1],s['Features'])
        for f in e.FEATURES[2:]:treino[f] = 0.
        with self.assertRaisesRegex(ValueError,'não constantes'):e.selecionar_features(treino,e.estrategias()[1],ano=2024)
        treino = original.copy();treino[e.FEATURES] = np.tile(np.arange(len(treino))[:,None],(1,len(e.FEATURES)))
        treino.Target = np.arange(len(treino))
        a = e.selecionar_features(treino,e.estrategias()[1],ano=2024)
        self.assertEqual(a['Features'],e.FEATURES[-10:])

    def test_filtro_nao_usa_target_da_validacao_e_checkpoint_retomavel(self):
        av = self.avaliador()
        selecao = av.selecao('M','mi_10',2024)
        self.dados['M'].loc[self.dados['M'].Season.ge(2024),'Target'] *= 100000
        outro = self.avaliador()
        self.assertEqual(selecao,outro.selecao('M','mi_10',2024))
        primeiro = av.corte('M_t0','f_test_10',2023)
        n = self.fit.call_count
        self.assertEqual(primeiro,av.corte('M_t0','f_test_10',2023))
        self.assertEqual(n,self.fit.call_count)
        with patch.object(e,'selecionar_features',side_effect=AssertionError('Não deveria reajustar o filtro')):
            av2 = e.Avaliador(av.dados,manifesto(),pasta=av.pasta)
            self.assertEqual(primeiro,av2.corte('M_t0','f_test_10',2023))

    def test_checkpoints_antigos_preservados_exceto_bases_que_agora_exigem_oof(self):
        antigo=manifesto()
        antigo['candidatos']=[c for c in antigo['candidatos'] if not e._stack(c)]
        antigo['dependencias_h2o']=[]
        av=e.Avaliador(self.dados,antigo,pasta=self.root/'checkpoints/exp16')
        for ident in ['M_h0','M_h2','M_t0']:av.corte(ident,'todas',2023)
        n=self.fit.call_count
        novo=self.avaliador()
        for ident in ['M_h2','M_t0']:novo.corte(ident,'todas',2023)
        self.assertEqual(self.fit.call_count,n)
        corte=novo.corte('M_h0','todas',2023)
        self.assertEqual(self.fit.call_count,n+1)
        self.assertTrue(corte['config']['h2o_oof'])

    def test_piloto_temporal_categorias_identidade_e_barreira(self):
        av = self.avaliador()
        antes = deepcopy(av.candidatos)
        cortes = av.avaliar_etapa1(piloto=True)
        self.assertEqual(len(cortes),24)
        self.assertTrue(all(r['UltimoAnoTreino']<r['Season'] and r['status']=='ok' for r in cortes))
        self.assertEqual(av.candidatos,antes)
        with self.assertRaisesRegex(RuntimeError,'Etapa 1 incompleta'):av.avaliar_etapa2()
        with self.assertRaisesRegex(RuntimeError,'Etapa 1 incompleta'):e.avaliar_ensembles(av)

    def test_falhas_registradas_retomada_somente_quando_solicitada(self):
        av = self.avaliador()
        self.fit.side_effect = RuntimeError('CUDA out of memory fixture')
        r = av.corte('M_t0','todas',2023)
        self.assertEqual(r['status'],'falha')
        self.assertIn('CUDA out of memory',r['erro'])
        n = self.fit.call_count
        av.corte('M_t0','todas',2023)
        self.assertEqual(self.fit.call_count,n)
        self.fit.side_effect = modelo
        av = self.avaliador(repetir_falhas=True)
        self.assertEqual(av.corte('M_t0','todas',2023)['status'],'ok')

    def test_alinhamento_e_metricas_preservam_jogos_target(self):
        a = pd.DataFrame([dict(Season=2023,TeamA=1000,TeamB=1001+i,Target=float(i+1),Pred=float(i-1)) for i in range(3)])
        b = a.iloc[::-1].copy();b.Pred += 3
        x,y = e.alinhar_previsoes(e.registros(a),e.registros(b))
        np.testing.assert_array_equal(x.TeamB,y.TeamB)
        pred = .25*x.Pred+.75*y.Pred
        m = e._medidas(x.Target,pred)
        self.assertAlmostEqual(m['RMSE'],float(np.sqrt(np.mean((x.Target-pred)**2))))
        self.assertAlmostEqual(m['LB'],e.logistic_brier(x.Target,pred))
        for errado in [b.iloc[:-1],pd.concat([b,b.iloc[:1]]),b.assign(Target=0.)]:
            with self.assertRaises(ValueError):e.alinhar_previsoes(e.registros(a),e.registros(errado))
        anual = [{'Season':a,'RMSE':i+1.,'LB':(i+1)/10} for i,a in enumerate(e.ANOS)]
        resultado = e._agregar(anual,{r['Season']:r['Peso'] for r in REFS})
        self.assertAlmostEqual(resultado['RMSE_pond'],2.3)
        self.assertAlmostEqual(resultado['LB_pond'],.23)

    def test_plano_234_ensembles_sem_fit_top5_csvs_e_retomada(self):
        av = self.avaliador()
        av.avaliar_etapa1(piloto=True)
        av.avaliar_etapa1()
        self.assertEqual(self.fit.call_count,90)
        finalistas = av.escolher_finalistas()
        self.assertEqual(finalistas.groupby(['Categoria','Abordagem']).size().tolist(),[2,2,2,2])
        av.avaliar_etapa2()
        self.assertEqual(self.fit.call_count,234)
        self.assertEqual(len(av.avaliacoes),234)
        self.assertEqual(sum(r['Abordagem']=='h2o' for r in av.avaliacoes.values()),132)
        self.assertEqual(sum(r['Abordagem']=='tabpfn' for r in av.avaliacoes.values()),102)
        ranking = e.avaliar_ensembles(av)
        self.assertEqual(self.fit.call_count,234)
        self.assertEqual(ranking.groupby('Categoria').size().tolist(),[84,84])
        top = e.top_ensembles(ranking)
        self.assertEqual(len(top),10)
        for cat in ['M','W']:
            grupo = top.loc[top.Categoria.eq(cat)]
            self.assertEqual(grupo.HashPrevisoes.nunique(),5)
            self.assertEqual(grupo.LB_pond.tolist(),sorted(grupo.LB_pond))
        comparacoes = e.comparar_resultados(av,ranking)
        self.assertEqual(len(comparacoes['melhores']),10)
        self.assertEqual(len(comparacoes['ensembles_componentes']),168)
        pares2026 = pares();sample = pares2026[['ID']].assign(Pred=0.)
        saidas = e.gerar_submissions(av,ranking,pares2026,sample,destino=self.root/'csv')
        self.assertEqual(len(saidas),5)
        self.assertLessEqual(self.fit.call_count-234,20)
        for saida in saidas:
            csv = pd.read_csv(self.root/'csv'/saida['Arquivo'])
            self.assertEqual(csv.ID.tolist(),sample.ID.tolist())
            self.assertEqual(csv.columns.tolist(),['ID','Pred'])
            self.assertTrue(np.isfinite(csv.Pred).all())
            self.assertTrue(csv.loc[~pares2026.TemDuasSeeds,'Pred'].eq(0).all())
            for cat,nome in [('M','Masculino'),('W','Feminino')]:
                det=saida[cat];mask=pares2026.Categoria.eq(nome)&pares2026.TemDuasSeeds
                x=pares2026.loc[mask,det['Features']]
                h=RegressorSimulado(av.candidatos[det['ModeloH2O']],det['Features']).predict(x)
                t=RegressorSimulado(av.candidatos[det['ModeloTabPFN']],det['Features']).predict(x)
                np.testing.assert_allclose(csv.loc[mask,'Pred'],det['PesoH2O']*h+det['PesoTabPFN']*t)
        n = self.fit.call_count
        av2 = self.avaliador()
        av2.avaliar_etapa1();av2.avaliar_etapa2()
        ranking2 = e.avaliar_ensembles(av2)
        e.gerar_submissions(av2,ranking2,pares2026,sample,destino=self.root/'csv')
        self.assertEqual(n,self.fit.call_count)
        with self.assertRaisesRegex(RuntimeError,'Faltam'):
            e.top_ensembles(ranking.loc[ranking.Categoria.eq('M')])

    def test_preparacao_29_cobertura_fallback_e_cache_sem_raw_duplicado(self):
        self._preparo_fixture()
        original = deepcopy(self.preparo)
        with patch.object(e.exp13,'preparar_dados',return_value=self.preparo) as base:
            preparado = e.preparar_dados(self.root/'raw_data',checkpoint=self.root/'features')
            for cat in ['M','W']:
                pd.testing.assert_frame_equal(preparado['jogos'][cat][e.exp13.FEATURES],self.preparo['jogos'][cat][e.exp13.FEATURES])
                pd.testing.assert_frame_equal(original['dados'][cat]['temporada_regular'],self.preparo['dados'][cat]['temporada_regular'])
            self.assertNotIn('dados',preparado)
            self.assertTrue(np.isfinite(preparado['confrontos'].loc[lambda t:t.TemDuasSeeds,e.FEATURES]).all().all())
            segundo = e.preparar_dados(self.root/'raw_data',checkpoint=self.root/'features')
            self.assertEqual(base.call_count,1)
            pd.testing.assert_frame_equal(preparado['jogos']['M'],segundo['jogos']['M'])
            self.preparo['dados']['M']['temporada_regular'].loc[0,'DayNum'] = 134
            with self.assertRaises(ValueError):e.preparar_dados(self.root/'raw_data')

    def _preparo_fixture(self):
        raw = self.root/'raw_data';raw.mkdir(exist_ok=True)
        for cat in ['M','W']:
            for nome in ['NCAATourneySeeds','NCAATourneyCompactResults','Teams','RegularSeasonCompactResults','RegularSeasonDetailedResults']:
                (raw/f'{cat}{nome}.csv').write_text('fixture\n',encoding='utf8')
        (raw/'SampleSubmissionStage2.csv').write_text('fixture\n',encoding='utf8')
        jogos,origem,limites = {},{},{}
        for cat,b in [('M',1000),('W',3000)]:
            regular = pd.DataFrame([dict(Season=a,DayNum=d,WTeamID=b if d%3 else b+1,
                LTeamID=b+1 if d%3 else b,WScore=80,LScore=70) for a in [2022,2023,2024,2025,2026] for d in range(1,21)])
            limites[cat] = {a:134 for a in [2022,2023,2024,2025,2026]}
            recentes = calcular_forma_recente(regular,limites_daynum=limites[cat]).set_index(['Season','TeamID'])
            jogos[cat] = pd.DataFrame([dict(Season=a,TeamA=b,TeamB=b+1,Target=2.,
                **{f:(recentes.loc[(a,b),'RecentWinRate10']-recentes.loc[(a,b+1),'RecentWinRate10'])
                   if f=='RecentWinRate10Diff' else .1 for f in e.exp13.FEATURES}) for a in [2022,2023,2024,2025]])
            origem[cat] = {'temporada_regular':regular,'resultados':pd.DataFrame([
                dict(Season=2023,DayNum=140,WTeamID=b,LTeamID=b+1)])}
        p = pares()
        # Somente o primeiro par de cada categoria existe nesta fixture.
        p.loc[p.TeamB.isin([1002,3002]),['TemDuasSeeds','SeedA','SeedB']] = [False,np.nan,np.nan]
        self.preparo = dict(jogos=jogos,dados=origem,limites=limites,confrontos=p,
            sample=p[['ID']].assign(Pred=0.),auditoria=pd.DataFrame({'Categoria':['M','W']}))

    def test_notebook_completo_com_backends_simulados(self):
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fonte(self.root);(self.root/'raw_data').mkdir()
        p = pares()
        preparo = dict(jogos=self.dados,confrontos=p,sample=p[['ID']].assign(Pred=0.),
            auditoria=pd.DataFrame({'Categoria':['M','W']}),auditoria_exp16=pd.DataFrame({'Categoria':['M','W']}))
        path = Path(__file__).resolve().parents[1]/'notebooks/features_incrementais/exp16_filtros_ensemble.ipynb'
        notebook = e._ler(path);ambiente = {}
        with ExitStack() as stack:
            stack.enter_context(patch.object(Path,'cwd',return_value=self.root))
            stack.enter_context(patch.object(e,'preparar_dados',return_value=preparo))
            stack.enter_context(patch.object(e.comum,'detectar_tabpfn',return_value={'device':'cuda:0'}))
            stack.enter_context(patch.object(e.comum,'carregar_token_tabpfn'))
            stack.enter_context(patch.object(e.comum,'validar_acesso_tabpfn',return_value={'fixture':True}))
            stack.enter_context(patch.object(e.exp12.backend,'inicializar_h2o',return_value={'fixture':True}))
            stack.enter_context(patch('IPython.display.display'))
            stack.enter_context(patch.object(plt,'show',side_effect=lambda:plt.close('all')))
            stack.enter_context(patch('sys.stdout',new_callable=io.StringIO))
            for i,cell in enumerate(notebook['cells']):
                if cell['cell_type']=='code':exec(compile(''.join(cell['source']),f'exp16_{i}','exec'),ambiente)
        self.assertGreaterEqual(self.fit.call_count,234)
        self.assertLessEqual(self.fit.call_count,254)
        self.assertEqual(ambiente['registro']['avaliacoes_registradas'],234)
        self.assertEqual(len(ambiente['submissions']),5)
        self.assertTrue(all(ambiente[n] for n in ['RODAR_AUDITORIA','RODAR_PILOTO','RODAR_ETAPA1',
            'RODAR_ETAPA2','RODAR_ENSEMBLES','GERAR_SUBMISSIONS']))


if __name__=='__main__':unittest.main()
