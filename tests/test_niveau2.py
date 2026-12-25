"""Contrôles du comparatif et du chemin de décision utilisé en vidéo."""
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
from src.comparaison_n2 import episodes_n2, score
from src.decision_engine import MLDecisionEngine, MLPostProcessor
from src.scenarios import simulate
from train_model import uses_simulations, fold_predictions, _make_cv


class TestNiveau2(unittest.TestCase):
    def test_annotations_externes_sans_simulation(self):
        data=pd.DataFrame({"label":[0,1,2,3],"label_source":["regles"]*4})
        self.assertTrue(uses_simulations(data))
        for origin in ("annotations","dossier",None):
            data.loc[0,"label_source"]=origin
            self.assertFalse(uses_simulations(data))

    def test_pli_sans_contamination(self):
        df=pd.DataFrame(dict(subject=["a"]*3+["b"]*3,video=["aa"]*3+["bb"]*3,
                             time_s=[0,.1,.2]*2, x=np.arange(6)))
        y=np.array([0,1,2,1,2,3])
        extra=(pd.DataFrame({"x":[10,11]}),np.array([0,3]))
        splits=list(_make_cv(df.subject).split(df,groups=df.subject))
        with patch("train_model._make_pipeline") as build:
            model=build.return_value
            model.classes_=np.array([0,1,2,3])
            model.predict_proba.return_value=np.array([[1.,0,0,0]]*3)
            pred,_=fold_predictions(df,y,splits,["x"],extra)
            self.assertEqual(len(pred),6)
            for call, (train,test) in zip(model.fit.call_args_list,splits):
                ids=set(call.args[0].x)
                self.assertEqual(ids,set(train)|{10,11})
                self.assertFalse(ids & set(test))

    def test_vote_a_froid_et_perte_de_signal(self):
        filt=MLPostProcessor([0,1,2,3],"RF-4",4,smoothing=config.ML_PEAK_FILTER)
        self.assertEqual(filt.apply_scores(np.array([0.,0.,1.,0.]),0,[]),2)
        self.assertEqual(filt.apply_scores(None,200,[]),0)
        self.assertEqual(filt.apply_scores(np.array([1.,0.,0.,0.]),600,[]),0)

    def test_comptage_episodes(self):
        df=pd.DataFrame(dict(video=["a","a","a","b"],subject=["a","a","a","b"],
                             label=[2,2,2,2],time_s=[1.,1.033,1.8,1.8],
                             memoire=[0]*4,apres=[0,2,0,2],avant_lisse=[0]*4,apres_lisse=[0,2,0,0]))
        events=list(episodes_n2(df))
        self.assertEqual(len(events),3)
        self.assertEqual(events[0]["delai_ms_apres_lisse"],33)
        self.assertIsNone(events[-1]["delai_ms_apres_lisse"])

    def test_metriques_n2(self):
        m=score(np.array([2,2,1,0]),np.array([2,0,2,0]))
        self.assertEqual((m["vrais_n2"],m["faux_n2"],m["manques_n2"]),(1,1,1))
        self.assertEqual(m["f1_n2"],.5)

    def test_modele_livre_detecte_un_hochement(self):
        # Scénario de contrôle sur une graine absente de l'augmentation.
        ref, sequence=simulate(163777,6)
        engine=MLDecisionEngine(ref)
        self.assertEqual(engine.settings,config.ML_PEAK_FILTER)
        self.assertEqual(len(engine.feature_names),4)
        levels=[]
        for m in sequence:
            levels.append(engine.update(m,m.timestamp_ms).level)
            if levels[-1]==2:
                break
        self.assertIn(2,levels)


if __name__=="__main__":
    unittest.main()
