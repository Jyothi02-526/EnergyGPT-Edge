import numpy as np
import torch
from energygpt_edge.core import Environment,tx_energy,Predictor,fairness,choose

def test_energy():
    assert tx_energy(10)<tx_energy(100)
    e=Environment(10,20); initial=e.b.copy()
    for _ in range(20):
        x=e.window(); g,m=choose(e,x,'SGR'); e.step(g,m)
    assert np.allclose(initial-e.b,e.ledger.sum(1)); assert e.generated==e.delivered+e.dropped+e.metrics()['pending']

def test_predictor():
    assert Predictor()(torch.zeros(6,12,16)).shape==(6,6)
    assert fairness([1,1])==1
