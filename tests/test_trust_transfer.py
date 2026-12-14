import numpy as np
import torch
from src.tasks.filtering import kalman, constant_gain
from research.post_3.hidden import build, run, sample, ARCH
from research.post_3.transfer import adaptive,imm,paired,sensitivity

def test_hidden_inputs_are_scalar_and_causal():
    y,x,r=sample(123,4)
    assert y.shape==x.shape==r.shape==(4,64)
    assert set(np.unique(r))=={.05,5.}
    future=y.copy()
    future[:,32:]+=10
    for fn in (imm,lambda z:adaptive(z,.2)):
        np.testing.assert_allclose(fn(y)[:,:32],fn(future)[:,:32])
    with torch.no_grad():
        for name in ARCH:
            net=build(name).eval()
            torch.testing.assert_close(run(net,name,y)[:,:32],run(net,name,future)[:,:32])

def test_identical_regimes_reduce_to_kalman():
    y,_,_=sample(123)
    np.testing.assert_allclose(imm(y,(.2,.2)),kalman(y,np.full_like(y,.2))[0],atol=1e-10)

def test_same_current_input_and_known_sensitivity():
    z=paired(991,(.15,1.5),n=48)
    np.testing.assert_array_equal(z[:48,-1],z[48:,-1])
    assert not np.allclose(z[:48,:-1],z[48:,:-1])
    for eps in (.01,.005):
        g=sensitivity(lambda v:constant_gain(v,.123),z,eps)
        np.testing.assert_allclose(g,.123,atol=1e-10)

def test_first_imm_update_matches_direct_mixture():
    z=np.array([[.3],[4.]])
    v=1.01+np.array([.05,5.])
    density=np.exp(-z**2/(2*v))/np.sqrt(v)
    expected=(density*(1.01*z/v)).sum(1)/density.sum(1)
    np.testing.assert_allclose(imm(z)[:,0],expected)

def test_gain_diagonal_matches_full_jacobian():
    from research.post_3.diagonal import diagonal_gain
    from src.filter_analysis import effective_gain
    from src.models.regression import build_regression
    torch.manual_seed(20)
    u=torch.randn(3,12,2)
    for key in ARCH:
        model=build_regression(key,2,16,2,scan='parallel')
        opts=dict(input_independent=key=='mamba_ablated')
        np.testing.assert_allclose(diagonal_gain(model,u,**opts),effective_gain(model,u,**opts),atol=2e-6)
