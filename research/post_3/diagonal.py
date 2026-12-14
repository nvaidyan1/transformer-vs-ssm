"""Exact same-time partial derivatives by treating earlier causal states as constants."""
from contextlib import ExitStack
from unittest.mock import patch
import torch
from src.models import mamba
from src.models.regression import RegGRU

def diagonal_gain(model,u,**kwargs):
    model.eval()
    z=u.detach().requires_grad_(True)
    if isinstance(model,RegGRU):
        state=None
        outputs=[]
        for row in model.in_proj(z).split(1,dim=1):
            current,state=model.gru(row,state)
            outputs.append(current)
            state=state.detach()
        result=model.head(torch.cat(outputs,dim=1)).squeeze(-1)
    else:
        def conv_grad(layer,args,out):
            # Depthwise convolution with left padding k-1. Only the final tap
            # depends on the observation at this step. Keep forward values intact.
            x=args[0]
            assert layer.groups==x.size(1) and layer.padding[0]==layer.kernel_size[0]-1
            local=(x-x.detach())*layer.weight[:,0,-1][None,:,None]
            return out.detach()+torch.nn.functional.pad(local,(0,out.size(2)-x.size(2)))
        def local_scan(d,a,b,c,x,scan):
            keep=torch.exp(d[...,None]*a)
            write=d[...,None]*b[:,:,None,:]*x[...,None]
            with torch.no_grad():
                states=mamba._associative_scan(keep,write)
                prev=torch.cat([torch.zeros_like(states[:,:1]),states[:,:-1]],dim=1)
            return ((prev*keep+write)*c[:,:,None,:]).sum(-1)
        with ExitStack() as stack:
            for block in model.blocks:
                stack.enter_context(block.ssm.conv1d.register_forward_hook(conv_grad))
            stack.enter_context(patch.object(mamba,'selective_scan',local_scan))
            result=model(z,**kwargs)
    with torch.no_grad():
        torch.testing.assert_close(model(u,**kwargs),result,atol=1e-5,rtol=1e-5)
    return torch.autograd.grad(result.sum(),z)[0][:,:,0].numpy()
