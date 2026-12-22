"""Portable training loop for user-supplied arrays, with a CPU-only synthetic smoke test."""
import argparse
from pathlib import Path
import numpy as np
import torch
from joint_model import JointArrayMIPP, normalize_waveform
from objectives import polarity_loss, balanced_coefficient
from loss_full import phase_loss


def synthetic():
    n,t=3,1024
    picks=np.array([[[120,600],[320,810]],[[131,610],[338,828]],[[143,620],[355,847]]])
    wave=np.random.default_rng(42).normal(0,.04,(n,3,t)).astype('f4')
    for i in range(n):
        for j in picks[i].ravel():
            wave[i,:,j:j+14]+=np.array([1,-1,1])[:,None]*np.hanning(14)
    return dict(waveform=wave,stations=np.arange(n),picks=picks,supervision_mask=np.ones((n,t),bool),
                polarity_labels=np.tile([0,1,0],(n,1)),polarity_tier=np.ones((n,3),int))


def step(model,record,device,epoch):
    def get(k,dtype):
        return torch.as_tensor(record[k],dtype=dtype,device=device)[None]
    wave=get('waveform',torch.float32)
    pos=get('stations',torch.long)
    real=torch.ones_like(pos,dtype=torch.bool)
    picks=get('picks',torch.long)
    mask=get('supervision_mask',torch.bool)
    out=model(normalize_waveform(wave,real),real,pos-pos.amin(dim=1,keepdim=True))
    main=phase_loss(out['phase_logits'],picks,real,mask)
    aux=phase_loss(out['phase_logits_base'],picks,real,mask)
    phase=(main+.2*aux)/1.2
    pol,_,counts=polarity_loss(out['polarity_logits'],picks[:,:,0,0],get('polarity_labels',torch.long),
                               get('polarity_tier',torch.long),real)
    scale=min(.20,.05+.15*(epoch-1)/4)
    if sum(counts):
        scale,_=balanced_coefficient(phase,pol,out['shared_gradient_probe'],scale)
    return phase+scale*pol


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model=JointArrayMIPP().to(args.device).train()
    groups=([model.backbone],[model.array_context,model.phase_delta],[model.polarity_enz])
    opt=torch.optim.AdamW([dict(params=[p for mod in group for p in mod.parameters() if p.requires_grad],lr=lr)
                             for group,lr in zip(groups,[3e-5,1e-4,3e-4])],weight_decay=.002)
    files=sorted(args.data.glob('*.npz')) if args.data else [None]
    if not files:
        raise ValueError('No NPZ files found')
    before=next(model.backbone.stem.parameters()).detach().clone()
    for epoch in range(1,args.epochs+1):
        for i in np.random.default_rng(43+epoch).permutation(len(files)):
            opt.zero_grad(set_to_none=True)
            if args.data:
                with np.load(files[i],allow_pickle=False) as b:
                    loss=step(model,b,args.device,epoch)
            else:
                loss=step(model,synthetic(),args.device,epoch)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
        print('Epoch',epoch,'last joint loss',float(loss.detach()))
    if torch.equal(before,next(model.backbone.stem.parameters())):
        raise RuntimeError('No parameter update')
    if args.data:
        with Path('trained.pt').open('xb') as f:
            torch.save(dict(config=model.config,model=model.state_dict()),f)
    else:
        print('PASS: synthetic multi-event joint training step')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path)
    parser.add_argument('--epochs',default=1,type=int)
    parser.add_argument('--device',default='cpu')
    train(parser.parse_args())
