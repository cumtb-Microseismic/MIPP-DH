"""Run the epoch-10 network on real data. No arrival labels enter the picker."""
import argparse, io, hashlib, struct, time, zlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks
from obspy.io.segy.segy import SEGYFile
from joint_model import JointArrayMIPP, normalize_waveform
from fetch import ROOT, windows
from calibration import NEZ

WEIGHT_SHA = 'a6d16447f886e85e5a8c9c706f334e4921559a41521646b9514b22ef1525cf55'
WIDTH, HOP, GAP = 4000, 1550, 20
POL = ['prob_'+c+str(j) for c in 'ENZ' for j in range(3)]
KEYS = ['segment_id','receiver','phase_code','sample_in_segment']


def decode(row, data):
    traces = []
    offset = 0
    for _ in range(row['records']):
        sig,_,flag,method,_,_,crc,nc,nr,nf,ne = struct.unpack_from('<4s5H3I2H',data,offset)
        if sig!=b'PK\x03\x04' or flag & 9 or method!=8 or nr>2000000:
            raise ValueError('Unexpected SEG-Y ZIP header')
        offset+=30+nf+ne
        chunk=zlib.decompress(data[offset:offset+nc],-15)
        offset+=nc
        if zlib.crc32(chunk)!=crc or len(chunk)!=nr:
            raise ValueError('Record failed CRC verification')
        seg=SEGYFile(io.BytesIO(chunk))
        if len(seg.traces)!=36 or seg.binary_file_header.sample_interval_in_microseconds!=500:
            raise ValueError('Wrong instrument acquisition settings')
        traces.append(np.stack([tr.data for tr in seg.traces]).reshape(12,3,6016))
    raw=np.concatenate(traces,axis=-1).astype('f4')
    wave=np.einsum('rij,rjt->rit',np.array(NEZ,'f4'),raw).astype('f4')[:,[1,0,2]]
    if hashlib.sha256(wave.tobytes()).hexdigest()!=row['sha256_enz']:
        raise ValueError(f"Waveform mismatch in block {row['i']}")
    return np.ascontiguousarray(wave)


def load_model(device):
    path=ROOT/'mippdh.pt'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=WEIGHT_SHA:
        raise ValueError('Unexpected checkpoint digest')
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=JointArrayMIPP(**ck['config'])
    model.load_state_dict(ck['model'],strict=True)
    return model.eval().requires_grad_(False).to(device)


def grid(row):
    tail=row['samples']-WIDTH
    a,b=row['start']-1,row['stop']+1  # one-sample boundary guard on each side
    first=max(0,((a-WIDTH)//HOP+1)*HOP)
    yield from range(first,min(b-1,tail)+1,HOP)
    if tail%HOP and tail<b and tail+WIDTH>a:
        yield tail


@torch.inference_mode()
def run(work,device):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.set_float32_matmul_precision('highest')
    net=load_model(device)
    valid=torch.ones((1,12),dtype=torch.bool,device=device)
    pos=torch.arange(12,device=device)[None]
    out=work/'pred'
    out.mkdir(parents=True,exist_ok=True)
    t0=time.monotonic()
    n=0
    for row in windows():
        tag='%04d'%row['i']
        raw=work/'raw'/(tag+'.bin')
        wave=decode(row,raw.read_bytes())
        records=[]
        for st in grid(row):
            off=st-row['origin']
            if off<0 or off+WIDTH>wave.shape[-1]:
                raise ValueError('Missing context')
            x=torch.from_numpy(wave[...,off:off+WIDTH].copy()[None]).to(device)
            o=net(normalize_waveform(x,valid),valid,pos)
            prob=torch.cat([o['phase_logits'].float().softmax(2)[0,:,:2],
                            o['polarity_logits'].float().softmax(3)[0,:,:,0]],dim=1).cpu().numpy()
            if not np.isfinite(prob).all():
                raise ValueError('Nonfinite network output')
            n+=1
            for rec in range(12):
                for ph in range(2):
                    peaks=find_peaks(prob[rec,ph],height=.90,distance=GAP)[0]
                    for ix in peaks:
                        if row['start']-1<=st+ix<row['stop']+1:
                            pol=np.full((3,3),np.nan)
                            if ph==0:
                                block=prob[rec,2:,ix:ix+3]
                                pol[:,:block.shape[1]]=block
                            records.append((row['segment'],rec+1,ph,st+ix,float(prob[rec,ph,ix]),st,*pol.ravel()))
        np.save(out/(tag+'.npy'),np.asarray(records,dtype='f8').reshape(-1,15),allow_pickle=False)
        if row['i']%40==0:
            print(tag,n,'windows',round(time.monotonic()-t0,1),'s',flush=True)
    if n!=5846:
        raise RuntimeError('Unexpected sliding window count')
    print('Verified 508 SEG-Y blocks and processed',n,'windows on',device,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('work'))
    cli.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=cli.parse_args()
    run(args.work,args.device)
