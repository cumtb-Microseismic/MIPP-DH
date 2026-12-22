"""Download, infer, evaluate and verify the MIPP-DH MSEEL 3H field experiment."""
import argparse, hashlib, math
from pathlib import Path
import torch
from fetch import fetch, ROOT
from metadata import metadata
from infer import run
from score import evaluate


def check(result):
    expected=dict(events=954,at_least_four=920,at_least_one=935,four_with_both=871,
                  unique_pairs=604,files=541,waveform=[2802,3252],geometry=[3981,5050])
    errors=[]
    for key,value in expected.items():
        if result[key]!=value:
            errors.append(f'{key}: {result[key]} vs {value}')
    for name,n,r,h,mae in [('P',12298,9577,8600,1.1724615116262616),('S',15668,10796,9715,1.3985866186289488)]:
        d=result[name]
        if (d['peaks'],d['references'],d['matched'])!=(n,r,h) or not math.isclose(d['mae_ms'],mae,rel_tol=0,abs_tol=1e-8):
            errors.append(f'{name}: {d} vs {(n,r,h,mae)}')
    if errors:
        raise RuntimeError('Field regression failed. Inspect generated tables. '+str(errors))
    print('PASS: MIPP-DH MSEEL 3H field metrics match the publication targets.')


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path,default=Path('work'))
    cli.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    source=cli.add_mutually_exclusive_group()
    source.add_argument('--archive',type=Path,help='Extracted 3H_SEGY.zip from NETL')
    source.add_argument('--edx',type=Path,help='Full NETL microseismic.zip')
    cli.add_argument('--amber',type=Path,help='Local Zenodo amber_raw_segys.zip')
    cli.add_argument('--offline',action='store_true',help='Use only verified local inputs')
    cli.add_argument('--download-only',action='store_true')
    args=cli.parse_args()
    work=args.work
    for filename,digest in MANIFEST.items():
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Changed protocol file: {filename}')
    metadata(work,args.edx,args.amber,args.offline)
    fetch(work/'raw',archive=args.archive or args.edx,outer=bool(args.edx),offline=args.offline)
    if not args.download_only:
        run(work,args.device)
        check(evaluate(work))


MANIFEST={'index.csv': '0b2ec9dec68cba67eafba0f68c1bafc487b455e518694d0776bac0b7e5444fa3', 'windows.csv': '77326fb12007c6312a594f4598649e8f6447953698abff35fa0b1bbbe18b08b4', 'calibration.py': '3054c66b0ee36bb87877755ed864cb9f0ac1aaa7713ba89aa4ac5d497f1f73f5'}

if __name__=='__main__':
    main()
