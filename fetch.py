"""Fetch only the archived 3H windows used in the paper. All byte stops are exclusive."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv, hashlib, os, threading, time
import requests

EDX = 'https://edx.netl.doe.gov/storage/f/edx/2021/12/2021-12-15T16:16:16.953Z/458aa321-a353-47d0-81c5-40b6c81a8cef/microseismic.zip'
INNER = 18366832  # 3H_SEGY.zip is a stored member of the EDX archive
ROOT = Path(__file__).resolve().parent
LOCAL = threading.local()


def windows():
    with (ROOT / 'windows.csv').open() as fp:
        for i,row in enumerate(csv.DictReader(fp)):
            yield dict(i=i, **{k: int(v) if not k.startswith('sha256_') else v for k,v in row.items()})


def get_range(url, start, stop):
    if not hasattr(LOCAL,'s'):
        LOCAL.s = requests.Session()
    for attempt in range(8):
        try:
            with LOCAL.s.get(url, headers={'Range':f'bytes={start}-{stop-1}', 'Accept-Encoding':'identity'},
                             timeout=(20,90),stream=True) as res:
                if res.status_code == 429:
                    delay=res.headers.get('Retry-After','')
                    time.sleep(int(delay) if delay.isdigit() else min(60,3*2**attempt))
                    continue
                if res.status_code in (401,403,404):
                    raise ValueError(f'Archive server HTTP {res.status_code}. Stop and retry later or use a local archive.')
                res.raise_for_status()
                if res.status_code!=206 or not res.headers.get('Content-Range','').startswith(f'bytes {start}-{stop-1}/'):
                    raise ValueError('Archive server did not honor byte ranges. Use the offline archive option.')
                buf=res.content
                if len(buf)!=stop-start:
                    raise IOError('Truncated data')
                return buf
        except (requests.RequestException, OSError) as exc:
            print('Retry',attempt+1,start,str(exc)[:120],flush=True)
            if attempt==7:
                raise
            time.sleep(min(60,2**attempt))
    raise IOError('Rate limited. Retry later to resume.')


def fetch(dest, jobs=1, archive=None, outer=False, offline=False):
    dest.mkdir(parents=True,exist_ok=True)
    def one(row):
        path=dest/('%04d.bin'%row['i'])
        lo,hi=row['first_byte'],row['end_byte']
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256_raw']:
            return
        if archive:
            with open(archive,'rb') as fp:
                fp.seek(lo + (INNER if outer else 0))
                data=fp.read(hi-lo)
        else:
            if offline:
                raise ValueError(f'Absent or bad block {path}')
            time.sleep(1.2)
            data=get_range(EDX, INNER+lo, INNER+hi)
        if hashlib.sha256(data).hexdigest()!=row['sha256_raw'] or len(data)!=hi-lo or not data.startswith(b'PK\x03\x04'):
            raise ValueError(f'Incorrect archive or offsets for {path}')
        tmp=path.with_suffix('.part')
        tmp.write_bytes(data)
        os.replace(tmp,path)
    if jobs==1:
        for n,row in enumerate(windows(),1):
            one(row)
            if n%25==0 or n==508: print("Checked",n,"of 508 blocks",flush=True)
        return
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for n,_ in enumerate(pool.map(one,windows()),1):
            if n==1 or n%25==0 or n==508:
                print('Fetched',n,'of 508 blocks',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work',type=Path,default=Path('work'))
    parser.add_argument('--archive',type=Path,help='Local NETL 3H_SEGY.zip for offline replay')
    parser.add_argument('--jobs',type=int,default=1)
    args=parser.parse_args()
    fetch(args.work/'raw',args.jobs,args.archive)
