"""Retrieve or verify the original MSEEL operator locations and AMBER reference files."""
import hashlib, struct, zlib, zipfile
from fetch import EDX, get_range

ZENODO='https://zenodo.org/records/18944111/files/amber_raw_segys.zip?download=1'
FILES={
 'locations.zip':('95ecd2cabfbd894b30eb0b21dcfe394c8d230a573e8eb7e3273a304a14d445cf',80,362518),
 'MSEEL_3H.Catalog.csv':('7c0a5b4cb081b2f267b714ebc8df82e4e87e57d2f6f65b705d3d3c85ffa81221',251023,108307),
 'MSEEL.Vmodel.csv':('2a27bf5168c31502348bf306f84c34093af10d54e658418294a39d5c6f0fbb54',14911,1493)
}


def metadata(work,edx=None,amber=None,offline=False):
    work.mkdir(parents=True,exist_ok=True)
    for name,(digest,offset,size) in FILES.items():
        path=work/name
        outer=name=='locations.zip'
        archive=edx if outer else amber
        if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==digest:
            continue
        if not archive and offline:
            raise FileNotFoundError(f'Provide {name} or its source archive for offline mode.')
        if archive:
            with open(archive,'rb') as src:
                src.seek(offset)
                data=src.read(size if outer else size+256)
        elif outer:
            data=get_range(EDX,offset,offset+size)
        else:
            data=get_range(ZENODO,offset,offset+size+256)
        if not outer:
            if data[:4]!=b'PK\x03\x04':
                raise ValueError('Unexpected AMBER archive')
            start=30+sum(struct.unpack_from('<HH',data,26))
            data=zlib.decompress(data[start:start+size],-15)
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f'{name} does not match the pinned public source.')
        path.write_bytes(data)
        print('Verified',name,flush=True)
