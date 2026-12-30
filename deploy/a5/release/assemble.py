"""Create a Docker + OCI archive using a verified offline base, no daemon or network."""
import hashlib, io, json, os, tarfile, sys
from pathlib import Path

BASE='3669b58bdf30db01f307b3fb38f356dfc99242c850dd6d08200a49112aa8df38'
IMAGE='deepinfer-online:0.2.0-a5'
NAME='deepinfer-online-0.2.0-a5-linux-arm64.tar'
OCI='application/vnd.oci.image.'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4<<20), b''):
            h.update(b)
    return h.hexdigest()
def jsonbytes(d):
    return json.dumps(d,separators=(',',':'),sort_keys=True).encode()
def pack(folder,base,out):
    meta=json.loads((folder/'overlay.json').read_bytes())
    layer=folder/'online.layer'
    if digest(layer)!=meta['sha256'] or digest(base)!=BASE:
        raise SystemExit("Input layer checksum mismatch")
    conf=json.loads((folder/'baseconfig.json').read_bytes())
    when='2026-12-28T02:00:00Z'
    cfg={'architecture':'arm64','os':'linux','created':when,
         'config':{'Env':conf['config']['Env'],'WorkingDir':'/di/DeepInfer',
                   'Entrypoint':['/opt/di-release/entry.sh'],'Cmd':['help'],
                   'Labels':{'org.opencontainers.image.version':'0.2.0-a5',
                             'org.opencontainers.image.title':'DeepInfer Online A5',
                             'org.opencontainers.image.base.digest':'sha256:'+BASE,
                             'io.deepinfer.source.sha256':meta['source']}},
         'history':[{'created_by':'DeepInfer Serve A5 base v0.1.0'},
                    {'created':when,'created_by':'DeepInfer Online A5 verified overlay'}],
         'rootfs':{'type':'layers','diff_ids':conf['rootfs']['diff_ids']+['sha256:'+meta['diff']]}}
    out.mkdir(exist_ok=True,parents=True)
    path=out/NAME
    tmp=out/(NAME+'.tmp')
    with tarfile.open(tmp,'w',format=tarfile.GNU_FORMAT,copybufsize=4<<20) as tf:
        def add(name,data):
            info=tarfile.TarInfo(name)
            info.size=data.stat().st_size if isinstance(data, Path) else len(data)
            with (data.open('rb') if isinstance(data, Path) else io.BytesIO(data)) as f:
                tf.addfile(info,f)
        def blob(mt,data,h=None):
            h=h or hashlib.sha256(data).hexdigest()
            size=data.stat().st_size if isinstance(data,Path) else len(data)
            add('blobs/sha256/'+h,data)
            return {'mediaType':OCI+mt,'size':size,'digest':'sha256:'+h}
        def name(desc):
            return 'blobs/'+desc['digest'].replace(':','/')
        config=blob('config.v1+json',jsonbytes(cfg))
        layers=[blob('layer.v1.tar+gzip',p,h) for p,h in ((base,BASE),(layer,meta['sha256']))]
        m=blob('manifest.v1+json',jsonbytes({'schemaVersion':2,'mediaType':OCI+'manifest.v1+json','config':config,'layers':layers}))
        m.update(platform={'architecture':'arm64','os':'linux'},annotations={'io.containerd.image.name':'docker.io/library/'+IMAGE,'org.opencontainers.image.ref.name':IMAGE.split(':')[1]})
        add('index.json',jsonbytes({'schemaVersion':2,'mediaType':OCI+'index.v1+json','manifests':[m]}))
        add('oci-layout',jsonbytes({'imageLayoutVersion':'1.0.0'}))
        add('manifest.json',jsonbytes([{'Config':name(config),'Layers':list(map(name,layers)),'RepoTags':[IMAGE]}]))
    sha=digest(tmp)
    expected=folder/(NAME+'.sha256')
    if expected.exists() and expected.read_text().split()[0]!=sha:
        raise SystemExit("Archive does not match the published SHA256")
    os.replace(tmp,path)
    (out/(NAME+'.sha256')).write_text(sha+'  '+NAME+'\n')
    print(path, path.stat().st_size, sha, flush=True)
if __name__=='__main__':
    root=Path(__file__).resolve().parent
    pack(root,Path(sys.argv[1]) if len(sys.argv)>1 else root/'base.layer',Path(sys.argv[2]) if len(sys.argv)>2 else root/'images')
