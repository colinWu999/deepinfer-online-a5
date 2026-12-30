"""Assemble a release from the pinned base blob and selected build outputs."""
from assemble import digest,pack,BASE
from pathlib import Path, PurePosixPath
import tarfile, zipfile, sys, io, json, hashlib, gzip, shutil
R=Path.cwd()
H=Path(sys.argv[1]).resolve()
src=R/'DeepInfer-A5-source.zip'
sha=digest(src)
assert sha=='009e2dd5c826df3e9ef963b48ac97a440a08fd3ef270e320882e1efc7e1cc825'
assert digest(R/'baseconfig.json')=='de4409416e7c3fb39a51baf0f298115b11f4538a3c37287bc0feecffa4fc29cb'
so='DeepInfer/deepinfer/_so/ascend-aarch64/_C.cpython-312-aarch64-linux-gnu.so'
assert digest(H/so)=='57ec3ae1dd157e299e4c1dcf46d9bce9c0cde644b3d8154febe20932a5b60ddb'
assert digest(H/'gemmf/deep_gemm/_C.cpython-312-aarch64-linux-gnu.so')=='a6ef0d2652a018f6389072b909cbd795b137196451900e5fdf52fc402fe6d383'
raw=R/'overlay.tar'
seen=set()
with tarfile.open(raw,'w',format=tarfile.GNU_FORMAT) as tar:
    def add(name,data,mode=0o644):
        assert not name.startswith('/') and '..' not in PurePosixPath(name).parts and name not in seen,name
        seen.add(name)
        info=tarfile.TarInfo(name)
        info.mode=mode
        info.size=len(data)
        tar.addfile(info,io.BytesIO(data))
    def tree(s,d,source=False,py=False):
        assert s.is_dir(),s
        for p in sorted(s.rglob('*')):
            rel=p.relative_to(s)
            if any(x in rel.parts for x in ('__pycache__','build','.git','.pytest_cache','.ruff_cache','.venv','bin','tmp')):continue
            if p.is_symlink() or not p.is_file():continue
            if p.suffix in ('.log','.pyc','.pem','.key','.pfx') or (source and p.suffix in ('.so','.o','.whl','.a')):continue
            if py and p.suffix!='.py':continue
            add(d+'/'+rel.as_posix(),p.read_bytes(),0o755 if p.stat().st_mode&0o111 else 0o644)
    with zipfile.ZipFile(src) as z:
        for item in z.infolist():
            if item.is_dir():continue
            name=item.filename
            assert name.startswith('DeepInfer/')
            if name.startswith(('DeepInfer/.git/','DeepInfer/build/')) or '__pycache__' in name:continue
            add('di/'+name,z.read(item),0o755 if name.endswith('.sh') else 0o644)
        for name in ('env','profile','mixed'):
            b=z.read('DeepInfer/deploy/a5/'+name).decode().replace('\r','')
            b=b.replace('=/models','=/model').replace('cat /di/secret',"python -c 'import secrets; print(secrets.token_hex(32))'").replace('=/di/jit','=/state/jit$CORES').replace('/di/gemm28:/di/mla28:', '')
            add('di/'+name,b.encode())
    add('di/'+so,(H/so).read_bytes(),0o755)
    for sub in ('gemmf/deep_gemm','gemm28/deep_gemm','mla28/flash_mla','pylib'):
        tree(H/sub,'di/'+sub)
    tree(H/'gemmf-src/tests','di/gemmf-src/tests',py=True)
    add('di/gemmf/validated.sha256',(H/'gemmf/validated.sha256').read_bytes())
    for s in ('gemm28-src','mla28'):
        tree(H/s,'opt/di-src/'+s,source=True)
    for s in ('deep_jit/cache','tilelang/cache','tilelang/0.1.15'):
        tree(H/'jit'/s,'opt/di-jit/'+s)
    with zipfile.ZipFile(H/'cache/cann_shmem-1.7.0+multilink.g5d034efc-cp312-cp312-linux_aarch64.whl') as z:
        for item in z.infolist():
            if item.is_dir():continue
            add('usr/local/python3.12.13/lib/python3.12/site-packages/'+item.filename,z.read(item),0o755 if item.filename.endswith('.so') else 0o644)
    for f in ('entry.sh','cores.py','build32.sh'):
        add('opt/di-release/'+f,(R/f).read_bytes(),0o755)
    add('opt/di-release/source.sha256',(sha+'\n').encode())
print('overlay',len(seen),raw.stat().st_size,flush=True)
layer=R/'online.layer'
with raw.open('rb') as fin,layer.open('wb') as fo,gzip.GzipFile(filename='',fileobj=fo,mode='wb',mtime=0,compresslevel=4) as gz:
    shutil.copyfileobj(fin,gz,4<<20)
meta=dict(source=sha,sha256=digest(layer),diff=digest(raw))
(R/'overlay.json').write_text(json.dumps(meta))
print('layer',layer.stat().st_size,meta,flush=True)
pack(R,R/'base.layer',R/'images')
