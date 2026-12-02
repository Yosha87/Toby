#!/usr/bin/env python3
"""Build the macOS port from this checkout; licensed under AGPL-3.0."""
import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import urllib.error
import zipfile
from source_files import publishable_files
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
WORK = REPO / '.build/macos'
OUT = REPO / 'dist/macos'
BUNDLE = OUT / 'Toby Chess'
VERSION = '2.0-macos.2'
BT3 = 'BT3-768x15x24h-swa-2790000.pb.gz'
HASHES = {'toby2_b.pt':'3219cfc6f01bcd218441f67466475f27b05174fd462c40c8a4053d9753a1b281',
          'toby2_lhead.pt':'d0c278bba6b87369f79e1cd8d89ba11227fdfd173734aeba52f001d2e78497da',
          'toby2_level.pt':'6e83ce50c7d688847f5ad8be5c855c2638b6b678004b617ec70e8a639bb7f6ce',
          'toby2_level_cal.json':'1a104601c5b093ec021d3eb63c057d1206c8f36fc7f1e040765ef56f2efd1e22',
          BT3:'e3067757d1fc2dfc66947b21d15ace0cedf4c54254fc1de83d77c378a3e8b8e1'}

def run(args, **kw):
    print('Running:', ' '.join(map(str,args)), flush=True)
    return subprocess.run(list(map(str,args)), check=True, **kw)

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(1024*1024),b''): h.update(data)
    return h.hexdigest()

def download(url, path):
    print('Download:',url,flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.part')
    request=urllib.request.Request(url,headers={'User-Agent':'Toby-macOS-port/2.0'})
    with urllib.request.urlopen(request,timeout=120) as r,tmp.open('wb') as f: shutil.copyfileobj(r,f)
    tmp.replace(path)

def assets(folder):
    nets=REPO/'nets'
    if folder:
        for name in HASHES:
            if not (nets/name).exists() and (folder/name).is_file(): shutil.copy2(folder/name,nets/name)
    if not (nets/'toby2_b.pt').exists():
        m=WORK/'downloads/toby_manifest.json';download('https://toby.tribychess.org/toby_manifest.json',m)
        manifest=json.loads(m.read_text());assert manifest['version']=='2.0'
        item=manifest['linux']['light'];archive=WORK/'downloads'/item['fichier']
        if not archive.exists():download('https://toby.tribychess.org/'+item['fichier'],archive)
        assert sha(archive)==item['sha256']
        with zipfile.ZipFile(archive) as z:
            names=[n for n in z.namelist() if Path(n).name=='toby2_b.pt'];assert len(names)==1
            with z.open(names[0]) as src,(nets/'toby2_b.pt').open('wb') as dst:shutil.copyfileobj(src,dst)
    if not (nets/BT3).exists():
        try:
            download('https://storage.lczero.org/files/networks-contrib/'+BT3,nets/BT3)
        except (urllib.error.HTTPError,urllib.error.URLError):
            # Some networks/servers reject direct storage downloads. Use the official full package.
            m=WORK/'downloads/toby_manifest.json';download('https://toby.tribychess.org/toby_manifest.json',m)
            manifest=json.loads(m.read_text());assert manifest['version']=='2.0'
            item=manifest['linux']['full'];archive=WORK/'downloads'/item['fichier']
            if not archive.exists():download('https://toby.tribychess.org/'+item['fichier'],archive)
            assert sha(archive)==item['sha256']
            with zipfile.ZipFile(archive) as z:
                names=[n for n in z.namelist() if Path(n).name==BT3];assert len(names)==1
                with z.open(names[0]) as src,(nets/BT3).open('wb') as dst:shutil.copyfileobj(src,dst)
    for name,want in HASHES.items():
        assert sha(nets/name)==want,'Asset hash mismatch: '+name

def environment(python):
    if python:return python.absolute()
    uv=shutil.which('uv')
    if not uv:raise SystemExit('Install uv first (see macos/docs/BUILD.md), or pass --python with a build-venv interpreter')
    env=dict(os.environ,UV_PYTHON_INSTALL_DIR=str(WORK/'python'),UV_CACHE_DIR=str(WORK/'uv-cache'))
    run([uv,'python','install','3.12.15','--no-bin'],env=env)
    interpreters=list((WORK/'python').glob('cpython-3.12.15-macos-aarch64-*/bin/python3.12'));assert len(interpreters)==1
    venv=WORK/'venv'
    if not (venv/'bin/python').exists():run([uv,'venv','--python',interpreters[0],venv],env=env)
    run([uv,'pip','install','--python',venv/'bin/python','-r',REPO/'macos/requirements-lock.txt'],env=env)
    return venv/'bin/python'

def lc0(args):
    source=args.lc0_source
    if not source:
        source=WORK/'lc0-source'
        if not source.exists():
            tar=WORK/'downloads/lc0-v0.32.1.tar.gz'
            download('https://api.github.com/repos/LeelaChessZero/lc0/tarball/v0.32.1',tar)
            unpack=WORK/'lc0-unpack';unpack.mkdir(exist_ok=True)
            with tarfile.open(tar) as z:z.extractall(unpack,filter='data')
            dirs=list(unpack.iterdir());assert len(dirs)==1;dirs[0].rename(source)
    if args.lc0:return args.lc0.resolve(),source.resolve()
    build=WORK/'lc0-build'
    env=dict(os.environ,CC='/usr/bin/clang',CXX='/usr/bin/clang++',MACOSX_DEPLOYMENT_TARGET='14.0')
    if not (build/'build.ninja').exists():
        run(['meson','setup',build,source,'--buildtype=release','-Dmetal=enabled','-Dplain_cuda=false','-Dcudnn=false',
             '-Dblas=false','-Dopenblas=false','-Daccelerate=false','-Donnx=false','-Dgtest=false','-Dispc=false',
             '-Dnative_arch=false','-Ddefault_backend=metal'],env=env)
    run(['meson','compile','-C',build,'-j','6'],env=env)
    run(['/usr/bin/codesign','--force','--sign','-',build/'lc0'])
    return build/'lc0',source.resolve()

def stockfish(args):
    if args.stockfish:
        if not args.stockfish_source:raise SystemExit('--stockfish requires --stockfish-source for corresponding source')
        return args.stockfish.resolve(),args.stockfish_source.resolve()
    archive=WORK/'downloads/stockfish-macos-universal.tar'
    source=WORK/'stockfish'
    if not source.exists():
        release=WORK/'downloads/stockfish-release.json'
        download('https://api.github.com/repos/official-stockfish/Stockfish/releases/tags/sf_19',release)
        release=json.loads(release.read_text());items=[a for a in release['assets'] if a['name'] in ('stockfish-macos-universal.tar','stockfish-macos-universal.tar.gz')]
        assert len(items)==1,'Official macOS universal asset not found'
        download(items[0]['browser_download_url'],archive)
        if items[0].get('digest'):assert sha(archive)==items[0]['digest'].split(':')[1]
        unpack=WORK/'sf-unpack';unpack.mkdir(exist_ok=True)
        with tarfile.open(archive) as z:z.extractall(unpack,filter='data')
        (unpack/'stockfish').rename(source)
    return source/'stockfish-macos-universal',source

def freeze(args):
    assets(args.assets_from)
    python=environment(args.python)
    leela,leela_source=lc0(args);sf,sf_source=stockfish(args)
    cmd=[python,'-m','PyInstaller','--noconfirm','--clean','--onedir','--name','toby','--target-arch','arm64',
         '--distpath',WORK/'frozen','--workpath',WORK/'pyinstaller','--specpath',WORK,'--paths',REPO,'--paths',REPO/'toby2net']
    for m in ['toby_uci','toby2','leela_torch','model','encode','leela_feats','levelgen','levelhead','corrector','wdl_endgame_p1']:cmd+=['--hidden-import',m]
    for m in ['matplotlib','tkinter','IPython','pytest','onnx','onnxruntime','scipy','maia3','huggingface_hub','tensorboard']:cmd+=['--exclude-module',m]
    for m in ['torch','numpy','chess']:cmd+=['--copy-metadata',m]
    cmd+=[REPO/'macos_entry.py']
    run(cmd,env=dict(os.environ,PYINSTALLER_CONFIG_DIR=str(WORK/'pyinstaller-cache')))
    if BUNDLE.exists():shutil.rmtree(BUNDLE)
    shutil.copytree(WORK/'frozen/toby',BUNDLE,symlinks=True)
    for folder in ['nets','nn','nibbler_scripts']:shutil.copytree(REPO/folder,BUNDLE/folder)
    for folder,exe in [('lc0',leela),('stockfish',sf)]:
        (BUNDLE/folder).mkdir();shutil.copy2(exe,BUNDLE/folder/folder)
    cfg=BUNDLE/'nets/toby2_accurate.json';data=json.loads((REPO/'macos/nets/toby2_accurate.json').read_text())
    for key in ('network','head'):data[key]['file']=Path(data[key]['file']).name
    data['leela']['lc0_sha256']['macos']=sha(BUNDLE/'lc0/lc0');cfg.write_text(json.dumps(data,indent=1)+'\n')
    launchers={'toby-metal':['TOBY2_DEVICE=Metal'],'toby-cpu':['TOBY2_DEVICE=CPU'],'toby-human':['TOBY_HUMAN=1'],
               'toby-nibbler':['TOBY_DEFAULT_DISPLAY=Nibbler'],'toby-accurate':['TOBY2_PRODUCT=Accurate','TOBY2_DEVICE=Metal'],
               'toby-accurate-human':['TOBY2_PRODUCT=Accurate','TOBY2_DEVICE=Metal','TOBY_HUMAN=1'],
               'toby-accurate-nibbler':['TOBY2_PRODUCT=Accurate','TOBY2_DEVICE=Metal','TOBY_DEFAULT_DISPLAY=Nibbler']}
    for name,variables in launchers.items():
        p=BUNDLE/name;p.write_text('#!/bin/bash\nset -euo pipefail\nHERE="$(cd -- "$(dirname -- "$0")" && pwd)"\n'+''.join('export '+v+'\n' for v in variables)+'exec "$HERE/toby" "$@"\n');p.chmod(0o755)
    sources=BUNDLE/'sources';sources.mkdir()
    shutil.copytree(leela_source,sources/'lc0',ignore=shutil.ignore_patterns('.git','build','packagecache','__pycache__'))
    shutil.copytree(sf_source,sources/'stockfish',ignore=shutil.ignore_patterns('stockfish-macos-universal','.git'))
    # Keep Python and every collected distribution's license notices.
    licenses=BUNDLE/'licenses';licenses.mkdir()
    collector="""import importlib.metadata as m,shutil,sys;from pathlib import Path
out=Path(sys.argv[1])
for d in m.distributions():
 for f in d.files or []:
  if '.dist-info' in str(f) and any(t in str(f).upper() for t in ('LICENSE','COPYING','NOTICE')):
   p=d.locate_file(f)
   if p.is_file():
    q=out/d.metadata['Name']/str(f);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
"""
    run([python,'-B','-c',collector,licenses])
    pylicense=subprocess.check_output([python,'-c','import sysconfig;print(sysconfig.get_path("stdlib")+"/LICENSE.txt")'],text=True).strip()
    shutil.copy2(pylicense,licenses/'Python-LICENSE.txt')
    run(['/usr/bin/codesign','--verify','--strict',BUNDLE/'toby'])

def package():
    assert (BUNDLE/'toby').is_file()
    for f in ['LICENSE','NOTICE.md']:shutil.copy2(REPO/f,BUNDLE/f)
    shutil.copytree(REPO/'macos/docs',BUNDLE/'docs',dirs_exist_ok=True)
    shutil.copytree(REPO/'macos/reports',BUNDLE/'reports',dirs_exist_ok=True)
    src=BUNDLE/'sources/Toby'
    if src.exists():shutil.rmtree(src)
    src.mkdir(parents=True)
    for path in publishable_files(REPO):
        dest=src/path.relative_to(REPO);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
    shutil.copy2(REPO/'macos/README.md',BUNDLE/'README.md')
    manifest={'version':VERSION,'upstream_commit':(REPO/'macos/UPSTREAM_COMMIT').read_text().strip(),
              'repository':'https://github.com/Yosha87/Toby','architecture':'arm64','minimum_macos':'14.0',
              'installer_location':'/Applications/Toby Chess','notarized':False,
              'assets':{name:sha(BUNDLE/'nets'/name) for name in HASHES},'lc0_sha256':sha(BUNDLE/'lc0/lc0')}
    (BUNDLE/'BUILD-MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n')
    archive=OUT/'Toby-2.0-macOS-Accurate-arm64.zip'
    run(['/usr/bin/ditto','-c','-k','--keepParent',BUNDLE,archive])
    payload=WORK/'installer-payload'
    if payload.exists():shutil.rmtree(payload)
    payload.mkdir();shutil.copytree(BUNDLE,payload/'Toby Chess',symlinks=True)
    pkg=OUT/'Toby-2.0-macOS-Accurate-arm64.pkg'
    run(['/usr/bin/pkgbuild','--root',payload,'--install-location','/Applications','--identifier','org.local.tobychess.macos',
         '--version','2.0.2','--ownership','recommended',pkg])
    (OUT/'SHA256SUMS.txt').write_text(''.join(sha(p)+'  '+p.name+'\n' for p in (archive,pkg)))
    print('Built ZIP and installer:',OUT,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--package-only',action='store_true')
    for name in ['assets-from','python','stockfish','stockfish-source','lc0','lc0-source']:p.add_argument('--'+name,type=Path)
    args=p.parse_args()
    assert sys.platform=='darwin' and platform.machine()=='arm64','Build on an Apple Silicon Mac'
    WORK.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
    if not args.package_only:freeze(args)
    package()
