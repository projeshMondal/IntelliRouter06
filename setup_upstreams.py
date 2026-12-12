"""Fetch exact third-party commits for optional execution. No experiment runs."""
from pathlib import Path
import json, subprocess
root=Path(__file__).resolve().parent
for name, spec in json.loads((root/'UPSTREAMS.json').read_text()).items():
    path=root/name
    if not (path/'.git').exists():
        if (root/'.git').exists():
            subprocess.run(['git','submodule','update','--init','--',name],cwd=root,check=True)
        else:
            subprocess.run(['git','clone','--no-checkout',spec['url'],str(path)],check=True)
            subprocess.run(['git','checkout','--detach',spec['commit']],cwd=path,check=True)
    actual=subprocess.check_output(['git','rev-parse','HEAD'],cwd=path,text=True).strip()
    if actual!=spec['commit']: raise RuntimeError(f'{name}: wrong commit {actual}')
    if subprocess.check_output(['git','status','--porcelain'],cwd=path,text=True).strip(): raise RuntimeError(f'{name}: dirty checkout')
    print(name,actual)
