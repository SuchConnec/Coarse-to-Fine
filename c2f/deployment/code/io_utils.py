from pathlib import Path
import hashlib,json,os
import numpy as np
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1048576),b""):h.update(b)
    return h.hexdigest()
def read(path):return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    def scalar(v):
        if isinstance(v,np.generic):return v.item()
        raise TypeError(type(v).__name__)
    tmp=path.with_name(path.name+"."+str(os.getpid())+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False,default=scalar)+"\n",encoding="utf-8")
    os.replace(tmp,path)

