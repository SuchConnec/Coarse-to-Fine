"""Render independent GIF clips with the original demonstration's camera and clock."""
from fit import ROOT,HERE,read,SHA
from concurrent.futures import ProcessPoolExecutor
import sys,shutil
from PIL import Image
PREVIOUS=HERE.parent/'padthr_showcase_20261216_r01'
sys.path.insert(0,str(PREVIOUS))
import animate as m
OUTPUT=ROOT/'showcase'
def draw_one(name):
    m.SRC=ROOT/'new/series'
    m.HOME=ROOT
    m.DEST=OUTPUT
    m.METHODS.update(gp='E',pd='E_PD')
    m.run(('a19p75',name))
def main():
    assert (ROOT/'comparison.json').is_file()
    with ProcessPoolExecutor(2) as pool:
        list(pool.map(draw_one,['gp','pd']))
    prev=read(PREVIOUS/'gif_verification.json')
    dest=OUTPUT/'a19p75'
    for row in prev:
        if '19p75deg_' not in row['filename']:continue
        src=PREVIOUS/'showcase/a19p75'/row['filename']
        assert SHA(src)==row['sha256']
        if not (dest/src.name).exists():shutil.copyfile(src,dest/src.name)
        assert SHA(dest/src.name)==row['sha256']
    files=sorted(dest.glob('*.gif'))
    assert len(files)==6
    for f in files:
        with Image.open(f) as img:
            assert img.n_frames==186 and img.size==(1280,720)
            for i in range(img.n_frames):
                img.seek(i);assert img.info['duration']==40
    print('6 independent animations checked',flush=True)
if __name__=='__main__':main()
