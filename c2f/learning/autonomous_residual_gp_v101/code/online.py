"""Frozen causal observation, force integration and momentum assembly."""
from experiment import *
import learning

parent = module('v101_parent_online',SOURCE/'code/online.py')


class Predictor(parent.Predictor):
    def __init__(self,name,model_root=None):
        self.scene = scene(name)
        self.history = old.History(self.scene)
        self.contact = old.ContactSet(ROOT/'native/contact_descriptor.dll',self.scene,
            [(('0','1'),physical_dir(name,6)/'otto_gpts.dat')])
        tag = Path(model_root).name
        families = {b.shape['kind'] for b in self.scene.bodies}
        self.models = {k:learning.load_model(tag,k) for k in families}
        self.norms = {k:read(SOURCE/'models'/k/'normalization.json') for k in families}


def contextual_module(name,path):
    result = module(name,path)
    if Path(path)==old.V89/'code/online.py':
        result.ROOT,result.DATA,result.scene = ROOT,data_root(CASE),scene
    return result


if __name__=='__main__':
    cfg = read(sys.argv[sys.argv.index('--config')+1])
    CASE = cfg['case']
    parent.Predictor,parent.module = Predictor,contextual_module
    if cfg['variant']=='teacher_history':
        parent.ROOT = ROOT/'tables'/cfg['candidate']
    parent.main()
