"""Unchanged v93 mean interface and assembly with validated perturbation scenes."""
from experiment import *
import joblib

parent = module('v106_v93_online', SOURCE/'code/online.py')


class Predictor(parent.Predictor):
    def __init__(self, name, model_root=None):
        self.scene = scene(name)
        self.history = old.History(self.scene)
        self.contact = old.ContactSet(SOURCE/'native/contact_descriptor.dll', self.scene,
            [(('0','1'),physical_dir(name,6)/'otto_gpts.dat')])
        self.models, self.norms = {}, {}
        for family in {b.shape['kind'] for b in self.scene.bodies}:
            base = Path(model_root) if family == 'circle' else SOURCE/'models'
            self.models[family] = joblib.load(base/family/'model.joblib')
            self.norms[family] = read(base/family/'normalization.json')


def contextual_module(name,path):
    value=module(name,path)
    if Path(path)==old.V89/'code/online.py':
        value.ROOT,value.DATA,value.scene=ROOT,data_root(CFG['case']),scene
    return value


if __name__ == '__main__':
    cfg = read(sys.argv[sys.argv.index('--config')+1])
    CFG = cfg
    parent.Predictor = Predictor
    parent.module = contextual_module
    if cfg['variant'] == 'teacher_history':
        parent.ROOT = ROOT/'tables'/cfg['candidate']
    parent.main()
