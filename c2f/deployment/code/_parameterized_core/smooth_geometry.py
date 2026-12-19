from __future__ import annotations
from pathlib import Path
import numpy as np
from types import SimpleNamespace as NS
from . import common, mesh
from .common import rotation
from .interface import build_interface_reduction
from .projection import nested_q4_map, write_map
from .mesh_adapter144 import sha
from .io import read, write
CONFIG = dict(material=dict(youngs_modulus_pa=5e8, density_kg_m3=1200.,
    poisson_ratio=.3, thickness_m=.01), equivalent_radius_m=.08,
    initial_gap_m=.005, contact_gap_m=.001, friction=0.)
base = NS(mesh=mesh, r74=NS(V73=NS(CONFIG=CONFIG, cards=common.cards,
    coordinates=common.coordinates), deck=common.deck),
    extended=NS(extended_master_indices=common.extended_master_indices,
    LEGACY=NS(write_model=common.write_model, TRANSITION=.001, PRESSURE_TRANSITION=1e8)))
old_geometry = common
ex = NS(old_geometry=common, base=base)
old = NS(INPUTS=['CONTACT_0000.rad','CONTACT_0001.rad','otto_gpts.dat',
                'otto_gpts.on','mass_project.dat','mass_project.on'])

from .ellipse_gap import placement

def body_xy(ratio,angle,n):
    return (old_geometry.body_xy('circle',n)*[np.sqrt(ratio),1/np.sqrt(ratio)])@rotation(angle).T


def prepare(row,n,folder,end=.0024):
    name=row['id']
    signature=dict(record=row,n=n,end_s=end)
    receipt=folder/'generation.json'
    if receipt.exists():
        saved=read(receipt)
        if saved['signature']!=signature:raise ValueError('Geometry configuration changed')
        for p,h in saved['files'].items():
            if sha(p)!=h:raise ValueError('Prepared geometry changed: '+p)
        return folder
    if (folder/'run_complete.json').exists():raise ValueError('Cannot overwrite completed solver inputs')
    folder.mkdir(parents=True,exist_ok=True)
    centers,gap=placement(row)
    x=np.concatenate([body_xy(row['axis_ratios'][b],row['initial_angles_deg'][b],n)+centers[b] for b in (0,1)])
    rec=dict(id=name,axis_ratio_1=1.,axis_ratio_2=1.,angle_1_deg=0.,angle_2_deg=0.,relative_speed_m_s=80.)
    cfg=dict(base.r74.V73.CONFIG,contact_model='type7')
    template,_=base.mesh.starter_deck('CONTACT',n,rec,cfg);cards=base.r74.V73.cards(template);head=[]
    for block in cards:
        if block[0]=='/NODE':break
        head+=block
    prop=next(b for b in cards if b[0]=='/PROP/SHELL/1')[2:]
    lines=head+['/NODE']+[f'{i+1:10d}{p[0]:20.10E}{p[1]:20.10E}{0.:20.10E}' for i,p in enumerate(x)]
    count=(n+1)**2
    for b in (0,1):
        gid=101+b;ids=np.arange(b*count+1,(b+1)*count+1)
        lines += [f'/BCS/{b+1}','planar',f'   001 111         0{gid:10d}',f'/GRNOD/NODE/{gid}','body_nodes']+base.mesh.fmt_ids(ids)
        lines += [f'/PART/{b+1}','ellipse',f'{b+1:10d}{1:10d}{0:10d}',f'/SHELL/{b+1}']
        lines += [f'{b*n*n+i+1:10d}'+''.join(f'{v+1:10d}' for v in q) for i,q in enumerate(old_geometry.connectivity(n,b*count))]
        lines += [f'/PROP/SHELL/{b+1}','property']+prop
        lines += [f'/INIVEL/TRA/{b+1}','initial_velocity',f'{40.*(1 if b==0 else -1):20.8E}{0.:20.8E}{0.:20.8E}{gid:10d}{0:10d}']
    (folder/'CONTACT_0000.rad').write_text('\n'.join(lines+['/END'])+'\n',encoding='ascii')
    (folder/'CONTACT_0001.rad').write_text(base.r74.deck(end),encoding='ascii')
    x=base.r74.V73.coordinates(folder/'CONTACT_0000.rad');grid=np.arange(count).reshape(n+1,n+1)
    master=base.extended.extended_master_indices(n);slave=count+grid[:,0]
    red=build_interface_reduction(x[master],np.ones(len(master)),quadrature_order=8)
    base.extended.LEGACY.write_model(folder/'otto_gpts.dat',master+1,x[master],red.projection,red.curve,
        slave+1,x[slave],base.extended.LEGACY.TRANSITION,base.extended.LEGACY.PRESSURE_TRANSITION,
        cfg['material']['thickness_m'],8)
    (folder/'otto_gpts.on').touch()
    indices,weights=nested_q4_map(n,6,bodies=2)
    write_map(folder/'mass_project.dat',x,indices,weights,2e-6);(folder/'mass_project.on').touch()
    quality=[old_geometry.quality(x[b*count:(b+1)*count],n) for b in (0,1)]
    write(folder/'case.json',dict(case=name,record=row,n=n,kinds=['ellipse','ellipse'],centers_xy_m=centers.tolist(),
        material=cfg['material'],quality=quality,initial_gap=gap,end_s=end,friction=0.,master_body=0,
        contact_law_changed=False,physical_shape_rotation_deg=row['initial_angles_deg'],internal_mesh_rotation_deg=0.,
        scope='Existing facing open boundary patches; actual active-patch coverage is a required FEM gate'))
    write(receipt,dict(signature=signature,files={str(folder/p):sha(folder/p) for p in old.INPUTS+['case.json']}))
    return folder
