from pathlib import Path
import shutil
import numpy as np
from scipy.spatial import cKDTree
import numeric_common as V73
from numeric_common import interp,cumulative_integral
from io_utils import read,write,sha
TAU=6e-6
CAP=1e-7

def frame_table(path,count=98):
    t,ids,v=V73.frame_table(path)
    if len(ids)!=count or not np.isfinite(v).all(): raise ValueError('Invalid two-body frame table')
    return t,ids,v

def deck(end,cap=CAP):
    return ('#RADIOSS ENGINE\n/DT/NODA/STOP\n0.67 1e-10 0\n/DTIX\n'
            f'{cap:.16e} {cap:.16e}\n/PRINT/-100/55\n/TFILE/4\n2e-6\n'
            f'/RUN/CONTACT/1\n{end:.16e}\n/VERS/2023\n')


def stage_inputs(folder,source,names):
    folder.mkdir(parents=True,exist_ok=True)
    for name in names:
        dst=folder/name
        if dst.exists() and sha(dst)!=sha(source/name):
            raise ValueError('Existing staged input changed: '+str(dst))
        if not dst.exists(): shutil.copy2(source/name,dst)


def node_order(initial,x0):
    distances,order=cKDTree(initial).query(x0)
    if distances.max()>1e-8 or len(np.unique(order))!=len(x0):
        raise ValueError('Initial node mapping is not one-to-one')
    return order


def reference(name):
    with np.load(SOURCE/name/'n120/trajectory.npz') as f:
        ref={k:f[k] for k in ('times','x','d','v')}
    if not all(np.isfinite(v).all() for v in ref.values()): raise ValueError('Nonfinite reference')
    end=int(np.floor((ref['times'][-1]+1e-12)/TAU))*TAU
    return ref,end


def mapping(name):
    folder=DATA/name/'mapping'
    source=SOURCE/name/'n6'
    stage_inputs(folder,source,['CONTACT_0000.rad'])
    (folder/'CONTACT_0001.rad').write_text(deck(2*CAP),encoding='ascii')
    for n in ('dump_node_trajectory.on','dump_total_force.on'): (folder/n).touch()
    names=['CONTACT_0000.rad','CONTACT_0001.rad','dump_node_trajectory.on','dump_total_force.on']
    execute(folder,ENGINE,names)
    t,ids,states=frame_table(folder/'nodal_trajectory.txt')
    ft,fi,forces=frame_table(folder/'coarse_total_force.txt')
    np.testing.assert_array_equal(ids,fi)
    x0=V73.coordinates(source/'CONTACT_0000.rad')
    order=node_order(states[0,:,:2],x0)
    # All target and correction tables use internal solver IDs, not deck ordering.
    result=dict(internal_ids=ids[order].astype(int).tolist(),mass=forces[0,order,0].tolist(),
                mapping_error_m=float(np.max(np.abs(states[0,order,:2]-x0))))
    write(folder/'mapping.json',result)
    return result


def write_target(path,ref,internal_ids):
    n=len(internal_ids)
    with path.open('w',encoding='ascii',newline='\n') as f:
        f.write('# cycle time node_id x y dx dy vx vy ax_unused ay_unused\n')
        # APPLY_TARGET_STATE reads x,d,v only. No acceleration estimate enters labels.
        for k,t in enumerate(ref['times']):
            rows=np.column_stack((np.full(n,k),np.full(n,t),internal_ids,
                                  ref['x'][k],ref['d'][k],ref['v'][k],np.zeros((n,2))))
            np.savetxt(f,rows,fmt=['%d','%.16e','%d']+['%.16e']*8)


def interval_average(t,values,starts):
    if starts[0]<t[0]-1e-12 or starts[-1]+TAU>t[-1]+1e-12: raise ValueError('Integral outside evidence')
    return (cumulative_integral(t,values,starts+TAU)-cumulative_integral(t,values,starts))/TAU


def labels(name,ref,end,mapinfo,probe):
    folder=DATA/name/'labels';folder.mkdir(parents=True,exist_ok=True)
    t,states,bulk,mass=probe
    extra,cm=contact(folder,name,states[:,:,:2],mass,bulk)
    starts=np.arange(int(round(end/TAU)))*TAU
    v0=interp(ref['times'],ref['v'],starts);v1=interp(ref['times'],ref['v'],starts+TAU)
    dp=mass[None,:,None]*(v1-v0)
    ba=interval_average(t,bulk,starts);ca=interval_average(t,extra,starts)
    label=dp/TAU-ba-ca
    closure=float(np.linalg.norm(TAU*(label+ba+ca)-dp)/max(np.linalg.norm(dp),1e-30))
    if closure>1e-12: raise ValueError('Impulse residual does not close')
    np.savez_compressed(folder/'interval_label.npz',starts=starts,centers=starts+TAU/2,
        internal_ids=mapinfo['internal_ids'],external_ids=np.arange(1,len(mass)+1),mass=mass,
        velocity_start=v0,velocity_end=v1,momentum_change=dp,bulk_average=ba,
        contact_operator_increment_average=ca,label=label)
    result=dict(intervals=len(starts),nodes=len(mass),label_shape=list(label.shape),tau_s=TAU,end_s=end,
        momentum_closure_relative_l2=closure,force_vector_rms_n=float(np.sqrt(np.mean(np.sum(label**2,axis=-1)))),
        force_node_max_n=float(np.max(np.linalg.norm(label,axis=-1))),
        native_residual_max=float(cm[:,3].max()),assembly_order_relative_max=float(cm[:,4].max()),
        maximum_contact_penetration_on_target_m=float(cm[:,1].max()),contact_active_samples=int((cm[:,2]>0).sum()))
    write(folder/'audit.json',result)
    return starts,label,result


def force_table(path,starts,label,internal):
    times=np.r_[starts,starts[-1]+TAU]
    values=np.concatenate((label,label[-1:]),axis=0)
    with path.open('w',encoding='ascii',newline='\n') as f:
        f.write('# cycle time node_id fx_corr fy_corr\n')
        for k,t in enumerate(times):
            np.savetxt(f,np.column_stack((np.full(len(internal),k),np.full(len(internal),t),internal,values[k])),
                       fmt=['%d','%.16e','%d','%.16e','%.16e'])
