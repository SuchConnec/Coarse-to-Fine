"""Read-only S017 error/impulse audit of the frozen local-contact GP pilot."""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import time
import numpy as np
from scipy.integrate import cumulative_trapezoid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HOME=Path('D:/2026Spring/Coarse-to-Fine/FEM')
RUN=HOME/'v016_learning/local_contact_gp_v45'
OUT=RUN/'diagnostics/S017_v01'
CASE=HOME/'v016_dataset/nurbs-gpts-label-v1-pilot64-v01/cases/S017'
ONLINE=RUN/'fem/pilot_local_contact/S017/1896us/neural'
DATA=HOME/'v016_dataset/nurbs-gpts-label-v1-pilot64-v01/processed/S017.npz'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path,data):
    Path(path).write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False,
        default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()),encoding='utf-8')


def load(path,keys=None):
    with np.load(path) as f:
        return {k:f[k] for k in (keys or f.files)}


def interp(t,x,q):
    if min(q)<t[0]-2e-12 or max(q)>t[-1]+2e-12:
        raise ValueError('Extrapolation forbidden')
    flat=x.reshape(len(t),-1)
    return np.stack([np.interp(q,t,flat[:,j]) for j in range(flat.shape[1])],-1).reshape(len(q),*x.shape[1:])


def rms(x):
    return float(np.sqrt(np.mean(np.sum(x*x,axis=-1))))


def body_sum(x):
    return np.stack([x[:,b*49:(b+1)*49].sum(axis=1) for b in (0,1)],axis=1)


def center(x,mass):
    return np.stack([np.einsum('tnc,n->tc',x[:,b*49:(b+1)*49],mass[b*49:(b+1)*49]) /
                     mass[b*49:(b+1)*49].sum() for b in (0,1)],axis=1)


def integrals(t,f,query,linear=True):
    """Integral F dt and integral (query-t) F dt for linear or left-constant F."""
    t=np.asarray(t);f=np.asarray(f);query=np.asarray(query)
    if query.min()<t[0]-1e-12 or query.max()>t[-1]+1e-12:
        raise ValueError('Force integral outside support')
    shape=(len(t)-1,)+(1,)*(f.ndim-1)
    dt=np.diff(t).reshape(shape)
    slope=np.diff(f,axis=0)/dt if linear else np.zeros_like(f[:-1])
    tt=t[:-1].reshape(shape)
    area=f[:-1]*dt+.5*slope*dt**2
    moment=tt*f[:-1]*dt+.5*(f[:-1]+tt*slope)*dt**2+slope*dt**3/3
    zero=np.zeros_like(f[:1])
    ai=np.concatenate([zero,np.cumsum(area,axis=0)])
    mi=np.concatenate([zero,np.cumsum(moment,axis=0)])
    k=np.clip(np.searchsorted(t,query,side='right')-1,0,len(t)-2)
    qshape=(len(query),)+(1,)*(f.ndim-1)
    h=(query-t[k]).reshape(qshape);tk=t[k].reshape(qshape)
    impulse=ai[k]+f[k]*h+.5*slope[k]*h**2
    first=mi[k]+tk*f[k]*h+.5*(f[k]+tk*slope[k])*h**2+slope[k]*h**3/3
    return impulse,query.reshape(qshape)*impulse-first


def modal_error(pred,truth):
    dx=pred-truth
    translation=np.zeros_like(dx);rotation=np.zeros_like(dx);angle=[]
    for b in (0,1):
        sl=slice(b*49,(b+1)*49)
        d=dx[:,sl];r=truth[:,sl]-truth[:,sl].mean(axis=1,keepdims=True)
        trans=d.mean(axis=1,keepdims=True)
        tangent=np.stack([-r[...,1],r[...,0]],axis=-1)
        theta=np.sum((d-trans)*tangent,axis=(1,2))/np.sum(r*r,axis=(1,2))
        translation[:,sl]=trans;rotation[:,sl]=theta[:,None,None]*tangent
        pp=pred[:,sl]-pred[:,sl].mean(axis=1,keepdims=True)
        angle.append(np.arctan2(np.sum(r[...,0]*pp[...,1]-r[...,1]*pp[...,0],axis=1),np.sum(r*pp,axis=(1,2))))
    residual=dx-translation-rotation
    parts=np.stack([np.mean(np.sum(z*z,axis=-1),axis=1) for z in (translation,rotation,residual)],axis=1)
    np.testing.assert_allclose(parts.sum(axis=1),np.mean(np.sum(dx*dx,axis=-1),axis=1),atol=1e-18,rtol=1e-9)
    return parts,np.stack(angle,axis=1)


def contact_csv(folder):
    a=np.genfromtxt(folder/'otto_gpts_history.csv',delimiter=',',names=True)
    fs=np.column_stack((a['fx_slave_n'],a['fy_slave_n']))
    force=np.stack((-fs,fs),axis=1)
    active=a['active']>0
    changes=np.diff(np.r_[False,active,False].astype(int))
    starts,ends=np.flatnonzero(changes==1),np.flatnonzero(changes==-1)-1
    episodes=[dict(start_s=float(a['time_s'][i]),end_s=float(a['time_s'][j])) for i,j in zip(starts,ends)]
    return a,force,dict(episodes=episodes,first_s=float(a['time_s'][active][0]) if active.any() else None,
                       last_s=float(a['time_s'][active][-1]) if active.any() else None,
                       maximum_penetration_mm=float(a['penetration_m'].max()*1000))


def main():
    begun=time.perf_counter()
    OUT.mkdir(parents=True,exist_ok=True)
    if Path(__file__).resolve()!=(OUT/'analyze.py').resolve():
        shutil.copy2(__file__,OUT/'analyze.py')
    q=read(CASE/'quality.json');start=q['contact']['contact_start_s'];release=q['contact']['contact_end_s']
    d=load(DATA,['nodal_mass','label_starts','correction_force','initial_geometry'])
    mass=d['nodal_mass'];body_mass=np.array([mass[:49].sum(),mass[49:].sum()])
    target=load(CASE/'reference_n120_projected/projected_trajectory.npz',['times','x','v'])
    folders={'raw':CASE/'replay/baseline','true_label':CASE/'replay/corrected','local_gp':ONLINE}
    teacher_folder=OUT/'teacher_prediction_replay/predicted_table'
    if (teacher_folder/'result.json').exists():folders['teacher_table']=teacher_folder
    trajectories={k:load(p/'trajectory.npz',['times','external','x','v']) for k,p in folders.items()}
    end=min(target['times'][-1],*(v['times'][-1] for v in trajectories.values()))
    times=np.arange(0,end+1e-14,2e-6)
    tx,tv=interp(target['times'],target['x'],times),interp(target['times'],target['v'],times)
    phases={'approach':times<start,'contact':(times>=start)&(times<=release),'free':times>release,'all':np.ones(len(times),bool)}
    result={};series={};contacts={};force_source={}
    for name,tr in trajectories.items():
        np.testing.assert_array_equal(tr['external'],np.arange(1,99))
        np.testing.assert_allclose(tr['x'][0],target['x'][0],atol=1e-9,rtol=0)
        x,v=interp(tr['times'],tr['x'],times),interp(tr['times'],tr['v'],times)
        dx,dv=x-tx,v-tv;parts,angle=modal_error(x,tx)
        qframe=np.sqrt(np.mean(np.sum(dx*dx,axis=-1),axis=1))*1000
        vframe=np.sqrt(np.mean(np.sum(dv*dv,axis=-1),axis=1))
        series[name]=dict(x=x,v=v,dx=dx,dv=dv,parts=parts,angle=angle,q=qframe,vel=vframe,
                          com_q=center(dx,mass),com_v=center(dv,mass))
        phase_result={}
        for p,m in phases.items():
            pe=parts[m].sum(axis=0);den=pe.sum()
            phase_result[p]=dict(frames=int(m.sum()),q_rms_mm=rms(dx[m])*1000,v_rms_m_s=rms(dv[m]),
                squared_error_fraction=dict(zip(('translation','linear_rotation','remaining_deformation'),pe/max(den,1e-30))),
                body_q_rms_mm=[rms(dx[m,b*49:(b+1)*49])*1000 for b in (0,1)],
                body_v_rms_m_s=[rms(dv[m,b*49:(b+1)*49]) for b in (0,1)])
        crossings={}
        for threshold in (.1,.25,.5,1.):
            idx=np.flatnonzero(qframe>threshold)
            crossings[str(threshold)]=float(times[idx[0]]) if len(idx) else None
        result[name]=dict(phases=phase_result,final_q_mm=float(qframe[-1]),final_v_m_s=float(vframe[-1]),
                first_pointwise_q_crossing_s=crossings,final_angle_error_deg=np.rad2deg(angle[-1]),
                final_com_q_mm=series[name]['com_q'][-1]*1000,final_com_v_m_s=series[name]['com_v'][-1])
        force_source[name]=contact_csv(folders[name]);contacts[name]=force_source[name][2]
    summary=read(ONLINE.parent/'summary.json')['result']['error']
    np.testing.assert_allclose(result['local_gp']['phases']['all']['q_rms_mm'],summary['position_rms_mm'],atol=1e-10)
    np.testing.assert_allclose(result['local_gp']['phases']['all']['v_rms_m_s'],summary['velocity_rms_m_s'],atol=1e-10)
    for key,which in (('raw','baseline_vs_projected_n120'),('true_label','interval_label_replay_vs_projected_n120')):
        np.testing.assert_allclose(result[key]['phases']['all']['q_rms_mm'],q['replay'][which]['position_rms_mm'],atol=1e-9)

    online=load(ONLINE/'online_history.npz',['query_times','predicted_force','steps'])
    np.testing.assert_allclose(online['query_times'],d['label_starts'],atol=3e-13,rtol=0)
    offline=load(RUN/'arms/pilot_local_contact/offline/S017/forces.npz')['force']
    forces={'label':d['correction_force'],'teacher_prediction':offline,'autonomous_prediction':online['predicted_force']}
    force_times=np.r_[d['label_starts'],316*6e-6]
    force_series={};force_stats={}
    fphase={'approach':d['label_starts']<start,'contact':(d['label_starts']>=start)&(d['label_starts']<=release),
            'free':d['label_starts']>release,'all':np.ones(316,bool)}
    for name,f in forces.items():
        net=body_sum(f);j,z=integrals(force_times,np.concatenate([net,net[-1:]]),times,linear=False)
        force_series[name]=dict(net=net,j=j,z=z)
        force_stats[name]={}
        for phase,mask in fphase.items():
            err=f[mask]-forces['label'][mask]
            force_stats[name][phase]=dict(nominal_table_relative_l2=float(np.linalg.norm(err)/max(np.linalg.norm(forces['label'][mask]),1e-30)),
                node_vector_rms_N=rms(err),body_net_rms_N=[rms(net[mask,b]) for b in (0,1)],
                total_net_rms_N=rms(net[mask].sum(axis=1)),body_mean_net_N=net[mask].mean(axis=0))
    # Contact resultants and correction resultants explain body COM momentum independently of internal forces.
    for name in ('true_label','local_gp'):
        cc,cf,_=force_source[name]
        j,z=integrals(cc['time_s'],cf,times)
        force_source[name]=dict(j=j,z=z,csv=cc,force=cf)
    dj_contact=force_source['local_gp']['j']-force_source['true_label']['j']
    dz_contact=force_source['local_gp']['z']-force_source['true_label']['z']
    dj_corr=force_series['autonomous_prediction']['j']-force_series['label']['j']
    dz_corr=force_series['autonomous_prediction']['z']-force_series['label']['z']
    delta_v=series['local_gp']['com_v']-series['true_label']['com_v']
    delta_q=series['local_gp']['com_q']-series['true_label']['com_q']
    iv=(dj_contact+dj_corr)/body_mass[None,:,None]
    iq=(dz_contact+dz_corr)/body_mass[None,:,None]
    closure=dict(velocity_vector_rms_m_s=rms(delta_v-iv),position_vector_rms_mm=rms(delta_q-iq)*1000,
        max_velocity_component_error_m_s=float(np.max(np.abs(delta_v-iv))),
        max_position_component_error_mm=float(np.max(np.abs(delta_q-iq))*1000),
        interpretation='Continuous-time integration of stored contact samples and 6us correction holds; small leapfrog staggering error retained.')
    # The physical comparison is meaningful only if the resultant accounting closes numerically.
    if closure['position_vector_rms_mm']>.02 or closure['velocity_vector_rms_m_s']>.05:
        raise AssertionError('COM impulse accounting needs investigation: '+repr(closure))
    common_release=max(release,contacts['local_gp']['last_s'],contacts['true_label']['last_s'])
    # Pick the next label boundary so the decomposition does not mix a contact-ending interval.
    free_anchor=float(np.ceil(common_release/6e-6)*6e-6)
    k=int(np.searchsorted(times,free_anchor-1e-14));anchor=float(times[k])
    postmask=times>=anchor;elapsed=times[postmask]-anchor
    ballistic=delta_q[k][None]+elapsed[:,None,None]*delta_v[k][None]
    post_actual=delta_q[postmask]
    additional=post_actual-ballistic
    free_budget=dict(anchor_s=anchor,relative_to='true-label replay',
        body_com_error_at_anchor_mm=delta_q[k]*1000,body_com_velocity_error_at_anchor_m_s=delta_v[k],
        body_ballistic_final_com_error_mm=ballistic[-1]*1000,
        body_actual_final_com_error_mm=post_actual[-1]*1000,
        body_additional_post_separation_com_error_mm=additional[-1]*1000,
        additional_component_fraction_squared_norm=float(np.sum(additional[-1]**2)/max(np.sum(post_actual[-1]**2),1e-30)),
        note='Ballistic and additional vectors can cancel; their squared magnitudes are not additive percentages.')
    checkpoints=[]
    for t in [0,120e-6,300e-6,500e-6,700e-6,release,anchor,1e-3,1.2e-3,1.5e-3,times[-1]]:
        j=int(np.argmin(abs(times-t)))
        checkpoints.append(dict(time_s=float(times[j]),q_mm=float(series['local_gp']['q'][j]),v_m_s=float(series['local_gp']['vel'][j]),
            com_q_mm=series['local_gp']['com_q'][j]*1000,com_v_m_s=series['local_gp']['com_v'][j],
            angle_deg=np.rad2deg(series['local_gp']['angle'][j]),
            cumulative_correction_impulse_error_N_s=dj_corr[j],cumulative_contact_impulse_difference_N_s=dj_contact[j]))
    windows=[]
    cuts=np.unique(np.r_[0,np.arange(.0001,.0019,.0001),times[-1]])
    for a,b in zip(cuts[:-1],cuts[1:]):
        ids=np.flatnonzero((times>=a-1e-14)&(times<=b+1e-14))
        if not len(ids):continue
        ia,ib=ids[0],ids[-1]
        windows.append(dict(start_s=float(a),end_s=float(b),q_start_mm=series['local_gp']['q'][ia],q_end_mm=series['local_gp']['q'][ib],
            q_rms_mm=rms(series['local_gp']['dx'][ids])*1000,
            correction_impulse_error_N_s=dj_corr[ib]-dj_corr[ia],contact_impulse_difference_N_s=dj_contact[ib]-dj_contact[ia],
            final_com_displacement_contribution_from_correction_mm=((times[-1]-times[ib])*(dj_corr[ib]-dj_corr[ia])+dz_corr[ib]-dz_corr[ia]-(times[ib]-times[ia])*dj_corr[ia])/body_mass[:,None]*1000))

    # Verify the integrator and geometric decomposition with analytically known signals.
    tt=np.array([0.,.25,.7,1.]);ff=np.ones((4,2))*np.array([2.,-3.])
    jj,zz=integrals(tt,ff,tt)
    np.testing.assert_allclose(jj,tt[:,None]*ff);np.testing.assert_allclose(zz,.5*tt[:,None]**2*ff)
    shifted=tx.copy();shifted[:,:49]+=[.001,-.002]
    parts,_=modal_error(shifted,tx)
    np.testing.assert_allclose(parts[:,1:],0,atol=1e-25)
    meta=dict(case='S017',frames=len(times),end_s=float(times[-1]),reference_contact=dict(start_s=start,end_s=release),
        contacts=contacts,trajectories=result,force_statistics=force_stats,impulse_closure=closure,free_motion_budget=free_budget,
        checkpoints=checkpoints,windows=windows,body_mass_kg=body_mass,elapsed_s=time.perf_counter()-begun,
        no_new_training=True,new_diagnostic_FEM_runs=int('teacher_table' in folders),autonomous_force_comparison_is_nominal_table_deviation_not_offtrajectory_oracle=True,
        squared_error_fraction_is_not_mechanical_energy=True)
    write(OUT/'metrics.json',meta)
    np.savez_compressed(OUT/'diagnostic_series.npz',times=times,parts=series['local_gp']['parts'],
        q=series['local_gp']['q'],v=series['local_gp']['vel'],com_q=series['local_gp']['com_q'],com_v=series['local_gp']['com_v'],
        delta_q=delta_q,delta_v=delta_v,corr_impulse=dj_corr,contact_impulse=dj_contact,
        corr_displacement=dz_corr/body_mass[None,:,None],contact_displacement=dz_contact/body_mass[None,:,None])
    plot(times,series,forces,d['label_starts'],start,release,force_series,dj_corr,dj_contact,delta_q,iq,body_mass)
    report(meta)
    files=[DATA,CASE/'quality.json',CASE/'reference_n120_projected/projected_trajectory.npz',ONLINE/'online_history.npz',
        RUN/'arms/pilot_local_contact/offline/S017/forces.npz',RUN/'config.json',OUT/'analyze.py']
    files += [p/f for p in folders.values() for f in ('trajectory.npz','otto_gpts_history.csv')]
    write(OUT/'manifest.json',dict(files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}))
    print(json.dumps({k:meta[k] for k in ('trajectories','force_statistics','impulse_closure','free_motion_budget')},
                     ensure_ascii=False,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else x.tolist()))


def plot(times,series,forces,ft,start,release,force_series,djc,djt,dq,iq,mass):
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    colors={'raw':'#909090','true_label':'#228833','local_gp':'#cc6677','teacher_table':'#4477aa'}
    labels={'raw':'Raw n6','true_label':'True-label replay','local_gp':'Autonomous local GP','teacher_table':'GP table from replay history'}
    for name in series:
        axes[0,0].plot(times*1e3,series[name]['q'],label=labels[name],color=colors[name])
        axes[0,1].plot(times*1e3,series[name]['vel'],label=labels[name],color=colors[name])
    axes[1,0].stackplot(times*1e3,series['local_gp']['parts'].T*1e6,
        labels=['Body translation','Small-angle rotation','Remaining deformation'],colors=['#4477aa','#eecc66','#66ccee'])
    for b in (0,1):
        axes[1,1].plot(times*1e3,np.linalg.norm(series['local_gp']['com_v'][:,b],axis=-1),label=f'Body {b+1}')
    for ax,label in zip(axes.ravel(),['Position RMS [mm]','Velocity RMS [m/s]','Squared position error [mm^2]','COM velocity error [m/s]']):
        ax.axvspan(start*1e3,release*1e3,color='.85',alpha=.4)
        ax.axvline(release*1e3,color='.4',ls=':',lw=1)
        ax.set(xlabel='Time [ms]',ylabel=label);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('S017: where autonomous displacement error accumulates')
    fig.savefig(OUT/'error_decomposition.png',dpi=160);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(11,7),layout='constrained')
    for b in (0,1):
        for name,color,label in [('label','#228833','True label'),('teacher_prediction','#4477aa','GP on replay history'),('autonomous_prediction','#cc6677','Autonomous GP')]:
            axes[0,b].plot(ft*1e3,force_series[name]['net'][:,b,0],color=color,label=label,lw=1)
        axes[0,b].set_title(f'Body {b+1}: x resultant of correction')
        for j,(impulse,color,label) in enumerate([(djc,'#cc6677','Correction difference'),(djt,'#4477aa','Contact difference'),(djc+djt,'#222222','Sum')]):
            axes[1,b].plot(times*1e3,impulse[:,b,0]/mass[b],color=color,label=label)
        axes[1,b].set_title(f'Body {b+1}: COM velocity change vs label replay')
    for i,ax in enumerate(axes.ravel()):
        ax.axvspan(start*1e3,release*1e3,color='.85',alpha=.4);ax.axvline(release*1e3,color='.4',ls=':',lw=1)
        ax.set(xlabel='Time [ms]',ylabel='Force [N]' if i<2 else 'Impulse / body mass [m/s]');ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.savefig(OUT/'resultant_impulse.png',dpi=160);plt.close(fig)


def report(m):
    lines=['# S017 位移误差诊断','','数据来自冻结的 v45 实验；没有重训，另运行了一次已保存 GP 预测力表的诊断回放。',
        '位移、速度均与同一 n120 质量投影目标比较；公共网格为 2 us，共 948 帧。',
        f"细参考接触时间：{m['reference_contact']['start_s']*1e3:.6f} 至 {m['reference_contact']['end_s']*1e3:.6f} ms。",'',
        '| 模型 | 阶段 | 位移 RMS mm | 速度 RMS m/s | 平移误差占比 | 转动误差占比 | 剩余形变占比 |',
        '|---|---|---:|---:|---:|---:|---:|']
    for name,r in m['trajectories'].items():
        for phase,p in r['phases'].items():
            f=p['squared_error_fraction'];lines.append(f"| {name} | {phase} | {p['q_rms_mm']:.5f} | {p['v_rms_m_s']:.5f} | {f['translation']:.2%} | {f['linear_rotation']:.2%} | {f['remaining_deformation']:.2%} |")
    lines+=['','占比是节点几何平方误差的正交分解，不是机械能。转动项是小角度刚体模式投影，剩余项含高阶旋转效应。','',
        '| 时间 ms | GP 位移 RMS mm | GP 速度 RMS m/s | 左体质心位置误差 mm (x,y) | 右体质心位置误差 mm (x,y) |',
        '|---:|---:|---:|---|---|']
    for r in m['checkpoints']:
        fmt=lambda x:', '.join(f'{v:.4f}' for v in x)
        lines.append(f"| {r['time_s']*1e3:.4f} | {r['q_mm']:.5f} | {r['v_m_s']:.5f} | {fmt(r['com_q_mm'][0])} | {fmt(r['com_q_mm'][1])} |")
    lines+=['','## 力与动量核对','',
        '用保存的接触合力与修正力分别积分，重建 GP 相对真实标签回放的质心位置和速度差。',
        f"位置闭合 RMS 残差：{m['impulse_closure']['position_vector_rms_mm']:.6g} mm；速度闭合 RMS 残差：{m['impulse_closure']['velocity_vector_rms_m_s']:.6g} m/s。",'',
        '| 力来源 | 阶段 | 相对名义标签力差异 | 左体修正合力 RMS N | 右体修正合力 RMS N | 全系统修正合力 RMS N |',
        '|---|---|---:|---:|---:|---:|']
    for name,phases in m['force_statistics'].items():
        for phase in ('contact','free','all'):
            p=phases[phase];lines.append(f"| {name} | {phase} | {p['nominal_table_relative_l2']:.3%} | {p['body_net_rms_N'][0]:.5f} | {p['body_net_rms_N'][1]:.5f} | {p['total_net_rms_N']:.5f} |")
    lines+=['','自主轨迹已经偏离名义轨迹，其与原标签的差异不称为“偏离状态上的真实力预测误差”。',
        '在线减去正确历史预测的变化，反映反馈与状态偏移共同影响，不能仅凭相关性确认因果。',
        '质心合力积分核对提供独立于内部应力分布的动量证据。',
        '完整数值及自由飞行外推分解见 metrics.json；图见 error_decomposition.png 与 resultant_impulse.png。']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')


if __name__=='__main__':main()
