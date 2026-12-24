"""Comparison tables, captions, and handoff of the two old and two new replay lanes."""
from fit import ROOT,read,publish,HERE,SHA
from media import PREVIOUS,OUTPUT
from parity import parity
from pathlib import Path
import sys,zipfile,shutil
import plates as p
from PIL import Image
c=read(ROOT/'comparison.json')
L=c['lanes']
w='shared_support'
q='q_um';v='v_mm_s'
order=['raw','old_gp','new_gp','old_pd','new_pd','fine']
names=['原粗 C52','十档 · 仅 GP','E · 仅 GP','十档 · GP＋PD','E · GP＋PD','F16 细参考']
tags=['C52','GP','E','GP_PD','E_PD','F16']
p.OUT=OUTPUT
r=lambda name,field,window=w,s='rms':L[name]['windows'][window][field][s]
def tables():
    p.start('19.75°   /   整档留出','十档模型的速度误差约为 E 组的一半','0.25° 网格移除 19.75° 后剩余 115 档。下表为局部运动 RMS 误差，时间范围与原十档实验一致。')
    rows=[]
    for name,t in zip(names,order):
        rows.append([name]+[p.num(r(t,b,a)) for a in [w,'whole'] for b in (q,v)])
    p.block(['求解路线','共承载位移 μm','共承载速度 mm/s','全程位移 μm','全程速度 mm/s'],rows,[400,325,375,300,344],size=41)
    p.close('comparison','共同承载时，E 组加入 PD 后，速度误差降低 12.4%，位移误差上升 72.8%。','共同承载窗为 68.4–73.4 ms，全程为 0.0–74.0 ms。两版均使用同一 F16、同一原粗与相同 PD 增益。')
    for key,lbl in [(w,'两垫共同承载  ·  68.4–73.4 ms'),('front_touch','前掌初触  ·  63.4–64.3 ms'),('whole','全程  ·  0.0–74.0 ms')]:
        p.start('19.75°   /   运动误差',lbl,'位移单位为 μm，速度单位为 mm/s。箭头给出相对原粗的变化，下降表示改善。')
        rows=[]
        for name,t in zip(names,order):
            row=[name]
            for x,stat in [(q,'rms'),(v,'rms'),(q,'peak'),(v,'peak')]:
                a=r(t,x,key,stat)
                row.append(p.num(a) if t in ('raw','fine') else p.rel(a,r('raw',x,key,stat)))
            rows.append(row)
        p.block(['求解路线','位移 RMS','速度 RMS','位移帧峰值','速度帧峰值'],rows,[334,332,356,348,374],size=36)
        p.close(key,'两套模型的修正路线均通过全部 11 项物理检查。原粗未通过能量残差和前掌间隙检查。',
                '局部运动在足板坐标系下比较。每 20.0 μs 计算一次 56 个共有自由节点的向量 RMS，帧峰值取时窗内最大值。')
    p.start('19.75°   /   误差分解','新旧模型的速度差距主要来自前掌','共同承载窗  ·  两垫各含 28 个自由节点。速度为局部速度 RMS 误差，反力为原生竖向反力 RMS 误差。')
    rows=[]
    for name,t in zip(names,order):
        react=L[t]['windows'][w]['reaction']
        rows.append([name]+[p.num(r(t,v,w,pad)) for pad in ['heel','forefoot']]+[p.num(react[pad]['vertical_rms_error_n']) for pad in ['heel','forefoot']])
    p.block(['求解路线','后掌速度 mm/s','前掌速度 mm/s','后掌反力 N','前掌反力 N'],rows,[400,359,359,313,313],size=40)
    p.close('pads','仅 GP 和加 PD 时，前掌分别贡献了新增速度均方误差的 97.7% 和 94.1%。',
        '相对十档同一路线分解。原生接触反力按 100.0 μs 冲量差计算，不含外加修正力及反馈力。')
    p.start('19.75°   /   输入误差','前掌修正力和 PD 参考轨迹的预测误差都增大','共同承载窗内的离线 RMS 误差。求解完成后才用留出档的反演标签及 F16 轨迹做诊断。')
    rows=[]
    for label,f in [('前掌竖向修正合力（N）',lambda x:x['force']['forefoot']['net_y_N']),
                    ('前掌节点累计冲量（μN·s）',lambda x:x['force']['forefoot']['node_cumulative_mNs']*1000),
                    ('GP 参考位移（μm）',lambda x:x[q]['rms']),('GP 参考速度（mm/s）',lambda x:x[v]['rms'])]:
        a,b=[f(c['prediction_only'][n][w]) for n in ('old','new')]
        rows.append([label,p.num(a),p.num(b),p.num(b/a)+' 倍'])
    p.block(['预测量','十档模型','E 组','误差比值'],rows,[680,345,345,374])
    p.close('inputs','E 组最近的两档距目标各 0.25°，原十档最近的两档分别相距 0.05° 和 0.10°。','两版的训练角度、时间映射和权重规则不同，无法单凭这一档把误差增量归因于角度间距。')
def report():
    x=['# 19.75° 足垫落地 · 整档留出对照','',
       '原十档模型在共同承载、初触和全程的位移与速度 RMS 均更低。保留原十档主演示，E 组用于说明宽角度模型的局限。','',
       '![同档速度和位移](comparison.png)','',
       '[共同承载](shared_support.png) · [前掌初触](front_touch.png) · [全程](whole.png) · [分垫误差](pads.png) · [修正力与参考误差](inputs.png)','',
       '## 试验设计','',
       'E 组由本次任务指定。0° 至 30° 网格保留原有 1°、9°、15°、23°、29° 五个留出角，又在加载任何训练标签前移除 19.75°。115 档内做整档留一，去掉两端点及 18 个缺少同类双侧供体的角度，95 折可评分，51 折有共同承载窗。重新比较 180 组 E 参数和 15 组参考轨迹参数。未重做八组间排名。','',
       '事件预测长度尺度 2.4°，参考轨迹 0.30°，修正力 0.15°。均与上一轮选参相同。事件和参考采用同类 35 档。修正力采用 18.75° 至 20.75° 范围内剔除 19.75° 的八档。按含释放事件的时间映射传输冲量，权重非负，限制最大倍率为 2.0。本档实际最大值为 1.34，未触发上限。原十档最近供体为 19.70° 和 19.85°。','',
       '原十档的训练角为 '+ '、'.join(f'{a:.2f}°' for a in c['old_ten'])+'。新模型先在 100 ms 时域生成预测，原时间轴截取前 74 ms。原粗和细解均复用原记录，F16 两份档案前 74 ms 的 56 个共有自由节点局部位移、速度逐值相同。','',
       '两条新回放复用原 C52 初态、原生求解器回调和步长 0.4 μs，均正常完成。配对名义力每 2.0 μs 更新，逐步核对完全一致。PD 对照使用新模型预测的位移和旧半步速度，更新间隔 0.8 μs，增益 10⁸ s⁻²、2×10⁴ s⁻¹。F16 仅用于离线检验。C52、F16 分别有 52 和 26,624 个单元。运动记录间隔分别为 0.4 和 20.0 μs。F16 实际步长 235.7–244.5 ns。按原生旧半步 t−Δt/2 对齐速度，扣除足板刚体运动，按节点二维向量求均方后对时间做梯形积分。','',
       '## 如何理解差异','',
       '仅 GP 时，E 组前掌局部速度误差升至 222.3 mm/s，后掌为 74.6 mm/s。前掌占新增速度均方误差的 97.7%。前掌节点累计冲量 RMS 误差增长到约 7.8 倍。加入 PD 后 E 组的速度误差有所降低，但参考位移预测误差已达 43.0 μm，闭环位移误差也高于仅 GP。','',
       'E＋PD 的前掌原生反力误差为 140.9 N，比十档加 PD 的 228.2 N 低，但仍远高于原粗的 5.0 N。该项不包括外加修正力。','',
       '已在回放封存后复核原留一档的初触、共同承载两窗力与冲量评分。精度记录见 [comparison.json](comparison.json) 及 [parity.json](parity.json)。本次比较精度，未重测纯计算速度。','']
    lines=['19.75° 足垫落地。各路都覆盖 0.0–74.0 ms，实际位移、固定视窗，物理取帧间隔 0.4 ms，25 帧/秒。青色为后掌，橙色为前掌。共同承载窗为 68.4–73.4 ms。','']
    for t,n,k in zip(tags,names,order):
        fn='PADTHR_19p75deg_'+t+'.gif'
        x.append(f'- [{n}](a19p75/{fn})')
        lines.extend([fn,f'19.75° 足垫落地 · {n}',('采用 115 档整档留出的 E 组。' if k.startswith('new') else '采用原十档整档留出模型。' if k.startswith('old') else '')+
                      (f'共同承载时，局部位移 RMS 误差为 {r(k,q):.1f} μm，速度 RMS 误差为 {r(k,v):.1f} mm/s。' if k!='fine' else '归档 F16 作为评分真值。动画保留全部边界节点，内部网格每四条线显示一条。'),''])
    (OUTPUT/'results.md').write_text('\n'.join(x),encoding='utf8')
    (OUTPUT/'captions.txt').write_text('\n'.join(lines),encoding='utf-8-sig')
if __name__=='__main__':
    publish(OUTPUT/'parity.json',parity())
    tables();report()
    for src in [ROOT/'comparison.json',ROOT/'selection.json',ROOT/'new/prediction_lock.json',ROOT/'new/rollout.json']:
        dest=OUTPUT/src.name
        if not dest.exists():shutil.copy2(src,dest)
        assert SHA(src)==SHA(dest)
    assert len(list(OUTPUT.glob('*.png')))==6 and len(list(OUTPUT.rglob('*.gif')))==6
    for f in OUTPUT.glob('*.png'):
        with Image.open(f) as img: assert img.size==(1920,1080)
    dest=ROOT/'19p75_E_vs_ten.zip'
    with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(OUTPUT.rglob('*')):
            if f.is_file():z.write(f,f.relative_to(OUTPUT).as_posix())
    with zipfile.ZipFile(dest) as z:assert z.testzip() is None
    print('verified',dest,dest.stat().st_size,SHA(dest))
