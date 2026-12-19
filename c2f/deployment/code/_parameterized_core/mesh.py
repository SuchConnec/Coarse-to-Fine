from __future__ import annotations
from pathlib import Path
import numpy as np
import math

def fmt_ids(ids):
    return [''.join(f'{int(n):10d}' for n in ids[i:i+10]) for i in range(0, len(ids), 10)]


def square_to_disk(u, v):
    # Smooth elliptical-grid map; no coincident center nodes.
    return u*np.sqrt(np.maximum(0.0, 1.0-0.5*v*v)), v*np.sqrt(np.maximum(0.0, 1.0-0.5*u*u))


def dimensions(radius, ratio):
    return radius*math.sqrt(ratio), radius/math.sqrt(ratio)


def local_boundary(a, b, angle_deg, count=4096):
    t = np.linspace(0, 2*np.pi, count, endpoint=False)
    x, y = a*np.cos(t), b*np.sin(t)
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    return np.column_stack([c*x-s*y, s*x+c*y])


def center_separation(case, config):
    from scipy.spatial import cKDTree
    r = config['equivalent_radius_m']
    a1, b1 = dimensions(r, case['axis_ratio_1'])
    a2, b2 = dimensions(r, case['axis_ratio_2'])
    left = local_boundary(a1, b1, case['angle_1_deg'])
    right0 = local_boundary(a2, b2, case['angle_2_deg'])
    tree = cKDTree(left)
    lo, hi = 0.05, 0.30
    for _ in range(44):
        mid = 0.5*(lo+hi)
        distance = float(tree.query(right0 + [mid, 0])[0].min())
        if distance < config['initial_gap_m']: lo = mid
        else: hi = mid
    return hi


def body_mesh(n, a, b, angle_deg, cx, start_node, start_element):
    c, s = math.cos(math.radians(angle_deg)), math.sin(math.radians(angle_deg))
    nodes, all_ids = [], []
    grid = np.arange((n+1)*(n+1), dtype=np.int64).reshape(n+1, n+1) + start_node
    uv = np.linspace(-1, 1, n+1)
    xy_by_id = {}
    for j, v in enumerate(uv):
        for i, u in enumerate(uv):
            dx, dy = square_to_disk(u, v)
            x0, y0 = a*dx, b*dy
            x, y = cx+c*x0-s*y0, s*x0+c*y0
            nid = int(grid[j, i]); xy_by_id[nid] = (x, y)
            nodes.append(f'{nid:10d}{x:20.10E}{y:20.10E}{0.0:20.10E}')
            all_ids.append(nid)
    boundary = (grid[0, :].tolist() + grid[1:, -1].tolist() +
                grid[-1, -2::-1].tolist() + grid[-2:0:-1, 0].tolist())
    shells, element_ids, quality = [], [], []
    eid = start_element
    for j in range(n):
        for i in range(n):
            conn = [int(grid[j, i]), int(grid[j, i+1]), int(grid[j+1, i+1]), int(grid[j+1, i])]
            p = np.asarray([xy_by_id[k] for k in conn])
            cross = np.cross(p[(np.arange(4)+1)%4]-p, p[(np.arange(4)+2)%4]-p)
            area = 0.5*abs(np.dot(p[:,0], np.roll(p[:,1],-1))-np.dot(p[:,1],np.roll(p[:,0],-1)))
            lengths = np.linalg.norm(np.roll(p,-1,axis=0)-p, axis=1)
            quality.append((area, lengths.max()/lengths.min(), cross.min()))
            shells.append(f'{eid:10d}'+''.join(f'{k:10d}' for k in conn)); element_ids.append(eid); eid += 1
    q = np.asarray(quality)
    if q[:,0].min() <= 0 or q[:,2].min() <= 0:
        raise ValueError('invalid or inverted Q4 mesh')
    audit = {'nodes': len(nodes), 'elements': len(shells), 'boundary_nodes': len(boundary),
             'min_area_m2': float(q[:,0].min()), 'max_edge_aspect': float(q[:,1].max()),
             'min_corner_cross': float(q[:,2].min())}
    return nodes, shells, all_ids, boundary, element_ids, audit


def starter_deck(root, n, case, config):
    radius = config['equivalent_radius_m']; sep = center_separation(case, config)
    a1,b1 = dimensions(radius,case['axis_ratio_1']); a2,b2 = dimensions(radius,case['axis_ratio_2'])
    left = body_mesh(n,a1,b1,case['angle_1_deg'],-sep/2,1,1)
    right_start = 1+len(left[2]); right_eid = 1+len(left[4])
    right = body_mesh(n,a2,b2,case['angle_2_deg'],sep/2,right_start,right_eid)
    mat=config['material']; half=0.5*case['relative_speed_m_s']; gap=config['contact_gap_m']
    contact_model = config.get('contact_model', 'type7').lower()
    contact_istf = int(config.get('contact_istf', 5))
    contact_stfac = float(config.get('contact_stfac', 0.20))
    contact_icurv = int(config.get('contact_icurv', 0))
    if contact_icurv not in (0, 1, 2, 3):
        raise ValueError(f'unsupported TYPE7 Icurv={contact_icurv}')
    reference_n = config.get('contact_stfac_reference_n')
    if reference_n is not None:
        contact_stfac *= float(reference_n) / n
    lines=['#RADIOSS STARTER','/BEGIN',root,'      2023         0',
      '                  kg                   m                   s','                  kg                   m                   s',
      '/TITLE',f'Filled ellipse collision n={n}, case={case["id"]}',
      '/ANALY','#    N2D3D             IPARITH      ISUB','         0         0         0',
      '/DEF_SHELL','#   ISHELL    ISMSTR    ITHICK     IPLAS   ISTRAIN                        I_SH3N     IDRIL','         0         0         0         0         0         1         0',
      '/IOFLAG','#     IPRI               IGTYP     IOUTP    IOUTYY   IROOTYY     IDROT','         1         0         0         0         0         0',
      '/SPMD','#   DOMDEC     Nproc              Dkword             Nthread','         0         0         0         1',
      '/SHFRA/V4','/MAT/ELAST/1','fixed linear elastic material','#        Init. dens.          Ref. dens.',f'{mat["density_kg_m3"]:20.10E}{0:20.10E}',
      '#                  E                  nu',f'{mat["youngs_modulus_pa"]:20.10E}{mat["poisson_ratio"]:20.10E}','/NODE']
    lines += left[0]+right[0]
    for body,(mesh,pid,gid) in enumerate(((left,1,101),(right,2,102)),1):
        lines += [f'/BCS/{body}',f'body_{body}_planar','#  Tra rot   skew_ID  grnod_ID',f'   001 111         0{gid:10d}',f'/GRNOD/NODE/{gid}',f'body_{body}_all']+fmt_ids(mesh[2])
        lines += [f'/PART/{pid}',f'body_{body}',f'{pid:10d}{1:10d}{0:10d}',f'/SHELL/{pid}']+mesh[1]
    prop=['#   Ishell    Ismstr     Ish3n    Idrill                            P_thick_fail','        12         0        30         0         0',
      '#                 hm                  hf                  hr                  dm                  dn','      0.01      0.01      0.01         0         0',
      '#        N   Istrain               Thick              Ashear              Ithick     Iplas',f'         0         1{mat["thickness_m"]:10.4G}     0.833         0         0']
    lines += ['/PROP/SHELL/1','left_property']+prop+['/PROP/SHELL/2','right_property']+prop
    def interface(i,slave_gid,master_sid,slave,master_part):
        type7_flags = ''.join((
            f'{slave_gid:10d}', f'{master_sid:10d}', f'{contact_istf:10d}',
            f'{0:10d}', f'{0:10d}', f'{"":10s}', f'{0:10d}', f'{0:10d}',
            f'{contact_icurv:10d}', f'{0:10d}',
        ))
        return [f'/INTER/TYPE7/{i}',f'interface_{i}',
          '#  Slav_id   Mast_id      Istf      Ithe      Igap                Ibag      Idel     Icurv      Iadm',type7_flags,
          '#          Fscalegap             Gap_max             Fpenmax','                   0                   0                   0',
          '#              Stmin               Stmax          %mesh_size               dtmin  Irem_gap   Irem_i2','                   0                   0                   0                   0                   0                   0',
          '#              Stfac                Fric              Gapmin              Tstart               Tstop',f'{contact_stfac:20.8E}{config["friction"]:20.8E}{gap:20.8E}{0:20.8E}{0:20.8E}',
          '#      IBC                        Inacti                VisS                VisF              Bumult','       000                             0                   0                   0                   0',
          '#    Ifric    Ifiltr               Xfreq     Iform   sens_ID   fct_IDf             AscaleF   fric_ID','         0         0         0         0         0         0         0         0',
          f'/GRNOD/NODE/{slave_gid}',f'slaves_{i}']+fmt_ids(slave)+[f'/SURF/PART/{master_sid}',f'master_{i}',f'{master_part:10d}']
    if contact_model == 'type7':
        lines += interface(1,201,301,left[3],2)+interface(2,202,302,right[3],1)
    elif contact_model == 'type25':
        # TYPE25 is defined as one symmetric surface-to-surface interface.
        # IPSTIF=0, STFAC_MDT=0 and DTSTIF=0 keep the optional
        # mass/time-step-derived penalty stiffness disabled.
        gap_scale = float(config.get(
            'type25_gap_scale', config['contact_gap_m'] / mat['thickness_m']))
        gap_max = float(config.get('type25_gap_max_m', config['contact_gap_m']))
        inacti = int(config.get('type25_inacti', 1000))
        iedge = int(config.get('type25_iedge', 1))
        lines += [
            '/INTER/TYPE25/1', 'surface_to_surface_contact',
            '# surf_ID1  surf_ID2      Istf      Ithe      Igap   Irem_i2                Idel     Iedge    IPSTIF',
            (f'{301:10d}{302:10d}{contact_istf:10d}{0:10d}{1:10d}{3:10d}'
             f'{"":10s}{1000:10d}{iedge:10d}{0:10d}'),
            '# grnd_IDs                     Gap_scale          %mesh_size           Gap_max_s           Gap_max_m',
            (f'{0:10d}{"":10s}{gap_scale:20.10E}{0.0:20.10E}'
             f'{gap_max:20.10E}{gap_max:20.10E}'),
            '#              Stmin               Stmax     Igap0    Ishape          Edge_angle          STFAC_MDT',
            (f'{0.0:20.10E}{0.0:20.10E}{1000:10d}{1:10d}'
             f'{135.0:20.10E}{0.0:20.10E}'),
            '#              Stfac                Fric           Tpressfit              Tstart               Tstop',
            (f'{contact_stfac:20.10E}{config["friction"]:20.10E}'
             f'{0.0:20.10E}{0.0:20.10E}{0.0:20.10E}'),
            '#      IBC               IVIS2    Inacti                VISs    Ithick                          Pmax',
            (f'{"":7s}{0:1d}{0:1d}{0:1d}{"":10s}{0:10d}{inacti:10d}'
             f'{0.0:20.10E}{1000:10d}{"":10s}{0.0:20.10E}'),
            '#    Ifric    Ifiltr               Xfreq             sens_ID              DTSTIF             fric_ID',
            (f'{0:10d}{0:10d}{0.0:20.10E}{"":10s}{0:10d}'
             f'{0.0:20.10E}{"":10s}{0:10d}'),
            '/SURF/PART/301', 'body_1_contact_surface', f'{1:10d}',
            '/SURF/PART/302', 'body_2_contact_surface', f'{2:10d}',
        ]
    else:
        raise ValueError(f'unsupported contact_model={contact_model!r}')
    for i,(mesh,vx,gid) in enumerate(((left,half,401),(right,-half,402)),1):
        lines += [f'/INIVEL/TRA/{i}',f'body_{i}_initial_velocity','#                 Vx                  Vy                  Vz   Gnod_id   Skew_id',f'{vx:20.8E}{0:20.8E}{0:20.8E}{gid:10d}{0:10d}',f'/GRNOD/NODE/{gid}',f'velocity_nodes_{i}']+fmt_ids(mesh[2])
    lines += ['/END']
    return '\n'.join(lines)+'\n', {'center_separation_m':sep,'actual_gap_target_m':config['initial_gap_m'],'contact_model':contact_model,
                                   'contact_icurv':contact_icurv if contact_model == 'type7' else None,'left':left[5],'right':right[5],
                                   'nodes_total':len(left[2])+len(right[2]),'elements_total':len(left[4])+len(right[4]),
                                   'left_boundary_external':left[3],'right_boundary_external':right[3]}
