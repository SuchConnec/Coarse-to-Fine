"""Six preregistered fresh combinations, conditional on unchanged DEV gates."""
from experiment import *
import rollout


def generate(name):
    guard(1200)
    configure(name)
    geometry = module('v101_existing_eccentric_geometry',old.V90/'code/eccentric_geometry.py')
    geometry.RECORDS = RECORDS
    geometry.physical_dir = physical_dir
    base = old.base
    base.geometry = geometry
    for n in (6,120):
        guard(600)
        folder = physical_dir(name,n)
        if (folder/'metrics.json').exists():
            if not read(folder/'metrics.json')['passed']:
                raise ValueError('Recorded physical failure: '+name)
        else:
            status('fresh_physical',case=name,n=n)
            base.run_physical(name,n)
    guard(1200)
    quality = base.labels(name)
    if not quality['passed']:
        raise ValueError('Fresh true-label replay failed: '+name)
    mass_geometry = module('v101_fresh_static_weights',old.V89/'code/geometry_mass.py')
    material = read(physical_dir(name,120)/'case.json')['material']
    # Existing records use rho_kg_m3; reject unrecognized units instead of guessing.
    density = material.get('rho_kg_m3',material.get('density_kg_m3'))
    if density is None:
        raise ValueError('Unknown material density field: '+str(material))
    weights = mass_geometry.integrate_map(physical_dir(name,120)/'mass_project.dat',
                                         density,material['thickness_m'])
    mass = np.asarray(read(label_dir(name)/'mapping/mapping.json')['mass'])
    np.savez_compressed(ROOT/'geometry'/(name+'.npz'),coarse_mass=mass,weights=weights)


def run(tag):
    if not (ROOT/'selected_candidate.json').exists():
        raise ValueError('Fresh tests cannot precede candidate freeze')
    result = []
    for name in FRESH_RECORDS:
        generate(name)
        baseline = rollout.run(name,'zero')
        candidate = rollout.run(name,tag)
        ratio = {k:candidate['error'][k]/baseline['error'][k]
                 for k in ('q_rms_mm','v_rms_m_s','last_q_rms_mm')}
        passed = candidate['passed'] and all(v<=1.1 for v in ratio.values())
        result.append(dict(case=name,parameters=FRESH_RECORDS[name],v93=baseline,
                           candidate=candidate,ratios=ratio,passed=bool(passed)))
        write(ROOT/'fresh_tests.json',dict(complete=False,cases=result))
        if not passed:
            write(ROOT/'fresh_tests.json',dict(complete=False,stopped_on_acceptance_failure=True,cases=result))
            return dict(passed=False,completed_cases=len(result),reason='Frozen fresh-test gate failed')
    averages = {k:float(np.mean([r['ratios'][k] for r in result])) for k in ('q_rms_mm','v_rms_m_s')}
    passed = all(v<=.95 for v in averages.values())
    write(ROOT/'fresh_tests.json',dict(complete=True,passed=passed,mean_error_ratios=averages,cases=result))
    return dict(passed=passed,completed_cases=len(result),mean_error_ratios=averages)
