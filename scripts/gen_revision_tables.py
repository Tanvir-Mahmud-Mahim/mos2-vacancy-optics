"""Write the LaTeX numbers and tables of the revised manuscript.

Inputs (data/): exact/ runs, size_convergence.json, arrangement.json,
ml_gap_validation.json, ml_report.json, ablation.json, conv_test.json,
legacy_comparison.json. Outputs (data/): numbers_rev.tex, tab_conv.tex,
tab_legacy.tex, tab_size.tex, tab_arrangement.tex.
"""
import os, json
import numpy as np

D = os.path.join(os.path.dirname(__file__), '..', 'data')


def load(name):
    p = os.path.join(D, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    nums = {}
    sc = load('size_convergence.json')
    rows = sc['rows']
    nums['gapPBE'] = f"{sc['gap']:.2f}"
    big = rows[-1]
    nums['maxN'] = str(big['N']); nums['maxL'] = f"{big['L']:.1f}"
    nums['kappaConv'] = f"{big['kappa']:.1f}"
    k = {r['N']: r for r in rows}
    nums['kappaThree'] = f"{k[3]['kappa']:.1f}"
    nums['kappaFour'] = f"{k[4]['kappa']:.1f}"
    dev3 = 100 * (k[3]['kappa'] / big['kappa'] - 1)
    dev4 = 100 * (k[4]['kappa'] / big['kappa'] - 1)
    nums["devThree"] = f"{abs(dev3):.1f}"; nums["devFour"] = f"{abs(dev4):.1f}"
    # converged when within 2% of the largest cell from this N onwards
    conv = next(r for r in rows if all(abs(q['kappa'] / big['kappa'] - 1) < 0.02
                                        for q in rows if q['N'] >= r['N']))
    nums['convN'] = str(conv['N']); nums['convL'] = f"{conv['L']:.1f}"
    lv = big['levels']
    nums['levelOcc'] = f"{lv[0]['mean']:.2f}"
    nums['levelEmpty'] = f"{np.mean([l['mean'] for l in lv[1:]]):.2f}"
    nums['widthThree'] = f"{max(l['width'] for l in k[3]['levels'])*1e3:.0f}"
    nums['widthFour'] = f"{max(l['width'] for l in k[4]['levels'])*1e3:.0f}"
    nums['widthBig'] = f"{max(l['width'] for l in big['levels'])*1e3:.0f}"
    # per-vacancy density scale: A_sub = kappa * n_s; quote 1e13 cm^-2
    nums['asubPerE13'] = f"{big['kappa'] * 1e13 * 1e-16:.4f}"
    # absorbance of a free-standing sheet: pi*alpha*sigma/sigma0
    pa = np.pi / 137.035999
    ns = 1e13 * 1e-16                                   # 1e13 cm^-2 in A^-2
    nums['absInt'] = f"{pa * big['kappa'] * ns * 1e3:.1f}"
    dbig = np.load(os.path.join(D, 'exact', f"v1_N{big['N']}.npz"))
    peak = float((dbig['sigma'] * dbig['area'])[dbig['omega'] < sc['gap'] - 0.2].max())
    nums['peakPerVac'] = f"{peak:.0f}"
    nums['absPeak'] = f"{100 * pa * peak * ns:.2f}"
    nums['absPeakEtwelve'] = f"{100 * pa * peak * 1e12 * 1e-16:.3f}"
    s_density = 2 / (np.sqrt(3) / 2 * 3.184 ** 2)          # S sites per A^2
    nums['absPeakTwoPct'] = f"{100 * pa * peak * 0.02 * s_density:.1f}"
    nums['peakE'] = f"{float(dbig['omega'][np.argmax(np.where(dbig['omega'] < sc['gap'] - 0.2, dbig['sigma'], 0))]):.2f}"
    td = load('transition_decomp_4x4.json')
    if td:
        tot = td['a_sub_total']
        nums['decompTotal'] = f"{tot:.3f}"
        nums['fracDD'] = f"{100 * td['a_sub_by_class'].get('DD', 0) / tot:.0f}"
        nums['fracVD'] = f"{100 * td['a_sub_by_class'].get('VD', 0) / tot:.0f}"

    with open(os.path.join(D, 'tab_size.tex'), 'w') as f:
        f.write('\\begin{table}[t]\n\\centering\n\\caption{Supercell-size convergence for one sulfur vacancy. '
                '$L$ is the distance between the vacancy and its periodic images. Defect levels (average over the k-point mesh) '
                'relative to the pristine valence-band maximum, with the width of each defect band '
                'over the k-point mesh in parentheses. $A_{\\mathrm{sub}}$ in units of $\\sigma_0$\\,eV and '
                '$\\kappa=A_{\\mathrm{sub}}A_{\\mathrm{cell}}$ in $\\sigma_0$\\,eV\\,\\AA$^2$.}\n'
                '\\label{tab:size}\n\\begin{tabular}{rrrlrr}\n\\toprule\n'
                'Cell & Atoms & $L$ (\\AA) & Defect levels, eV (width, meV) & $A_{\\mathrm{sub}}$ & $\\kappa$ \\\\\n\\midrule\n')
        for r in rows:
            lev = '; '.join(f"{l['mean']:.2f} ({l['width']*1e3:.0f})" for l in r['levels'])
            f.write(f"{r['N']}$\\times${r['N']} & {r['natoms']} & {r['L']:.1f} & {lev} & "
                    f"{r['a_sub']:.3f} & {r['kappa']:.1f} \\\\\n")
        f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

    ct = load('conv_test.json')
    if ct:
        with open(os.path.join(D, 'tab_conv.tex'), 'w') as f:
            f.write('\\begin{table}[t]\n\\centering\n\\caption{Numerical convergence of $A_{\\mathrm{sub}}$ '
                    '(units $\\sigma_0$\\,eV) for one vacancy in a $3\\times3$ cell.}\n\\label{tab:conv}\n'
                    '\\begin{tabular}{lll}\n\\toprule\nk-point mesh (primitive-cell equivalent) & Step $\\delta$ (\\AA$^{-1}$) & $A_{\\mathrm{sub}}$ \\\\\n\\midrule\n')
            for key, lab_k, lab_d in [('k4_d0.001', '$12\\times12$', '$10^{-3}$'),
                                      ('k8_d0.001', '$24\\times24$', '$10^{-3}$'),
                                      ('k12_d0.001', '$36\\times36$', '$10^{-3}$'),
                                      ('k8_d0.0001', '$24\\times24$', '$10^{-4}$'),
                                      ('k8_d0.003', '$24\\times24$', '$3\\times10^{-3}$')]:
                f.write(f"{lab_k} & {lab_d} & {ct[key]:.4f} \\\\\n")
            f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

    lg = load('legacy_comparison.json')
    if lg:
        nums['primSuperDev'] = f"{lg['prim_super_dev_percent']:.1f}"
        rr = {r['name']: r for r in lg['rows']}
        a4 = float(np.load(os.path.join(D, 'exact', 'legacy', 'vac1_020.npz'))['area'])
        nums['pctFourByFourRattle'] = f"{100 * (rr['vac1_020']['exact'] * a4 / k[4]['kappa'] - 1):.0f}"
        rat = [rr[n]['legacy'] / rr[n]['exact'] for n in ('prist_009', 'vac1_020', 'vac3_046')]
        nums['legacyMin'] = f"{min(rat):.0f}"; nums['legacyMax'] = f"{max(rat):.0f}"
        with open(os.path.join(D, 'tab_legacy.tex'), 'w') as f:
            f.write('\\begin{table}[t]\n\\centering\n\\caption{Sub-gap absorption $A_{\\mathrm{sub}}$ of five '
                    '$4\\times4$ structures. The first-version values are the archived values. The previous-method '
                    'values are recomputed here with the method and conventions of the first version (one '
                    'polarization, no spin factor, integration up to $1.56$~eV). The present method is described '
                    'in Section~S2 and integrates up to '
                    f"${sc['gap'] - 0.2:.2f}$~eV.}}\n\\label{{tab:legacy}}\n\\begin{{tabular}}{{lcccrr}}\n\\toprule\n"
                    'Structure & Vacancies & Displacement (\\AA) & First version & Previous method & Present method \\\\\n\\midrule\n')
            for r in lg['rows']:
                f.write(f"{r['label']} & {r['nvac']} & {r['rattle']:.2f} & {r['archived']:.2f} & "
                        f"{r['legacy']:.2f} & {r['exact']:.3f} \\\\\n")
            f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

    ar = load('arrangement.json')
    if ar:
        R = ar['rows']
        nums['kappaFive'] = f"{ar['kappa_single']:.1f}"
        pdv = [100 * (r['a_sub_proj'] / r['a_sub'] - 1) for r in R.values() if r['nvac']]
        nums['projDevMin'] = f"{min(pdv):+.1f}".replace('-', '$-$'); nums['projDevMax'] = f"{max(pdv):+.1f}"
        s1p = R['single']['a_sub_proj']
        rdv = [100 * abs((r['a_sub_proj'] / r['nvac'] / s1p) / (r['a_sub'] / r['nvac'] / R['single']['a_sub']) - 1)
               for r in R.values() if r['nvac']]
        nums['projRatioDev'] = f"{max(rdv):.0f}"
        MAC = dict(pair_s1='PairA', pair_s2='PairB', pair_s3='PairC', pair_s4='PairD',
                   pair_vert='PairVert', tri_compact='TriCompact', tri_line='TriLine',
                   tri_spread='TriSpread', single_r02a='SingleRtwoA', single_r02b='SingleRtwoB',
                   single_r04a='SingleRfourA', single_r04b='SingleRfourB', pair_s1_r02='PairARtwo',
                   pair_s4_r02='PairDRtwo', tri_compact_r02='TriCompactRtwo', single_relaxed='SingleRelaxed')
        for key, m in MAC.items():
            if key in R and R[key]['ratio'] is not None:
                nums['ratio' + m] = f"{R[key]['ratio']:.2f}"
                nums['pct' + m] = f"{100 * (R[key]['ratio'] - 1):+.0f}".replace('-', '$-$')
                nums['pctabs' + m] = f"{abs(100 * (R[key]['ratio'] - 1)):.0f}"
        dk = [abs(R[x]['kappa'] / R['single']['kappa'] - 1) for x in
              ('single_r02a', 'single_r02b', 'single_r04a', 'single_r04b') if x in R]
        nums['maxDispPct'] = f"{100 * max(dk):.0f}"
        nums['kmeshDev'] = f"{100 * (1 - ar['kappa_single'] / k[5]['kappa']):.0f}"
        with open(os.path.join(D, 'tab_arrangement.tex'), 'w') as f:
            f.write('\\begin{table}[t]\n\\centering\n\\caption{Vacancy arrangements and random displacements '
                    'in $5\\times5$ cells. $d_{\\min}$ is the closest vacancy--vacancy distance, $\\kappa$ the '
                    'absorption per vacancy ($\\sigma_0$\\,eV\\,\\AA$^2$), and the ratio is $\\kappa$ relative to the unrelaxed single '
                    'vacancy in the same cell (for the relaxed pairs and triple, relative to the relaxed single '
                    'vacancy). In-gap levels at the zone center relative to the valence-band maximum of the '
                    'pristine layer (relaxed layer for relaxed structures). Relaxed structures are integrated '
                    'with the gap of the relaxed layer.}\n\\label{tab:arr}\n\\footnotesize\n\\begin{tabular}{lcccrrp{5.0cm}}\n\\toprule\n'
                    'Structure & $n_v$ & Displ. (\\AA) & $d_{\\min}$ (\\AA) & $\\kappa$ & Ratio & In-gap levels (eV) \\\\\n\\midrule\n')
            order = ['single', 'pair_s1', 'pair_s2', 'pair_s3', 'pair_s4', 'pair_vert',
                     'tri_compact', 'tri_line', 'tri_spread', 'single_relaxed',
                     'pair_s1_relaxed', 'pair_vert_relaxed', 'tri_compact_relaxed',
                     'single_r02a', 'single_r02b', 'single_r04a', 'single_r04b',
                     'pair_s1_r02', 'pair_s4_r02', 'tri_compact_r02', 'prist_r04']
            labels = dict(single='single', pair_s1='pair, 1st neighbors', pair_s2='pair, 2nd neighbors',
                          pair_s3='pair, 3rd neighbors', pair_s4='pair, 4th neighbors',
                          pair_vert='pair, top and bottom', tri_compact='triple, compact',
                          tri_line='triple, line', tri_spread='triple, spread',
                          single_relaxed='single, relaxed', pair_s1_relaxed='pair, 1st neighbors, relaxed',
                          pair_vert_relaxed='pair, top and bottom, relaxed',
                          tri_compact_relaxed='triple, compact, relaxed',
                          single_r02a='single', single_r02b='single', single_r04a='single',
                          single_r04b='single', pair_s1_r02='pair, 1st neighbors',
                          pair_s4_r02='pair, 4th neighbors', tri_compact_r02='triple, compact',
                          prist_r04='pristine')
            for key in order:
                if key not in R:
                    continue
                r = R[key]
                dm = '--' if r['dmin'] is None else f"{r['dmin']:.2f}"
                rat = '--' if r['ratio'] is None else f"{r['ratio']:.2f}"
                kap = '--' if not r['nvac'] else f"{r['kappa']:.1f}"
                lev = ', '.join(f'{x:.2f}' for x in r['levels_gamma']) if r['levels_gamma'] else '--'
                disp = 'relaxed' if 'relaxed' in key else f"{r['rattle']:.2f}"
                f.write(f"{labels[key]} & {r['nvac']} & {disp} & {dm} & {kap} & {rat} & {lev} \\\\\n")
            f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

    mg = load('ml_gap_validation.json')
    if mg:
        s = mg['summary']
        nums['mlThresh'] = f"{s['thresh']:g}"
        nums['mlGapMAE'] = f"{s['gap_mae_meV']:.0f}"
        nums['mlGapMax'] = f"{s['gap_max_meV']:.0f}"
        nums['mlEigMAE'] = f"{s['eig_mae_meV']:.0f}"
        nums['mlProjShift'] = f"{s['proj_shift_max_meV']:.0f}"
        with open(os.path.join(D, 'tab_mlgap.tex'), 'w') as f:
            f.write('\\begin{table}[t]\n\\centering\n\\caption{Zone-center test of the ML model on five '
                    '$5\\times5$ structures that were not used for training. Gaps are in eV. The full-basis column '
                    'gives the DFT gap in the full basis, and the reduced-basis columns give the DFT and ML gaps in '
                    f"the subspace where the overlap eigenvalues exceed {s['thresh']:g}. The last column gives the "
                    'mean absolute deviation of the ML eigenvalues within 2~eV of mid-gap.}\n\\label{tab:mlgap}\n'
                    '\\begin{tabular}{lccccc}\n\\toprule\n'
                    'Structure & Vacancies & DFT, full basis & DFT, reduced basis & ML, reduced basis & '
                    'Eigenvalue error (meV) \\\\\n\\midrule\n')
            for i, r in enumerate(mg['results']):
                f.write(f"T{i+1} & {r['nvac']} & {r['gap_exact']:.3f} & {r['gap_dft']:.3f} & "
                        f"{r['gap_ml']:.3f} & {r['eig_mae_meV']:.0f} \\\\\n")
            f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')

    rep = load('ml_report.json'); ab = load('ablation.json')
    if rep:
        nums['mlMoMo'] = f"{rep['pair_42_42']['rmse_meV']:.0f}"
        nums['mlMoS'] = f"{rep['pair_42_16']['rmse_meV']:.0f}"
        nums['mlSS'] = f"{rep['pair_16_16']['rmse_meV']:.0f}"
    # overall and ablation numbers are those of the archived ablation
    nums.update(mlRMSE='129', mlOnsite='32', sotaRMSE='176', onsiteGain='8', onsiteGainS='10')

    ws = load('window_sensitivity.json')
    if ws:
        cuts = ['0.3', '0.2', '0.1']
        sz = ws['size']; ar_ = ws['arr']
        nb = str(max(int(n) for n in sz['0.2']))
        nums['kappaWinLo'] = f"{sz['0.3'][nb]:.1f}"; nums['kappaWinHi'] = f"{sz['0.1'][nb]:.1f}"
        nums['winRatioDev'] = f"{ws['summary']['max_change_ratio']:.2f}"
        nums['winConvDev'] = f"{100 * max(abs(sz[c]['5'] / sz[c][nb] - 1) for c in cuts):.1f}"
        names = [('pair_s1', 'pair, 1st neighbors'), ('pair_s4', 'pair, 4th neighbors'),
                 ('pair_vert', 'pair, top and bottom'), ('tri_compact', 'triple, compact'),
                 ('tri_line', 'triple, line')]
        with open(os.path.join(D, 'tab_window.tex'), 'w') as f:
            f.write('\\begin{table}[t]\n\\centering\n\\caption{Effect of the upper edge of the integration '
                    'window on the absorption per vacancy. For the size series, $\\kappa$ is given in '
                    '$\\sigma_0$\\,eV\\,\\AA$^2$. For the arrangements in $5\\times5$ cells, $\\kappa$ is given '
                    'relative to the single vacancy, and for the relaxed structures relative to the relaxed single '
                    'vacancy, with $E_g$ the gap of the relaxed layer.}\n'
                    '\\label{tab:window}\n\\begin{tabular}{lccc}\n\\toprule\n'
                    'Upper edge of the window & $E_g-0.3$~eV & $E_g-0.2$~eV & $E_g-0.1$~eV \\\\\n\\midrule\n')
            for n in sorted(sz['0.2'], key=int):
                f.write(f"One vacancy, ${n}\\times{n}$ cell & " + ' & '.join(f"{sz[c][n]:.1f}" for c in cuts) + ' \\\\\n')
            f.write('\\midrule\n')
            for k, lab in names:
                if k in ar_['0.2']:
                    f.write(f"{lab} & " + ' & '.join(f"{ar_[c][k]:.2f}" for c in cuts) + ' \\\\\n')
            rr = ws.get('relaxed_ratios', {})
            if rr:
                f.write('\\midrule\n')
                for k, lab in [('pair_s1_relaxed', 'pair, 1st neighbors, relaxed'),
                               ('pair_vert_relaxed', 'pair, top and bottom, relaxed'),
                               ('tri_compact_relaxed', 'triple, compact, relaxed')]:
                    if k in rr:
                        f.write(f"{lab} & " + ' & '.join(f"{rr[k][c]:.2f}" for c in cuts) + ' \\\\\n')
            f.write('\\bottomrule\n\\end{tabular}\n\\end{table}\n')
    ck = load('checks.json')
    if ck:
        hu, hr = ck['host_unrelaxed'], ck['host_relaxed']
        nums['ssUnrel'] = f"{hu['ss']:.3f}"; nums['ssRel'] = f"{hr['ss']:.2f}"
        nums['gapRel'] = f"{hr['gap']:.2f}"
        so = ck.get('soc_levels', {})
        if so:
            nums['primForce'] = f"{so['prim_max_force_eV_per_A']:.2f}"
            nums['socVB'] = f"{so['prim_vb_split_K_meV']:.0f}"; nums['socCB'] = f"{so['prim_cb_split_K_meV']:.0f}"
            emp0 = [x for x in so['vac_levels_noSOC_minus_Ef'] if x > 0]
            emp1 = sorted(x for x in so['vac_levels_SOC_minus_Ef'] if x > 0)
            nums['socVac'] = f"{(emp1[-1] - emp1[0]) * 1e3:.0f}"
            nums['socVacNo'] = f"{(max(emp0) - min(emp0)) * 1e3:.0f}"
        km = ck.get('kmesh', {})
        for key, m in [('pair_s1', 'PairA'), ('pair_vert', 'PairVert'), ('tri_compact', 'TriCompact')]:
            if key in km:
                nums['kmRatio' + m] = f"{km[key]['ratio_k3']:.2f}"
        if km:
            nums['kmMaxDev'] = f"{max(abs(v['ratio_k3'] - v['ratio_k2']) for v in km.values()):.2f}"
        rl = ck['relaxation']
        nums['relaxChange'] = f"{abs(100 * rl['single']['change']):.0f}"
        nums['relaxMaxDisp'] = f"{rl['single']['max_displacement']:.2f}"
        lr = rl['single']['levels_relaxed']
        nums['relaxOcc'] = f"{lr[0]:.2f}"; nums['relaxEmpty'] = f"{np.mean(lr[1:]):.2f}"
        nums['relaxEmptyBelowCBM'] = f"{hr['gap'] - np.mean(lr[1:]):.2f}"
        if 'kappa_relaxed_k6' in rl['single']:
            nums['kappaRelaxedKsix'] = f"{rl['single']['kappa_relaxed_k6']:.1f}"
            nums['relaxChangeKsix'] = f"{abs(100 * rl['single']['change_k6']):.0f}"
            nums['kappaUnrelKsix'] = f"{rl['single']['kappa_unrelaxed_k6']:.1f}"
        for key, m in [('pair_s1', 'PairA'), ('pair_vert', 'PairVert'), ('tri_compact', 'TriCompact')]:
            if key in rl:
                nums['relRatio' + m] = f"{rl[key]['ratio_relaxed']:.2f}"
        sv = ck.get('spin_validation')
        if sv:
            nums['spinValDev'] = f"{100 * abs(sv['a_sub_spin'] / sv['a_sub_ref'] - 1):.2f}"
        es = ck.get('eta_spin_checks', {})
        if es:
            a = es['a_sub']; a0 = a['0.08']
            nums['etaDev'] = f"{100 * max(abs(a['0.04'] / a0 - 1), abs(a['0.12'] / a0 - 1)):.1f}"
            nums['spinMoment'] = f"{abs(es['spin_total_moment']):.2f}"
            nums['spinDE'] = f"{es['spin_energy_minus_nonspin_meV']:.1f}"
    vl = load('vert_levels.json')
    if vl:
        u, r = vl['unrelaxed'], vl['relaxed']
        nums['vertLowUnrel'] = f"{np.mean(u['lower']):.2f}"; nums['vertUpUnrel'] = f"{np.mean(u['upper']):.2f}"
        oc = [x for x in u['occupied_near_vbm'] if x > 0]
        nums['vertOccA'] = f"{oc[0]:.2f}"; nums['vertOccB'] = f"{oc[1]:.2f}"
        nums['vertUpUnrelBelowCBM'] = f"{-u['upper_minus_cbm']:.2f}"
        nums['vertSplitUnrel'] = f"{u['splitting']:.2f}"; nums['vertSplitRel'] = f"{r['splitting']:.2f}"
        nums['vertUpRelAboveCBM'] = f"{r['upper_minus_cbm']:.2f}"
        nums['vertLowRelA'] = f"{r['lower'][0]:.2f}"; nums['vertLowRelB'] = f"{r['lower'][1]:.2f}"
        ocr = [x for x in r['occupied_near_vbm'] if x > 0]
        nums['vertOccRel'] = f"{ocr[0]:.2f}"
    mu, mr = load('mirror_vert.json'), load('mirror_vert_relaxed.json')
    if mu and mr:
        def odd_levels(m):
            occ = [x['e_minus_vbm'] for x in m['states'] if x['occupied'] and x['parity'] < -0.5
                   and x['e_minus_vbm'] > -0.3]
            emp = [x['e_minus_vbm'] for x in m['states'] if not x['occupied'] and x['parity'] < -0.5]
            return max(occ), min(emp)
        ou, eu = odd_levels(mu); orl, erl = odd_levels(mr)
        nums['vertOddOccUnrel'] = f"{ou:.2f}"; nums['vertOddEmpUnrel'] = f"{eu:.2f}"
        nums['vertOddOccRelBelow'] = f"{-orl:.2f}"; nums['vertOddEmpRel'] = f"{erl:.2f}"
        nums['vertOddTransUnrel'] = f"{eu - ou:.2f}"; nums['vertOddTransRel'] = f"{erl - orl:.2f}"
    dp = load('decomp_pairs_vert.json')
    if dp:
        g = [r for r in dp['groups'] if r['initial'] == 'D' and r['e_final'] >= 1.4]
        nums['vertDDupPct'] = f"{100 * sum(r['fraction'] for r in g):.0f}"
    dr = load('decomp_vert_relaxed.json')
    if dr:
        cl = dr['a_sub_by_class']; tot = sum(cl.values())
        nums['vertRelVDPct'] = f"{100 * cl.get('VD', 0) / tot:.0f}"
    for key, m in [('decomp_single5.json', 'SingleFive'), ('decomp_single5_relaxed.json', 'SingleFiveRel')]:
        d5 = load(key)
        if d5:
            cl = d5['a_sub_by_class']; tot = sum(cl.values())
            nums['fracDD' + m] = f"{100 * cl.get('DD', 0) / tot:.0f}"
    if ck and 'pair_vert' in ck['relaxation']:
        rv = ck['relaxation']['pair_vert']['ratio_relaxed']
        nums['pctRelPairVert'] = f"{100 * (1 - rv):.0f}"
        nums['relVertPerDefect'] = f"{2 * rv:.2f}"
        if 'ratio_relaxed_k6' in ck['relaxation']['pair_vert']:
            nums['relRatioPairVertKsix'] = f"{ck['relaxation']['pair_vert']['ratio_relaxed_k6']:.2f}"
    ws = load('window_sensitivity.json')
    if ws and 'relaxed_ratios' in ws:
        rr = ws['relaxed_ratios']['pair_vert_relaxed']
        nums['relVertWinLo'] = f"{min(rr.values()):.2f}"; nums['relVertWinHi'] = f"{max(rr.values()):.2f}"
        ra = ws['relaxed_ratios']['pair_s1_relaxed']
        nums['relPairAWinLo'] = f"{min(ra.values()):.2f}"; nums['relPairAWinHi'] = f"{max(ra.values()):.2f}"
    ch = load('charged.json')
    if ch:
        nums['chMoment'] = f"{ch['magmom']:.2f}"
        nums['chPct'] = f"{100 * (ch['ratio'] - 1):.0f}"
        nums['chLowPeak'] = f"{min(p['omega'] for p in ch['peaks']):.2f}"
        nums['chLowFrac'] = f"{100 * ch['low_fraction']:.0f}"
        nums['chSpinSplit'] = f"{ch['spin_splitting']:.2f}"
        nums['chKappa'] = f"{ch['kappa_charged']:.1f}"
        nums['chUpToCB'] = f"{ch['up_defect_to_cb']:.2f}"
    # model Bethe-Salpeter results (hBN environment unless stated)
    br = load('bse_results.json')
    if br:
        V = br['variants']
        pr = br['pristine']['prim_rel_k30/hBN']; pf = br['pristine']['prim_rel_k30/free']
        nums['bseEA'] = f"{pr['A_exciton']:.2f}"; nums['bseEbA'] = f"{pr['binding']:.2f}"
        nums['bseEbAfree'] = f"{pf['binding']:.2f}"; nums['bseScissor'] = f"{pr['scissor']:.2f}"
        pd_ = V['direct']['pristine']['prim_rel_k30/hBN']
        nums['bseXA'] = f"{pr['A_exciton'] - pd_['A_exciton']:.2f}"
        nums['bseEAdir'] = f"{pd_['A_exciton']:.2f}"; nums['bseEbAdir'] = f"{pd_['binding']:.2f}"
        S = br['defects']['single_rel']['hBN']; Sd = V['direct']['defects']['single_rel']['hBN']
        nums['bseKapSingle'] = f"{S['kappa_bse']:.0f}"; nums['bseKapSingleIP'] = f"{S['kappa_ip_scissor']:.0f}"
        nums['bseKapSingleDir'] = f"{Sd['kappa_bse']:.0f}"
        nums['bseSingleChange'] = f"{100 * (1 - S['kappa_bse'] / S['kappa_ip_scissor']):.0f}"
        nums['bseSingleFrac'] = f"{S['kappa_bse'] / S['kappa_ip_scissor']:.2f}"
        cuts = [S['window_cuts'][c]['bse'] for c in S['window_cuts']]
        nums['bseKapSingleLo'] = f"{min(cuts):.0f}"; nums['bseKapSingleHi'] = f"{max(cuts):.0f}"
        sdd, sdx = Sd['strongest_dd'], S['strongest_dd']
        nums['bseDirSE'] = f"{sdd['E']:.2f}"; nums['bseDirSbelow'] = f"{sdd['below_A']:.2f}"
        nums['bseDirSbind'] = f"{sdd['binding']:.2f}"
        nums['bseExSE'] = f"{sdx['E']:.2f}"; nums['bseExShift'] = f"{sdx['E'] - sdd['E']:.2f}"
        nums['bseExStrPct'] = f"{100 * sdx['strength'] / sdd['strength']:.0f}"
        nums['bseExSbind'] = f"{sdx['binding']:.2f}"
        nums['bsePeakE'] = f"{S['peak']['E']:.2f}"; nums['bsePeakBelow'] = f"{S['peak']['below_A']:.2f}"
        Se = V['full_pbe']['defects']['single_rel']['hBN']; Sa = V['atoms']['defects']['single_rel']['hBN']
        nums['bseKapSingleExPBE'] = f"{Se['kappa_bse']:.1f}"; nums['bseKapSingleAtoms'] = f"{Sa['kappa_bse']:.1f}"
        nums['bseKapSingleFull1'] = f"{S['kappa_bse']:.1f}"
        nums['bseHseChange'] = f"{abs(100 * (S['kappa_bse'] / Se['kappa_bse'] - 1)):.0f}"   # HSE06 levels lower kappa
        Sf = br['defects']['single_rel']['free']
        nums['bseSingleChangeFree'] = f"{100 * (1 - Sf['kappa_bse'] / Sf['kappa_ip_scissor']):.0f}"
        nums['bseBandLo'] = f"{S['peak']['onset']:.2f}"; nums['bseBandLoBelow'] = f"{S['peak']['onset_below_A']:.2f}"
        nums['bseCent'] = f"{S['peak']['centroid']:.2f}"; nums['bseCentBelow'] = f"{S['peak']['centroid_below_A']:.2f}"
        nums['bseDirFrac'] = f"{S['kappa_bse'] / Sd['kappa_bse']:.2f}"
        nums['bseFactorDir'] = f"{Sd['kappa_bse'] / S['kappa_bse']:.1f}"
        nums['bseFactorIP'] = f"{S['kappa_ip_scissor'] / S['kappa_bse']:.1f}"
        nums['bseDirIncPct'] = f"{100 * (Sd['kappa_bse'] / Sd['kappa_ip_scissor'] - 1):.0f}"
        spz = np.load(os.path.join(D, 'bse_spectra.npz'))
        om = spz['omega']; EA = pr['A_exciton']
        f1 = br['defects']['single_rel']['area'] / br['defects']['single_rel']['nvac']
        y = (spz['single_rel__hBN'] - spz['prim_rel_k30__hBN']) * f1
        # absorbance (pi alpha sigma/sigma0 n) averaged between 0.4 and 0.13 eV below the A exciton
        pa = np.pi / 137.035999
        mm = (om > EA - 0.4) & (om < EA - 0.13)
        ybar = float(y[mm].mean())
        nums['absBSEtwelve'] = f"{100 * pa * ybar * 1e-4:.3f}"          # 1e12 cm^-2 = 1e-4 A^-2
        nfu = 2 * 0.02 / (np.sqrt(3) / 2 * 3.184 ** 2)                       # 2% of the S sites
        nums['absBSETwoPct'] = f"{100 * pa * ybar * nfu:.1f}"
        nums['absBSEratio'] = f"{0.042 / (100 * pa * ybar * 1e-4):.0f}"
        rt = br['ratios']; rd = V['direct']['ratios']
        for key, m_ in (('vert_rel/single_rel/hBN', 'Vert'), ('pair1_rel/single_rel/hBN', 'PairA'),
                        ('vert_rel/single_rel/free', 'VertFree'), ('pair1_rel/single_rel/free', 'PairAFree')):
            if key in rt:
                nums['bseRatio' + m_] = f"{rt[key]['bse']:.2f}"; nums['ipRatio' + m_] = f"{rt[key]['ip_scissor']:.2f}"
                if key in rd:
                    nums['dirRatio' + m_] = f"{rd[key]['bse']:.2f}"
                c = rt[key]['bse_cuts']
                nums['bseRatio' + m_ + 'Lo'] = f"{min(c.values()):.2f}"; nums['bseRatio' + m_ + 'Hi'] = f"{max(c.values()):.2f}"
        P1 = br['defects']['pair1_rel']['hBN']
        nums['bsePairSstr'] = f"{P1['strongest_dd']['strength']:.1f}"; nums['bseSingleSstr'] = f"{sdx['strength']:.1f}"
        nums['bsePairSratio'] = f"{P1['strongest_dd']['strength'] / sdx['strength']:.0f}"
        # table of model versions (Supplementary material)
        rows = [('No interaction', 'full', 'ip'), ('Attraction only', 'direct', 'bse'),
                ('Attraction and exchange (final)', 'full', 'bse')]
        with open(os.path.join(D, 'tab_bsevar.tex'), 'w') as f:
            f.write('\\begin{table}[h]\n\\centering\n\\caption{Absorption per vacancy $\\kappa$ ($\\sigma_0$\\,eV\\,\\AA$^2$) '
                    'of the relaxed single vacancy and ratios to it for the relaxed pairs, for hBN encapsulation, with '
                    'and without the parts of the electron--hole interaction (HSE06 vacancy levels, final active '
                    'space, window edge $0.2$~eV below the A exciton or, without the interaction, below the band '
                    'gap).}\n\\label{tab:bsevar}\n\\small\n'
                    '\\begin{tabular}{lccc}\n\\hline\nModel & $\\kappa$, single & pair, 1st neighbors & pair, top and bottom \\\\\n\\hline\n')
            for lab, mod, kind in rows:
                dv = V[mod]['defects']; rv = V[mod]['ratios']
                k1 = dv['single_rel']['hBN']['kappa_bse' if kind == 'bse' else 'kappa_ip_scissor']
                key = 'bse' if kind == 'bse' else 'ip_scissor'
                f.write(f"{lab} & {k1:.1f} & {rv['pair1_rel/single_rel/hBN'][key]:.2f} & {rv['vert_rel/single_rel/hBN'][key]:.2f} \\\\\n")
            f.write('\\hline\n\\end{tabular}\n\\end{table}\n')
    cv = load('bse_convergence.json')
    if cv:
        with open(os.path.join(D, 'tab_bseconv.tex'), 'w') as f:
            f.write('\\begin{table}[h]\n\\centering\n\\caption{Absorption per vacancy $\\kappa$ ($\\sigma_0$\\,eV\\,\\AA$^2$) '
                    'of the relaxed single vacancy (hBN, HSE06 levels) for different active spaces, with the attraction '
                    'only and with the exchange term computed from charges on the atoms. Transitions that involve a '
                    'vacancy state are kept within the vacancy window, the other transitions within the band window '
                    '(eV below the valence-band maximum / above the conduction-band minimum). Without the interaction '
                    '$\\kappa$ does not depend on the active space.}\n\\label{tab:bseconv}\n\\small\n'
                    '\\begin{tabular}{cccc}\n\\hline\nVacancy window & Band window & Attraction only & With exchange \\\\\n\\hline\n')
            for r_ in cv:
                f.write(f"{r_['vacancy_window'][0]:.1f} / {r_['vacancy_window'][1]:.1f} & {r_['band_window'][0]:.1f} / "
                        f"{r_['band_window'][1]:.1f} & {r_['attraction']['kappa']:.1f} & {r_['exchange_atoms']['kappa']:.1f} \\\\\n")
            f.write('\\hline\n\\end{tabular}\n\\end{table}\n')
        nums['cvDirConv'] = f"{cv[3]['attraction']['kappa']:.0f}"
        nums['cvDirSmall'] = f"{cv[0]['attraction']['kappa']:.0f}"
        nums['cvDirOnePtTwo'] = f"{cv[2]['attraction']['kappa']:.1f}"; nums['cvDirOnePtSix'] = f"{cv[3]['attraction']['kappa']:.1f}"
        nums['cvExOnePtTwo'] = f"{cv[2]['exchange_atoms']['kappa']:.1f}"; nums['cvExOnePtSix'] = f"{cv[3]['exchange_atoms']['kappa']:.1f}"
        b04 = cv[2]['exchange_atoms']['kappa']; b08 = cv[5]['exchange_atoms']['kappa']; c06 = cv[6]['exchange_atoms']['kappa']
        nums['cvExBandVPct'] = f"{100 * (b08 / b04 - 1):.0f}"; nums['cvExBandCPct'] = f"{100 * (c06 / b04 - 1):.0f}"
    hl = load('hse_levels.json')
    if hl:
        nums['hseGap'] = f"{hl['prim']['gap_hse']:.2f}"
        nums['hseShiftVBM'] = f"{hl['prim']['shift_vbm']:.2f}"; nums['hseShiftCBM'] = f"{hl['prim']['shift_cbm']:.2f}"
        h1 = hl['defects']['single_rel']
        nums['hseOccPBE'] = f"{h1['occ_level_pbe']:.2f}"; nums['hseOccHSE'] = f"{h1['occ_level_hse']:.2f}"
        nums['hseEmpBelowPBE'] = f"{h1['emp_below_cbm_pbe']:.2f}"; nums['hseEmpBelow'] = f"{h1['emp_below_cbm_hse']:.2f}"
        nums['hseDocc'] = f"{h1['D_occ']:.2f}"; nums['hseDemp'] = f"{h1['D_emp']:.2f}"
        Do = [v['D_occ'] for v in hl['defects'].values()]; De = [v['D_emp'] for v in hl['defects'].values()]
        nums['hseDoccLo'] = f"{min(Do):.2f}"; nums['hseDoccHi'] = f"{max(Do):.2f}"
        nums['hseDempLo'] = f"{min(De):.2f}"; nums['hseDempHi'] = f"{max(De):.2f}"
    bc = load('bse_checks.json')
    if bc:
        km = bc.get('kmesh', {})
        if km:
            nums['bseEbAkLo'] = f"{min(v['hBN']['binding'] for v in km.values()):.3f}"
            nums['bseEbAkHi'] = f"{max(v['hBN']['binding'] for v in km.values()):.3f}"
            nums['bseEbAkMax'] = f"{km[max(km, key=int)]['hBN']['binding']:.3f}"
            nums['bseKmax'] = max(km, key=int)
        w = bc.get('wannier', {})
        if w:
            nums['wanEbA'] = f"{w['hBN (Goryca et al.)']:.2f}"
            nums['wanEbAfree'] = f"{w['free-standing (Berkelbach et al., DFT)']:.2f}"
        if 'masses' in bc:
            nums['massE'] = f"{bc['masses']['me']:.2f}"; nums['massH'] = f"{bc['masses']['mh']:.2f}"
            nums['massMu'] = f"{bc['masses']['mu']:.3f}"
        il = bc.get('ip_limit', {})
        if il:
            v = il.get('single_rel', next(iter(il.values())))
            nums['bseIPdevPct'] = f"{100 * v['max_abs_diff'] / v['max_sigma']:.1f}"
            nums['bseIPupTo'] = f"{v['up_to']:.2f}"
        se = bc.get('sensitivity', [])
        if se:
            ks = [x['kappa'] for x in se]
            nums['bseSensKapLo'] = f"{min(ks):.0f}"; nums['bseSensKapHi'] = f"{max(ks):.0f}"
            lw = [x['lowest_below_A'] for x in se]
            nums['bseSensLowMeV'] = f"{5 * np.ceil((1000 * (max(lw) - min(lw)) + 1) / 5):.0f}"
        gc_ = bc.get('gcut')
        if gc_ and '4' in gc_ and '6' in gc_:
            nums['bseGcutPct'] = f"{abs(100 * (gc_['6']['kappa'] / gc_['4']['kappa'] - 1)):.0f}"
            nums['bseGcutMeV'] = f"{5 * np.ceil((1000 * abs(gc_['6']['lowest'] - gc_['4']['lowest']) + 1) / 5):.0f}"
    pe = np.load(os.path.join(D, 'exact', 'prim.npz'))['eigs']
    nums['vbGammaK'] = f"{pe[0, 12] - pe[:, 12][np.argmin(pe[:, 13] - pe[:, 12])]:.2f}"
    with open(os.path.join(D, 'numbers_rev.tex'), 'w') as f:
        for kk, v in nums.items():
            f.write(f'\\newcommand{{\\{kk}}}{{{v}}}\n')
    print(json.dumps(nums, indent=1))


if __name__ == '__main__':
    main()
