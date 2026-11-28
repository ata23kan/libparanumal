#!/usr/bin/env python3
"""
Compare the plunging-airfoil force histories of several grid-velocity methods
against a reference run (setupMdsAirfoil*MN5Tri2D.rc).

Inputs per run name <n> in --dir:
  <n>_BNSForceData_N<order>.dat   t, Fv_x, Fv_y, Fp_x, Fp_y   (wall tag 1)
  <n>_diagnostics.csv       time,tstep,norm2,minRelJac,mdsIter
  <n>.out (optional)        stdout; "Time loop wall time" is read from it

C = F / (rho U^2 c / 2) with rho = 1, U = 0.1, c = 1, i.e. C = 200 F.
Over the last --periods periods, every coefficient is fitted by
  a0 + sum_{k=1..3} (a_k cos k Omega t + b_k sin k Omega t)
and the mean, the first-harmonic amplitude/phase of C_L and the
second-harmonic amplitude of C_D are reported, plus the RMS and max of the
difference to the reference.

Usage:
  python3 compare_forces.py --dir RESULTS --ref AirfoilReference \
      AirfoilLinearSolveLocal AirfoilPseudoTimeLocal [--periods 4] [--out fig.png]
"""
import argparse, os, re, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

U, CHORD, RHO = 0.1, 1.0, 1.0
H0, SR = 0.08, 0.46
OMEGA = U*SR/H0                     # 0.575, as in bnsAleAirfoil2D.h
PERIOD = 2*np.pi/OMEGA
QINF = 0.5*RHO*U*U*CHORD


def last_monotone(t, *cols):
    """The force file is opened in append mode: keep only the last run."""
    cut = 0
    for i in range(1, len(t)):
        if t[i] <= t[i-1]:
            cut = i
    return (t[cut:],) + tuple(c[cut:] for c in cols)


def load(d, name, order=3):
    f = np.loadtxt(os.path.join(d, name + '_BNSForceData_N%d.dat' % order), ndmin=2)
    t, fvx, fvy, fpx, fpy = last_monotone(*f.T)
    run = dict(name=name, t=t, CD=(fvx+fpx)/QINF, CL=(fvy+fpy)/QINF,
               CDp=fpx/QINF, CDv=fvx/QINF)
    dg = os.path.join(d, name + '_diagnostics.csv')
    if os.path.exists(dg):
        g = np.genfromtxt(dg, delimiter=',', names=True)
        run.update(tj=g['time'], jac=g['minRelJac'], norm=g['norm2'])
    # stdout: <name>.out, or any *.out whose [OUTPUT FILE NAME] ends in <name>
    for fn in sorted(os.listdir(d)):
        if not fn.endswith('.out'):
            continue
        txt = open(os.path.join(d, fn), errors='ignore').read()
        o = re.search(r'Name:\s*\[OUTPUT FILE NAME\]\s*\n\s*Value:\s*(\S+)', txt)
        if fn != name + '.out' and not (o and os.path.basename(o.group(1)) == name):
            continue
        m = re.findall(r'Time loop wall time:\s*([0-9.eE+-]+)', txt)
        if m:
            run['loop'] = float(m[-1])
            break
    return run


def fit(t, y, nh=3):
    cols = [np.ones_like(t)]
    for k in range(1, nh+1):
        cols += [np.cos(k*OMEGA*t), np.sin(k*OMEGA*t)]
    c, *_ = np.linalg.lstsq(np.array(cols).T, y, rcond=None)
    amp = [np.hypot(c[2*k-1], c[2*k]) for k in range(1, nh+1)]
    # y ~ a0 + A_k sin(k Omega t + phi_k)
    phs = [np.degrees(np.arctan2(c[2*k-1], c[2*k])) for k in range(1, nh+1)]
    return c[0], amp, phs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', default='.')
    ap.add_argument('--ref', required=True)
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--periods', type=float, default=4.0)
    ap.add_argument('--out', default='airfoil_forces.png')
    ap.add_argument('--order', type=int, default=3, help='polynomial degree in the force-file name')
    ap.add_argument('--labels', nargs='+', help='legend labels: reference first, then the runs')
    a = ap.parse_args()

    ref = load(a.dir, a.ref, a.order)
    runs = [load(a.dir, n, a.order) for n in a.runs]
    labels = a.labels if a.labels else [ref['name']] + [r['name'] for r in runs]
    for r, l in zip([ref] + runs, labels):
        r['label'] = l
    tend = min([ref['t'][-1]] + [r['t'][-1] for r in runs])
    t0 = tend - a.periods*PERIOD
    if t0 < 0:
        sys.exit('runs are shorter than %.1f periods (T=%.2f)' % (a.periods, PERIOD))
    w = (ref['t'] >= t0) & (ref['t'] <= tend)
    tw = ref['t'][w]
    print('window t in [%.2f, %.2f] = %.1f periods of %.3f, %d samples'
          % (t0, tend, a.periods, PERIOD, w.sum()))

    def stats(r):
        CL = np.interp(tw, r['t'], r['CL']); CD = np.interp(tw, r['t'], r['CD'])
        mL, aL, pL = fit(tw, CL); mD, aD, pD = fit(tw, CD)
        return dict(CL=CL, CD=CD, mL=mL, aL=aL[0], pL=pL[0], mD=mD, aD2=aD[1])

    s0 = stats(ref)
    hdr = ('%-26s %9s %9s %9s %9s %9s | %10s %10s %10s %9s | %9s %9s'
           % ('run', 'mean CD', 'CD 2w amp', 'mean CL', 'CL amp', 'CL phase',
              'rms dCL', 'max dCL', 'rms dCD', 'lag(time)', 'min Jrel', 'loop (s)'))
    print(hdr); print('-'*len(hdr))
    for r in [ref] + runs:
        s = stats(r)
        dL = s['CL'] - s0['CL']; dD = s['CD'] - s0['CD']
        dphi = (s['pL'] - s0['pL'] + 180) % 360 - 180
        jm = np.min(r['jac']) if 'jac' in r else np.nan
        print('%-26s %9.5f %9.5f %9.5f %9.5f %9.3f | %10.3e %10.3e %10.3e %9.2e | %9.6f %9.2f'
              % (r['name'], s['mD'], s['aD2'], s['mL'], s['aL'], s['pL'],
                 np.sqrt(np.mean(dL**2)), np.max(np.abs(dL)), np.sqrt(np.mean(dD**2)),
                 -np.radians(dphi)/OMEGA, jm, r.get('loop', np.nan)))
    print('relative to the reference amplitude: divide rms dCL by CL amp of the reference;'
          ' lag(time) > 0 means the run lags the reference')
    if 'norm' in ref:
        for r in runs:
            if 'norm' in r:
                print('%-26s final norm rel. diff to ref: %.3e'
                      % (r['name'], abs(r['norm'][-1]-ref['norm'][-1])/ref['norm'][-1]))

    # ---- figure
    plt.rcParams.update({'font.size': 8, 'font.family': 'serif', 'mathtext.fontset': 'cm'})
    fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6), sharex='col')
    cols = ['k'] + ['C%d' % i for i in range(len(runs))]
    for r, c in zip([ref] + runs, cols):
        ls = '-' if r is ref else '--'
        ax[0, 0].plot(r['t'], r['CL'], ls, color=c, lw=0.8, label=r['label'])
        ax[1, 0].plot(r['t'], r['CD'], ls, color=c, lw=0.8)
        if r is not ref:
            ax[0, 1].plot(tw, np.interp(tw, r['t'], r['CL']) - s0['CL'], color=c, lw=0.8)
            ax[1, 1].plot(tw, np.interp(tw, r['t'], r['CD']) - s0['CD'], color=c, lw=0.8)
    ax[0, 0].set_ylabel(r'$C_L$'); ax[1, 0].set_ylabel(r'$C_D$')
    ax[0, 1].set_ylabel(r'$C_L - C_L^{\mathrm{ref}}$'); ax[1, 1].set_ylabel(r'$C_D - C_D^{\mathrm{ref}}$')
    ax[1, 0].set_xlabel(r'$t$'); ax[1, 1].set_xlabel(r'$t$ (comparison window)')
    ax[0, 0].legend(fontsize=6.5, frameon=False)
    for x in ax.flat:
        x.tick_params(length=2)
    fig.tight_layout(pad=0.3)
    fig.savefig(a.out, dpi=300)
    print('saved', a.out)

    if all('jac' in r for r in [ref] + runs):
        fig, x = plt.subplots(figsize=(3.6, 2.4))
        for r, c in zip([ref] + runs, cols):
            x.plot(r['tj'], r['jac'], '-' if r is ref else '--', color=c, lw=0.8, label=r['label'])
        x.set_xlabel(r'$t$'); x.set_ylabel(r'min relative Jacobian')
        x.legend(fontsize=6, frameon=False); fig.tight_layout(pad=0.3)
        jo = os.path.splitext(a.out)[0] + '_jacobian.png'
        fig.savefig(jo, dpi=300); print('saved', jo)


if __name__ == '__main__':
    main()
