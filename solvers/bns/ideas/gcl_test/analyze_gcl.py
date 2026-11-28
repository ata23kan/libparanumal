#!/usr/bin/env python3
"""
Free-stream preservation (GCL) test: deviation of the solution from the
uniform state (RBAR, UBAR, VBAR) = (1, 0.1, 0).

For every run name <n> in --dir it reads
  <n>_0000_<frame>.vtu      field output (one rank), every output time
  <n>_BNSForceData_N3.dat   "forces" on tag 1 (exactly 0 for the uniform state
                            up to round-off: closed contour, zero stresses)
and prints, per output frame, max |v|, max |u - UBAR|, max |rho - 1| and
max |vorticity|. The VTU values are written with %g (6 significant digits),
so |u - UBAR| and |rho - 1| are only resolved to about 1e-7 and 1e-6; v and
the vorticity have a zero reference value and are resolved to round-off.

Usage: python3 analyze_gcl.py --dir OUTDIR GclStatic GclLinearSolveLocal ...
"""
import argparse, glob, os, re
import numpy as np

UBAR = 0.1


def read_arrays(fn):
    txt = open(fn).read()
    out = {}
    for m in re.finditer(r'<DataArray[^>]*Name="(\w+)"[^>]*>(.*?)</DataArray>', txt, re.S):
        out[m.group(1)] = np.array(m.group(2).split(), dtype=float)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('runs', nargs='+')
    a = ap.parse_args()
    for n in a.runs:
        files = sorted(glob.glob(os.path.join(a.dir, n + '_0000_*.vtu')))
        print('== %s (%d frames)' % (n, len(files)))
        print('%6s %12s %12s %12s %12s' % ('frame', 'max|v|', 'max|u-U|', 'max|rho-1|', 'max|vort|'))
        for f in files:
            d = read_arrays(f)
            vel = d['Velocity'].reshape(-1, 2)
            print('%6s %12.3e %12.3e %12.3e %12.3e' % (
                f.split('_')[-1][:-4], np.abs(vel[:, 1]).max(), np.abs(vel[:, 0] - UBAR).max(),
                np.abs(d['Density'] - 1.0).max(), np.abs(d['Vorticity']).max()))
        ff = os.path.join(a.dir, n + '_BNSForceData_N3.dat')
        if os.path.exists(ff):
            F = np.loadtxt(ff, ndmin=2)
            print('wall "forces" (Fv_x, Fv_y, Fp_x, Fp_y): max |.| over the run =',
                  ' '.join('%.3e' % v for v in np.abs(F[:, 1:]).max(0)))
            print('  at t = %.2f:' % F[-1, 0], ' '.join('%.3e' % v for v in F[-1, 1:]))


if __name__ == '__main__':
    main()
