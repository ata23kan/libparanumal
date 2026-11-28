/*

The MIT License (MIT)

Copyright (c) 2017-2022 Tim Warburton, Noel Chalmers, Jesse Chan, Ali Karakus

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/

#ifndef BNS_HPP
#define BNS_HPP 1

#include "core.hpp"
#include "platform.hpp"
#include "mesh.hpp"
#include "solver.hpp"
#include "timeStepper.hpp"
#include "linAlg.hpp"
#include "mds.hpp"

#define DBNS LIBP_DIR"/solvers/bns/"

using namespace libp;

class bnsSettings_t: public settings_t {
public:
  bnsSettings_t(comm_t& _comm);
  void report();
  void parseFromFile(platformSettings_t& platformSettings,
                     meshSettings_t& meshSettings,
                     const std::string filename);

  mdsSettings_t extractMdsSettings();
};

class bns_t: public solver_t {
public:
  mesh_t mesh;

  int Nfields;
  int Npmlfields;

  timeStepper_t timeStepper;

  ogs::halo_t traceHalo;
  memory<ogs::halo_t> multirateTraceHalo;

  dfloat RT, c, tauInv, Ma, Re, nu; // Flow parameters

  // Pml
  int pmlOrder;
  dfloat  sigmaXmax, sigmaYmax, sigmaZmax;
  memory<dfloat> pmlSigma;
  deviceMemory<dfloat> o_pmlSigma;
  dfloat pmlAlpha;

  // Flag for using cubature integration for sigma terms in pml
  int pmlcubature;

  // Flag for semi-analytic timestepping
  int semiAnalytic;

  memory<dfloat> q;
  deviceMemory<dfloat> o_q;

  memory<dfloat> pmlq;
  deviceMemory<dfloat> o_pmlq;

  kernel_t volumeKernel;
  kernel_t surfaceKernel;
  kernel_t relaxationKernel;

  kernel_t pmlVolumeKernel;
  kernel_t pmlSurfaceKernel;
  kernel_t pmlRelaxationKernel;

  kernel_t vorticityKernel;
  kernel_t qcriterionKernel;

  kernel_t initialConditionKernel;
  kernel_t pmlInitialConditionKernel;

  // ALE
  mesh_t meshN1;
  int testCase;

  memory<dfloat> meshVelx, meshVely, meshVelz;
  deviceMemory<dfloat> o_meshVelx, o_meshVely, o_meshVelz;
  deviceMemory<dfloat> o_VX, o_VX0;  // Vertex positions to be updated in ALE

  // Mesh deformation for ALE
  mdsSettings_t mdsSettings;
  mds_t mdsSolver;

  /* One linear solver object per coordinate direction (one in total for
     LINEARELASTIC). They share the mds_t operator and preconditioner but each
     carries its own initial-guess history, so the x-solve is never started
     from a y-solution.                                                       */
  memory<linearSolver_t<dfloat>> mdsLinearSolvers;
  int mdsNdirs;

  /* Pseudo-time grid velocity ([MESH VELOCITY METHOD] PSEUDOTIME): one
     Jacobi-scaled forward Euler step of dv/ds = D^{-1}(b - A v), of size
     mdsPseudoOmega, in every MoveMesh call instead of solving A v = b. The
     first call solves A v = b to convergence (converged start).               */
  int mdsPseudoTime;
  int mdsPcg1;                      // EXPERIMENTAL [MESH VELOCITY METHOD] PCG1
  int mdsPseudoStarted;             // 0 until the converged start is done
  dfloat mdsPseudoOmega;            // Jacobi weight = pseudo-time step
  deviceMemory<dfloat> o_GvPseudo;  // gathered v per direction, kept between calls

  /* Element-local variant ([MESH VELOCITY METHOD] PSEUDOTIMELOCAL, 2D
     Laplacian): the same Jacobi step on element-local storage, both
     directions together, one ogsMasked gather-scatter per call (see
     bnsAlePseudoLocalTri2D.okl). The converged start is shared with
     PSEUDOTIME. Layout of o_vPseudoL and o_rPseudoL is the ogs layout for
     K=2 fields, [element][node][field]: v[f + 2*(n + e*Np)].               */
  int mdsPseudoLocal;
  deviceMemory<dfloat> o_vPseudoL;        // grid velocity, kept between calls
  deviceMemory<dfloat> o_rPseudoL;        // residual work array
  deviceMemory<dfloat> o_pseudoInvDiagL;  // 1/diag(A) on every copy, [element][node]
  kernel_t pseudoLocalResidualKernel, pseudoLocalUpdateKernel, pseudoLocalPackKernel;
  void MoveMeshPseudoLocal(deviceMemory<dfloat>& o_rhsX, const dfloat T);

  /* Combined element-local linear solve ([MESH VELOCITY METHOD]
     LINEARSOLVELOCAL, 2D Laplacian): the LINEARSOLVE algorithm (Jacobi or
     no preconditioner, PCG, initial guess LAST, same tolerance and stopping
     criterion) with both directions in one element-local array, sharing
     every gather-scatter and every global reduction; the fair linear-solve
     counterpart of PSEUDOTIMELOCAL (see bnsAleLinearLocalTri2D.okl).
     K=2 arrays use the ogs layout [element][node][field].                  */
  int mdsLinearLocal;
  deviceMemory<dfloat> o_cgU;        // solution incl. Dirichlet data (LAST), K=2
  deviceMemory<dfloat> o_cgRB;       // residual and rhs, K=4
  deviceMemory<dfloat> o_cgR, o_cgZ, o_cgP, o_cgAp;  // PCG vectors, K=2
  deviceMemory<dfloat> o_cgW;        // 1/multiplicity, 0 at masked nodes
  deviceMemory<dfloat> o_cgPartial;  // per-block partial sums
  pinnedMemory<dfloat> h_cgPartial;
  memory<dfloat> cgRed;              // reduced sums (host)
  dlong cgNblocks;
  kernel_t cgResidualKernel, cgInitNormsKernel, cgPreconDotKernel;
  kernel_t cgAxKernel, cgDotKernel, cgUpdateKernel, cgCopyKernel;
  int MoveMeshLinearLocal(deviceMemory<dfloat>& o_rhsX, const dfloat T);
  int MoveMeshLinearLocalLinElastic(deviceMemory<dfloat>& o_rhsX, const dfloat T);
  void CgReduce(const int K, dfloat* out);

  dfloat mdsTOL, mdsLambda, mdsMu;
  int mdsNfields, Niter;
  memory<dfloat> mapB;  // boundary flag of face nodes
  deviceMemory<dfloat> o_mapB;

  memory<dfloat> IM;          // interpolation to higher order
  deviceMemory<dfloat> o_IM;

  kernel_t aleVolumeKernel, aleSurfaceKernel;
  kernel_t aleRhsKernel, aleBCKernel;
  kernel_t updateVgeoKernel, updateSgeoKernel;
  kernel_t velInterpolationKernel, posInterpolationKernel;
  kernel_t initialPositionKernel;
  kernel_t explicitDeformationKernel;

  int solver_max_iter;

  /* Timing. The time loop is always timed (one sync before and after).
     [MOVEMESH TIMING] TRUE also times every MoveMesh call; that adds a
     platform.finish() and a barrier at the start and end of each call.     */
  int moveMeshTiming;
  double moveMeshTime;   // accumulated MoveMesh wall time on this rank (s)
  dlong moveMeshCalls;
  deviceMemory<dfloat> o_wJ0; // Initial Jacobian field for relative deformation calculation
  kernel_t relativeJacobianKernel;

  bns_t() = default;
  bns_t(platform_t &_platform, mesh_t &_mesh,
              bnsSettings_t& _settings) {
    Setup(_platform, _mesh, _settings);
  }

  //setup
  void Setup(platform_t& _platform, mesh_t& _mesh,
             bnsSettings_t& _settings);

  void PmlSetup();

  void Run();

  void Report(dfloat time, int tstep);

  void ComputeForces(const dfloat T);

  void PlotFields(memory<dfloat>& Q, memory<dfloat>& V, std::string fileName);

  void PlotConstantError(memory<dfloat>& Q, dfloat rbar, dfloat Ubar, dfloat Vbar, std::string fileName);

  void constantErrorNorm(memory<dfloat>& Q, dfloat rbar, dfloat Ubar, dfloat Vbar);

  void EnergyTGV(memory<dfloat>& Q, std::string fileName, dfloat time);
  
  dfloat MaxWaveSpeed();

  void rhsf_pml(deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_pmlQ,
                deviceMemory<dfloat>& o_RHS, deviceMemory<dfloat>& o_pmlRHS, const dfloat T);

  void rhsf_MR_pml(deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_pmlQ,
                   deviceMemory<dfloat>& o_RHS, deviceMemory<dfloat>& o_pmlRHS,
                   deviceMemory<dfloat>& o_fQM, const dfloat T, const int lev);

  //seperate components of rhs evaluation
  void rhsVolume(dlong N, deviceMemory<dlong>& o_ids,
                 deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_RHS, const dfloat T);
  void rhsPmlVolume(dlong N, deviceMemory<dlong>& o_ids, deviceMemory<dlong>& o_pmlids,
                    deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_pmlQ,
                    deviceMemory<dfloat>& o_RHS, deviceMemory<dfloat>& o_pmlRHS, const dfloat T);
  void rhsRelaxation(dlong N, deviceMemory<dlong>& o_ids,
                     deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_RHS);
  void rhsPmlRelaxation(dlong N, deviceMemory<dlong>& o_ids, deviceMemory<dlong>& o_pmlids,
                        deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_pmlQ,
                        deviceMemory<dfloat>& o_RHS, deviceMemory<dfloat>& o_pmlRHS);
  void rhsSurface(dlong N, deviceMemory<dlong>& o_ids,
                  deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_RHS, const dfloat T);
  void rhsPmlSurface(dlong N, deviceMemory<dlong>& o_ids, deviceMemory<dlong>& o_pmlids,
                     deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_pmlQ,
                     deviceMemory<dfloat>& o_RHS, deviceMemory<dfloat>& o_pmlRHS, const dfloat T);
  void rhsSurfaceMR(dlong N, deviceMemory<dlong>& o_ids,
                    deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_RHS,
                    deviceMemory<dfloat>& o_fQM, const dfloat T);
  void rhsPmlSurfaceMR(dlong N, deviceMemory<dlong>& o_ids, deviceMemory<dlong>& o_pmlids,
                       deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_pmlQ,
                       deviceMemory<dfloat>& o_RHS, deviceMemory<dfloat>& o_pmlRHS,
                       deviceMemory<dfloat>& o_fQM, const dfloat T);
  void MoveMesh(deviceMemory<dfloat>& o_VX, deviceMemory<dfloat>& o_rhsX,
                const dfloat T, const dfloat stageDt);

  void UpdateGeo(deviceMemory<dfloat>& o_VX);

  void UpdateX(deviceMemory<dfloat>& o_VX);

  void rhsf(deviceMemory<dfloat>& o_Q, deviceMemory<dfloat>& o_RHS, const dfloat T);
};
#endif


/*
  // Some Iso-surfacing variables
  int isoField, isoColorField, isoNfields, isoNlevels, isoMaxNtris, *isoNtris;
  dfloat isoMinVal, isoMaxVal, *isoLevels, *isoq;
  size_t isoMax;

  deviceMemory<dfloat> o_isoLevels, o_isoq, o_isoNtris;

  // MRSAAB Coefficients
  dfloat *MRSAAB_A, *MRSAAB_B, *MRSAAB_C, *MRAB_A, *MRAB_B, *MRAB_C;
  // SARK and RK3 Coefficients
  dfloat RK_A[5][5], RK_B[5], RK_C[5], SARK_A[5][5], SARK_B[5], SARK_C[5];

  int *isoGNlevels, isoGNgroups;
  dfloat **isoGLvalues;

  deviceMemory<dfloat> *o_isoGLvalues;

  // NBN: add storage for compacted isosurf data for gmsh write
  std::vector<dfloat> iso_nodes;
  std::vector<int> iso_tris;
*/


