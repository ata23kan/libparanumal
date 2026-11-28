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

#include "bns.hpp"
#include "timer.hpp"
#define PI 3.14159265

/* Skip a mesh-velocity solve whose gathered right-hand side is exactly zero:
     1 -> compute ||b|| first; if it is 0.0 the solution of the SPD system with
          homogeneous Dirichlet data is exactly 0 (o_Gv* is already zeroed), so
          the solver (and its initial-guess update) is not called at all
     0 -> always call the solver (previous behaviour)                         */
#define BNS_SKIP_ZERO_RHS_SOLVE 0

static int MdsSolveNeeded(platform_t& platform, comm_t comm,
                          const dlong N, deviceMemory<dfloat>& o_b){
#if BNS_SKIP_ZERO_RHS_SOLVE
  platform.linAlg().InitKernels({"norm2"});
  return platform.linAlg().norm2(N, o_b, comm) != 0.0;
#else
  return 1;
#endif
}

void bns_t::MoveMesh(deviceMemory<dfloat>& o_Vx, deviceMemory<dfloat>& o_rhsX,
                     const dfloat T, const dfloat stageDt){

  // [MOVEMESH TIMING]: sync so that only this call's work is timed
  timePoint_t moveMeshStart;
  if (moveMeshTiming)
    moveMeshStart = GlobalPlatformTime(platform, mesh.comm);

  switch(testCase){

  default:
  case 1:{
    // printf("MoveMesh: BOX\n");
    const dlong nx = 1;
    const dlong ny = 1;
    const dlong nt = 1;
    const dlong Lx = 20;  // BOX DIMX
    const dlong Ly = 20;  // BOX DIMY
    const dfloat t0 = sqrt(200);
    const dfloat Ax = 0.95;
    const dfloat Ay = 0.95;

    const dfloat omega = 2 * PI * nt / t0;
    // const dfloat S     = sin(omega * T);
    const dfloat kx    = 2 * PI * nx / Lx;
    const dfloat ky    = 2 * PI * ny / Ly;

    // Explicit deformation
    explicitDeformationKernel(mesh.NnonPmlElements,
                              mesh.o_nonPmlElements,
                              T,
                              Ax,
                              Ay,
                              kx,
                              ky,
                              omega,
                              o_VX0,
                              o_rhsX,
                              o_Vx);

    break;
  } // end case 1 (BOX)

  case 2:{
    printf("MoveMesh: PLUNGING AIRFOIL\n");
    // Plunging airfoil
    const dfloat u_inf = 0.1;
    const dfloat xc = 0.5, yc = 0.0;;
    const dfloat r1 = 1.00, r2 = 4.7;

    // // Slow Plunge
    const dfloat H0 = 0.08;  // Plunging amplitude
    const dfloat Sr = 0.46;  // Strouhal number

    const dfloat omega = u_inf*Sr/H0;
    // const dfloat f  = 0.01;  // Plunging frequency
    // const dfloat omega = 2*PI*f;
    const dfloat ex = 0.0, ey = 1.0; // Plunging directions

    const dfloat inv_dr = 1.0 / (r2 - r1);
    const dfloat h = H0 * sin(omega*T);
    const dfloat dhdt = H0 * omega * cos(omega*T);

    // Explicit deformation
    explicitDeformationKernel(mesh.NnonPmlElements,
                              mesh.o_nonPmlElements,
                              T,
                              xc,
                              yc,
                              ex,
                              ey,
                              h,
                              dhdt,
                              r1,
                              r2,
                              inv_dr,
                              o_VX0,
                              o_rhsX,
                              o_Vx);

    break;

  } // end case 2 (PLUNGINGAIRFOIL)

  case 3:{
    // printf("MoveMesh: SOLVE MESH\n");

    // LINEARSOLVELOCAL: combined element-local PCG solve, which also writes
    // o_rhsX; the velocity interpolation follows the switch
    if (mdsLinearLocal) {
      solver_max_iter = mdsSolver.deform_linElastic
                      ? MoveMeshLinearLocalLinElastic(o_rhsX, T)
                      : MoveMeshLinearLocal(o_rhsX, T);
      break;
    }

    // PSEUDOTIMELOCAL after the converged start: element-local Jacobi step,
    // which also writes o_rhsX; the velocity interpolation follows the switch
    if (mdsPseudoLocal && mdsPseudoStarted) {
      MoveMeshPseudoLocal(o_rhsX, T);
      break;
    }

    // first call of PSEUDOTIMELOCAL: converged start below, then pack the
    // result into the element-local vector after aleBCKernel
    const int packPseudoLocal = mdsPseudoLocal && !mdsPseudoStarted;

    // AA: This may only solve for nonPml elements
    dlong Ntotal = (meshN1.Nelements+meshN1.totalHaloPairs)*meshN1.Np*mdsNfields;

    // Create the solution and rhs vectors in every direction
    deviceMemory<dfloat> o_rhsVx = platform.reserve<dfloat>(Ntotal);
    deviceMemory<dfloat> o_vxL   = platform.reserve<dfloat>(Ntotal);
    deviceMemory<dfloat> o_rhsVy, o_vyL, o_rhsVz, o_vzL;

    // set solution vector to zero
    platform.linAlg().set(meshN1.Nelements*meshN1.Np*mdsNfields, (dfloat)0.0, o_rhsVx);
    platform.linAlg().set(meshN1.Nelements*meshN1.Np*mdsNfields, (dfloat)0.0, o_vxL);

    // Create gather arrays
    deviceMemory<dfloat> o_GrhsVx = platform.reserve<dfloat>(mdsSolver.Ndofs+mdsSolver.Nhalo);
    deviceMemory<dfloat> o_Gvx    = platform.reserve<dfloat>(mdsSolver.Ndofs+mdsSolver.Nhalo);
    deviceMemory<dfloat> o_GrhsVy, o_Gvy, o_GrhsVz, o_Gvz;

    if(mdsSolver.deform_laplace){
      o_rhsVy = platform.reserve<dfloat>(Ntotal);
      o_vyL   = platform.reserve<dfloat>(Ntotal);
      platform.linAlg().set(meshN1.Nelements*meshN1.Np*1, (dfloat)0.0, o_rhsVy);
      platform.linAlg().set(meshN1.Nelements*meshN1.Np*1, (dfloat)0.0, o_vyL);

      o_GrhsVy = platform.reserve<dfloat>(mdsSolver.Ndofs+mdsSolver.Nhalo);
      o_Gvy    = platform.reserve<dfloat>(mdsSolver.Ndofs+mdsSolver.Nhalo);

      if(mesh.dim==3){
        o_rhsVz = platform.reserve<dfloat>(Ntotal);
        o_vzL   = platform.reserve<dfloat>(Ntotal);
        platform.linAlg().set(meshN1.Nelements*meshN1.Np*1, (dfloat)0.0, o_rhsVz);
        platform.linAlg().set(meshN1.Nelements*meshN1.Np*1, (dfloat)0.0, o_vzL);

        o_GrhsVz = platform.reserve<dfloat>(mdsSolver.Ndofs+mdsSolver.Nhalo);
        o_Gvz    = platform.reserve<dfloat>(mdsSolver.Ndofs+mdsSolver.Nhalo);
      }
    }

    aleRhsKernel(mesh.Nelements,
                 meshN1.o_wJ,
                 meshN1.o_ggeo,
                 meshN1.o_vgeo,
                 meshN1.o_S,
                 meshN1.o_Se,
                 meshN1.o_vmapM,
                 mdsLambda,
                 mdsMu,
                 T,
                 meshN1.o_x,
                 meshN1.o_y,
                 meshN1.o_z,
                 mdsSolver.o_gamma,
                 mdsSolver.o_mapB,
                 o_rhsVx,
                 o_rhsVy,
                 o_rhsVz);

    int maxIter = 5000;
    int verbose = 0;


    // Gather - Solve - Scatter
    //
    // NOTE: the solution vectors o_Gv* are NOT gathered from o_v*L any more.
    // linearSolver_t::Solve() calls ig->FormInitialGuess(o_x, o_rhs) first,
    // which overwrites the whole vector, so gathering a guess here would be
    // dead work. We only zero the buffers (reserve() hands back pool memory,
    // and the halo region is filled by gHalo.Exchange inside mds_t::Operator).
    const dlong mdsNtot = mdsSolver.Ndofs+mdsSolver.Nhalo;

    mdsSolver.ogsMasked.Gather(o_GrhsVx, o_rhsVx, mdsNfields, ogs::Add, ogs::Trans);
    platform.linAlg().set(mdsNtot, (dfloat)0.0, o_Gvx);

    if(mdsSolver.deform_laplace && mdsPseudoTime){

      /* Pseudo-time grid velocity: instead of solving A v = b in every
         stage, the persistent gathered v of each direction is

           - solved to convergence in the first call (converged start, same
             linear solver, tolerance and initial guess as LINEARSOLVE), and
           - afterwards advanced by one Jacobi-scaled forward Euler step

               v <- v + omega D^{-1} (b - A v)

             per call (mds_t::PseudoTimeStep: one operator application, no
             global reductions), so v tracks the slowly changing solution.

         The step size is omega, set by the spectrum of D^{-1}A rather than by
         the physical step, so stageDt is not used here and every call
         (including the first stage, stageDt=0) takes one step. The Dirichlet
         data enters through the lifting in b (aleRhsKernel) and is written
         onto the boundary nodes by aleBCKernel below, exactly as for the
         linear solve. */
      mdsSolver.ogsMasked.Gather(o_GrhsVy, o_rhsVy, 1, ogs::Add, ogs::Trans);
      if(mesh.dim==3)
        mdsSolver.ogsMasked.Gather(o_GrhsVz, o_rhsVz, 1, ogs::Add, ogs::Trans);

      deviceMemory<dfloat> o_Grhs[3] = {o_GrhsVx, o_GrhsVy, o_GrhsVz};
      deviceMemory<dfloat> o_vL[3]   = {o_vxL, o_vyL, o_vzL};

      solver_max_iter = 0; // stays 0 after the converged start

      for (int d=0;d<mdsNdirs;++d) {
        deviceMemory<dfloat> o_Gv = o_GvPseudo + d*mdsNtot;

        if (!mdsPseudoStarted) {
          const int it = mdsSolver.Solve(mdsLinearSolvers[d],
                                         o_Gv, o_Grhs[d], mdsTOL, maxIter, verbose);
          solver_max_iter = std::max(solver_max_iter, it);
        } else if (mdsPcg1) {
          mdsSolver.OneIterationPCG(o_Gv, o_Grhs[d]);   // EXPERIMENTAL
        } else {
          mdsSolver.PseudoTimeStep(o_Gv, o_Grhs[d], mdsPseudoOmega);
        }

        mdsSolver.ogsMasked.Scatter(o_vL[d], o_Gv, 1, ogs::NoTrans);
      }

      if (!mdsPseudoStarted && mesh.rank==0)
        printf("MDS: pseudo-time converged start, %d iterations\n", solver_max_iter);
      mdsPseudoStarted = 1;

      o_GrhsVx.free(); o_Gvx.free();
      o_GrhsVy.free(); o_Gvy.free();
      if(mesh.dim==3){
        o_GrhsVz.free(); o_Gvz.free();
      }

    } else if(mdsSolver.deform_laplace){

      mdsSolver.ogsMasked.Gather(o_GrhsVy, o_rhsVy, 1, ogs::Add, ogs::Trans);
      platform.linAlg().set(mdsNtot, (dfloat)0.0, o_Gvy);
      if(mesh.dim==3){
        mdsSolver.ogsMasked.Gather(o_GrhsVz, o_rhsVz, 1, ogs::Add, ogs::Trans);
        platform.linAlg().set(mdsNtot, (dfloat)0.0, o_Gvz);
      }

      // One solver object (and therefore one initial-guess history) per
      // coordinate direction.
      // A skipped solve leaves o_Gv* at zero and counts as 0 iterations.
      Niter = 0;
      if (MdsSolveNeeded(platform, comm, mdsSolver.Ndofs, o_GrhsVx))
        Niter = mdsSolver.Solve(mdsLinearSolvers[0],
                                o_Gvx, o_GrhsVx, mdsTOL, maxIter, verbose);
      int Nitery = 0;
      if (MdsSolveNeeded(platform, comm, mdsSolver.Ndofs, o_GrhsVy))
        Nitery = mdsSolver.Solve(mdsLinearSolvers[1],
                                 o_Gvy, o_GrhsVy, mdsTOL, maxIter, verbose);
      solver_max_iter = std::max(Niter, Nitery);
      if(mesh.dim==3){
        int Niterz = 0;
        if (MdsSolveNeeded(platform, comm, mdsSolver.Ndofs, o_GrhsVz))
          Niterz = mdsSolver.Solve(mdsLinearSolvers[2],
                                   o_Gvz, o_GrhsVz, mdsTOL, maxIter, verbose);
        solver_max_iter = std::max(solver_max_iter, Niterz);
      }

      mdsSolver.ogsMasked.Scatter(o_vxL, o_Gvx, 1, ogs::NoTrans);
      mdsSolver.ogsMasked.Scatter(o_vyL, o_Gvy, 1, ogs::NoTrans);
      o_GrhsVx.free(); o_Gvx.free();
      o_GrhsVy.free(); o_Gvy.free();
      if(mesh.dim==3){
        mdsSolver.ogsMasked.Scatter(o_vzL, o_Gvz, 1, ogs::NoTrans);
        o_GrhsVz.free(); o_Gvz.free();
      }


    } else if(mdsSolver.deform_linElastic){

      Niter = 0;
      if (MdsSolveNeeded(platform, comm, mdsSolver.Ndofs, o_GrhsVx))
        Niter = mdsSolver.Solve(mdsLinearSolvers[0],
                                o_Gvx, o_GrhsVx, mdsTOL, maxIter, verbose);
      solver_max_iter = Niter;

      // printf("Total Number of Iterations: %d\n", Niter);
      mdsSolver.ogsMasked.Scatter(o_vxL, o_Gvx, mdsNfields, ogs::NoTrans);
      o_GrhsVx.free(); o_Gvx.free();
    }

    aleBCKernel(meshN1.Nelements,
                meshN1.o_x,
                meshN1.o_y,
                meshN1.o_z,
                T,
                mdsSolver.o_mapB,
                o_rhsX,
                o_vxL,
                o_vyL,
                o_vzL);

    // o_vxL, o_vyL now hold the converged velocity with the boundary data
    if (packPseudoLocal) {
      if (mdsSolver.deform_laplace) {
        pseudoLocalPackKernel(meshN1.Nelements*meshN1.Np, o_vxL, o_vyL, o_vPseudoL);
      } else {
        /* LINEARELASTIC: the converged start came from the coupled solve
           above; o_vxL is already interleaved [element][node][field] */
        o_vPseudoL.copyFrom(o_vxL, 2*meshN1.Nelements*meshN1.Np);
        if (mesh.rank==0)
          printf("MDS: pseudo-time converged start, %d iterations\n", solver_max_iter);
        mdsPseudoStarted = 1;
      }
    }

    break;

  } // end case 3 (Solve Mesh)

  case 4:{ 
    // printf("MoveMesh: 3D TGV\n");
    // Explicit deformation for 3D TGV
    const dfloat A  = 3.141592654359/6.;
    const dfloat TG = 20;
    explicitDeformationKernel(mesh.NnonPmlElements,
                              mesh.o_nonPmlElements,
                              T,
                              A,
                              TG,
                              o_VX0,
                              o_rhsX,
                              o_Vx);

    break;
  } // end case 4 (3D TGV)

  case 5: {
    // printf("MoveMesh: CARANGIFORM FISH\n");
    // Explicit deformation of the carangiform fish
    const dfloat r1 = 0.20, r2 = 0.80;
    const dfloat inv_dr = 1.0 / (r2 - r1);
    const dfloat U_inf = 0.1; // swimming speed

    const dfloat a0 = 0.02, a1 = -0.08, a2 = 0.16;
    const dfloat k = 2*PI; // Wave number
    const dfloat Af = 0.2; // Peak to peak tailbeat amplitude 0.2/L
    const dfloat St = 0.91; // Strouhal number
    const dfloat f = St * U_inf / Af; // tailbeat frequency
    const dfloat omega = 2.0*PI*f;

    // Explicit deformation
    explicitDeformationKernel(mesh.NnonPmlElements,
                              mesh.o_nonPmlElements,
                              T,
                              a0,
                              a1,
                              a2,
                              r1,
                              r2,
                              inv_dr,
                              omega,
                              k,
                              o_VX0,
                              o_rhsX,
                              o_Vx);
    break;
  } // end case 5 (carangiform fish)
}

  // }
  // Interpolate vertex velocities to the computational nodes

  velInterpolationKernel(mesh.NnonPmlElements,
                         mesh.o_nonPmlElements,
                         o_IM,
                         o_rhsX,
                         mesh.o_x,
                         mesh.o_y,
                         mesh.o_z,
                         o_meshVelx,
                         o_meshVely,
                         o_meshVelz);

  if (moveMeshTiming) {
    moveMeshTime += ElapsedTime(moveMeshStart, GlobalPlatformTime(platform, mesh.comm));
    moveMeshCalls++;
  }
}

/* [MESH VELOCITY METHOD] PSEUDOTIMELOCAL: one Jacobi-scaled pseudo-time step
   of the Laplacian grid-velocity problem on element-local storage,

     v_L <- v_L + omega D^{-1} G^T G (-A_K v_L)      at unmasked nodes,

   with the Dirichlet data g(T) written onto the masked nodes of v_L first, so
   G^T G (-A_K v_L) = b - A v including the lifting. It is the PSEUDOTIME step
   (same D, same omega) with v stored as G^T v instead of v: both directions
   share one ogsMasked gather-scatter (one MPI exchange), and there is no
   right-hand-side kernel, no gather and no scatter. o_vPseudoL and
   o_rPseudoL use the ogs layout for K=2 fields, [element][node][field];
   the update kernel writes o_rhsX in the libP layout [element][field][node].
   Requires the converged start of bns_t::MoveMesh (mdsPseudoStarted).      */
void bns_t::MoveMeshPseudoLocal(deviceMemory<dfloat>& o_rhsX, const dfloat T){

  solver_max_iter = 0; // no linear solve after the converged start

  // g(T) onto the masked nodes of v, and r = -A_K v per element (unassembled)
  if (mdsSolver.deform_linElastic) {
    // LINEARELASTIC: coupled elasticity operator (alePseudoLocalResidualLinElastic)
    pseudoLocalResidualKernel(meshN1.Nelements,
                              T,
                              meshN1.o_x,
                              meshN1.o_y,
                              meshN1.o_z,
                              mdsSolver.o_mapB,
                              meshN1.o_wJ,
                              meshN1.o_vgeo,
                              meshN1.o_Se,
                              mdsLambda,
                              mdsMu,
                              mdsSolver.o_gamma,
                              o_vPseudoL,
                              o_rPseudoL);
  } else {
    pseudoLocalResidualKernel(meshN1.Nelements,
                              T,
                              meshN1.o_x,
                              meshN1.o_y,
                              meshN1.o_z,
                              mdsSolver.o_mapB,
                              meshN1.o_ggeo,
                              meshN1.o_S,
                              mdsSolver.o_gamma,
                              o_vPseudoL,
                              o_rPseudoL);
  }

  // assemble: r <- G^T G r, both fields at once (masked nodes skipped)
  mdsSolver.ogsMasked.GatherScatter(o_rPseudoL, 2, ogs::Add, ogs::Sym);

  // v += omega D^{-1} r at unmasked nodes, and copy v into o_rhsX
  pseudoLocalUpdateKernel(meshN1.Nelements*meshN1.Np,
                          mdsPseudoOmega,
                          mdsSolver.o_mapB,
                          o_pseudoInvDiagL,
                          o_rPseudoL,
                          o_vPseudoL,
                          o_rhsX);
}

/* Sum the per-block partial sums of K fields (partial[f + K*b]) on the host
   and over all ranks: one device sync and one MPI_Allreduce, as one
   linAlg.innerProd of LINEARSOLVE costs.                                    */
void bns_t::CgReduce(const int K, dfloat* out){

  for (int f=0;f<K;f++) cgRed[f] = 0.0;

  if (cgNblocks>0) {
    h_cgPartial.copyFrom(o_cgPartial, K*cgNblocks, 0, properties_t("async", true));
    platform.finish();
    for (dlong b=0;b<cgNblocks;b++)
      for (int f=0;f<K;f++)
        cgRed[f] += h_cgPartial[f + K*b];
  }

  mesh.comm.Allreduce(cgRed, Comm::Sum);

  for (int f=0;f<K;f++) out[f] = cgRed[f];
}

/* [MESH VELOCITY METHOD] LINEARSOLVELOCAL: the LINEARSOLVE solve (PCG with
   the JACOBI or no preconditioner, initial guess LAST, tolerance mdsTOL and
   the same stopping criterion) for both directions at once, in
   element-local storage. Each direction runs its own PCG iteration (own
   alpha, beta and stopping test, as linearSolverPCG.cpp), but the two share
   every operator gather-scatter and every global reduction:

     setup of the solve: 1 gather-scatter (residual and rhs, K=4),
                         1 reduction (|r_x|,|r_y|,|b_x|,|b_y|)
     per iteration:      1 gather-scatter (A p, K=2),
                         3 reductions (r.z, p.Ap, r.r; 2 values each)

   against, for LINEARSOLVE and each direction separately, a gather of the
   rhs, two exchanges per operator application (halo and gather), a scatter
   and the same reductions. A direction that has converged keeps alpha = 0
   (its solution is unchanged) while the other continues. Returns the larger
   iteration count, like solver_max_iter for LINEARSOLVE.                   */
int bns_t::MoveMeshLinearLocal(deviceMemory<dfloat>& o_rhsX, const dfloat T){

  const dlong N = meshN1.Nelements*meshN1.Np;
  const int maxIter = 5000;   // as LINEARSOLVE in bns_t::MoveMesh
  const int rhs2norm = mdsSettings.compareSetting("LINEAR SOLVER STOPPING CRITERION",
                                                  "ABS/REL-RHS-2NORM");

  // g(T) onto the masked nodes of u; rb = (-A_K u, -A_K g) per element
  cgResidualKernel(meshN1.Nelements,
                   T,
                   meshN1.o_x,
                   meshN1.o_y,
                   meshN1.o_z,
                   mdsSolver.o_mapB,
                   meshN1.o_ggeo,
                   meshN1.o_S,
                   mdsSolver.o_gamma,
                   o_cgU,
                   o_cgRB);

  // assemble: r = b - A x and b, both directions
  mdsSolver.ogsMasked.GatherScatter(o_cgRB, 4, ogs::Add, ogs::Sym);

  // r (K=2) and |r_x|^2, |r_y|^2, |b_x|^2, |b_y|^2
  dfloat s4[4];
  cgInitNormsKernel(N, cgNblocks, o_cgW, o_cgRB, o_cgR, o_cgPartial);
  CgReduce(4, s4);

  dfloat rdotr[2] = {s4[0], s4[1]};
  dfloat TOL[2];
  for (int f=0;f<2;f++)
    TOL[f] = rhs2norm ? std::max(mdsTOL*mdsTOL*s4[2+f], mdsTOL*mdsTOL)
                      : std::max(mdsTOL*mdsTOL*rdotr[f], mdsTOL*mdsTOL);

  dfloat rdotz1[2] = {0.0, 0.0}, rdotz2[2] = {0.0, 0.0};
  int it[2] = {0, 0};

  for (int iter=0;iter<maxIter;++iter) {

    // per direction: exit if the tolerance is reached, taking at least one
    // step (linearSolverPCG.cpp)
    int active[2];
    for (int f=0;f<2;f++)
      active[f] = !(((it[f]==0) && (rdotr[f]==0.0)) ||
                    ((it[f]>0)  && (rdotr[f]<=TOL[f])));
    if (!active[0] && !active[1]) break;

    // z = M^{-1} r and r.z
    dfloat rz[2];
    cgPreconDotKernel(N, cgNblocks, o_cgW, o_pseudoInvDiagL, o_cgR, o_cgZ, o_cgPartial);
    CgReduce(2, rz);

    dfloat beta[2] = {0.0, 0.0};
    for (int f=0;f<2;f++) {
      if (active[f]) {
        rdotz2[f] = rdotz1[f];
        rdotz1[f] = rz[f];
        beta[f] = (it[f]==0) ? 0.0 : rdotz1[f]/rdotz2[f];
      }
    }

    // p = z + beta p, Ap = A p (assembled), p.Ap
    cgAxKernel(meshN1.Nelements, beta[0], beta[1],
               meshN1.o_ggeo, meshN1.o_S, mdsSolver.o_gamma,
               o_cgZ, o_cgP, o_cgAp);
    mdsSolver.ogsMasked.GatherScatter(o_cgAp, 2, ogs::Add, ogs::Sym);

    dfloat pAp[2];
    cgDotKernel(N, cgNblocks, o_cgW, o_cgP, o_cgAp, o_cgPartial);
    CgReduce(2, pAp);

    dfloat alpha[2] = {0.0, 0.0};
    for (int f=0;f<2;f++)
      if (active[f]) alpha[f] = rdotz1[f]/pAp[f];

    // u += alpha p, r -= alpha Ap, r.r
    dfloat rr[2];
    cgUpdateKernel(N, cgNblocks, alpha[0], alpha[1],
                   o_cgW, o_cgP, o_cgAp, o_cgU, o_cgR, o_cgPartial);
    CgReduce(2, rr);

    for (int f=0;f<2;f++) {
      if (active[f]) {
        rdotr[f] = rr[f];
        it[f]++;
      }
    }
  }

  // solution (with the Dirichlet data) into o_rhsX
  cgCopyKernel(N, o_cgU, o_rhsX);

  return std::max(it[0], it[1]);
}

/* [MESH VELOCITY METHOD] LINEARSOLVELOCAL with [MDS DEFORMATION METHOD]
   LINEARELASTIC: the LINEARSOLVE solve of the coupled elasticity system
   (PCG with the JACOBI or no preconditioner, initial guess LAST, tolerance
   mdsTOL and the same stopping criterion, as linearSolverPCG.cpp on the
   gathered dofs of both fields) in element-local storage. Unlike the
   LAPLACIAN variant there is one system, so one alpha, one beta and one
   stopping test; the per-field partial sums of the shared reduction kernels
   are added. Gather-scatters and reductions per call:

     setup of the solve: 1 gather-scatter (residual and rhs, K=4),
                         1 reduction (|r|^2, |b|^2)
     per iteration:      1 gather-scatter (A p, K=2),
                         3 reductions (r.z, p.Ap, r.r)                      */
int bns_t::MoveMeshLinearLocalLinElastic(deviceMemory<dfloat>& o_rhsX, const dfloat T){

  const dlong N = meshN1.Nelements*meshN1.Np;
  const int maxIter = 5000;   // as LINEARSOLVE in bns_t::MoveMesh
  const int rhs2norm = mdsSettings.compareSetting("LINEAR SOLVER STOPPING CRITERION",
                                                  "ABS/REL-RHS-2NORM");

  // g(T) onto the masked nodes of u; rb = (-A_K u, -A_K g) per element
  cgResidualKernel(meshN1.Nelements,
                   T,
                   meshN1.o_x,
                   meshN1.o_y,
                   meshN1.o_z,
                   mdsSolver.o_mapB,
                   meshN1.o_wJ,
                   meshN1.o_vgeo,
                   meshN1.o_Se,
                   mdsLambda,
                   mdsMu,
                   mdsSolver.o_gamma,
                   o_cgU,
                   o_cgRB);

  // assemble: r = b - A x and b
  mdsSolver.ogsMasked.GatherScatter(o_cgRB, 4, ogs::Add, ogs::Sym);

  // r (K=2) and |r|^2 = |r_u|^2 + |r_v|^2, |b|^2 = |b_u|^2 + |b_v|^2
  dfloat s4[4];
  cgInitNormsKernel(N, cgNblocks, o_cgW, o_cgRB, o_cgR, o_cgPartial);
  CgReduce(4, s4);

  dfloat rdotr = s4[0] + s4[1];
  const dfloat bdotb = s4[2] + s4[3];
  const dfloat TOL = rhs2norm ? std::max(mdsTOL*mdsTOL*bdotb, mdsTOL*mdsTOL)
                              : std::max(mdsTOL*mdsTOL*rdotr, mdsTOL*mdsTOL);

  dfloat rdotz1 = 0.0, rdotz2 = 0.0;
  int it = 0;

  for (int iter=0;iter<maxIter;++iter) {

    // exit if the tolerance is reached, taking at least one step
    if (((it==0) && (rdotr==0.0)) || ((it>0) && (rdotr<=TOL))) break;

    // z = M^{-1} r and r.z
    dfloat rz[2];
    cgPreconDotKernel(N, cgNblocks, o_cgW, o_pseudoInvDiagL, o_cgR, o_cgZ, o_cgPartial);
    CgReduce(2, rz);

    rdotz2 = rdotz1;
    rdotz1 = rz[0] + rz[1];
    const dfloat beta = (it==0) ? 0.0 : rdotz1/rdotz2;

    // p = z + beta p, Ap = A p (assembled), p.Ap
    cgAxKernel(meshN1.Nelements, beta,
               meshN1.o_wJ, meshN1.o_vgeo, meshN1.o_Se,
               mdsLambda, mdsMu, mdsSolver.o_gamma,
               o_cgZ, o_cgP, o_cgAp);
    mdsSolver.ogsMasked.GatherScatter(o_cgAp, 2, ogs::Add, ogs::Sym);

    dfloat pAp[2];
    cgDotKernel(N, cgNblocks, o_cgW, o_cgP, o_cgAp, o_cgPartial);
    CgReduce(2, pAp);

    const dfloat alpha = rdotz1/(pAp[0] + pAp[1]);

    // u += alpha p, r -= alpha Ap (same alpha for both fields), r.r
    dfloat rr[2];
    cgUpdateKernel(N, cgNblocks, alpha, alpha,
                   o_cgW, o_cgP, o_cgAp, o_cgU, o_cgR, o_cgPartial);
    CgReduce(2, rr);

    rdotr = rr[0] + rr[1];
    it++;
  }

  // solution (with the Dirichlet data) into o_rhsX
  cgCopyKernel(N, o_cgU, o_rhsX);

  return it;
}
