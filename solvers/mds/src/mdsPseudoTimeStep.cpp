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

#include "mds.hpp"

/* Inverse of the assembled operator diagonal on the gathered dofs, for the
   Jacobi-scaled pseudo-time step. Built once from the host geometric factors,
   i.e. the mesh at setup; the operator itself uses the current (deformed)
   geometry, so D is a fixed approximation of diag(A), exactly as for the
   JACOBI preconditioner.                                                     */
void mds_t::SetupPseudoTime(){

  memory<dfloat> diagA(Ndofs);
  BuildOperatorDiagonal(diagA);

  memory<dfloat> invDiagA(Ndofs);
  for (dlong n=0;n<Ndofs;n++)
    invDiagA[n] = 1.0/diagA[n];

  o_pseudoInvDiag = platform.malloc<dfloat>(invDiagA);

  platform.linAlg().InitKernels({"axpy", "amxpy", "innerProd"});
}

/* One Jacobi-scaled forward Euler step, of pseudo-time step omega, of

     dv/ds = D^{-1} (b - A v),     D = diag(A)

   on the gathered (masked, C0-assembled) degrees of freedom:

     v <- v + omega D^{-1} (b - A v)

   i.e. one damped Jacobi sweep. A is the operator of mds_t::Operator and b
   is the gathered right-hand side with the Dirichlet lifting, i.e. the same
   pair mds_t::Solve hands to the linear solver, so the steady state is the
   solution of A v = b. With the scaling the step is stable for
   omega*lambda_max(D^{-1}A) < 2, independent of the element size and of
   gamma.

   Boundary conditions: Dirichlet nodes are masked out of the gathered vector,
   so v holds the interior unknowns only (A acts with v=0 on the boundary) and
   the boundary data g enters through the lifting b = -A_IB g. The caller
   overwrites the boundary nodes with g after scattering (aleBCKernel), as for
   the linear solve.

   One operator application per call, no global reductions. o_v (in/out)
   needs Ndofs+Nhalo entries, since the operator exchanges its halo; o_b
   needs Ndofs. SetupPseudoTime must have been called.                       */
void mds_t::PseudoTimeStep(deviceMemory<dfloat>& o_v,
                           deviceMemory<dfloat>& o_b,
                           const dfloat omega){

  linAlg_t& linAlg = platform.linAlg();

  deviceMemory<dfloat> o_r = platform.reserve<dfloat>(Ndofs+Nhalo);

  // r = A v
  Operator(o_v, o_r);

  // r = b - A v
  linAlg.axpy(Ndofs, (dfloat)1.0, o_b, (dfloat)-1.0, o_r);

  // v = v + omega D^{-1} r
  linAlg.amxpy(Ndofs, omega, o_pseudoInvDiag, o_r, (dfloat)1.0, o_v);
}

/* EXPERIMENTAL ([MESH VELOCITY METHOD] PCG1): one Jacobi-preconditioned CG
   iteration from the current v, with no norm checks:

     r = b - A v,  z = D^{-1} r,  alpha = (r.z)/(z.Az),  v <- v + alpha z

   This is the first PCG iteration (p = z) without the initial-residual norm,
   the updated-residual norm and the stopping test. Two operator applications
   and two global reductions (r.z, z.Az) per call; the reductions are what a
   CG step length needs and cannot be dropped. Uses o_pseudoInvDiag, so
   SetupPseudoTime must have been called.                                    */
void mds_t::OneIterationPCG(deviceMemory<dfloat>& o_v,
                            deviceMemory<dfloat>& o_b){

  linAlg_t& linAlg = platform.linAlg();

  deviceMemory<dfloat> o_r  = platform.reserve<dfloat>(Ndofs+Nhalo);
  deviceMemory<dfloat> o_z  = platform.reserve<dfloat>(Ndofs+Nhalo);
  deviceMemory<dfloat> o_Az = platform.reserve<dfloat>(Ndofs+Nhalo);

  // r = b - A v
  Operator(o_v, o_r);
  linAlg.axpy(Ndofs, (dfloat)1.0, o_b, (dfloat)-1.0, o_r);

  // z = D^{-1} r
  linAlg.amxpy(Ndofs, (dfloat)1.0, o_pseudoInvDiag, o_r, (dfloat)0.0, o_z);

  // Az = A z
  Operator(o_z, o_Az);

  const dfloat rdotz = linAlg.innerProd(Ndofs, o_r, o_z,  comm);
  const dfloat zAz   = linAlg.innerProd(Ndofs, o_z, o_Az, comm);

  // r = 0 (e.g. a direction with zero data) gives 0/0: leave v unchanged
  if (zAz > 0.0)
    linAlg.axpy(Ndofs, rdotz/zAz, o_z, (dfloat)1.0, o_v);
}
