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

void bns_t::Setup(platform_t& _platform, mesh_t& _mesh,
                  bnsSettings_t& _settings){

  platform = _platform;
  mesh = _mesh;
  comm = _mesh.comm;
  settings = _settings;

  //get physical paramters
  settings.getSetting("SPEED OF SOUND", c);
  settings.getSetting("VISCOSITY", nu);
  RT     = c*c;
  tauInv = RT/nu;

  Nfields    = (mesh.dim==3) ? 10:6;
  Npmlfields = mesh.dim*Nfields;

  //Trigger JIT kernel builds
  ogs::InitializeKernels(platform, ogs::Dfloat, ogs::Add);

  //setup cubature
  mesh.CubatureSetup();

  //Setup PML
  PmlSetup();

  //setup timeStepper
  dlong Nlocal = mesh.Nelements*mesh.Np*Nfields;
  dlong Nhalo  = mesh.totalHaloPairs*mesh.Np*Nfields;

  semiAnalytic = 0;
  if (settings.compareSetting("TIME INTEGRATOR","SARK4")
    ||settings.compareSetting("TIME INTEGRATOR","SARK5")
    ||settings.compareSetting("TIME INTEGRATOR","SAAB3")
    ||settings.compareSetting("TIME INTEGRATOR","MRSAAB3"))
    semiAnalytic = 1;

  //semi-analytic exponential coefficients
  memory<dfloat> lambda(Nfields);
  for (int i=0;i<mesh.dim+1;i++) lambda[i] = 0.0;
  for (int i=mesh.dim+1;i<Nfields;i++) lambda[i] = -tauInv;

  //make array of time step estimates for each element
  memory<dfloat> EtoDT(mesh.Nelements);
  dfloat vmax = MaxWaveSpeed();
  for(dlong e=0;e<mesh.Nelements;++e){
    dfloat h = mesh.ElementCharacteristicLength(e);
    dfloat dtAdv  = h/(vmax*(mesh.N+1.)*(mesh.N+1.));
    dfloat dtVisc = 1.0/tauInv;

    if (semiAnalytic)
      EtoDT[e] = dtAdv;
    else
      EtoDT[e] = std::min(dtAdv, dtVisc);

    /*
    Artificial warping of time step size for multirate testing
    */
#if 0
    dfloat x=0., y=0, z=0;
    for (int v=0;v<mesh.Nverts;v++){
      x += mesh.EX[e*mesh.Nverts+v];
      y += mesh.EY[e*mesh.Nverts+v];
      if (mesh.dim==3)
        z += mesh.EZ[e*mesh.Nverts+v];
    }
    x /=mesh.Nverts;
    y /=mesh.Nverts;
    z /=mesh.Nverts;

    dfloat f = std::min(fabs(x),fabs(y));
    if (mesh.dim==3)
      f = std::min(f,fabs(z));

    f = std::max(0.5, f);
    EtoDT[e] *= f;
#endif
  }

  mesh.mrNlevels=0;
  if (settings.compareSetting("TIME INTEGRATOR","MRAB3") ||
      settings.compareSetting("TIME INTEGRATOR","MRSAAB3")) {
    mesh.MultiRateSetup(EtoDT);
    mesh.MultiRatePmlSetup();
    multirateTraceHalo = mesh.MultiRateHaloTraceSetup(Nfields);
  }

  if (settings.compareSetting("TIME INTEGRATOR","MRAB3")){
    timeStepper.Setup<TimeStepper::mrab3>(mesh.Nelements, mesh.NpmlElements,
                                          mesh.totalHaloPairs,
                                          mesh.Np, Nfields, Npmlfields,
                                          platform, mesh);
  } else if (settings.compareSetting("TIME INTEGRATOR","MRSAAB3")){
    timeStepper.Setup<TimeStepper::mrsaab3>(mesh.Nelements, mesh.NpmlElements,
                                            mesh.totalHaloPairs,
                                            mesh.Np, Nfields, Npmlfields,
                                            lambda, platform, mesh);
  } else if (settings.compareSetting("TIME INTEGRATOR","SAAB3")) {
    timeStepper.Setup<TimeStepper::saab3>(mesh.Nelements, mesh.NpmlElements,
                                          mesh.totalHaloPairs,
                                          mesh.Np, Nfields, Npmlfields,
                                          lambda, platform, comm);
  } else if (settings.compareSetting("TIME INTEGRATOR","AB3")){
    timeStepper.Setup<TimeStepper::ab3>(mesh.Nelements, mesh.NpmlElements,
                                        mesh.totalHaloPairs,
                                        mesh.Np, Nfields, Npmlfields,
                                        platform, comm);
  } else if (settings.compareSetting("TIME INTEGRATOR","LSERK4")){
    timeStepper.Setup<TimeStepper::lserk4>(mesh.Nelements, mesh.NpmlElements,
                                           mesh.totalHaloPairs,
                                           mesh.Np, Nfields, Npmlfields,
                                           platform, comm);
  } else if (settings.compareSetting("TIME INTEGRATOR","DOPRI5")){
    timeStepper.Setup<TimeStepper::dopri5>(mesh.Nelements, mesh.NpmlElements,
                                           mesh.totalHaloPairs,
                                           mesh.Np, Nfields, Npmlfields,
                                           platform, comm);
  } else if (settings.compareSetting("TIME INTEGRATOR","SARK4")) {
    timeStepper.Setup<TimeStepper::sark4>(mesh.Nelements, mesh.NpmlElements,
                                          mesh.totalHaloPairs,
                                          mesh.Np, Nfields, Npmlfields,
                                          lambda, platform, comm);
  } else if (settings.compareSetting("TIME INTEGRATOR","SARK5")) {
    timeStepper.Setup<TimeStepper::sark5>(mesh.Nelements, mesh.NpmlElements,
                                          mesh.totalHaloPairs,
                                          mesh.Np, Nfields, Npmlfields,
                                          lambda, platform, comm);
  } else {
    LIBP_FORCE_ABORT("Requested TIME INTEGRATOR not found.");
  }

  //setup linear algebra module
  platform.linAlg().InitKernels({"innerProd"});
  
  // Set for mds performance
  platform.linAlg().InitKernels({"min", "max"});

  /*setup trace halo exchange */
  traceHalo = mesh.HaloTraceSetup(Nfields);

  // Setup mesh deformation solver
  // bc = 1 -> moving boundary, bc = 2 -> stationary boundary 
  // wall 1, inflow 2, outflow 3, x-slip 4, y-slip 5, physical bounding box 6
  int NBCTypes = 11;
  memory<int> mdsBCType(NBCTypes);
  mdsBCType[0] = 0;
  mdsBCType[1] = 1;
  mdsBCType[2] = 2;
  mdsBCType[3] = 3;
  mdsBCType[4] = 2;
  mdsBCType[5] = 2;
  mdsBCType[6] = 2;
  mdsBCType[7] = 2;
  mdsBCType[8] = 2;
  mdsBCType[9] = 2;
  mdsBCType[10] = 2; // Stationary wall boundary for flexible rod

  // Initialize timers
  moveMeshTiming = settings.compareSetting("MOVEMESH TIMING", "TRUE");
  moveMeshTime = 0.0;
  moveMeshCalls = 0;

  solver_max_iter = 0;
  
  // Build low order mesh for deformation
  meshN1 = mesh.SetupNewDegree(1);
  properties_t kernelInfoN1 = meshN1.props;

  // Build interpolation matrix to high order mesh
  if(mesh.dim==2){
    mesh.DegreeRaiseMatrixTri2D(meshN1.N, mesh.N, IM);
  } else if(mesh.dim==3){
    mesh.DegreeRaiseMatrixTet3D(meshN1.N, mesh.N, IM);
  }
  o_IM = platform.malloc<dfloat>(IM);

  mdsSettings = _settings.extractMdsSettings();

  // Lame parameters of the LINEARELASTIC deformation: [MDS LAMBDA], [MDS MU]
  mdsSettings.getSetting("LAMBDA", mdsLambda);
  mdsSettings.getSetting("MU", mdsMu);

  mdsSolver.Setup(platform, meshN1, mdsSettings,
                  mdsLambda, mdsMu, NBCTypes, mdsBCType);

  mdsNfields = mdsSolver.Nfields;
  kernelInfoN1["defines/" "p_Nfields"] = mdsNfields;

  dlong mdsNLocal = mdsSolver.Ndofs;
  dlong mdsNhalo = mdsSolver.Nhalo;

  /* LAPLACIAN solves one scalar system per coordinate direction;
     LINEARELASTIC solves one coupled system for all of them.                 */
  mdsNdirs = mdsSolver.deform_laplace ? mesh.dim : 1;

  mdsLinearSolvers.malloc(mdsNdirs);

  /* Guard: the history-based strategies allocate Ntotal*maxDim on the device in
     their constructor, and the library default for the dimension is -1.       */
  const bool mdsHistoryStrategy =
       mdsSettings.compareSetting("INITIAL GUESS STRATEGY","CLASSIC")
    || mdsSettings.compareSetting("INITIAL GUESS STRATEGY","QR")
    || mdsSettings.compareSetting("INITIAL GUESS STRATEGY","EXTRAP");
  if (mdsHistoryStrategy) {
    int mdsHistDim = -1;
    mdsSettings.getSetting("INITIAL GUESS HISTORY SPACE DIMENSION", mdsHistDim);
    LIBP_ABORT("[MDS INITIAL GUESS HISTORY SPACE DIMENSION] must be >0 when "
               "[MDS INITIAL GUESS STRATEGY] is CLASSIC, QR or EXTRAP",
               mdsHistDim < 1);
  }

  for (int n=0;n<mdsNdirs;++n) {
    linearSolver_t<dfloat>& ls = mdsLinearSolvers[n];

    if (mdsSettings.compareSetting("LINEAR SOLVER","NBPCG")){
      ls.Setup<LinearSolver::nbpcg<dfloat> >(mdsNLocal, mdsNhalo, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("LINEAR SOLVER","NBFPCG")){
      ls.Setup<LinearSolver::nbfpcg<dfloat> >(mdsNLocal, mdsNhalo, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("LINEAR SOLVER","PCG")){
      ls.Setup<LinearSolver::pcg<dfloat> >(mdsNLocal, mdsNhalo, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("LINEAR SOLVER","PGMRES")){
      ls.Setup<LinearSolver::pgmres<dfloat> >(mdsNLocal, mdsNhalo, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("LINEAR SOLVER","PMINRES")){
      ls.Setup<LinearSolver::pminres<dfloat> >(mdsNLocal, mdsNhalo, platform, mdsSettings, comm);
    } else {
      LIBP_FORCE_ABORT("Unknown [MDS LINEAR SOLVER] requested");
    }

    /* Replace the library default (InitialGuess::Zero, installed by Setup)
       with whatever [MDS INITIAL GUESS STRATEGY] asks for. Each solver object
       gets its own strategy object, hence its own history. */
    if (mdsSettings.compareSetting("INITIAL GUESS STRATEGY","ZERO")){
      ls.SetupInitialGuess<InitialGuess::Zero<dfloat> >(mdsNLocal, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("INITIAL GUESS STRATEGY","LAST")){
      ls.SetupInitialGuess<InitialGuess::Last<dfloat> >(mdsNLocal, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("INITIAL GUESS STRATEGY","CLASSIC")){
      ls.SetupInitialGuess<InitialGuess::ClassicProjection<dfloat> >(mdsNLocal, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("INITIAL GUESS STRATEGY","QR")){
      ls.SetupInitialGuess<InitialGuess::RollingQRProjection<dfloat> >(mdsNLocal, platform, mdsSettings, comm);
    } else if (mdsSettings.compareSetting("INITIAL GUESS STRATEGY","EXTRAP")){
      ls.SetupInitialGuess<InitialGuess::Extrap<dfloat> >(mdsNLocal, platform, mdsSettings, comm);
    } else {
      LIBP_FORCE_ABORT("Unknown [MDS INITIAL GUESS STRATEGY] requested");
    }
  }

  //Solver tolerance
  mdsSettings.getSetting("SOLVER TOLERANCE", mdsTOL);

  if (mesh.rank==0) {
    printf("MDS: %d linear solver(s) (one per direction), initial guess ", mdsNdirs);
    std::string igName;
    mdsSettings.getSetting("INITIAL GUESS STRATEGY", igName);
    printf("%s, tol %.3e\n", igName.c_str(), mdsTOL);
  }

  /* Pseudo-time grid velocity (see bns_t::MoveMesh): one persistent gathered
     grid velocity per direction, solved to convergence in the first MoveMesh
     call and then advanced by one Jacobi-scaled forward Euler step (a damped
     Jacobi sweep of weight omega) in every call. */
  mdsPseudoTime = settings.compareSetting("MESH VELOCITY METHOD", "PSEUDOTIME");
  /* EXPERIMENTAL PCG1: same persistent v and converged start, but each call
     takes one Jacobi-PCG iteration without norm checks instead of the
     Jacobi step (see mds_t::OneIterationPCG). */
  mdsPcg1 = settings.compareSetting("MESH VELOCITY METHOD", "PCG1");
  if (mdsPcg1) mdsPseudoTime = 1;
  /* PSEUDOTIMELOCAL: same converged start and Jacobi step, but after the
     start the step runs on element-local storage (MoveMeshPseudoLocal). */
  mdsPseudoLocal = settings.compareSetting("MESH VELOCITY METHOD", "PSEUDOTIMELOCAL");
  if (mdsPseudoLocal) mdsPseudoTime = 1;
  mdsPseudoStarted = 0;
  mdsPseudoOmega = 0.0;
  if (mdsPseudoTime) {
    LIBP_ABORT("[MESH VELOCITY METHOD] PSEUDOTIME and PCG1 require [MDS DEFORMATION METHOD] "
               "LAPLACIAN (for LINEARELASTIC use PSEUDOTIMELOCAL)",
               !mdsSolver.deform_laplace && !mdsPseudoLocal);

    settings.getSetting("PSEUDO TIME JACOBI WEIGHT", mdsPseudoOmega);
    LIBP_ABORT("[PSEUDO TIME JACOBI WEIGHT] must be positive", !mdsPcg1 && mdsPseudoOmega <= 0.0);

    mdsSolver.SetupPseudoTime();

    memory<dfloat> zeroV;
    zeroV.calloc(mdsNdirs*(mdsNLocal+mdsNhalo));
    o_GvPseudo = platform.malloc<dfloat>(zeroV);

    if (mdsPseudoLocal) {
      LIBP_ABORT("[MESH VELOCITY METHOD] PSEUDOTIMELOCAL is implemented for 2D only",
                 mesh.dim!=2);

      const dlong NnodesN1 = meshN1.Nelements*meshN1.Np;

      memory<dfloat> zeroL;
      zeroL.calloc(2*NnodesN1);
      o_vPseudoL = platform.malloc<dfloat>(zeroL);
      o_rPseudoL = platform.malloc<dfloat>(zeroL);

      /* the same D^{-1} as PSEUDOTIME, scattered to every local copy of each
         unmasked node; masked nodes keep 0 (they are never updated).
         LAPLACIAN: one value per node, shared by both directions;
         LINEARELASTIC: one per node and field, interleaved [f + 2*id]. */
      zeroL.calloc(mdsNfields*NnodesN1);
      o_pseudoInvDiagL = platform.malloc<dfloat>(zeroL);
      mdsSolver.ogsMasked.Scatter(o_pseudoInvDiagL, mdsSolver.o_pseudoInvDiag,
                                  mdsNfields, ogs::NoTrans);
    }

    if (mesh.rank==0) {
      if (mdsPseudoLocal)
        printf("MDS: element-local pseudo-time grid velocity (%s), converged start, then one Jacobi step (omega %g) per stage, one gather-scatter per call\n",
               mdsSolver.deform_laplace ? "LAPLACIAN" : "LINEARELASTIC", mdsPseudoOmega);
      else if (mdsPcg1)
        printf("MDS: EXPERIMENTAL PCG1 grid velocity, converged start, then one Jacobi-PCG iteration (no norm checks) per stage\n");
      else
        printf("MDS: pseudo-time grid velocity, converged start, then one Jacobi step (omega %g) per stage\n", mdsPseudoOmega);
    }
  }

  /* Combined element-local linear solve (see bns_t::MoveMeshLinearLocal) */
  mdsLinearLocal = settings.compareSetting("MESH VELOCITY METHOD", "LINEARSOLVELOCAL");
  if (mdsLinearLocal) {
    LIBP_ABORT("[MESH VELOCITY METHOD] LINEARSOLVELOCAL is implemented for 2D only",
               mesh.dim!=2);
    LIBP_ABORT("[MESH VELOCITY METHOD] LINEARSOLVELOCAL requires [MDS LINEAR SOLVER] PCG",
               !mdsSettings.compareSetting("LINEAR SOLVER", "PCG"));
    LIBP_ABORT("[MESH VELOCITY METHOD] LINEARSOLVELOCAL requires [MDS INITIAL GUESS STRATEGY] LAST",
               !mdsSettings.compareSetting("INITIAL GUESS STRATEGY", "LAST"));
    const int cgJacobi = mdsSettings.compareSetting("PRECONDITIONER", "JACOBI");
    LIBP_ABORT("[MESH VELOCITY METHOD] LINEARSOLVELOCAL requires [MDS PRECONDITIONER] JACOBI or NONE",
               !cgJacobi && !mdsSettings.compareSetting("PRECONDITIONER", "NONE"));

    const dlong NnodesN1 = meshN1.Nelements*meshN1.Np;

    memory<dfloat> zeroL;
    zeroL.calloc(4*NnodesN1);
    o_cgRB = platform.malloc<dfloat>(zeroL);
    zeroL.calloc(2*NnodesN1);
    o_cgU  = platform.malloc<dfloat>(zeroL);   // LAST starts from zero, as LINEARSOLVE
    o_cgR  = platform.malloc<dfloat>(zeroL);
    o_cgZ  = platform.malloc<dfloat>(zeroL);
    o_cgP  = platform.malloc<dfloat>(zeroL);
    o_cgAp = platform.malloc<dfloat>(zeroL);

    /* dot-product weights: 1/multiplicity of each unmasked node (over all
       ranks), 0 at masked nodes, so sum_i w_i a_i b_i over the local copies
       is the dot product of the assembled vectors */
    memory<dfloat> wL(NnodesN1);
    for (dlong n=0;n<NnodesN1;n++)
      wL[n] = (mdsSolver.mapB[n]>0) ? 0.0 : 1.0;
    mdsSolver.ogsMasked.GatherScatter(wL, 1, ogs::Add, ogs::Sym);
    for (dlong n=0;n<NnodesN1;n++)
      wL[n] = (mdsSolver.mapB[n]>0 || wL[n]==0.0) ? 0.0 : 1.0/wL[n];
    o_cgW = platform.malloc<dfloat>(wL);

    /* preconditioner on every local copy: the D^{-1} of the JACOBI
       preconditioner (built the same way, on the initial mesh), or 1 for
       NONE; 0 at masked nodes. LAPLACIAN: one value per node; LINEARELASTIC:
       one per node and field, interleaved [f + 2*id]. */
    if (cgJacobi) {
      mdsSolver.SetupPseudoTime();
      zeroL.calloc(mdsNfields*NnodesN1);
      o_pseudoInvDiagL = platform.malloc<dfloat>(zeroL);
      mdsSolver.ogsMasked.Scatter(o_pseudoInvDiagL, mdsSolver.o_pseudoInvDiag,
                                  mdsNfields, ogs::NoTrans);
    } else {
      memory<dfloat> oneL(mdsNfields*NnodesN1);
      for (dlong n=0;n<NnodesN1;n++)
        for (int f=0;f<mdsNfields;f++)
          oneL[f + mdsNfields*n] = (mdsSolver.mapB[n]>0) ? 0.0 : 1.0;
      o_pseudoInvDiagL = platform.malloc<dfloat>(oneL);
    }

    cgNblocks = std::min((NnodesN1+255)/256, (dlong)256);
    const dlong Npartial = 4*std::max(cgNblocks, (dlong)1);
    zeroL.calloc(Npartial);
    o_cgPartial = platform.malloc<dfloat>(zeroL);
    h_cgPartial = platform.hostMalloc<dfloat>(Npartial);
    cgRed.malloc(4);

    if (mesh.rank==0)
      printf("MDS: combined element-local linear solve (PCG, %s, LAST, %s)\n",
             cgJacobi ? "JACOBI" : "NONE",
             mdsSolver.deform_laplace
               ? "both directions per gather-scatter and reduction"
               : "LINEARELASTIC, one coupled system");
  }

  // Setup ALE velocity
  dlong NlocalAle = mesh.Nelements*mesh.Np;
  dlong NhaloAle = mesh.totalHaloPairs*mesh.Np;

  // mesh velocity at the interpolation nodes
  meshVelx.calloc(NlocalAle+NhaloAle);
  meshVely.calloc(NlocalAle+NhaloAle);
  o_meshVelx = platform.malloc<dfloat>(meshVelx);
  o_meshVely = platform.malloc<dfloat>(meshVely);

  if(mesh.dim==3){
    meshVelz.calloc(NlocalAle+NhaloAle);
    o_meshVelz = platform.malloc<dfloat>(meshVelz);
  }  

  o_VX  = platform.reserve<dfloat>(meshN1.Np*meshN1.Nelements*mesh.dim);
  o_VX0 = platform.reserve<dfloat>(meshN1.Np*meshN1.Nelements*mesh.dim);

  o_wJ0 = platform.reserve<dfloat>(mesh.Nelements);
  o_wJ0.copyFrom(mesh.o_wJ, mesh.Nelements, 0, properties_t("async", true));

  // compute samples of q at interpolation nodes
  q.malloc(Nlocal+Nhalo);
  o_q = platform.malloc<dfloat>(Nlocal+Nhalo);

  pmlq.malloc(mesh.NpmlElements*mesh.Np*Npmlfields);
  o_pmlq = platform.malloc<dfloat>(mesh.NpmlElements*mesh.Np*Npmlfields);

  mesh.MassMatrixKernelSetup(Nfields); // mass matrix operator

  // OCCA build stuff
  properties_t kernelInfo = mesh.props; //copy base occa properties

  //add boundary data to kernel info
  std::string dataFileName;
  settings.getSetting("DATA FILE", dataFileName);
  kernelInfo["includes"] += dataFileName;
  kernelInfoN1["includes"] += dataFileName;

  // ALE First order mesh properties
  kernelInfo["defines/" "p_NpN1"] = meshN1.Np;
  kernelInfo["defines/ p_NfieldsN1"] = mdsNfields;

  kernelInfo["defines/" "p_Nfields"]= Nfields;
  kernelInfo["defines/" "p_Npmlfields"]= Npmlfields;

  int maxNodes = std::max(mesh.Np, (mesh.Nfp*mesh.Nfaces));
  kernelInfo["defines/" "p_maxNodes"]= maxNodes;

  int Nmax = std::max(meshN1.Np, meshN1.Nfaces*meshN1.Nfp);
  kernelInfoN1["defines/" "p_Nmax"]= Nmax;

  int blockMax = 256;
  if (platform.device.mode()=="CUDA") blockMax = 512;

  int NblockV = std::max(1, blockMax/mesh.Np);
  kernelInfo["defines/" "p_NblockV"]= NblockV;

  int NblockVN1 = std::max(1, blockMax/meshN1.Np);
  kernelInfoN1["defines/" "p_NblockV"]= NblockVN1;
  kernelInfo["defines/" "p_NblockVN1"]= NblockVN1;

  int NblockS = std::max(1, blockMax/maxNodes);
  kernelInfo["defines/" "p_NblockS"]= NblockS;

  int NblockCub = std::max(1, blockMax/mesh.cubNp);
  kernelInfo["defines/" "p_NblockCub"]= NblockCub;

  // set kernel name suffix
  std::string suffix = mesh.elementSuffix();

  std::string oklFilePrefix = DBNS "/okl/";
  std::string oklFileSuffix = ".okl";

  std::string fileName, kernelName;

  // kernels from volume file
  fileName   = oklFilePrefix + "bnsVolume" + suffix + oklFileSuffix;
  kernelName = "bnsVolume" + suffix;
  volumeKernel =  platform.buildKernel(fileName, kernelName,
                                         kernelInfo);

  if (pmlcubature) {
    kernelName = "bnsPmlVolumeCub" + suffix;
    pmlVolumeKernel =  platform.buildKernel(fileName, kernelName,
                                         kernelInfo);
  } else {
    kernelName = "bnsPmlVolume" + suffix;
    pmlVolumeKernel =  platform.buildKernel(fileName, kernelName,
                                         kernelInfo);
  }

  // kernels from relaxation file
  fileName   = oklFilePrefix + "bnsRelaxation" + suffix + oklFileSuffix;
  kernelName = "bnsRelaxation" + suffix;
  relaxationKernel = platform.buildKernel(fileName, kernelName,
                                         kernelInfo);
  if (pmlcubature) {
    kernelName = "bnsPmlRelaxationCub" + suffix;
    pmlRelaxationKernel = platform.buildKernel(fileName, kernelName,
                                           kernelInfo);
  } else {
    pmlRelaxationKernel = platform.buildKernel(fileName, kernelName,
                                           kernelInfo);
  }


  // kernels from surface file
  fileName   = oklFilePrefix + "bnsSurface" + suffix + oklFileSuffix;
  if (settings.compareSetting("TIME INTEGRATOR","MRAB3") ||
      settings.compareSetting("TIME INTEGRATOR","MRSAAB3")) {
    kernelName = "bnsMRSurface" + suffix;
    surfaceKernel = platform.buildKernel(fileName, kernelName,
                                           kernelInfo);

    kernelName = "bnsMRPmlSurface" + suffix;
    pmlSurfaceKernel = platform.buildKernel(fileName, kernelName,
                                           kernelInfo);
  } else {
    kernelName = "bnsSurface" + suffix;
    surfaceKernel = platform.buildKernel(fileName, kernelName,
                                           kernelInfo);

    kernelName = "bnsPmlSurface" + suffix;
    pmlSurfaceKernel = platform.buildKernel(fileName, kernelName,
                                           kernelInfo);
  }

  // vorticity calculation
  fileName   = oklFilePrefix + "bnsVorticity" + suffix + oklFileSuffix;
  kernelName = "bnsVorticity" + suffix;

  vorticityKernel = platform.buildKernel(fileName, kernelName,
                                     kernelInfo);

  // // Q-Criterion calculation
  // fileName   = oklFilePrefix + "bnsQCriterion" + suffix + oklFileSuffix;
  // kernelName = "bnsQCriterion" + suffix;

  // qcriterionKernel = platform.buildKernel(fileName, kernelName,
  //                                    kernelInfo);                                     

  if (mesh.dim==2) {
    fileName   = oklFilePrefix + "bnsInitialCondition2D" + oklFileSuffix;
    initialConditionKernel = platform.buildKernel(fileName,
                                                  "bnsInitialCondition2D",
                                                  kernelInfo);
    pmlInitialConditionKernel = platform.buildKernel(fileName,
                                                  "bnsPmlInitialCondition2D",
                                                  kernelInfo);

    // ALE Initial Position
    kernelName = "bnsInitialPosition2D";
    initialPositionKernel  = platform.buildKernel(fileName, kernelName, kernelInfo);

  } else {
    fileName   = oklFilePrefix + "bnsInitialCondition3D" + oklFileSuffix;
    initialConditionKernel = platform.buildKernel(fileName,
                                                  "bnsInitialCondition3D",
                                                  kernelInfo);
    pmlInitialConditionKernel = platform.buildKernel(fileName,
                                                  "bnsPmlInitialCondition3D",
                                                  kernelInfo);

    // ALE Initial Position
    kernelName = "bnsInitialPosition3D";
    initialPositionKernel = platform.buildKernel(fileName, kernelName, kernelInfo);
  }

  // ALE Kernels
  fileName  = oklFilePrefix + "bnsExplicitDeformation" + suffix + oklFileSuffix;
  if(settings.compareSetting("ALE TEST", "BOX")){
    testCase = 1;
    kernelName = "explicitDeformationBox" + suffix;
    explicitDeformationKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
  } else if(settings.compareSetting("ALE TEST", "PLUNGINGAIRFOIL")){
    testCase = 2;
    kernelName = "explicitDeformationAirfoil" + suffix;
    explicitDeformationKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);    
  } else if(settings.compareSetting("ALE TEST", "SOLVEMESH")){
    testCase = 3;
  } else if(settings.compareSetting("ALE TEST", "TGV")){
    testCase = 4;
    kernelName = "explicitDeformationTGV" + suffix;
    explicitDeformationKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
  } else if(settings.compareSetting("ALE TEST", "CARANGIFORMFISH")){
    testCase = 5;
    kernelName = "explicitDeformationFish" + suffix;
    explicitDeformationKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
  } else {
    LIBP_FORCE_ABORT("Requested ALE TEST not found.");
  }

  // Relative Jacobian Kernel
  fileName = oklFilePrefix + "bnsRelativeJacobian" + suffix + oklFileSuffix;
  kernelName = "relativeJacobian" + suffix;
  relativeJacobianKernel = platform.buildKernel(fileName, kernelName, kernelInfo);

  fileName = oklFilePrefix + "bnsInterpolateDeformation" + suffix + oklFileSuffix;
  kernelName = "interpolateVelocity" + suffix;
  velInterpolationKernel = platform.buildKernel(fileName, kernelName, kernelInfo); // kernelInfo of high order

  kernelName = "interpolatePosition" + suffix;
  posInterpolationKernel = platform.buildKernel(fileName, kernelName, kernelInfo); // kernelInfo of high order

  fileName  = oklFilePrefix + "bnsUpdateGeometricFactors" + suffix + oklFileSuffix;
  kernelName = "updateVgeo" + suffix;
  updateVgeoKernel = platform.buildKernel(fileName, kernelName, kernelInfo);

  kernelName = "updateSgeo" + suffix;
  updateSgeoKernel = platform.buildKernel(fileName, kernelName, kernelInfo);

  fileName   = oklFilePrefix + "bnsAleSurface" + suffix + oklFileSuffix;
  kernelName = "bnsAleSurface" + suffix;
  aleSurfaceKernel = platform.buildKernel(fileName, kernelName, kernelInfo);

  fileName   = oklFilePrefix + "bnsAleVolume" + suffix + oklFileSuffix;
  kernelName = "bnsAleVolume" + suffix;
  aleVolumeKernel = platform.buildKernel(fileName, kernelName, kernelInfo);

  fileName   = oklFilePrefix + "bnsAleRhs" + suffix + oklFileSuffix;
  if (mdsSettings.compareSetting("DEFORMATION METHOD", "LINEARELASTIC")){
    kernelName = "aleRhsLinElastic" + suffix;
    aleRhsKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    kernelName = "aleBCLinElastic" + suffix;
    aleBCKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
  }else if(mdsSettings.compareSetting("DEFORMATION METHOD", "LAPLACIAN")){
    kernelName = "aleRhsLaplace" + suffix;
    aleRhsKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    kernelName = "aleBCLaplace" + suffix;
    aleBCKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
  }

  if (mdsPseudoLocal) {
    // LINEARELASTIC: the elasticity residual and the per-field update
    const std::string leName = mdsSolver.deform_linElastic ? "LinElastic" : "";
    fileName   = oklFilePrefix + "bnsAlePseudoLocal" + suffix + oklFileSuffix;
    kernelName = "alePseudoLocalResidual" + leName + suffix;
    pseudoLocalResidualKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    kernelName = "alePseudoLocalUpdate" + leName + suffix;
    pseudoLocalUpdateKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    kernelName = "alePseudoLocalPack" + suffix;
    pseudoLocalPackKernel = platform.buildKernel(fileName, kernelName, kernelInfoN1);
  }

  if (mdsLinearLocal) {
    // LINEARELASTIC: elasticity residual and Ax, per-field Jacobi diagonal
    const std::string leName = mdsSolver.deform_linElastic ? "LinElastic" : "";
    fileName   = oklFilePrefix + "bnsAleLinearLocal" + suffix + oklFileSuffix;
    kernelName = "alePcgLocalResidual" + leName + suffix;
    cgResidualKernel  = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    kernelName = "alePcgLocalAx" + leName + suffix;
    cgAxKernel        = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    kernelName = "alePcgLocalCopy" + suffix;
    cgCopyKernel      = platform.buildKernel(fileName, kernelName, kernelInfoN1);
    cgInitNormsKernel = platform.buildKernel(fileName, "alePcgLocalInitNorms", kernelInfoN1);
    cgPreconDotKernel = platform.buildKernel(fileName, "alePcgLocalPreconDot" + leName, kernelInfoN1);
    cgDotKernel       = platform.buildKernel(fileName, "alePcgLocalDot", kernelInfoN1);
    cgUpdateKernel    = platform.buildKernel(fileName, "alePcgLocalUpdate", kernelInfoN1);
  }
}
