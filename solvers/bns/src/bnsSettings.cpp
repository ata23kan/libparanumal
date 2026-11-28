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

//settings for bns solver
bnsSettings_t::bnsSettings_t(comm_t& _comm):
  settings_t(_comm) {

  newSetting("DATA FILE",
             "data/bnsTalorVortex2D.h",
             "Boundary and Initial conditions header");

  newSetting("SPEED OF SOUND",
             "1.0",
             "Speed of sound in fluid");

  newSetting("VISCOSITY",
             "1.0",
             "Fluid viscosity");

  newSetting("PML PROFILE ORDER",
             "4",
             "Polynomial degree of PML damping");

  newSetting("PML SIGMAX MAX",
             "100",
             "Coefficent of polynomial PML damping in x direction");

  newSetting("PML SIGMAY MAX",
             "100",
             "Coefficent of polynomial PML damping in y direction");

  newSetting("PML SIGMAZ MAX",
             "100",
             "Coefficent of polynomial PML damping in z direction");

  newSetting("PML INTEGRATION",
             "COLLOCATION",
             "Type of integration rule to PML damping profile",
             {"COLLOCATION", "CUBATURE"});

  newSetting("TIME INTEGRATOR",
             "DOPRI5",
             "Time integration method",
             {"AB3", "SAAB3", "DOPRI5", "LSERK4", "SARK4", "SARK5", "MRAB3", "MRSAAB3"});

  newSetting("CFL NUMBER",
             "1.0",
             "Multiplier for timestep stability bound");

  newSetting("START TIME",
             "0",
             "Start time for time integration");

  newSetting("FINAL TIME",
             "10",
             "End time for time integration");

  newSetting("OUTPUT INTERVAL",
             ".1",
             "Time between printing output data");

  newSetting("OUTPUT TO FILE",
             "FALSE",
             "Flag for writing fields to VTU files",
             {"TRUE", "FALSE"});

  newSetting("OUTPUT FILE NAME",
             "bns");

  newSetting("ALE TEST",
             "SOLVEMESH",
             "ALE Test Case",
             {"BOX", "PLUNGINGAIRFOIL", "TGV", "CARANGIFORMFISH", "SOLVEMESH"});

  newSetting("MESH VELOCITY METHOD",
             "LINEARSOLVE",
             "SOLVEMESH grid velocity: linear solve, or pseudo-time relaxation of the same problem in every RK stage (PSEUDOTIME: gathered dofs; PSEUDOTIMELOCAL: element-local storage, one gather-scatter per call; LINEARSOLVELOCAL: the linear solve with both directions combined in element-local storage, one gather-scatter per operator; the LOCAL variants are 2D Laplacian only)",
             {"LINEARSOLVE", "LINEARSOLVELOCAL", "PSEUDOTIME", "PSEUDOTIMELOCAL", "PCG1"});

  newSetting("PSEUDO TIME JACOBI WEIGHT",
             "0.6666666666666667",
             "PSEUDOTIME: Jacobi weight omega = pseudo-time step of v <- v + omega D^{-1}(b - A v); stable for omega*lambda_max(D^{-1}A) < 2");

  newSetting("MOVEMESH TIMING",
             "FALSE",
             "Time every MoveMesh call (adds a device sync and a barrier at the start and end of each call)",
             {"TRUE", "FALSE"});

  newSetting("REPORT FORCES",
             "FALSE",
             "Compute and write the wall force history at every Report call",
             {"TRUE", "FALSE"});

  mdsAddSettings(*this, "MDS ");
  parAlmond::AddSettings(*this, "MDS ");
  
}

void bnsSettings_t::report() {

  if (comm.rank()==0) {
    std::cout << "BNS Settings:\n\n";
    reportSetting("DATA FILE");
    reportSetting("SPEED OF SOUND");
    reportSetting("VISCOSITY");
    reportSetting("PML PROFILE ORDER");
    reportSetting("PML SIGMAX MAX");
    reportSetting("PML SIGMAY MAX");
    reportSetting("PML SIGMAZ MAX");
    reportSetting("PML INTEGRATION");
    reportSetting("TIME INTEGRATOR");
    reportSetting("START TIME");
    reportSetting("FINAL TIME");
    reportSetting("OUTPUT INTERVAL");
    reportSetting("OUTPUT TO FILE");
    reportSetting("MESH VELOCITY METHOD");
    if (compareSetting("MESH VELOCITY METHOD","PSEUDOTIME") ||
        compareSetting("MESH VELOCITY METHOD","PSEUDOTIMELOCAL"))
      reportSetting("PSEUDO TIME JACOBI WEIGHT");
    reportSetting("MOVEMESH TIMING");
    reportSetting("REPORT FORCES");
    reportSetting("OUTPUT FILE NAME");
    reportSetting("MDS DEFORMATION METHOD");
    if (compareSetting("MDS DEFORMATION METHOD","LINEARELASTIC")) {
      reportSetting("MDS LAMBDA");
      reportSetting("MDS MU");
      reportSetting("MDS LINEAR ELASTIC GAMMA SCALING");
    }
  }
}

void bnsSettings_t::parseFromFile(platformSettings_t& platformSettings,
                                  meshSettings_t& meshSettings,
                                  const std::string filename) {
  //read all settings from file
  settings_t s(comm);
  s.readSettingsFromFile(filename);

  for(auto it = s.settings.begin(); it != s.settings.end(); ++it) {
    setting_t& set = it->second;
    const std::string name = set.getName();
    const std::string val = set.getVal<std::string>();
    if (platformSettings.hasSetting(name))
      platformSettings.changeSetting(name, val);
    else if (meshSettings.hasSetting(name))
      meshSettings.changeSetting(name, val);
    else if (hasSetting(name)) //self
      changeSetting(name, val);
    else  {
      LIBP_FORCE_ABORT("Unknown setting: [" << name << "] requested");
    }
  }
}


mdsSettings_t bnsSettings_t::extractMdsSettings(){

  mdsSettings_t mdsSettings(comm);

  for(auto it = mdsSettings.settings.begin(); it != mdsSettings.settings.end(); ++it) {
    setting_t& set = it->second;
    const std::string name = set.getName();

    std::string val;
    getSetting("MDS "+name, val);

    set.updateVal(val);
  }

  return mdsSettings;
}