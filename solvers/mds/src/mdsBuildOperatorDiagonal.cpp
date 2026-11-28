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

void mds_t::BuildOperatorDiagonal(memory<dfloat>& diagA){

  if(Comm::World().rank()==0) {printf("Building diagonal...");fflush(stdout);}

  /* element-local diagonal, Nfields values per node, interleaved
     [element][node][field] as the gathered vectors of the solve            */
  memory<dfloat> diagAL(mesh.Np*mesh.Nelements*Nfields);

  switch(mesh.elementType){
  case Mesh::TRIANGLES:
    if (deform_linElastic) BuildOperatorDiagonalLinElasticTri2D(diagAL);
    else                   BuildOperatorDiagonalLaplacianTri2D(diagAL);
    break;
  case Mesh::TETRAHEDRA:
    LIBP_ABORT("LINEARELASTIC operator diagonal is implemented for triangles only",
               deform_linElastic);
    BuildOperatorDiagonalLaplacianTet3D(diagAL); break;
  case Mesh::QUADRILATERALS:
    LIBP_FORCE_ABORT("Quadrilaterals are not supported yet for mesh deformation!");
  case Mesh::HEXAHEDRA:
    LIBP_FORCE_ABORT("Hexahedral elements are not supported yet for mesh deformation!");
  }

  // gather the diagonal to assemble it
  ogsMasked.Gather(diagA, diagAL, Nfields, ogs::Add, ogs::Trans);

  if(Comm::World().rank()==0) printf("done.\n");
}

void mds_t::BuildOperatorDiagonalLaplacianTri2D(memory<dfloat>& A) {

  for(dlong eM=0;eM<mesh.Nelements;++eM){
    dlong gbase = eM*mesh.Nggeo;
    dfloat Grr = mesh.ggeo[gbase + mesh.G00ID];
    dfloat Grs = mesh.ggeo[gbase + mesh.G01ID];
    dfloat Gss = mesh.ggeo[gbase + mesh.G11ID];

    // variable diffusion coefficient
    const dfloat gammaElement = gamma[eM];

    /* start with stiffness matrix  */
    for(int n=0;n<mesh.Np;++n){
      if (mapB[n+eM*mesh.Np]!=1) { //dont fill rows for masked nodes
        A[eM*mesh.Np+n]  = gammaElement*Grr*mesh.Srr[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Grs*mesh.Srs[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Gss*mesh.Sss[n+n*mesh.Np];
      } else {
        A[eM*mesh.Np+n] = 1; //just put a 1 so A is invertable
      }
    }
  }
}

/* Diagonal of the LINEARELASTIC element operator of
   mdsPartialAxLinElasticTri2D, both fields of every node (interleaved):

     A_uu(n,n) = gamma_e J [ (lambda+2mu) Kxx(n,n) + mu Kyy(n,n) ]
     A_vv(n,n) = gamma_e J [ mu Kxx(n,n) + (lambda+2mu) Kyy(n,n) ]

   with K_ab(n,n) = int (d_a phi_n)(d_b phi_n) from the reference matrices
   Srre, Srse, Ssre, Ssse (diagonal entries, so the storage order does not
   matter). Uses the host geometric factors, i.e. the mesh at setup.        */
void mds_t::BuildOperatorDiagonalLinElasticTri2D(memory<dfloat>& A) {

  const int Np = mesh.Np;

  for(dlong eM=0;eM<mesh.Nelements;++eM){
    const dlong vbase = eM*mesh.Nvgeo;
    const dfloat rx = mesh.vgeo[vbase + mesh.RXID];
    const dfloat ry = mesh.vgeo[vbase + mesh.RYID];
    const dfloat sx = mesh.vgeo[vbase + mesh.SXID];
    const dfloat sy = mesh.vgeo[vbase + mesh.SYID];
    const dfloat gJ = gamma[eM]*mesh.wJ[eM];

    for(int n=0;n<Np;++n){
      const dlong id = n + eM*Np;
      if (mapB[id]!=1) { //dont fill rows for masked nodes
        const dfloat Srr = mesh.Srre[n+n*Np];
        const dfloat Srs = mesh.Srse[n+n*Np];
        const dfloat Ssr = mesh.Ssre[n+n*Np];
        const dfloat Sss = mesh.Ssse[n+n*Np];

        const dfloat Kxx = rx*rx*Srr + rx*sx*(Srs+Ssr) + sx*sx*Sss;
        const dfloat Kyy = ry*ry*Srr + ry*sy*(Srs+Ssr) + sy*sy*Sss;

        A[0 + Nfields*id] = gJ*((lambda+2*mu)*Kxx + mu*Kyy);
        A[1 + Nfields*id] = gJ*(mu*Kxx + (lambda+2*mu)*Kyy);
      } else {
        A[0 + Nfields*id] = 1; //just put a 1 so A is invertable
        A[1 + Nfields*id] = 1;
      }
    }
  }
}

void mds_t::BuildOperatorDiagonalLaplacianTet3D(memory<dfloat>& A) {

  for(dlong eM=0;eM<mesh.Nelements;++eM){
    dlong gbase = eM*mesh.Nggeo;
    dfloat Grr = mesh.ggeo[gbase + mesh.G00ID];
    dfloat Grs = mesh.ggeo[gbase + mesh.G01ID];
    dfloat Grt = mesh.ggeo[gbase + mesh.G02ID];
    dfloat Gss = mesh.ggeo[gbase + mesh.G11ID];
    dfloat Gst = mesh.ggeo[gbase + mesh.G12ID];
    dfloat Gtt = mesh.ggeo[gbase + mesh.G22ID];

    // variable diffusion coefficient
    const dfloat gammaElement = gamma[eM];

    /* start with stiffness matrix  */
    for(int n=0;n<mesh.Np;++n){
      if (mapB[n+eM*mesh.Np]!=1) { //dont fill rows for masked nodes
        A[eM*mesh.Np+n]  = gammaElement*Grr*mesh.Srr[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Grs*mesh.Srs[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Grt*mesh.Srt[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Gss*mesh.Sss[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Gst*mesh.Sst[n+n*mesh.Np];
        A[eM*mesh.Np+n] += gammaElement*Gtt*mesh.Stt[n+n*mesh.Np];
      } else {
        A[eM*mesh.Np+n] = 1; //just put a 1 so A is invertable
      }
    }
  }
}
