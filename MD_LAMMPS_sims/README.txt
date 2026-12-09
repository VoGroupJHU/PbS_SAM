README for LAMMPS Simulations

This folder contains the scripts used to build the PbS nanocrystal (NC) geometries, add ligands, and generate LAMMPS input files.

NOTE: The simulations were run with a custom build of LAMMPS and a custom force field (SMRFF-type parameters are listed in the SI). The LAMMPS build is not included in the ZIP file.

%%%%%%%%%%%%%%%%%%%%%%
%%% Python Scripts %%%
%%%%%%%%%%%%%%%%%%%%%%

generate_ncs.py
    Geometry generation script. Builds a faceted cubic rock-salt PbS NC (dim=20, spacing=3.6 angstroms, 4848 atoms), replaces randomly chosen surface Pb ions on the {100}, {110}, and {111} facets with lead oleate ligands, and places pairs of ligand-coated NCs side by side along x. Run with "python generate_ncs.py". Settings (ligands per facet, number of pairs, gap, and which xyz files to write) are set at the bottom of the script. Ligand placement is seeded, so output is reproducible. Requires lead_oleate_cg.cml.

write_input_file.py
    Script that generates the LAMMPS input and data files from the xyz geometries.

sample_run.py
    Script used to submit the LAMMPS MD simulation to the SLURM job scheduler.

%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%
%%% Geometry Files %%%
%%%%%%%%%%%%%%%%%%%%%%

lead_oleate_cg.cml
    CML file of the lead oleate ligand template used by generate_ncs.py. The Pb atom is the attachment point that replaces a surface Pb ion of the NC.

dppc.xyz
    XYZ file of 1,2-Dipalmitoylphosphatidylcholine.

dmpc.xyz
    XYZ file of 1,2-Dimyristoyl-sn-glycero-3-phosphocholine.

dlpc.xyz
    XYZ file of 1,2-Dilauroyl-sn-glycero-3-phosphocholine.

sample_packmol_script.inp
    Input script for building the monolayer using PACKMOL.

%%%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%
%%% Parameter Files %%%
%%%%%%%%%%%%%%%%%%%%%%%

bonding_parameters.txt
    Text file containing all the bonding parameters for the atom types used in MD simulations.

smrff_parameters.txt
    Text file containing all parameters requried for SMRFF.


%%%%%%%%%%%%%%%%%%%%%%%