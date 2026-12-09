README for LAMMPS Simulations

This folder contains the scripts used to build the PbS nanocrystal (NC) geometries, add ligands, generate LAMMPS input files, and analyze the MD simulations shown in the main text.

NOTE: The simulations were run with a custom build of LAMMPS and a custom force field (SMRFF-type parameters are listed in the SI). The LAMMPS build is not included in the ZIP file; see the "LAMMPS Build" section below. Scripts that need the custom build are marked.

%%%%%%%%%%%%%%%%%%%%%
%%% PYTHON Script %%%
%%%%%%%%%%%%%%%%%%%%%

Python [VERSION] with NumPy [VERSION] and Squid [VERSION / COMMIT]

generate_ncs.py
Geometry generation script. Builds a faceted cubic rock-salt PbS NC (dim=20, spacing=3.6 Angstroms, 4848 atoms), replaces randomly chosen surface Pb ions on the {100}, {110}, and {111} facets with lead oleate ligands, and places pairs of ligand-coated NCs side by side along x. Run with "python generate_ncs.py". Settings (ligands per facet, number of pairs, gap, and which xyz files to write) are set at the bottom of the script. Ligand placement is seeded, so output is reproducible. Requires lead_oleate_cg.cml.

[LAMMPS_INPUT_SCRIPT].py
Script that generates the LAMMPS input and data files from the xyz geometries. Describe: what it needs as input, what files it writes, and which parameters (temperature, timestep, run length, etc.) are set inside.

[ANALYSIS_SCRIPT].py
Analysis script for [DESCRIBE: e.g., interaction energies, ligand coverage, RDFs]. Reads [INPUT FILES] and reproduces the data in Figures [X, Y, Z] of the main text.

%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%
%%% Input Files %%%
%%%%%%%%%%%%%%%%%%%%%

lead_oleate_cg.cml
CML file of the lead oleate ligand template used by generate_ncs.py. The Pb atom is the attachment point that replaces a surface Pb ion of the NC.

[FORCE_FIELD_FILE(S)]
Force field parameters used in the simulations, in machine-readable form. The same parameters are tabulated in the SI. The functional form of the model is described in [CITATION TO PREVIOUS PUBLICATION].

%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%
%%% LAMMPS Build %%%
%%%%%%%%%%%%%%%%%%%%%

Simulations were performed with a custom build of LAMMPS [VERSION / COMMIT] that implements the force field above. [DESCRIBE: how it differs from the stock release, and where the source, patch, or archive can be obtained (repository, DOI, or by request from the corresponding author).]

Running the LAMMPS simulations requires this build. The geometry generation and analysis scripts do not.

%%%%%%%%%%%%%%%%%%%%%

%%%%%%%%%%%%%%%%%%%%%%%%%
%%% Simulation Output %%%
%%%%%%%%%%%%%%%%%%%%%%%%%

Example output files for [SYSTEM DESCRIPTION]

[SAMPLE_GEOMETRY].xyz
Example NC pair geometry produced by generate_ncs.py, used as the starting configuration.

[SAMPLE_TRAJECTORY_OR_LOG]
Example [trajectory / thermo log] from a short simulation. This file serves as input to the analysis script provided and shows the results that should come back from running the included files.

Reading xyz and LAMMPS trajectory files is readily available using the OVITO visualization software.

%%%%%%%%%%%%%%%%%%%%%%%%%