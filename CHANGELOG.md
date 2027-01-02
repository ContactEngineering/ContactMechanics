<!--
Don't edit this file by hand. Each PR adds its entry as a fragment in
changelog.d/, and the release turns the fragments into a new version section
here with towncrier. Style rules, file names and the release steps are in
changelog.d/README.md.

Style, in short: newest version first, headed `vX.Y.Z (DDMonYY)` and
underlined with dashes. One bullet per user-visible change, at most two lines
(about 200 characters), starting with ENH:, BUG:, API:, PERF:, SEC:, BUILD:,
MAINT:, TST:, DOC: or CI:. Say what changed for the user and, if useful, why
or by how much. Name only public API (functions, classes, arguments), and only
where needed, e.g. for an API: change; no internal names, environment
variables, commit, PR or issue references; no trailing period.
-->

Change log for ContactMechanics
===============================

<!-- towncrier release notes start -->

v1.10.0 (02Jan27)
-----------------

- API: Removed the unused function `compute_wavevectors`
- DOC: Usage guide explains the signs of forces and describes the installed command line
  tool

v1.9.1 (30Dec26)
----------------

- BUILD: The package is uploaded to PyPI again; version 1.9.0 is only on GitHub, as its
  upload failed
- CI: The upload to PyPI uses a trusted publisher instead of a stored token

v1.9.0 (30Dec26)
----------------

- API: Removed unused substrate base classes and FFT helpers
- API: Default force tolerance scales with modulus and grid; Polonsky-Keer warns when it
  does not converge
- API: Nonperiodic substrates warn when the contact reaches the boundary
- API: Contact calculations iterate until convergence by default; this is slower but avoids
  unconverged steps near full contact
- API: Polonsky & Keer solver measures the change of the displacements between iterations on
  the topography only, not in the padding region
- API: The normal force is positive for compressive contact, also after evaluating the
  elastic energy
- ENH: Nonperiodic substrates accept a Poisson ratio
- ENH: Command line tool uses the same load steps as the pipeline, can set the number of
  steps and reports convergence
- ENH: Polonsky-Keer accepts a hardness that varies in space; plastic deformation only
  occurs where the material flows
- ENH: Primal solver supports nonperiodic substrates and logging
- BUG: Green's function of nonperiodic substrates is accurate to 1e-10 on large grids
  (previously 1e-4)
- BUG: Periodic substrates no longer crash in 1D with a vanishing stiffness of the uniform
  mode or for incompressible layers
- BUG: Anisotropic Green's function works for all crystal orientations, the isotropic one
  for small wavevectors
- BUG: Semi-periodic substrates converge with the number of periodic images and work in
  parallel runs
- BUG: Polonsky-Keer could stall near full contact and return a wrong contact area; on 81
  test problems it now always converges
- BUG: Automatic load steps work for topographies with nonzero mean height
- BUG: Reading NetCDF output works without the netCDF4 package
- BUG: Command line tool: displacement mode works, contact maps include plastic points and
  plastic deformation is reset between steps
- BUG: Polonsky-Keer no longer crashes or stalls for flat punches
- BUG: Cone reference solution: correct contact area, displacements independent of the
  sampling points
- BUG: Hertz reference stresses are accurate close to the center and the surface
- BUG: Greenwood-Tripp reference solution converges to the requested tolerance
- BUG: NetCDF output: global attributes and files of the AMBER convention can be read with
  both backends; rigid surfaces of different size work
- BUG: Loggers without output file no longer keep all output in memory
- BUG: Inverse of the profile function of the Greenwood-Tripp solution failed for
  intermediate values
- BUG: Contact systems can be created from a file without specifying the physical sizes
- BUG: Checking whether a contact system supports a topography failed
- BUG: Default tolerances of the primal and dual solvers scale with the problem instead of
  depending on the system of units
- BUG: Primal and dual solvers reported wrong forces and gaps after converging; the state is
  now computed from the solution
- BUG: Sign and grid of the substrate force no longer depend on the solver that computed the
  state
- BUG: Primal and dual solvers no longer crash without an initial guess; the dual energy is
  correct in parallel runs
- PERF: Polonsky & Keer solver and nonperiodic substrates need about half the memory;
  `evaluate_disp` takes an `out` array
- MAINT: Changelog entries are fragments in changelog.d/, which a release turns into the
  changelog with towncrier, so open pull requests no longer conflict there
- MAINT: Python 3.11 or later is required
- MAINT: Require numpy 2.2.5 or later (older versions break the FFT engine), scipy 1.13 or
  later and a recent DiscoverVersion
- DOC: The contact area returned by the pipeline is the fractional area
- DOC: Example notebooks are part of the documentation; the documentation shows the
  parameters of constructors
- DOC: Self-contained examples for the size of contact patches and the contact area as a
  function of load
- DOC: Sign conventions of forces and the results of the solvers
- CI: The online documentation is updated again when changes are merged
- CI: Tests must cover at least 90% of the code
- CI: Test Python 3.15 and the oldest supported versions of all dependencies
- CI: New commits are checked for passwords, keys and tokens
- CI: A release tag creates its page on GitHub from the changelog

v1.8.3 (28Jul26)
----------------
- MAINT: Bump required muGrid version to >=1.0

v1.8.2 (25Jul26)
----------------
- MAINT: fix compatibility with NuMPI 0.12 API
- MAINT: remove pytest-flake8 optional dependency


v1.8.1 (19Mar26)
----------------
- MAINT: fix compatibility with Pandas 3 

v1.8.0 (14Jan26)
----------------

- MAINT: Updated examples to current API
- MAINT: Formatting with black
- CI: Update actions/checkout to v5 and actions/setup-python to v6

v1.7.0 (29Oct25)
-----------------

- ENH: semiperiodic elastic halfspace
- ENH: Dual proxy works in parallel 
- ENH: dual minimize proxy for now also works on nonperiodic substrates (i.e. with padding)

v1.6.1 (13May25)
----------------

- MAINT: Drop python 3.8 support
- TST: adapt to changes in convergence messages in scipy 


v1.6.0 (23Dec24)
----------------

- MAINT: Support for muFFT >= 0.93.0
- MAINT Bumped SurfaceTopography to 1.17.1

v1.5.0 (02Aug24)
----------------

- MAINT: Support for numpy >= 2.0.0

v1.4.0 (11June24)
-----------------

- MAINT: Bumped SurfaceTopography to 1.13.0
- MAINT: Switched from muSpectre to muFFT

v1.3.0 (20Apr24)
----------------

- API: Homogeneized solver naming convention to use hypens rather than
  underscores
- MAINT: Bumped NuMPI to 0.5.0
- MAINT: Changed version discovery to use the `DiscoverVersion` package

v1.2.1 (16June24)
-----------------

- MAINT: Limit numpy to <2.0 (because of compatibility issues)

- v1.2.0 (14Jan24)
----------------

- MAINT: Compatiblity with SurfaceTopography 1.12.x
- MAINT: Update NuMPI-dependency to 0.4.0 for modern build system
- BUG: Fixed `make_contact_system` pipeline function

v1.1.1 (29Jan23)
----------------

- BUG: Fixed discover of version when in a git repository that is not the
  source directory of ContactMechanics

v1.1.0 (31Dec22)
----------------

- API: `hard_wall.py` is now installed as `ce_hard_wall`
- BUILD: Changed build/packaging from setuptools to flit
- MAINT: Compatibility with optimizers of scipy 1.93

v1.0.0 (23Jul22)
----------------

- MAINT: Bumped version to 1.0 (otherwise identical to 0.93.0)

v0.93.0 (24May22)
-----------------

- API: `callback` argument of optimizer was renamed to `results_callback`
- ENH: Improved algorithm for pure plastic calculations (#68)
- ENH: Pipeline function for contact calculations (#44, #65)
- ENH: Report bibliography (#52)
- MAINT: Removed buffer copy (#39)
- MAINT: Removed `disp_scale` (#29)
- MAINT: Renamed `prestol` to `forcetol` force consistent naming
  (addressed aspects of #28)

v0.92.0 (12Apr22)
-----------------

- BUG: hard_wall.py under pressure control was not working anymore 
- BUG: hardness was ignored in hard_wall (closes #59)
- TST: test hard_wall.py with pytest
- ENH: Emulation of scanning probe images
- DOC: repaired example notebooks

v0.91.0 (9Sep21)
----------------

- DOC: example file for the use of NuMPI's CCGs 
- TST: testing the NuMPI CCGs on nonadhesive primal and dual contact problems
- ENH: use NuMPI CCG also on nonperiodic problem
- ENH: parallelize the primal (gap as variable) objective
- BUG: repair 1D periodic substrate
- ENH: minimize proxy for primal (minimize wrt. gap) and dual (minimize wrt. pressure) formulation 
- Drop support for Python 3.5
- API: ConstrainedConjugateGradients, minimize_proxy: 
    changed disp0 to initial_displacements. 
- API: ConstrainedConjugateGradients, NonSmooth minimize_proxy: 
    added possibility to directly give initial_forces

v0.90.1 (23Jul20)
-----------------

- MAINT: Bumped muFFT dependency to v0.10.0
- MAINT: Avoid unnecessary buffer copies in FFT

v0.90.0 (29Jun20)
-----------------

- Refactored PyCo code into three separate Python modules:
  SurfaceTopography, ContactMechanics and Adhesion
- muFFT dependency updated to muFFT-0.9.3
- Moved documentation from README.md to the docs folder 

Change log for PyCo (previous name of the package)
==================================================

v0.57.0 (15May20)
-----------------

- MAINT: Support for new, rewritten muFFT bindings
- ENH: Bicubic interpolation of two-dimensional topography maps
- ENH: Fourier derivative of topography
- BUG: Computation of plastic area is now parallelized (#303)
- BUG: Info dictionary mutable from user 

v0.56.0 (26Feb20)
-----------------

- ENH: Change orientation of some readers such that all topographies
       look like the image in Gwyddion when plotted with
       "pcolormesh(t.heights().T)" (#295)
- BUG: Fixes unknown unit "um" when reading mi file (#296)
- BUG: Fixes missing channel name for mi files (#294)
- ENH: generate self-affine random surfaces by specifying the self-affine prefactor (#261, #278, #279)
- BUG: now fourier synthesis can generate Linescans again (#277, #279)


v0.55.0 (14Feb20)
-----------------

- API: Readers now report channel info in ChannelInfo class,
       fixes inconsistencies in reporting channel information (#190, #192, #236)
- ENH: Readers report format identifier and are self-documented (#229, #238)
- ENH: Readers now support Gwyddion's text export format for English and German locale (#230)
- ENH: DI reader now read acquisition date and stores it in the info dictionary
- BUG: DI reader autodetection did not work (#258)
- BUG: Fixes orientation for DI files (#291)
- DOC: Added notebook showing how 2D topographies can be plotted
- TST: Added demo notebook which shows how to plot 2D topographies
- ENH: adhesive ideal plastic simulations with Softwall system (#260, #283)

v0.54.4 (20Dec19)
-----------------

- BUG: Fixes missing 'nb_grid_pts' key in channels from IBW reader

v0.54.3 (20Dec19)
-----------------

- BUG: Fixes assertion because of wrong number of channel names (#252)

v0.54.2 (13Dec19)
-----------------

- BUG: fix rms_laplacian for periodic topographies (#247)

v0.54.1 (13Dec19)
-----------------

- ENH: higher order derivative for periodic surface (#234,#227)
- ENH: new reader for Igor Binary Wave files (IBW) (#224)
- BUG: opdx reader can now handle binary filestreams (#209)
- BUG: store and restore periodic flag in NonuniformTopography (#240)

v0.54.0 (06Dec19)
-----------------

- MAINT: correct installation problems because Eigen repository has moved
- ENH: anisotropic cubic Green's Functions 
- BUG: NPY reader can now handle filestreams (#209, NUMPI/#24)
- BUG: opdx reader can now handle filestreams (#209)

v0.53.1 (21Nov19)
-----------------
- API: Detrended Topographies with mode "center" keep is_periodic property. Other modes lead to is_periodic=False. 
  See pastewka/TopoBank/#347

v0.53.0 (20Nov19)
-----------------

- API: ability to set periodic property of HeightContainer in reader.topography (#198)
- API: default window for computing PSD is choosen according to topography.is_periodic (#217)
- Feature: interpolate_fourier pipeline function
- API: Default of check_boundaries in FreeSystem is False
- Bug fix: fourier synthesis had a padding line in the generation of topographies with odd number of points (#202)
- Bug fix: `topography.rms_curvature` no returns rms_curvature, previously rms_laplacian (#200)
- gnuplot scripts to plot logger output

v0.52.0 (25Aug19)
-----------------

- API: Return contact map (the 'active set') from constrained conjugate gradient
- Bug fix: `assign_patch_numbers` was broken on some configurations since v0.51.2

v0.51.2 (8Aug19)
----------------

- Bug fix: `assign_patch_numbers` crashed for maps larger that 64k x 64k (#191)

v0.51.1 (7Aug19)
----------------

- Bug fix: Setting physical_sizes argument in readers (#188)
- Bug fix: physical_sizes should be None for surfacs without a physical size (#189)
- Bug fix: Running and testing without mpi4py is now possible (#179)
- Bug fix: Multiple calls to `topography` method of readers (#187)
- Method to inspect pipeline (#175)
- CI: All tests (serial and MPI parallel) pass in Travis CI

v0.51.0 (5Aug19)
----------------

- Cleanup of new reader API

v0.50.2 (1Aug19)
----------------

- Bug fix: Missing `channel` argument for `topography` method of `WrappedReader` (#181)
- `WrappedReader` now uses 'Default' as channel name

v0.50.1 (1Aug19)
----------------

- Bug fix: Running without an MPI installation
- Bug fix: Reading DI files with non-topographic data (#338)

v0.50.0 (31Jul19)
-----------------

Overview:

- MPI parallelization of topographies, substrates and interaction.
- Updated reader framework that supports loading files in parallel. This requires to peek at the files (without
  loading them) to understand the number of grid points to decide on a domain decomposition strategy.

Technical:

- Use MPI wrapper provided by NuMPI (https://github.com/IMTEK-Simulation/NuMPI) for serial calculations.
- Switch to parallel L-BFGS of NuMPI. 
- Removed Cython dependencies. (Parallel) FFT is now handled by muFFT (https://gitlab.com/muspectre/muspectre).
- Tests have been partially converted to pytest. Parallel tests are run through run-tests
  (https://github.com/AntoineSIMTEK/runtests).

v0.32.0 (15Jul19)
-----------------

- Autocorrelation and power-spectrum updates. Both now have an option 'algorithm' that let's the user select
  between a (fast) FFT and a (slow) brute-force implementation.
  
v0.31.3 (7Jul19)
----------------

- Removed check for existing forces on boundaries (nonperiodic calculations only).

v0.31.1 (20May19)
-----------------

- Bug fix: Contact calculations now also run with detrended/scaled topographies.
- Updated hard wall command line script to new topography interface.

v0.31.0 (5Mar19)
----------------

- Added height-difference autocorrelation and variable bandwidth analysis for nonuniform
  line scans.
- Added wrapper 'to_nonuniform' function that turns uniform into nonuniform line scans.
- Bug fix: 'center' detrend mode for nonunform line scans now minimizes rms height.

v0.30.0 (15Feb19)
-----------------

Overview:

- Added non-uniform line scans, which can be loaded from text files or constructed from arrays.
- New class structure for topographies and line scans (for easier maintenance).
- Major API changes and several bug fixes (see below).
- Added Hardwall simulation tutorial.
- Added calculation for second derivative and RMS curvature for nonuniform topographies.
- Added coordination counting for contact patches. 
- Simplified computation of perimeter using coordination counting.
- Started Sphinx documentation with notes how to use the package.

API Changes:

- New API for generating topographies and line scans (height containers) from data, 
  please use "from PyCo Topography import Topography, NonlinearLineScan, UniformLineScan" now.
- New API for building pipelines using methods on height containers, e.g. "topography.scale(2).detrend()".
- Uniform topographies and line scans can be periodic.
- Removed unit property from height containers. Units are now stored in the info dictionary,
  which has to be set on generation of the height container.
- All topographies must have a physical_sizes. Readers use the resolution as the default physical_sizes 
  if the files contain no physical_sizes information. 
- Removed 'shape' alias to 'resolution' property for height containers.
- Size + shape are now always tuples, physical_sizes is also always set as tuple.
- Topographies can now be pickled and unpickled.  
- Replaced class 'Sphere' with generator function 'make_sphere'.
- Contact with "FreeFFTElasticHalfSpace": 
  Now an error is raised when points at the outer ring of the surface are interacting. 
  See notebook "examples/Hardwall_Simulation.ipynb".
  
Bug fixes:
   
- periodicity was ignored in calculation of the distance between contact patches in `distance_map`
- computation of energy in fourier space didn't match the computation of energy in real space 
  (however it is not used in actual simulation)   
- Removed keyword "full_output" from shift_and_tilt().
- Text files without spaces at beginning of line can be read now.
- Enable reading topography data from memory buffers and from binary streams.
- Calculation of 2D autocorrelation function was broken, e.g. radial average.
- 1D autocorrelation was broken for nonperiodic calculations.


v0.18.0 (31Oct18)
-----------------

- Refactored "Surface" to "Topography".
- Bug fix: Corrected computation of attractive contact area in Smooth contact system.
- Bug fix: Corrected computation of inflexion point in LJ93 and VW82 smoothed potentials.

v0.17.0 (06Jul18)
-----------------

- Height-difference autocorrelation function.

v0.16.0 (23Oct17)
-----------------

- PyCo now licensed under MIT license.

v0.15.0 (06Sep17)
-----------------

- Implemented substrates of finite thickness.
- Support for additional DI file formats.
- More clever unit conversion in DI files.

v0.14.1 (16Jun17)
-----------------

- macOS compatibility fixes.
- Automatic conversion from hardness value (given in units of pressure)
  into internal units in constrained CG solver.

v0.14.0 (14Mar17)
-----------------

- Added penetration hardness model for simple plastic calculations.

v0.13.1 (07Mar17)
-----------------

- Bug fix: Periodic Green's function offset by one lattice constant.

v0.13.0 (13Jan17)
-----------------

- Added further adhesive reference models (Maugis-Dugdale type models for
  cylinder and wedge).
- Added callback option for Polonsky & Keer optimizer.
- setup.py now has '--openmp' option that triggers compilation of shared-memory
  (OpenMP) parallel code.

v0.12.0 (05Dec16)
-----------------

- Main enhancement: Support for masked_arrays in NumpySurface. This allows to
  have undefined (missing) data points in surfaces. Polonsky & Keer can handle
  this now.
- Polonsky & Keer can now optimize at constant pressure (in addition to
  constant displacement)
- Updated hard wall script to accept command line arguments.
- Moved scripts to new 'commandline' folder.
- Added plotmap.py, tool for plotting surfaces from the command line.
- Added plotpsd.py, tool for plotting the PSD of a surface from the command
  line.

v0.11.0 (21Sep16)
-----------------

- Renamed TiltedSurface to DetrendedSurface.

v0.10.3 (16Sep16)
-----------------

- Added reader for HGT files (topography data from NASA Shuttle Radar Topography
  Mission).
- Bug fix in deprecated 'set_size' that broke hard wall example.

v0.10.2 (29Aug16)
-----------------

- Added reader for MATLAB files.

v0.10.1 (22Aug16)
-----------------

- Added 'center' detrending mode which just subtracts the mean value.
- Added getter and setter for detrend_mode.
- Added function to return string representation of subtracted plane.
- Added area_per_pt property to Surface object.

v0.10.0 (31Jul16)
-----------------

- Exponential adhesion potential from Martin's contact mechanics challenge, to
  be used in combination with hard-wall (bounded L-BFGS). Added tests for this
  potential. Thanks go to Joe Monty for implementing this.
- Surfaces now have a *unit* property, that can be any object but will likely
  be a string in many cases.
- Readers now create NumpySurface with *raw* data and wrap it into a
  ScaledSurface to convert to proper unit.
- Travis-CI integration

v0.9.4 (27Apr16)
----------------

- Greenwood-Tripp reference solution
- Many bug fixes in topography file readers

v0.9.3 (20Mar16)
----------------

- Wyko OPD reader (.opd)
- Digital Instruments Nanoscope reader (.di)
- Igor Binary Wave reader (.ibw)
- Detrending

v0.9.2 (06Mar16)
----------------

- X3P reader (.x3p)
- Automatic file format detection
