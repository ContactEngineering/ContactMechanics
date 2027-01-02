Usage
=====

The code is documented via Python's documentation strings that can be accessed via the `help` command or by appending a question mark `?` in ipython/jupyter.

The command line tool `ce_hard_wall` is installed with the package and may be a good starting point. It carries out calculations with hard, impenetrable walls between a rigid surface and an elastic flat, using Polonsky & Keer's constrained conjugate gradient solver. Run ``ce_hard_wall --help`` to get a list of command line options. Soft (possibly adhesive) interactions are implemented in the `Adhesion <https://github.com/ContactEngineering/Adhesion>`_ package.

Elastic half-space module
-------------------------

Coordinate system
+++++++++++++++++

.. image:: ./Figures/fig_kinematics.svg

:math:`h(x)` is the content of the topography.

:math:`b`: rigid body penetration

:math:`h_b(x) = b + h(x)` is the height of the indenter with respect to the surface of the undeformed halfspace

:math:`u(x)` displacement of the halfspace

:math:`g(x)  = u(x) - (b + h(x))`: gap


The simulation models the indentation of an elastic halfspace (flat) with a rigid indenter whose geometry is given by the topography.


If :math:`h(x)` contains positive values the first contact will occur at :math:`b < 0`

Forces and pressures
++++++++++++++++++++

Displacements are positive into the half-space. A force that pushes the surface of the half-space down is therefore positive if it acts *on* the half-space. The force that the half-space exerts in return has the opposite sign. Both appear in the code:

- The **contact force** acts *on* the half-space. It is positive in the contact area and zero outside.
- The **substrate force** is exerted *by* the half-space, :math:`f = -\partial E_\text{el} / \partial u` with the elastic energy :math:`E_\text{el}`. It is negative where the half-space is compressed.

.. list-table::
   :header-rows: 1

   * - Quantity
     - Force
     - Sign in contact
   * - `system.force` after a minimization
     - contact force
     - positive
   * - `result.jac` of `system.minimize_proxy`
     - contact force
     - positive
   * - `external_force` and `system.compute_normal_force()`
     - total contact force
     - positive
   * - `system.substrate.force`
     - substrate force
     - negative
   * - `substrate.evaluate_force(disp)` (result) and `substrate.evaluate_disp(forces)` (argument)
     - substrate force
     - negative
   * - `system.force` after `system.evaluate(..., forces=True)`
     - substrate force
     - negative

Without `forces=True`, `system.evaluate` computes only the energy and sets `system.force` to `None`.

The force fields are forces per grid point, *not* pressures. Divide them by the area of a grid point to obtain the pressure. `external_force` and `system.compute_normal_force()` are total loads, summed over all grid points. Divide them by the nominal area of the topography to obtain the mean pressure:

.. code-block:: python

    result = system.minimize_proxy(external_force=1.0)
    pressure = system.force / system.area_per_pt
    mean_pressure = system.compute_normal_force() / np.prod(system.surface.physical_sizes)

The solvers behind `primal_minimize_proxy` and `dual_minimize_proxy` optimize different variables (gaps and forces, respectively), and the attributes `x` and `jac` of their results have a different meaning. Use `system.force`, `system.disp` and `system.compute_gap(system.disp, system.offset)`, which do not depend on the solver.

For nonperiodic half-spaces, the substrate force and `system.disp` include the padding region, while the contact force is only defined on the grid of the topography.
