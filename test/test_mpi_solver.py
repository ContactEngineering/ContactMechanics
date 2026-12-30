#
# Copyright 2026 Lars Pastewka
#
# ### MIT license
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
"""
The Polonsky & Keer solver on a domain-decomposed grid gives the same result
as on a single process. Nonperiodic substrates pad the grid: with several
processes, some hold only part of the topography or none of it.
"""

import numpy as np
import pytest
from NuMPI import MPI
from NuMPI.Tools.Reduction import Reduction
from SurfaceTopography import Topography

from ContactMechanics import (FreeFFTElasticHalfSpace, PeriodicFFTElasticHalfSpace, SemiPeriodicFFTElasticHalfSpace,
                              make_system)

_substrates = {
    'periodic': (PeriodicFFTElasticHalfSpace, {}),
    'free': (FreeFFTElasticHalfSpace, {}),
    'semi-periodic-y': (SemiPeriodicFFTElasticHalfSpace, {'periodicity': (False, True), 'n_images': 2}),
    'semi-periodic-x': (SemiPeriodicFFTElasticHalfSpace, {'periodicity': (True, False), 'n_images': 2}),
}


def _solve(name, communicator, nb_grid_pts, heights, **kwargs):
    physical_sizes = (3.0, 2.0)
    substrate_class, substrate_kwargs = _substrates[name]
    substrate = substrate_class(nb_grid_pts, 2.3, physical_sizes,
                                fft='serial' if communicator.Get_size() == 1 else 'mpi',
                                communicator=communicator, **substrate_kwargs)
    topography = Topography(heights, physical_sizes,
                            periodic=name == 'periodic',
                            decomposition='domain',
                            subdomain_locations=substrate.topography_subdomain_locations,
                            nb_subdomain_grid_pts=substrate.topography_nb_subdomain_grid_pts,
                            communicator=communicator)
    system = make_system(substrate=substrate, surface=topography)
    return substrate, system.minimize_proxy(pentol=1e-10, **kwargs)


@pytest.mark.parametrize('name', list(_substrates))
@pytest.mark.parametrize('load', [{'offset': 0.05}, {'external_force': 0.02}])
def test_decomposed_solve_equals_serial_solve(comm, name, load):
    # Enough rows and columns for nonempty Fourier subdomains
    nb_grid_pts = nx, ny = (24, 8 * comm.Get_size() + 5)
    x, y = np.arange(nx).reshape(-1, 1) / nx, np.arange(ny).reshape(1, -1) / ny
    heights = 0.1 * np.cos(2 * np.pi * x) * np.cos(4 * np.pi * y) + 0.03 * np.sin(6 * np.pi * (x + 2 * y))

    substrate, result = _solve(name, comm, nb_grid_pts, heights, **load)
    # Reference: every process solves the full problem by itself
    reference_substrate, reference = _solve(name, MPI.COMM_SELF, nb_grid_pts, heights, **load)

    assert result.success and reference.success
    assert result.nit == reference.nit
    assert result.nfev == reference.nfev
    np.testing.assert_allclose(result.offset, reference.offset, rtol=1e-8)

    # Forces live on the subdomain of the topography, displacements on the
    # subdomain of the (padded) grid of the substrate
    assert result.jac.shape == tuple(substrate.topography_nb_subdomain_grid_pts)
    assert result.x.shape == tuple(substrate.nb_subdomain_grid_pts)
    scale = np.abs(reference.jac).max()
    np.testing.assert_allclose(result.jac, reference.jac[substrate.topography_subdomain_slices], atol=1e-8 * scale)
    scale = np.abs(reference.x).max()
    np.testing.assert_allclose(result.x, reference.x[substrate.subdomain_slices], atol=1e-8 * scale)
    np.testing.assert_array_equal(result.active_set, reference.active_set[substrate.subdomain_slices]
                                  if result.active_set.shape == tuple(substrate.nb_subdomain_grid_pts)
                                  else reference.active_set[substrate.topography_subdomain_slices])

    reduction = Reduction(comm)
    np.testing.assert_allclose(reduction.sum(result.jac), reference.jac.sum(), rtol=1e-8)
    assert reduction.sum(np.count_nonzero(result.jac)) == np.count_nonzero(reference.jac) > 0
    if name in ['free', 'semi-periodic-x'] and comm.Get_size() > 1:
        # The grid is padded along the direction that is decomposed: some
        # processes hold no part of the topography
        assert reduction.any(result.jac.size == 0)
