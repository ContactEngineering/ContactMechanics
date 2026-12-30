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
Tests of the arrays that the elastic response and the Polonsky & Keer solver
allocate
"""

import tracemalloc

import numpy as np
import pytest
from SurfaceTopography import Topography

from ContactMechanics import (FreeFFTElasticHalfSpace,
                              PeriodicFFTElasticHalfSpace, make_system)

pytestmark = pytest.mark.skipif(
    __import__("NuMPI").MPI.COMM_WORLD.Get_size() > 1,
    reason="tests only serial functionalities, please execute with pytest")


def _rough_heights(nb_grid_pts, seed=3):
    """Smooth random heights with zero mean"""
    rng = np.random.default_rng(seed)
    coefficients = np.zeros(nb_grid_pts, dtype=complex)
    coefficients[:5, :5] = rng.normal(size=(5, 5)) + 1j * rng.normal(size=(5, 5))
    heights = np.fft.ifft2(coefficients).real
    return (heights - heights.mean()) / heights.std()


def _traced_peak(function):
    """Largest number of bytes that numpy holds in addition while `function` runs"""
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("substrate_class", [PeriodicFFTElasticHalfSpace, FreeFFTElasticHalfSpace])
def test_displacements_are_written_to_the_given_array(substrate_class):
    nb_grid_pts = (12, 9)
    substrate = substrate_class(nb_grid_pts, 1.3, (2.0, 3.0))
    forces = -np.random.default_rng(1).random(substrate.nb_subdomain_grid_pts)
    if substrate_class is FreeFFTElasticHalfSpace:
        forces[nb_grid_pts[0]:] = 0
        forces[:, nb_grid_pts[1]:] = 0
    expected = substrate.evaluate_disp(forces)

    out = np.empty_like(forces)
    assert substrate.evaluate_disp(forces, out=out) is out
    np.testing.assert_array_equal(out, expected)

    # The forces may be overwritten with the displacements
    forces_copy = forces.copy()
    assert substrate.evaluate_disp(forces_copy, out=forces_copy) is forces_copy
    np.testing.assert_array_equal(forces_copy, expected)


def test_unpadded_forces_of_nonperiodic_substrate():
    nb_grid_pts = (12, 9)
    substrate = FreeFFTElasticHalfSpace(nb_grid_pts, 1.3, (2.0, 3.0))
    forces = -np.random.default_rng(1).random(nb_grid_pts)
    padded_forces = np.zeros(substrate.nb_subdomain_grid_pts)
    padded_forces[:12, :9] = forces
    expected = substrate.evaluate_disp(padded_forces)

    displacements = substrate.evaluate_disp(forces)
    np.testing.assert_array_equal(displacements, expected[:12, :9])
    # The result does not keep the padded array alive
    assert displacements.base is None
    np.testing.assert_array_equal(substrate.evaluate_disp(forces, bIncludePadding=True), expected)

    out = np.empty(nb_grid_pts)
    assert substrate.evaluate_disp(forces, out=out) is out
    np.testing.assert_array_equal(out, expected[:12, :9])
    out = np.empty(substrate.nb_subdomain_grid_pts)
    assert substrate.evaluate_disp(forces, bIncludePadding=True, out=out) is out
    np.testing.assert_array_equal(out, expected)

    with pytest.raises(substrate.Error):
        substrate.evaluate_disp(np.zeros((5, 5)))


@pytest.mark.parametrize("substrate_class", [PeriodicFFTElasticHalfSpace, FreeFFTElasticHalfSpace])
def test_forces_do_not_need_the_stored_surface_stiffness(substrate_class):
    substrate = substrate_class((12, 9), 1.3, (2.0, 3.0))
    disp = np.random.default_rng(2).random(substrate.nb_subdomain_grid_pts)
    forces = substrate.evaluate_force(disp)
    assert substrate._surface_stiffness is None
    # The stiffness is computed when it is asked for, and gives the same forces
    assert substrate.surface_stiffness.shape == substrate.greens_function.shape
    np.testing.assert_allclose(substrate.evaluate_force(disp), forces, rtol=1e-10, atol=1e-12 * abs(forces).max())


def test_greens_function_does_not_depend_on_block_size(monkeypatch):
    import ContactMechanics.FFTElasticHalfSpace as module
    reference = FreeFFTElasticHalfSpace((12, 9), 1.3, (2.0, 3.0)).greens_function
    monkeypatch.setattr(module, "_nb_block_pts", 40)
    np.testing.assert_array_equal(FreeFFTElasticHalfSpace((12, 9), 1.3, (2.0, 3.0)).greens_function, reference)


def test_memory_of_nonperiodic_substrate():
    nb_grid_pts = (512, 512)
    nb_pts = np.prod(nb_grid_pts)
    peak = _traced_peak(lambda: FreeFFTElasticHalfSpace(nb_grid_pts, 1.0, (1.0, 1.0)))
    # The Green's function in Fourier space takes 32 bytes per point; computing
    # it for all points of the padded grid at once took 370
    assert peak < 60 * nb_pts


@pytest.mark.parametrize("load", [dict(offset=0.5), dict(external_force=0.02)])
def test_memory_of_nonperiodic_solve(load):
    nb_grid_pts = (256, 256)
    nb_pts = np.prod(nb_grid_pts)
    topography = Topography(_rough_heights(nb_grid_pts), (1.0, 1.0))
    system = make_system(substrate="free", surface=topography, young=1.0, poisson=0.0)
    peak = _traced_peak(lambda: system.minimize_proxy(maxiter=5, pentol=1e-12, **load))
    # The result holds the padded displacements and forces (32 bytes per point
    # each); the solver adds five arrays on the topography grid. With its
    # state on the padded grid, the solver needed 234 bytes per point.
    assert peak < 130 * nb_pts


def test_solver_callback_receives_forces_on_the_substrate_grid():
    nb_grid_pts = (16, 16)
    topography = Topography(_rough_heights(nb_grid_pts), (1.0, 1.0))
    system = make_system(substrate="free", surface=topography, young=1.0, poisson=0.0)
    shapes = []
    system.minimize_proxy(offset=0.5, maxiter=3, pentol=1e-12,
                          callback=lambda it, forces, info: shapes.append(forces.shape))
    assert shapes == [system.substrate.nb_subdomain_grid_pts] * 3
