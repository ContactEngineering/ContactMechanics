#
# Copyright 2016-2017, 2019-2020 Lars Pastewka
#           2018, 2020 Antoine Sanner
#           2019 Kai Haase
#           2015-2016 Till Junge
#           2025 Christoph Huber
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

r"""
Implement the FFT-based elasticity solver of ContactMechanics

Convention used for the DFT :
-----------------------------

In addition to the sum of the product with the exponential function, the
one has to divide by :math:`n_x n_y` once during the roundtrip.

When this is actually done is arbitrary.

Our convension:

fourier transform:

.. math ::

    \tilde h_{op} =
    \sum_{mn} h_{mn} e^{-i x_{mn} q_{op}}

corresponding `np.fft.rfft` and `fftengine.fft`

fourier space input fields are assumed to be linked to the realspace field through
this fourier transform.

fourier inverse transform:

.. math ::

    h_{mn} = \frac{1}{n_x n_y}
    \sum_{op} \tilde h_{op} e^{i x_{mn} q_{op}}

corresponding `np.fft.irfft` and `fftengine.fft * fftengine.normalisation`

Note that this is different from the definition in
Jacobs, T. D. B. et al. Surf. Topogr.: Metrol. Prop. 5, 013001 (2017)
(Equations A.3, A.4), that is closer to the continuous fourier transform.

Parseval's theorem, Convolutions and powers:
--------------------------------------------

The prefactors in front of the sums depend on the definition of
the fourier transform.

`Convolution theorem <https://ccrma.stanford.edu/~jos/mdft/Convolution_Theorem.html>`_:

.. math ::

    (x * y)_m = \sum_n x_n y_{m-n} = IDFT(\tilde x_k \tilde y_k)_m

The `power theorem <https://ccrma.stanford.edu/~jos/mdft/Power_Theorem.html>`_
can be deduced from the convolution theorem and states that:

.. math ::

    \sum_n x_n \overline{y_n} = \frac{1}{N} \sum_n \tilde x_n
                                \overline{\tilde y_n}


Parseval's Theorem is a special case of the power theorem:

.. math::

    \sum_n |x_n|^2 = \frac{1}{N} \sum_n |\tilde x_n|^2


When the fourier space array contains only half the spectrum, making use of
hermitian symmetry, extra care has to be taken when performing the sum: Each
wavevector whose hermitian partner was omitted has to be counted twice. See
`PeriodicFFTElasticHalfSpace.evaluate_scalar_product_k_space`.


muGrid.FFTEngine fourier transform:
------------------------------------

`fft` and `ifft` never applies the normalisation factor, meaning that you will need
to multiply `ifft(fft)` by `1 / np.prod(nb_grid_pts) = fftengine.normalisation`)
in order to have a roundtrip.

muGrid.FFTEngine vs. np.fft:
----------------------------

Normalisation:
---------------

`np.fft.rfft` <--> `fftengine.fft`

`np.fft.irfft` <--> `fftengine.ifft * fftengine.normalisation`


2D FFT:
-------

numpy's `rfft2` keeps half of the spectrum along the *last* axis.
muGrid's FFTEngine keeps half of the spectrum along the *first* axis, i.e. for
a real-space array of shape (nx, ny) the Fourier-space array has shape
(nx // 2 + 1, ny):
```
real_buffer.p = a
fftengine.fft(real_buffer, fourier_buffer)
fourier_buffer.p <--> np.fft.rfft2(a.T).T <--> np.fft.rfft2(a, axes=(1, 0))
```

"""  # noqa E501


import warnings
from collections import namedtuple

import numpy as np
import numpy.typing as npt
from muGrid import Communicator, FFTEngine
from NuMPI import MPI
from NuMPI.Tools import Reduction
from SurfaceTopography.Support import doi

from .Substrates import ElasticSubstrate

NDArray = npt.NDArray[np.floating]


# Distance (in units of the half-width of a pixel) beyond which the multipole
# expansion of the Love kernel is more accurate than the closed form
_LOVE_FAR_FIELD_RADIUS = 400


# Number of grid points for which a real-space Green's function is evaluated
# at a time
_nb_block_pts = 2 ** 16


def _love_kernel(x, y, a, b):
    """
    Surface displacement at (x, y) due to a uniform pressure p acting on the
    rectangle [-a, a] x [-b, b] of an elastic half-space, in units of
    p / (pi E*). See A.E.H. Love, Phil. Trans. R. Soc. A 228, 377 (1929) and
    K.L. Johnson, Contact Mechanics (1985), p. 54.

    The kernel is even in x and y. It is evaluated for |x| and |y|, which
    avoids cancellation in the logarithms at large negative coordinates.
    Far from the rectangle, the four terms of the closed-form expression
    cancel to a result of order a*b/r, i.e. the relative roundoff error grows
    as (r/a)**2. Beyond _LOVE_FAR_FIELD_RADIUS half-widths, the multipole expansion
    (truncation error of relative order (a/r)**4) is used instead.
    """
    x, y = np.broadcast_arrays(np.abs(x), np.abs(y))
    x = x.astype(float)
    y = y.astype(float)

    def r(u, v):
        return np.sqrt(u * u + v * v)

    r_sq = x * x + y * y
    far = r_sq > (_LOVE_FAR_FIELD_RADIUS * max(a, b)) ** 2
    kernel = np.empty(x.shape)

    # Closed-form expression
    xn, yn = x[~far], y[~far]
    kernel[~far] = ((xn + a) * np.log(((yn + b) + r(yn + b, xn + a)) / ((yn - b) + r(yn - b, xn + a)))
                    + (yn + b) * np.log(((xn + a) + r(yn + b, xn + a)) / ((xn - a) + r(yn + b, xn - a)))
                    + (xn - a) * np.log(((yn - b) + r(yn - b, xn - a)) / ((yn + b) + r(yn + b, xn - a)))
                    + (yn - b) * np.log(((xn - a) + r(yn - b, xn - a)) / ((xn + a) + r(yn - b, xn + a))))

    # Multipole expansion: monopole (point force) and quadrupole
    xf, yf, rf_sq = x[far], y[far], r_sq[far]
    rf = np.sqrt(rf_sq)
    kernel[far] = 4 * a * b / rf + 2 * a * b / rf ** 5 * (
        xf * xf * a * a + yf * yf * b * b - rf_sq * (a * a + b * b) / 3)
    return kernel


class PeriodicFFTElasticHalfSpace(ElasticSubstrate):
    """Uses the FFT to solve the displacements and stresses in an elastic
    Halfspace due to a given array of point forces.
    The implementation follows the description in Stanley & Kato J. Tribol.
    119(3), 481-485 (Jul 01, 1997)

    A net pressure on a periodic half-space of infinite thickness would
    result in an infinite displacement. The stiffness at wavevector q=0,
    which relates mean pressure and mean displacement (and hence the offset
    of a rigid indenter and the load), is therefore a convention: By default,
    it is taken equal to the stiffness of the lowest nonvanishing wavevector
    (in two dimensions, the mean of the stiffnesses of the lowest
    wavevectors along x and y), i.e. it depends on the size of the domain. It can be set with `stiffness_q0`; for
    `stiffness_q0=0`, the q=0 mode is decoupled (mean pressure leads to no
    mean displacement and vice versa). For a substrate of finite `thickness`,
    the stiffness at q=0 is the physical stiffness of the layer.
    """

    name = "periodic_fft_elastic_halfspace"
    _periodic = True

    @doi(
        "10.1115/1.2833523",  # Stanley & Kato
        "10.1103/PhysRevB.74.075420",  # Campana & Müser
        "10.1103/PhysRevB.86.075459",  # Pastewka, Sharp, Robbins
    )
    def __init__(
        self,
        nb_grid_pts,
        young,
        physical_sizes=2 * np.pi,
        stiffness_q0=None,
        thickness=None,
        poisson=0.0,
        superclass=True,
        fft="serial",
        communicator=None,
        fftengine=None,
    ):
        """
        Parameters
        ----------
        nb_grid_pts : int tuple
            containing number of points in spatial directions.
            The length of the tuple determines the spatial dimension
            of the problem.
        young : float
            Young's modulus, if poisson is not specified it is the
            contact modulus as defined in Johnson, Contact Mechanics
        physical_sizes : float or float tuple
            (default 2π) domain size.
            For multidimensional problems,
            a tuple can be provided to specify the lengths per
            dimension. If the tuple has less entries than dimensions,
            the last value in repeated.
        stiffness_q0 : float, optional
            Substrate stiffness at the Gamma-point (wavevector q=0).
            If None, this is taken equal to the stiffness of the lowest
            nonvanishing wavevector (in two dimensions, the mean of the
            stiffnesses of the lowest wavevectors along x and y). Cannot be
            used in combination with thickness.
        thickness : float, optional
            Thickness of the elastic half-space. If None, this
            models an infinitely deep half-space. Cannot be used in
            combination with stiffness_q0. If a finite thickness is used,
            this function implements the greens function for an
            elastic layer of thickness `thickness` on top of a rigid flat as
            derived in [Carbone and Mangialardi, JMPS (2008)](https://doi.org/10.1016/j.jmps.2007.05.009)
            (Equation A.30), see also equation A9 in
            [Carbone, Lorenz, Persson and Wohlers, EJPE (2009)](https://doi.org/10.1140/epje/i2009-10484-8)
            for a more classical way of writing the Greens function.
            The elastic layer has youngs modulus `young`
            and poisson ratio `poisson`.
        poisson : float
            Default 0
             Poisson number. Need only be specified for substrates
             of finite thickness. If left unspecified for substrates
             of infinite thickness, then young is the contact
             modulus.
        superclass : bool
            (default True)
            client software never uses this.
            Only inheriting subclasses use this.
        fft: string
            Deprecated, ignored if fftengine is provided.
        communicator : mpi4py communicator or NuMPI stub communicator
            MPI communicator object. Ignored if fftengine is provided.
        fftengine : muGrid.FFTEngine, optional
            External FFT engine instance. If provided, this engine will be
            used instead of creating a new one internally. The engine's
            nb_domain_grid_pts must match the half-space's nb_domain_grid_pts.
        """
        super().__init__(nb_grid_pts, physical_sizes)
        if self.dim not in (1, 2):
            raise self.Error(
                (
                    "Dimension of this problem is {}. Only 1 and 2-dimensional "
                    "problems are supported"
                ).format(self.dim)
            )
        if stiffness_q0 is not None and thickness is not None:
            raise self.Error(
                "Please specify either stiffness_q0 or thickness " "or neither."
            )
        if thickness is not None and self.dim == 1:
            raise self.Error("Substrates of finite thickness are only implemented for two-dimensional problems.")

        try:
            self._steps = tuple(
                float(size) / res
                for size, res in zip(self.physical_sizes, self.nb_grid_pts)
            )
        except ZeroDivisionError as err:
            raise ZeroDivisionError(
                (
                    "{}, when trying to handle "
                    "    self._steps = tuple("
                    "        float(physical_sizes)/res for physical_sizes, res in"
                    "        zip(self.physical_sizes, self.nb_grid_pts))"
                    "Parameters: self.physical_sizes = {}, self.nb_grid_pts = {}"
                    ""
                ).format(err, self.physical_sizes, self.nb_grid_pts)
            )
        self.young = young
        self.poisson = poisson
        self.contact_modulus = young / (1 - poisson**2)
        self.stiffness_q0 = stiffness_q0
        self.thickness = thickness

        if fftengine is not None:
            # Use external FFT engine
            self.fftengine = fftengine
            if tuple(fftengine.nb_domain_grid_pts) != tuple(self.nb_domain_grid_pts):
                raise self.Error(
                    f"FFTEngine grid size {tuple(fftengine.nb_domain_grid_pts)} "
                    f"doesn't match expected {self.nb_domain_grid_pts}"
                )
            # Reductions must run over the processes that share the engine's
            # domain decomposition
            communicator = getattr(fftengine.communicator, 'mpi4py_comm', None)
            if communicator is None:
                communicator = MPI.COMM_SELF  # Serial engine
        else:
            # Create internal FFT engine (muGrid 0.105+ supports 1D, 2D, and 3D)
            if communicator is not None:
                mu_comm = Communicator(communicator)
            else:
                mu_comm = None
            self.fftengine = FFTEngine(list(self.nb_domain_grid_pts), mu_comm)

        # Allocate buffers and create plan for one degree of freedom
        self.real_buffer = self.fftengine.real_space_field("real-space")
        self.fourier_buffer = self.fftengine.fourier_space_field("fourier-space")

        self.greens_function = None
        self._surface_stiffness = None

        self._communicator = communicator
        self.pnp = Reduction(communicator)

        if superclass:
            self.greens_function = self._compute_greens_function()

    @property
    def nb_domain_grid_pts(
        self,
    ):
        """
        usually, the nb_grid_pts of the system is equal to the geometric
        nb_grid_pts (of the surface). For example free boundary conditions,
        require the computational nb_grid_pts to differ from the geometric one,
        see FreeFFTElasticHalfSpace.
        """
        return self.nb_grid_pts

    @property
    def nb_subdomain_grid_pts(self):
        """
        When working in Parallel one processor holds only Part of the Data

        :return:
        """
        return self.fftengine.nb_subdomain_grid_pts

    @property
    def topography_nb_subdomain_grid_pts(self):
        return self.nb_subdomain_grid_pts

    @property
    def subdomain_locations(self):
        """
        When working in Parallel one processor holds only Part of the Data

        :return:
        """
        return self.fftengine.subdomain_locations

    @property
    def topography_subdomain_locations(self):
        return self.subdomain_locations

    @property
    def subdomain_slices(self):
        """
        When working in Parallel one processor holds only Part of the Data

        :return:
        """
        return tuple(
            slice(s, s + n)
            for s, n in zip(self.subdomain_locations, self.nb_subdomain_grid_pts)
        )

    @property
    def topography_subdomain_slices(self):
        return tuple(
            [
                slice(s, s + n)
                for s, n in zip(
                    self.topography_subdomain_locations,
                    self.topography_nb_subdomain_grid_pts,
                )
            ]
        )

    @property
    def local_topography_subdomain_slices(self):
        """
        slice representing the local subdomain without the padding area
        """
        return tuple([slice(0, n) for n in self.topography_nb_subdomain_grid_pts])

    @property
    def nb_fourier_grid_pts(self):
        """
        When working in Parallel one processor holds only Part of the Data

        :return:
        """
        return self.fftengine.nb_fourier_subdomain_grid_pts

    @property
    def fourier_locations(self):
        """
        When working in Parallel one processor holds only Part of the Data

        :return:
        """
        return self.fftengine.fourier_subdomain_locations

    @property
    def fourier_slices(self):
        """
        When working in Parallel one processor holds only Part of the Data

        :return:
        """
        return tuple(
            slice(s, s + n)
            for s, n in zip(self.fourier_locations, self.nb_fourier_grid_pts)
        )

    @property
    def communicator(self):
        """Return the MPI communicator"""
        return self._communicator

    def __repr__(self):
        dims = "x", "y", "z"
        size_str = ", ".join(
            "{}: {}({})".format(dim, size, nb_grid_pts)
            for dim, size, nb_grid_pts in zip(
                dims, self.physical_sizes, self.nb_grid_pts
            )
        )
        return (
            "{0.dim}-dimensional halfspace '{0.name}', "
            "physical_sizes(nb_grid_pts) in {1}, E* = {0.contact_modulus}".format(self, size_str)
        )

    def _compute_greens_function(self):
        r"""
        Compute the weights w relating fft(displacement) to fft(pressure):
        fft(u) = w*fft(p), see (6) Stanley & Kato J. Tribol. 119(3), 481-485
        (Jul 01, 1997).

        For the infinite halfspace,
        .. math ::

            w = q E^* / 2

        q is the wavevector (:math:`2 \pi / wavelength`)

        WARNING: the paper is dimensionally *incorrect*. see for the correct
        1D formulation: Section 13.2 in
            K. L. Johnson. (1985). Contact Mechanics. [Online]. Cambridge:
            Cambridge  University Press. Available from: Cambridge Books Online
            <http://dx.doi.org/10.1017/CBO9781139171731> [Accessed 16 February
            2015]
        for correct 2D formulation: Appendix 1, eq A.2 in
            Johnson, Greenwood and Higginson, "The Contact of Elastic Regular
            Wavy surfaces", Int. J. Mech. Sci. Vol. 27 No. 6, pp. 383-396, 1985
            <http://dx.doi.org/10.1016/0020-7403(85)90029-3> [Accessed 18 March
            2015]
        """
        if self.dim == 1:
            (nx,) = self.nb_grid_pts
            (sx,) = self.physical_sizes
            # Note: q-values from 0 to 1, not from 0 to 2*pi
            qx = np.arange(
                self.fourier_locations[0],
                self.fourier_locations[0] + self.nb_fourier_grid_pts[0],
                dtype=np.float64,
            )
            qx = np.where(qx <= nx // 2, qx / sx, (nx - qx) / sx)
            surface_stiffness = np.pi * self.contact_modulus * qx

            if self.stiffness_q0 is None:
                surface_stiffness[0] = surface_stiffness[1].real
            elif self.stiffness_q0 == 0.0:
                surface_stiffness[0] = 1.0
            else:
                surface_stiffness[0] = self.stiffness_q0

            greens_function = 1 / surface_stiffness
            if self.fourier_locations == (0,):
                if self.stiffness_q0 == 0.0:
                    greens_function[0] = 0.0

        elif self.dim == 2:
            if np.prod(self.nb_fourier_grid_pts) == 0:
                greens_function = np.zeros(
                    self.nb_fourier_grid_pts, order="f", dtype=complex
                )
            else:
                nx, ny = self.nb_grid_pts
                sx, sy = self.physical_sizes
                # Note: q-values from 0 to 1, not from 0 to 2*pi
                qx = np.arange(
                    self.fourier_locations[0],
                    self.fourier_locations[0] + self.nb_fourier_grid_pts[0],
                    dtype=np.float64,
                )
                qx = np.where(qx <= nx // 2, qx / sx, (nx - qx) / sx)
                qy = np.arange(
                    self.fourier_locations[1],
                    self.fourier_locations[1] + self.nb_fourier_grid_pts[1],
                    dtype=np.float64,
                )
                qy = np.where(qy <= ny // 2, qy / sy, (ny - qy) / sy)
                q = np.sqrt((qx * qx).reshape(-1, 1) + (qy * qy).reshape(1, -1))
                if self.fourier_locations == (0, 0):
                    q[0, 0] = np.nan
                    # q[0,0] has no Impact on the end result,
                    # but q[0,0] =  0 produces runtime Warnings
                    # (because corr[0,0]=inf)
                surface_stiffness = np.pi * self.contact_modulus * q
                #                   E* / 2 (2 \pi / \lambda)
                #                   (q is 1 / lambda, here)
                if self.thickness is not None:
                    # Compute correction for finite thickness
                    q *= 2 * np.pi * self.thickness
                    fac = 3 - 4 * self.poisson
                    off = 4 * self.poisson * (2 * self.poisson - 3) + 5
                    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                        corr = (fac * np.cosh(2 * q) + 2 * q**2 + off) / (
                            fac * np.sinh(2 * q) - 2 * q
                        )
                    # The expression easily overflows numerically. These are
                    # then q-values that are converged to the infinite system
                    # expression.
                    corr[np.isnan(corr)] = 1.0
                    surface_stiffness *= corr
                    if self.fourier_locations == (0, 0):
                        if self.poisson == 0.5:
                            # An incompressible layer on a rigid substrate
                            # cannot be compressed uniformly. Its Green's
                            # function vanishes at q=0; the q=0 mode is then
                            # decoupled as for stiffness_q0=0.
                            surface_stiffness[0, 0] = np.inf
                        else:
                            surface_stiffness[0, 0] = (
                                self.young
                                / self.thickness
                                * (1 - self.poisson)
                                / ((1 - 2 * self.poisson) * (1 + self.poisson))
                            )
                else:
                    if self.fourier_locations == (0, 0):
                        if self.stiffness_q0 is None:
                            surface_stiffness[0, 0] = (
                                surface_stiffness[1, 0].real
                                + surface_stiffness[0, 1].real
                            ) / 2
                        elif self.stiffness_q0 == 0.0:
                            surface_stiffness[0, 0] = 1.0
                        else:
                            surface_stiffness[0, 0] = self.stiffness_q0

                greens_function = 1 / surface_stiffness
                if self.fourier_locations == (0, 0):
                    if self.stiffness_q0 == 0.0:
                        greens_function[0, 0] = 0.0
        return greens_function

    def _compute_surface_stiffness(self):
        """
        Invert the weights w relating fft(displacement) to fft(pressure):
        """
        surface_stiffness = np.zeros(self.nb_fourier_grid_pts, order="f", dtype=complex)
        surface_stiffness[self.greens_function != 0] = (
            1.0 / self.greens_function[self.greens_function != 0]
        )
        return surface_stiffness

    @property
    def surface_stiffness(self):
        """
        Inverse of the Green's function in Fourier space. It is computed when
        it is first needed, since only the Fourier-space functions use it.
        """
        if self._surface_stiffness is None and self.greens_function is not None:
            self._surface_stiffness = self._compute_surface_stiffness()
        return self._surface_stiffness

    @surface_stiffness.setter
    def surface_stiffness(self, surface_stiffness):
        self._surface_stiffness = surface_stiffness

    def _displacements_from_buffer(self, region=Ellipsis, out=None):
        """
        Displacements due to the negative forces that are stored in the
        real-space buffer.

        Parameters
        ----------
        region : tuple of slices, optional
            Part of the (local) grid for which displacements are returned.
            (Default: all of it)
        out : np.ndarray, optional
            Array that receives the displacements. (Default: a new array)
        """
        self.fftengine.fft(self.real_buffer, self.fourier_buffer)
        self.fourier_buffer.p[...] *= self.greens_function
        self.fftengine.ifft(self.fourier_buffer, self.real_buffer)
        out = np.divide(self.real_buffer.p[region], self.area_per_pt, out=out)
        out *= self.fftengine.normalisation
        return out

    def evaluate_disp(self, forces, out=None):
        """Computes the displacement due to a given force array

        Sign convention: `forces` are the forces exerted *by* the substrate
        on its surface nodes (as returned by `evaluate_force`), i.e. they are
        negative where the substrate is compressed. Displacements are
        positive into the substrate.

        Keyword Arguments:
        forces   -- a numpy array containing point forces (*not* pressures)
        out      -- array that receives the displacements; `forces` itself is
                    allowed (default: a new array)
        """
        if forces.shape != self.nb_subdomain_grid_pts:
            raise self.Error(
                (
                    "force array has a different shape ({0}) than this "
                    "halfspace's nb_grid_pts ({1})"
                ).format(forces.shape, self.nb_subdomain_grid_pts)
            )
        np.negative(forces, out=self.real_buffer.p[...])
        return self._displacements_from_buffer(out=out)

    def evaluate_force(self, disp):
        """Computes the force (*not* pressures) due to a given displacement
        array.

        Sign convention: Displacements are positive into the substrate. The
        returned forces are the forces exerted *by* the substrate on its
        surface nodes, -dE/du, i.e. they are negative where the substrate is
        compressed.

        Keyword Arguments:
        disp   -- a numpy array containing point displacements
        """
        if disp.shape != self.nb_subdomain_grid_pts:
            raise self.Error(
                (
                    "displacements array has a different shape ({0}) than "
                    "this halfspace's nb_grid_pts ({1})"
                ).format(disp.shape, self.nb_subdomain_grid_pts)
            )
        self.real_buffer.p[...] = disp
        self.fftengine.fft(self.real_buffer, self.fourier_buffer)
        if self._surface_stiffness is None:
            # Divide by the Green's function, rather than storing its inverse
            fourier_coefficients = self.fourier_buffer.p[...]
            nonzero = self.greens_function != 0
            np.divide(fourier_coefficients, self.greens_function, out=fourier_coefficients, where=nonzero)
            fourier_coefficients[np.logical_not(nonzero, out=nonzero)] = 0
        else:
            self.fourier_buffer.p[...] *= self._surface_stiffness
        self.fftengine.ifft(self.fourier_buffer, self.real_buffer)
        forces = np.multiply(self.real_buffer.p, -self.area_per_pt)
        forces *= self.fftengine.normalisation
        return forces

    def evaluate_k_disp(self, forces):
        """Computes the K-space displacement due to a given force array

        Parameters
        __________

        forces : ndarray
            a numpy array containing point forces (*not* pressures)

        Returns
        _______

        displacement  :  ndarray
                        displacement in k-space
        """
        if forces.shape != self.nb_subdomain_grid_pts:
            raise self.Error(
                (
                    "force array has a different shape ({0}) than this halfspace'"
                    "s nb_grid_pts ({1})"
                ).format(forces.shape, self.nb_subdomain_grid_pts)
            )  # nopep8
        self.real_buffer.p[...] = -forces
        self.fftengine.fft(self.real_buffer, self.fourier_buffer)
        return self.greens_function * self.fourier_buffer.p / self.area_per_pt

    def evaluate_k_force(self, disp):
        """Computes the K-space forces (*not* pressures) due to a given
        displacement array.

        Keyword Arguments:
        disp   -- a numpy array containing point displacements
        """
        if disp.shape != self.nb_subdomain_grid_pts:
            raise self.Error(
                (
                    "displacements array has a different shape ({0}) than this "
                    "halfspace's nb_grid_pts ({1})"
                ).format(disp.shape, self.nb_subdomain_grid_pts)
            )  # nopep8
        self.real_buffer.p[...] = disp
        self.fftengine.fft(self.real_buffer, self.fourier_buffer)
        return -self.surface_stiffness * self.fourier_buffer.p * self.area_per_pt

    def evaluate_k_force_k(self, disp_k):
        """Computes the K-space forces (*not* pressures) due to a given
        K-space displacement array.

        Parameters
        __________

        disp : ndarray k-space
            a numpy k-space array containing point displacements

        Returns
        _______

        force_k : nd array k-sapce forces

        """

        return -self.surface_stiffness * disp_k * self.area_per_pt

    def evaluate_elastic_energy(self, forces, disp):
        """
        computes and returns the elastic energy due to forces and displacements
        Arguments:
        forces -- array of forces
        disp   -- array of displacements
        """
        # pylint: disable=no-self-use
        return 0.5 * self.pnp.dot(np.ravel(disp), np.ravel(-forces))

    def evaluate_scalar_product_k_space(self, ka, kb):
        r"""
        Computes the scalar product, i.e. the power, between the `a` and `b`,
        given their fourier representation.

        `Power theorem
        <https://ccrma.stanford.edu/~jos/mdft/Power_Theorem.html>`_:

        .. math ::

            P = \sum_{ij} a_{ij} b_{ij} =
                \frac{1}{n_x n_y}\sum_{ij}
                \tilde a_{ij} \overline{\tilde b_{ij}}

        Note that for `a`, `b` real,

        .. math :: P = \sum_{kl} Re(\tilde a_{kl}) Re(\tilde b_{kl})
        + Im(\tilde a_{kl}) Im(\tilde b_{kl})


        Parameters
        ----------
        ka, kb:
            arrays of complex type and of size substrate.nb_fourier_grid_pts
            Fourier representation (output of a 2D rfftn) `a` (resp. `b`)
            (`nx, ny` real array)


        Returns
        -------
        P
            The scalar product of a and b

        """

        # ka and kb are the output of muGrid's real-to-complex FFT, which
        # omits half of the transform along the *first* dimension because of
        # hermitian symmetry.
        #
        # That's why the components whose symmetric partners have been omitted
        # are weighted with a factor of 2.
        #
        # The first row (indexes [0, ...], wavevector 0 along the first
        # dimension) has no symmetric partner.
        #
        # When the number of points in the first dimension is even, the last
        # row (Nyquist frequency) has no symmetric partner either.
        #
        # The serial code implementation would look like this
        # if self.nb_domain_grid_pts[0] % 2 == 0:
        #     return (np.vdot(ka, kb).real +
        #             # adding the data that has been omitted
        #             np.vdot(ka[1:-1, ...], kb[1:-1, ...]).real
        #             ) / self.nb_pts
        # else:
        #     return (np.vdot(ka, kb).real +
        #             # adding the data that has been omitted
        #             np.vdot(ka[1:, ...], kb[1:, ...]).real
        #             ) / self.nb_pts
        #
        # Parallelized Version
        # The inner part of the fourier data should always be counted twice.
        # When the fourier subdomain contains boundary rows (wavevector 0, and
        # nx//2 for even nx) these rows should only be counted once

        if ka.size > 0:
            if self.fourier_locations[0] == 0:
                # First row of this fourier data is first of global data
                fact0 = 1
            elif self.nb_fourier_grid_pts[0] > 1:
                # local first row is not the first in the global data
                fact0 = 2
            else:
                fact0 = 0

            if self.fourier_locations[0] == 0 and self.nb_fourier_grid_pts[0] == 1:
                factend = 0
            elif self.nb_domain_grid_pts[0] % 2 == 1:
                # odd number of points, last row have always to be symmetrized
                factend = 2
            elif (
                self.fourier_locations[0] + self.nb_fourier_grid_pts[0] - 1
                == self.nb_domain_grid_pts[0] // 2
            ):
                # last row of the global rfftn already contains it's symmetric
                factend = 1
                # print("last Element of the even data has to be accounted
                # only once")
            else:
                factend = 2
                # print("last element of this local slice is not last element
                # of the total global data")
            # print("fact0={}".format(fact0))
            # print("factend={}".format(factend))

            if self.nb_fourier_grid_pts[0] > 2:
                factmiddle = 2
            else:
                factmiddle = 0

            # vdot(a, b) = conj(a) .  b
            locsum = (
                factmiddle * np.vdot(ka[1:-1, ...], kb[1:-1, ...]).real
                + fact0 * np.vdot(ka[0, ...], kb[0, ...]).real
                + factend * np.vdot(ka[-1, ...], kb[-1, ...]).real
            ) / np.prod(
                self.nb_domain_grid_pts
            )  # nopep8
            # We divide by the total number of points to get the appropriate
            # normalisation of the Fourier transform (in numpy the division by
            # happens only at the inverse transform)
        else:
            # This handles the case where the processor holds an empty
            # subdomain
            locsum = np.array([], dtype=ka.real.dtype)
        # print(locsum)
        return self.pnp.sum(locsum)

    def evaluate_elastic_energy_k_space(self, kforces, kdisp):
        r"""
        Computes the Energy due to forces and displacements using their Fourier
        representation.

        .. math ::

            E_{el} &= - \frac{1}{2} \sum_{ij} u_{ij} f_{ij}

                   &= - \frac{1}{2} \frac{1}{n_x n_y} \sum_{kl} \tilde u_{kl} \overline{\tilde f_{kl}}
        (:math:`\tilde f_{ij} = - \tilde K_{ijkl} \tilde u_{kl}`)

        In a parallelized code kforces and kdisp contain only the slice
        attributed to this processor


        Parameters
        ----------
        kforces:
            array of complex type and of size substrate.nb_fourier_grid_pts
            Fourier representation (output of a 2D rfftn) of the forces acting on the grid points
        kdisp:
            array of complex type and of physical_sizes substrate.nb_fourier_grid_pts
            Fourier representation (output of a 2D rfftn) of the displacements of the grid points


        Returns
        -------
        E
            The elastic energy due to the forces and displacements
        """  # noqa: E501, W291, W293

        return -0.5 * self.evaluate_scalar_product_k_space(kdisp, kforces)

    def evaluate(self, disp, pot=True, forces=False):
        """Evaluates the elastic energy and the point forces
        Keyword Arguments:
        disp   -- array of distances
        pot    -- (default True) if true, returns potential energy
        forces -- (default False) if true, returns forces
        """
        force = potential = None
        if forces:
            force = self.evaluate_force(disp)
            if pot:
                potential = self.evaluate_elastic_energy(force, disp)
        elif pot:
            # kforce = self.evaluate_k_force(disp)
            # TODO: OPTIMISATION: here kdisp is computed twice, because it's
            #  needed in kforce
            self.real_buffer.p[...] = disp
            self.fftengine.fft(self.real_buffer, self.fourier_buffer)
            dispk = self.fourier_buffer.p
            kforce = self.evaluate_k_force_k(dispk)
            potential = self.evaluate_elastic_energy_k_space(kforce, dispk)
        return potential, force

    def evaluate_k(self, disp_k, pot=True, forces=False):
        """Evaluates the elastic energy and the point forces in fourier sapce
        or k-space or reciprocal space.

        Parameters:
        -----------
        disp_k:
            array of displacements in fourier space
        pot: bool
            (default True) if true, returns potential energy
        forces: bool
            (default False) if true, returns forces
        """
        force_k = potential = None
        if forces:
            force_k = self.evaluate_k_force_k(disp_k)
            if pot:
                potential = self.evaluate_elastic_energy_k_space(force_k, disp_k)
        elif pot:
            force_k = self.evaluate_k_force_k(disp_k)
            potential = self.evaluate_elastic_energy_k_space(force_k, disp_k)
        return potential, force_k


class FreeFFTElasticHalfSpace(PeriodicFFTElasticHalfSpace):
    """
    Uses the FFT to solve the displacements and stresses in an non-periodic
    elastic Halfspace due to a given array of point forces. Uses the Green's
    functions formulation of Johnson (1985, p. 54). The application of the FFT
    to a nonperiodic domain is explained in Hockney (1969, p. 178.)

    K. L. Johnson. (1985). Contact Mechanics. [Online]. Cambridge: Cambridge
    University Press. Available from: Cambridge Books Online
    <http://dx.doi.org/10.1017/CBO9781139171731> [Accessed 16 February 2015]

    R. W. HOCKNEY, "The potential calculation and some applications," Methods
    of Computational Physics, B. Adler, S. Fernback and M. Rotenberg (Eds.),
    Academic Press, New York, 1969, pp. 136-211.
    """

    name = "free_fft_elastic_halfspace"
    _periodic = False

    @doi(
        "Hockney, Methods Comput. Phys. 9, 135 (1970)",  # Hockney 1970
        "10.1016/S0043-1648(00)00427-0",  # Liu, Wang, Liu 2000
        "10.1063/1.4950802",  # Pastewka & Robbins 2016
    )
    def __init__(
        self,
        nb_grid_pts,
        young,
        physical_sizes=2 * np.pi,
        fft="serial",
        communicator=None,
        check_boundaries=None,
        fftengine=None,
        poisson=0.0,
    ):
        """
        Parameters
        ----------
        nb_grid_pts : tuple of ints
            Tuple containing number of points in spatial directions. Only
            two-dimensional problems are supported.
            Warning: internally, the free boundary conditions require the
            system so store a system of 2*nb_grid_pts.x by 2*nb_grid_pts.y.
            Keep in mind that if your surface is nx by ny, the forces and
            displacements will still be 2nx by 2ny.
        young : float
            Young's modulus. If poisson is not specified, it is the contact
            modulus E*, 1/E* = (1-ν_1**2)/E_1 + (1-ν_2**2)/E_2
        physical_sizes : tuple of floats
            (default 2π) domain physical_sizes. For multidimensional problems,
            a tuple can be provided to specify the lengths per dimension. If
            the tuple has less entries than dimensions, the last value in
            repeated.
        communicator : mpi4py communicator NuMPI stub communicator
            MPI communicator object. Ignored if fftengine is provided.
        check_boundaries: bool, optional
            Whether `check()` tests that the forces are zero at the boundary
            of the topography domain. Nonzero forces there indicate that the
            contact geometry exceeds the bounds of the domain. If None
            (default), a warning is issued; if True, a `FreeBoundaryError` is
            raised; if False, the check is skipped.
            `check()` is called systematically at the end of system.minimize_proxy
        fftengine : muGrid.FFTEngine, optional
            External FFT engine instance. If provided, this engine will be
            used instead of creating a new one internally.
        poisson : float, optional
            Poisson number. If specified, `young` is Young's modulus and the
            contact modulus is young / (1 - poisson**2). (Default: 0)
        """
        if not hasattr(nb_grid_pts, "__iter__") or len(nb_grid_pts) != 2:
            raise self.Error("Nonperiodic substrates are only implemented for two-dimensional problems.")
        # do not use isinstance since it returns True for any class that inherits
        if type(self) is FreeFFTElasticHalfSpace:
            self._comp_nb_grid_pts = tuple((2 * r for r in nb_grid_pts))

        super().__init__(
            nb_grid_pts,
            young,
            physical_sizes,
            poisson=poisson,
            superclass=False,
            fft=fft,
            communicator=communicator,
            fftengine=fftengine,
        )
        self.greens_function = self._compute_greens_function()
        self._check_boundaries = check_boundaries

    def spawn_child(self, nb_grid_pts):
        """
        returns an instance with same physical properties with a smaller
        computational grid
        """
        size = tuple(
            (
                nb_grid_pts[i] / float(self.nb_grid_pts[i]) * self.physical_sizes[i]
                for i in range(self.dim)
            )
        )
        return type(self)(nb_grid_pts, self.young, size, poisson=self.poisson)

    @property
    def nb_domain_grid_pts(
        self,
    ):
        """
        usually, the nb_grid_pts of the system is equal to the geometric
        nb_grid_pts (of the surface). For example free boundary conditions,
        require the computational nb_grid_pts to differ from the geometric one,
        see FreeFFTElasticHalfSpace.
        """
        return self._comp_nb_grid_pts

    @property
    def topography_subdomain_locations(self):
        """
        Location of the local subdomain of the topography. Subdomains that
        lie entirely in the padding region are empty; their location is
        moved to the end of the topography such that it lies within the
        topography.
        """
        return tuple(min(location, nb_grid_pts) for location, nb_grid_pts
                     in zip(self.subdomain_locations, self.nb_grid_pts))

    @property
    def topography_nb_subdomain_grid_pts(self):
        return tuple(
            [
                max(
                    0,
                    min(
                        self.nb_grid_pts[i] - self.subdomain_locations[i],
                        self.nb_subdomain_grid_pts[i],
                    ),
                )
                for i in range(self.dim)
            ]
        )

    @property
    def domain_boundary_mask(self):
        r"""

        Returns a mask of the points that are on the boundary of the domain

        Returns
        -------
        bool ndarray with size self.topography_nb_subdomain_grid_pts
        """
        mask = np.zeros(self.topography_nb_subdomain_grid_pts, dtype=bool)
        if self.dim == 2:
            if self.subdomain_locations[1] == 0:
                mask[:, 0] = 1

            maxiy = self.nb_grid_pts[1] - 1 - self.topography_subdomain_locations[1]
            if 0 < maxiy < self.topography_nb_subdomain_grid_pts[1]:
                mask[:, maxiy] = 1

            if self.subdomain_locations[0] == 0:
                mask[0, :] = 1

            maxix = self.nb_grid_pts[0] - 1 - self.topography_subdomain_locations[0]
            if 0 < maxix < self.topography_nb_subdomain_grid_pts[0]:
                mask[maxix, :] = 1
        return mask

    def _grid_coordinates(self, local=True):
        """
        Positions of the grid points of the local subdomain (or, if `local`
        is False, of the full domain) of the computational grid relative to
        the origin. Grid index i corresponds to position i for
        i <= (n - 1) // 2 and to i - n otherwise, where n is the number of
        grid points of the computational grid (wrap-around of the FFT).

        Returns
        -------
        x : ndarray of shape (nb_subdomain_grid_pts[0], 1)
        y : ndarray of shape (1, nb_subdomain_grid_pts[1])
        """
        if local:
            locations, nb_grid_pts = self.subdomain_locations, self.nb_subdomain_grid_pts
        else:
            locations, nb_grid_pts = (0,) * self.dim, self.nb_domain_grid_pts
        coordinates = []
        for location, nb_pts, nb_domain_pts, step in zip(locations, nb_grid_pts, self.nb_domain_grid_pts,
                                                         self._steps):
            i = np.arange(location, location + nb_pts)
            coordinates += [np.where(i <= (nb_domain_pts - 1) // 2, i, i - nb_domain_pts) * step]
        x, y = coordinates
        return x.reshape(-1, 1), y.reshape(1, -1)

    def _real_space_greens_function(self, x, y):
        """
        Displacement at positions (x, y) due to a unit pressure acting on the
        pixel at the origin.
        """
        return _love_kernel(x, y, self._steps[0] / 2, self._steps[1] / 2) / (np.pi * self.contact_modulus)

    def _compute_greens_function(self):
        """Compute the weights w relating fft(displacement) to fft(pressure):
        fft(u) = w*fft(p), Johnson, p. 54, and Hockney, p. 178
        """
        x, y = self._grid_coordinates()
        greens_function = self.real_buffer.p[...]
        # Block by block, as evaluating the Green's function needs several
        # temporary arrays
        nb_rows = max(1, _nb_block_pts // max(1, y.size))
        for row in range(0, len(x), nb_rows):
            greens_function[row:row + nb_rows] = self._real_space_greens_function(x[row:row + nb_rows], y)
        self.fftengine.fft(self.real_buffer, self.fourier_buffer)
        return self.fourier_buffer.p.copy()

    def evaluate_disp(self, forces, bIncludePadding=False, out=None):
        """Computes the displacement due to a given force array

        Parameters
        ----------
        forces : ndarray
            Array of point forces (*not* pressures).
            If running in MPI this should be only the forces in the Subdomain.
            If running in serial, the force array can be given with (it's shape is then `nb_subdomain_grid_pts`),
            or without (the shape is `topography_nb_subdomain_grid_pts`) the padding region.

        bIncludePadding : bool
            if True, the returned displacement array includes the padded
            region, else only the unpadded region is returned.
            Defaults to False.

        out : ndarray, optional
            Array that receives the displacements; `forces` itself is allowed
            if it has the shape of the result. (Default: a new array)

        Returns
        -------
        displacement : ndarray
            displacement array corresponding to the input forces
        """
        # given forces match the (padded) subdomain grid points
        if forces.shape == self.nb_subdomain_grid_pts:
            return super().evaluate_disp(forces, out=out)
        if forces.shape != self.topography_nb_subdomain_grid_pts:
            if self.nb_subdomain_grid_pts != self.nb_domain_grid_pts:
                raise self.Error(
                    "forces should be of shape subdomain nb_grid_pts or "
                    "topography_nb_subdomain_grid_pts when using MPI"
                )
            raise self.Error(
                "force array has a different shape ({0}) "
                "than the subdomain nb_grid_pts ({1}), this "
                "halfspace's nb_grid_pts ({2}) or "
                "half of it.".format(
                    forces.shape, self.nb_subdomain_grid_pts, self.nb_domain_grid_pts
                )
            )
        # The forces are unpadded: They are padded with zeros in the buffer of
        # the Fourier transform
        topography_slices = self.local_topography_subdomain_slices
        padded_forces = self.real_buffer.p[...]
        padded_forces[...] = 0
        np.negative(forces, out=padded_forces[topography_slices])
        return self._displacements_from_buffer(Ellipsis if bIncludePadding else topography_slices, out=out)

    class FreeBoundaryError(Exception):
        """
        called when the forces overlap into the padding region
        (i.e. the outer ring of the force array equals zero),
        needing an increase of the nb_grid_pts
        """

        def __init__(self, message):
            super().__init__(message)

    def check_boundaries(self, force=None, tol=0):
        """
        Raises an error if the forces are not zero at the boundary of the
        active domain

        Parameters
        ----------
        force

        Returns
        -------

        """

        if force is None:
            force = self.force
        is_ok = True
        if self.dim == 2:
            if np.ma.is_masked(force):

                def check_vals(vals):
                    return (abs(vals) <= tol).all() or vals.mask.all()

            else:

                def check_vals(vals):
                    return (abs(vals) <= tol).all()

            if self.subdomain_locations[1] == 0:
                is_ok &= check_vals(force[:, 0])

            maxiy = self.nb_grid_pts[1] - 1 - self.topography_subdomain_locations[1]
            if 0 < maxiy < self.topography_nb_subdomain_grid_pts[1]:
                is_ok &= check_vals(force[:, maxiy])

            if self.subdomain_locations[0] == 0:
                is_ok &= check_vals(force[0, :])

            maxix = self.nb_grid_pts[0] - 1 - self.topography_subdomain_locations[0]
            if 0 < maxix < self.topography_nb_subdomain_grid_pts[0]:
                is_ok &= check_vals(force[maxix, :])

        is_ok = self.pnp.all(is_ok)

        if not is_ok:
            raise self.FreeBoundaryError(
                "The forces are not zero at the boundary of the active domain. "
                "This is typically an indication that the contact geometry "
                "exceeds the bounds of the domain. Since this is a nonperiodic "
                "calculation, you may want to increase the size of your "
                "domain. If you are sure that the calculation is correct, "
                "set check_boundaries to False."
            )

    def check(self, force=None):
        """
        Checks wether force is still in the value range handled correctly
        Parameters
        ----------
        force

        Returns
        -------

        """
        if self._check_boundaries is None:
            try:
                self.check_boundaries(force)
            except self.FreeBoundaryError as err:
                warnings.warn(str(err))
        elif self._check_boundaries:
            self.check_boundaries(force)


class SemiPeriodicFFTElasticHalfSpace(FreeFFTElasticHalfSpace):
    """
    Solution of displacements and stresses in a semi-periodic
    elastic halfspace due to a given array of point forces. Uses the Green's
    functions formulation of Johnson (1985, p. 54). The application of the FFT
    to a nonperiodic domain is explained in Hockney (1969, p. 178.).
    Periodic images are numerically summed to obtain the periodicity.
    """

    def __init__(
            self,
            nb_grid_pts: tuple[int, int],
            young: float,
            physical_sizes: tuple[float, float] = (2 * np.pi, 2 * np.pi),
            periodicity: tuple[bool, bool] = (False, True),
            n_images: int = 10,
            fft: str = "serial",
            communicator=None,
            check_boundaries: bool = False,
            fftengine=None,
            poisson: float = 0.0,
    ) -> None:
        """
        Parameters
        ----------
        nb_grid_pts : tuple of floats
            Tuple containing number of points in spatial directions. The length
            of the tuple determines the spatial dimension of the problem.
            Warning: internally, the free boundary conditions require the
            system to store a system of 2*nb_grid_pts.x-1 by 2*nb_grid_pts.y-1.
            Keep in mind that if your surface is nx by ny, the forces and
            displacements will still be 2nx-1 by 2ny-1.
        young : float
            Equiv. Young's modulus E', 1/E' = (i-ν_1**2)/E'_1 + (i-ν_2**2)/E'_2
        physical_sizes : tuple of floats
            (default 2π) domain physical_sizes. For multidimensional problems,
            a tuple can be provided to specify the lengths per dimension. If
            the tuple has less entries than dimensions, the last value in
            repeated.
        periodicity : tuple(bool, bool)
            Specify (x,y) periodicity for dim=2. 'True' assumes periodicity in the
            corresponding direction. (False, False) obtains result equal to
            FreeFFTElasticHalfSpace. (True, True) obtains results similar to
            PeriodicFFTElasticHalfSpace (but rigid displacement may differ).
            Defaults to (False, True): non-periodic in x- and periodic in y-direction.
        n_images : int
            Number of images (each in +/- direction) that are taken into account
            for the numeric periodization. The sum over the images of the
            1/r decay of the Green's function diverges; the value of each image
            at the origin is subtracted, which makes the sum converge and
            changes the displacements only by a constant. The mean
            displacement, and hence the relation between offset and load, is
            a convention for periodic directions: as for
            `PeriodicFFTElasticHalfSpace`, the stiffness at q = 0 is taken
            equal to the mean of the stiffnesses of the lowest nonvanishing
            wavevectors along the periodic direction(s). Defaults to 10.
        communicator : mpi4py communicator NuMPI stub communicator
            MPI communicator object. Ignored if fftengine is provided.
        check_boundaries: bool
            if set to true, the function check will test that the pressures are
            zero at the boundary of the topography-domain. Note that this also
            tests the boundaries in periodic directions. (Default: False)
            `check()` is called systematically at the end of system.minimize_proxy
        fftengine : muGrid.FFTEngine, optional
            External FFT engine instance. If provided, this engine will be
            used instead of creating a new one internally.
        poisson : float, optional
            Poisson number. If specified, `young` is Young's modulus and the
            contact modulus is young / (1 - poisson**2). (Default: 0)
        """
        if not hasattr(nb_grid_pts, "__iter__") or len(nb_grid_pts) != 2:
            raise self.Error("Semi-periodic substrates are only implemented for two-dimensional problems.")

        # extend domain in non-periodic direction(s)
        if periodicity[0]:
            nx = nb_grid_pts[0]
        else:
            nx = nb_grid_pts[0] * 2 - 1
        if periodicity[1]:
            ny = nb_grid_pts[1]
        else:
            ny = nb_grid_pts[1] * 2 - 1
        self._comp_nb_grid_pts = tuple((nx, ny))

        self.periodicity = periodicity
        self.n_images = n_images

        super().__init__(
            nb_grid_pts,
            young,
            physical_sizes,
            fft=fft,
            communicator=communicator,
            check_boundaries=check_boundaries,
            fftengine=fftengine,
            poisson=poisson,
        )

    def _real_space_greens_function(self, x, y) -> NDArray:
        """
        Displacement at positions (x, y) due to a unit pressure acting on the
        pixel at the origin and its periodic images.

        Parameters
        ----------
        x : ndarray
            Positions in x-direction
        y : ndarray
            Positions in y-direction

        Returns
        -------
        G_real : ndarray
            Real-space Green's function.
        """
        # get image iterators, for non-periodic, only [0] image is looked at
        images_x = np.arange(-self.n_images, self.n_images + 1) if self.periodicity[0] else [0]
        images_y = np.arange(-self.n_images, self.n_images + 1) if self.periodicity[1] else [0]
        sx, sy = self.physical_sizes

        G_real = np.zeros(np.broadcast(x, y).shape)
        for img_x in images_x:
            for img_y in images_y:
                G_real += super()._real_space_greens_function(x + img_x * sx, y + img_y * sy)
                if img_x != 0 or img_y != 0:
                    # Subtract the value of the image at the origin to make
                    # the sum over images converge
                    G_real -= super()._real_space_greens_function(img_x * sx, img_y * sy)

        return G_real

    def _fourier_coefficient(self, G_local, wavevector):
        """
        Fourier coefficient of the (local part of the) real-space Green's
        function on the computational grid at the given integer wavevector,
        reduced over all MPI processes. The coefficient is real because the
        Green's function is even.
        """
        phase = 0
        for location, nb_pts, nb_domain_pts, k, shape in zip(self.subdomain_locations, self.nb_subdomain_grid_pts,
                                                             self.nb_domain_grid_pts, wavevector, ((-1, 1), (1, -1))):
            i = np.arange(location, location + nb_pts).reshape(shape)
            phase = phase + 2 * np.pi * k * i / nb_domain_pts
        return self.pnp.sum(np.sum(G_local * np.cos(phase)))

    def _zero_mode_constant(self, G_local):
        """
        Constant that sets the compliance at wavevector q = 0. The sum over
        periodic images of the 1/r decay of the Green's function diverges,
        i.e. the mean displacement in response to a mean pressure is a
        convention. As for `PeriodicFFTElasticHalfSpace`, the stiffness at
        q = 0 is taken equal to the (mean) stiffness of the lowest
        nonvanishing wavevector(s) along the periodic direction(s). This
        keeps the elastic energy positive.
        """
        if not any(self.periodicity):
            return 0.
        stiffnesses = []
        for direction, periodic in enumerate(self.periodicity):
            if periodic:
                wavevector = [0, 0]
                wavevector[direction] = 1
                stiffnesses += [1 / self._fourier_coefficient(G_local, wavevector)]
        target = 1 / np.mean(stiffnesses)
        current = self._fourier_coefficient(G_local, (0, 0))
        return (target - current) / np.prod(self.nb_domain_grid_pts)

    def _compute_greens_function(self) -> NDArray:
        G_real = self._real_space_greens_function(*self._grid_coordinates())
        self._zero_mode_shift = self._zero_mode_constant(G_real)
        # The real-space Green's function of the local subdomain is kept for
        # analysis purposes
        self.G_real = G_real + self._zero_mode_shift
        self.real_buffer.p[...] = self.G_real
        self.fftengine.fft(self.real_buffer, self.fourier_buffer)
        return self.fourier_buffer.p.copy()

    def evaluate_disp(self, forces, bIncludePadding=False, out=None) -> NDArray:
        """Computes the displacement due to a given force array

        Parameters
        ----------
        forces : ndarray
            Array of point forces (*not* pressures).
            If running in MPI this should be only the forces in the Subdomain.
            If running in serial one can give the force array with or without the
            padded region.
        bIncludePadding : bool
            if True, the returned displacement array includes the padded
            region, else only the unpadded region is returned.
            Defaults to False.
        out : ndarray, optional
            Array that receives the displacements. (Default: a new array)

        Returns
        -------
        disp : ndarray
            A numpy array containing point displacements.
        """
        return super().evaluate_disp(forces, bIncludePadding, out=out)

    def evaluate_force(self, disp) -> NDArray:
        """Computes the force (*not* pressures) due to a given displacement
        array.

        Parameters
        ----------
        disp : ndarray
            A numpy array containing point displacements.
            Zero padding is applied if the shape does not match the
            computational (padded) grid points.

        Returns
        -------
        forces : ndarray
            Array of calculated point forces.
        """
        if disp.shape != self.nb_subdomain_grid_pts:
            disp_ = np.zeros(self.nb_subdomain_grid_pts)
            disp_[:disp.shape[0], :disp.shape[1]] = disp
            return super().evaluate_force(disp_)
        else:
            return super().evaluate_force(disp)

    def get_G_real(self) -> NDArray:
        """
        For analysis purposes.
        Returns the 'ordered' 2d G_real numpy array. The Green's function is
        evaluated on the full computational grid, also for domain-decomposed
        (MPI) calculations.

        Returns
        -------
        G_real_ordered : ndarray of shape (M, N)
            Green's function in real space with G(0,0) at the array center
        """
        G_real = self._real_space_greens_function(*self._grid_coordinates(local=False)) + self._zero_mode_shift

        nx, ny = self.nb_domain_grid_pts
        m = np.round(np.fft.fftfreq(nx) * nx).astype(int)
        n = np.round(np.fft.fftfreq(ny) * ny).astype(int)

        # Inverting the custom frequency ordering
        inv_x = np.argsort(m)
        inv_y = np.argsort(n)

        G_real_ordered = G_real[np.ix_(inv_x, inv_y)]

        return G_real_ordered

    def get_G_real_slices(self) -> tuple[NDArray, NDArray]:
        """
        For analysis purposes.
        Returns two 1d middle slices of the G_real array, in x- and y-direction

        Returns
        -------
        x_slice : ndarray of shape (M,)
            middle slice of G_real in x-direction
        y_slice : ndarray of shape (N,)
            middle slice of G_real in y-direction
        """

        # obtain G_real with centered (0,0) element
        G_real = self.get_G_real()

        mid_row = int(np.floor(G_real.shape[0] // 2))
        mid_col = int(np.floor(G_real.shape[1] // 2))

        y_slice = G_real[mid_row, :]
        x_slice = G_real[:, mid_col]

        return x_slice, y_slice


# convenient container for storing correspondences betwees small and large
# system
BndSet = namedtuple("BndSet", ("large", "small"))
