#
# Copyright 2015-2016, 2019-2020 Lars Pastewka
#           2018-2019 Antoine Sanner
#           2015-2016 Till Junge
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
Implementation of the constrained conjugate gradient algorithm as described in
I.A. Polonsky, L.M. Keer, Wear 231, 206 (1999)
"""


import warnings
from math import isnan, sqrt

import numpy as np
import scipy.optimize as optim

from NuMPI.Tools import Reduction

from SurfaceTopography import Topography
from SurfaceTopography.Support import doi

from ..Tools.Logger import quiet

# The Polonsky-Keer step requires a region with forces between zero and the
# hardness. If this region is smaller than this fraction of the contact area,
# a plastic calculation switches to simple mixing.
MIN_CG_AREA_FRACTION = 0.01


class ConvergenceWarning(UserWarning):
    """Issued when an optimizer stops without reaching its tolerances."""
    pass


@doi('10.1016/S0043-1648(99)00113-1'  # Polonsky & Keer
     )
def constrained_conjugate_gradients(substrate, topography, hardness=None,
                                    external_force=None, offset=None,
                                    initial_displacements=None,
                                    initial_forces=None,
                                    pentol=None,
                                    forcetol=None,
                                    thermotol=1e-6,
                                    mixfac=0.1,
                                    mixdecfac=0.95,
                                    minmixsteps=10,
                                    maxiter=100000,
                                    logger=quiet,
                                    callback=None,
                                    verbose=False):
    """
    Use a constrained conjugate gradient optimization to find the equilibrium
    configuration deflection of an elastic manifold. The conjugate gradient
    iteration is reset using the steepest descent direction whenever the
    contact area changes.

    This method is described in I.A. Polonsky, L.M. Keer, Wear 231, 206 (1999)

    For plastic calculations, the solver may switch to a simple overrelaxation.

    Default tolerances are derived from a characteristic length of the
    problem: the rms height of the topography or, for flat topographies,
    the offset (at constant offset) or the displacement of a rigid punch
    covering the domain (at constant external force).

    Parameters
    ----------
    substrate : elastic manifold
        Elastic manifold.
    topography : SurfaceTopography object
        Height profile of the rigid counterbody
    hardness : array_like, optional
        Hardness of the substrate, in units of force per pixel. Force cannot
        exceed this value. Can be scalar or array (i.e. per pixel) value. An
        array must have the shape of the (local) topography.
    external_force : float, optional
        External force. Constrains the sum of forces to this value.
    offset : float, optional
        Offset of rigid surface. Ignore if external_force is specified.
    initial_displacements : array_like, optional
        Displacement field for initializing the solver. Guess an initial
        value if set to None.
    initial_forces : array_like, optional
        pixel forces field for initializing the solver. Is computed from
        initial_displacements if none
    pentol : float, optional
        Maximum penetration of contacting regions required for convergence
        (absolute length). Default: rms height / (10 × mean number of grid
        points) or, for flat topographies, 1/1000 of the characteristic
        length.
    forcetol : float, optional
        Maximum (tensile) force outside the contact region and maximum excess
        over the hardness inside the flowing region allowed for convergence
        (absolute force per pixel). Default: E* × sqrt(area_per_pt) ×
        pentol (E* × pentol for line scans), i.e. the force needed to
        displace a single pixel by pentol.
    thermotol : float, optional
        Maximum *relative* change in thermodynamic control property during
        convergence: total force (relative to the total force) at constant
        offset; deviation from the external force (relative to the external
        force) and change in offset (relative to the characteristic length)
        at constant external force.
    mixfac : float, optional
        Mixing factor for simple overrelaxaton (only used for certain plastic
        calculations). (Default: 0.1)
    mixdecfac : float, optional
        Mixing factor is multiplied with this factor after every step.
        (Default: 0.95)
    minmixsteps : int, optional
        Minimum number of mixing steps. (Default: 10)
    maxiter : float, optional
        Maximum number of iterations. A `ConvergenceWarning` is issued if the
        solver stops at this limit.
    logger : :obj:`ContactMechanics.Tools.Logger`, optional
        Reports status and values at each iteration.
    callback : callable(int iteration, array_link forces, dict d), optional
        Called each iteration. The dictionary contains additional scalars.
    verbose : bool, optional
        If True, more scalar quantities are passed to the logger.

    Returns
    -------
    Optimisation result
        x: displacements
        fun: elastic energy
        jac: forces
        active_set: points where forces are not constrained to 0 or hardness
            (for plastic calculations that ended in the mixing regime:
            points in contact)
        plastic: points that flow plastically (only if hardness is given)
        offset: offset i rigid surface, results from the optimization processes
           when the external_force is constrained
        success: whether the tolerances were reached

    Notes
    -----
    Each iteration (1) determines the contact area from the sign of the
    forces, (2) computes the gap and, at given external force, the offset as
    the mean gap in the contact area, (3) updates the search direction, which
    is the gap in the contact area plus, in a conjugate-gradient step, a
    multiple of the previous direction, (4) computes the elastic displacement
    of the search direction and from it the step length, (5) updates the
    forces, sets tensile forces to zero and rescales them to the external
    force, (6) applies a force to points that penetrate without carrying
    force, which resets the iteration to steepest descent, and (7) computes
    the displacements of the new forces. For plastic calculations, forces are
    limited by the hardness; if (almost) all of the contact flows, the forces
    are mixed with the hardness of the penetrating points instead.

    The displacements, forces, search direction and gap are stored on the
    (local) grid of the topography and updated in place, with one more array
    as scratch space. Nonperiodic substrates pad this grid to twice its size
    in each direction. Forces vanish in the padding region; the substrate
    pads them in the buffer of its Fourier transform and returns the
    displacements on the topography. Displacements in the padding region
    are computed once, for `result.x`. Convergence of the displacements is
    judged on the topography.
    """

    @doi('10.1016/j.triboint.2005.11.008',  # Almqvist et al.
         '10.1038/s41467-018-02981-y'  # Weber et al.
         )
    def register_plastic_doi():
        pass

    if substrate.nb_subdomain_grid_pts != substrate.nb_domain_grid_pts:
        # check that a topography instance is provided and not only a numpy
        # array
        if not hasattr(topography, "nb_grid_pts"):
            raise ValueError("You should provide a topography object when working with MPI")

    if substrate.dim not in (1, 2):
        raise Exception(f'Constrained conjugate gradient currently only implemented for 1 or 2 dimensions (Your '
                        f'substrate has {substrate.dim}.).')

    reduction = Reduction(substrate.communicator)

    # surface is the array holding the data assigned to the processsor
    if not hasattr(topography, "nb_grid_pts"):
        heights = topography
        topography = Topography(heights, physical_sizes=substrate.physical_sizes)
    else:
        heights = topography.heights()  # Local data

    # Note: Suffix _r denotes real-space _q reciprocal space 2d-arrays

    # The state of the solver lives on the (local) grid of the topography.
    # Nonperiodic substrates pad this grid; forces vanish in the padding
    # region, and displacements there are only computed for the result.
    # Arrays of this shape are allocated once and updated in place.
    nb_pts = tuple(topography.nb_subdomain_grid_pts)
    # Slice of the local data of the computational subdomain that corresponds
    # to the topography subdomain
    comp_slice = tuple(slice(0, max(0, min(substrate.nb_grid_pts[i] - substrate.subdomain_locations[i],
                                           substrate.nb_subdomain_grid_pts[i])))
                       for i in range(substrate.dim))
    # Decided from the global grids: all MPI processes must take the same
    # branch because the elastic response is evaluated collectively
    is_padded = tuple(substrate.nb_domain_grid_pts) != tuple(topography.nb_grid_pts)

    # Points with undefined heights carry no force; `valid` is None if all
    # heights are defined
    valid = None
    if np.ma.getmask(heights) is not np.ma.nomask:
        valid = np.logical_not(np.ma.getmaskarray(heights))
        if valid.all():
            valid = None
    if valid is None:
        surface_r = np.ma.getdata(heights)
    else:
        surface_r = np.where(valid, np.ma.getdata(heights), 0.0)

    def count(mask):
        return reduction.sum(np.count_nonzero(mask))

    def restrict(mask):
        """Remove points with undefined heights from a mask, in place"""
        if valid is not None:
            np.logical_and(mask, valid, out=mask)
        return mask

    def valid_max(values):
        if valid is None:
            return reduction.max(values)
        return reduction.max(np.max(values, where=valid, initial=-np.inf))

    def valid_min(values):
        if valid is None:
            return reduction.min(values)
        return reduction.min(np.min(values, where=valid, initial=np.inf))

    nb_surface_pts = reduction.sum(surface_r.size) if valid is None else count(valid)

    def contact_modulus():
        # Only needed for default tolerances. Substrates that do not define a
        # contact modulus are described by Young's modulus (which then is the
        # contact modulus).
        modulus = getattr(substrate, 'contact_modulus', None)
        return substrate.young if modulus is None else modulus

    # Characteristic length of the problem. This is necessary because numbers
    # can vary greatly depending on the system of units.
    if topography.dim == 1:
        rms_height = topography.rms_height_from_profile()
    else:
        rms_height = topography.rms_height_from_area()
    length_scale = rms_height
    if length_scale == 0:
        # This is a flat surface, which only makes sense for nonperiodic
        # calculations, i.e. it is a punch.
        if external_force is not None:
            # Displacement of a rigid punch that covers the domain
            try:
                if topography.dim == 1:
                    # Forces of line scans are per unit length
                    length_scale = abs(external_force) / contact_modulus()
                else:
                    length_scale = abs(external_force) / (contact_modulus() *
                                                          sqrt(np.prod(topography.physical_sizes)))
            except AttributeError:
                # Substrate without elastic moduli: explicit tolerances
                # suffice, the length scale then is the penetration tolerance
                if pentol is None or forcetol is None:
                    raise
        elif offset is not None:
            length_scale = abs(offset + reduction.sum(surface_r) / nb_surface_pts)
    if length_scale == 0:
        if pentol is None:
            raise ValueError('Cannot infer a length scale for a flat topography without load. Please specify '
                             '`pentol`.')
        length_scale = pentol

    if pentol is None:
        if rms_height > 0:
            # Heuristics for the possible tolerance on penetration.
            pentol = length_scale / (10 * np.mean(topography.nb_grid_pts))
        else:
            pentol = length_scale / 1000
    if forcetol is None:
        # Stiffness of a single pixel; forces of line scans are per unit length
        pixel_stiffness = contact_modulus()
        if substrate.dim != 1:
            pixel_stiffness *= sqrt(substrate.area_per_pt)
        forcetol = pixel_stiffness * pentol

    logger.pr(f'maxiter = {maxiter}')
    logger.pr(f'pentol = {pentol}')
    logger.pr(f'forcetol = {forcetol}')

    if offset is None:
        offset = 0

    if hardness is not None:
        # Hardness on the topography grid (not copied if it is a number)
        hardness_r = np.broadcast_to(np.asarray(hardness, dtype=float), nb_pts)

        def total_hardness(mask=None):
            """Sum of the hardness over the points in `mask` that have defined heights"""
            if mask is None:
                mask = valid
            if mask is None:
                return reduction.sum(hardness_r)
            return reduction.sum(hardness_r[mask])

    result = optim.OptimizeResult()
    result.nfev = 0
    result.nit = 0
    result.success = False
    result.message = "Not Converged (yet)"

    def padded(values_r):
        """Copy of an array on the topography grid on the grid of the substrate"""
        if not is_padded:
            return values_r.copy()
        padded_values = np.zeros(substrate.nb_subdomain_grid_pts, dtype=values_r.dtype)
        padded_values[comp_slice] = values_r
        return padded_values

    # Displacements u_r, forces f_r, search direction t_r, gap g_r and a
    # scratch array s_r, all on the topography grid
    g_r = np.empty(nb_pts)
    if initial_forces is None:
        # Compute forces from displacements that do not penetrate
        if initial_displacements is None:
            u_r = np.zeros(substrate.nb_subdomain_grid_pts)
        else:
            u_r = np.array(initial_displacements, dtype=float)
        np.add(surface_r, offset, out=g_r)
        penetrating = restrict(u_r[comp_slice] < g_r)
        np.copyto(u_r[comp_slice], g_r, where=penetrating)
        f_r = substrate.evaluate_force(u_r)
        del u_r, penetrating
        if is_padded:
            # Forces outside the topography are not part of the problem
            f_r = f_r[comp_slice].copy()
    else:
        f_r = np.array(initial_forces, dtype=float)
        if f_r.shape != nb_pts:
            f_r = f_r[comp_slice].copy()
    result.nfev += 1
    # Force at undefined heights must be zero
    if valid is not None:
        f_r[np.logical_not(valid)] = 0.0

    if initial_forces is None:
        # Start from a consistent state: Remove tensile forces and recompute
        # the displacements. Otherwise the gap vanishes in the initial contact
        # area up to roundoff if the rigid surface penetrates everywhere,
        # while it is finite after the first step. The CG factor G/G_old then
        # becomes huge and the iteration stalls.
        f_r[f_r > 0.0] = 0.0
        result.nfev += 1
    u_r = substrate.evaluate_disp(f_r)
    s_r = np.empty(nb_pts)

    # iteration
    delta = 0
    delta_str = 'reset'
    G_old = 1.0
    t_r = np.zeros(nb_pts)

    tau = 0.0

    current_mixfac = mixfac
    mixsteps = 0

    last_offset = None
    last_total_force = None

    def finalize():
        """Store the final state, computed from the current iterate"""
        # Return the displacements on the full grid of the substrate because
        # this is required to reproduce the force from evaluate_force
        if is_padded:
            result.x = substrate.evaluate_disp(f_r, bIncludePadding=True)
            result.nfev += 1
        else:
            result.x = u_r
        # Return the force on the topography grid because the force outside
        # is zero anyway
        result.jac = -f_r
        np.subtract(u_r, surface_r, out=g_r)
        np.subtract(g_r, offset, out=g_r)
        penetrating = restrict(g_r < 0.0)
        if delta_str == 'mix':
            # All contact is plastic; contact is identified from the gap
            active_set = penetrating
        else:
            active_set = f_r < 0.0
            if hardness is not None:
                active_set = np.logical_and(active_set, f_r > -hardness_r)
        result.active_set = padded(active_set)
        if hardness is not None:
            if delta_str == 'mix':
                result.plastic = penetrating
            else:
                result.plastic = np.logical_and(f_r <= -hardness_r, penetrating)
        # Compute elastic energy
        result.fun = -reduction.sum(np.multiply(f_r, u_r, out=s_r)) / 2
        result.offset = offset
        return result

    for it in range(1, maxiter + 1):
        result.nit = it

        # Reset contact area (area that feels compressive stress)
        c_r = f_r < 0.0

        # Compute total contact area (area with compressive force)
        A_contact = count(c_r)

        # If a hardness is specified, exclude values that exceed the hardness
        # from the "contact area". Note: "contact area" here is the region that
        # is optimized by the CG iteration.
        if hardness is not None:
            register_plastic_doi()
            np.logical_and(c_r, f_r > -hardness_r, out=c_r)

        # Compute total are treated by the CG optimizer (which exclude flowing
        # portions).
        A_cg = count(c_r)

        # Compute the gap
        np.subtract(u_r, surface_r, out=g_r)

        # We now decide if we do a Polonsky-Keer (sd/cg) step or a mixing step.
        # The Polonsky-Keer step is only possible if we have a "cg" controlled
        # area, i.e. an area where the pressure is between 0 and the hardness.
        # We here use the heuristic criterion that this should be more than
        # MIN_CG_AREA_FRACTION of the overall contact area. In all other cases
        # we mix.
        if hardness is None or (A_contact > 0 and A_cg / A_contact > MIN_CG_AREA_FRACTION and mixsteps <= 0):
            if delta_str == 'mix':
                delta_str = 'sd'  # If the last step was mixing, this is now steepest descent

            # Adjust offset (if at constant external force)
            if external_force is not None:
                if A_cg > 0:
                    offset = reduction.sum(g_r[c_r]) / A_cg
                else:
                    # No contact (e.g. at zero load): the rigid surface just
                    # touches the substrate
                    offset = valid_min(g_r)
            g_r -= offset

            # Compute G = sum(g*g) (over contact area only)
            np.multiply(g_r, g_r, out=s_r)
            s_r *= c_r
            G = reduction.sum(s_r)

            # t = (g + delta*(G/G_old)*t) inside contact area and 0 outside
            if delta > 0 and G_old > 0:
                t_r *= delta * (G / G_old)
                t_r += g_r
                t_r *= c_r
            else:
                np.multiply(c_r, g_r, out=t_r)

            # Compute elastic displacement that belong to t_r
            # substrate (Nelastic manifold: r_r is negative of Polonsky,  Kerr's r)
            # r_r = -np.fft.ifft2(gf_q*np.fft.fft2(t_r)).real
            r_r = substrate.evaluate_disp(t_r, out=s_r)
            result.nfev += 1
            # Note: Sign reversed from Polonsky, Keer because this r_r is negative of theirs.
            tau = 0.0
            if A_cg > 0:
                # tau = -sum(g*t)/sum(r*t) where sum is only over contact
                # region, outside of which t vanishes
                r_r *= t_r
                x = -reduction.sum(r_r)
                if x > 0.0:
                    tau = reduction.sum(np.multiply(g_r, t_r, out=s_r)) / x
                else:
                    G = 0.0

            f_r += np.multiply(t_r, tau, out=s_r)

            # Reset mixing factor
            current_mixfac = mixfac
        else:
            # The CG area can vanish if this is a plastic calculation. In that
            # case we need to use the gap to decide which regions contact. All
            # contact area should then be the hardness value. We use a simple
            # relaxation algorithm to converge the contact area in that case.

            # We are now 'mixing'
            if delta_str != 'mix':
                mixsteps = minmixsteps
                delta_str = 'mix'

            # Adjust offset (if at constant external force)
            if external_force is not None:
                # We now compute an offset that corresponds to the bearing area solution using the deformed substrate,
                # i.e. the current gap
                if total_hardness() < external_force:
                    raise ValueError('The external force exceeds the load that the plastic substrate can carry.')
                # At the upper end of the interval, all pixels must penetrate
                offset = optim.bisect(
                    lambda x: total_hardness(restrict((g_r - x) < 0.0)) - external_force,
                    valid_max(g_r) + length_scale, valid_min(g_r), xtol=1e-12 * length_scale)
            g_r -= offset

            # Mix force
            c_r = restrict(g_r < 0.0)
            f_r *= 1 - current_mixfac
            f_r -= current_mixfac * np.where(c_r, hardness_r, 0.0)

            # Decrease mixfac
            current_mixfac *= mixdecfac

            # Count number of mixing steps
            if mixsteps > 0:
                mixsteps -= 1

        # Find area with tensile stress and negative gap
        # (i.e. penetration of the two surfaces)
        mask_tensile = f_r >= 0.0
        nc_r = restrict(np.logical_and(mask_tensile, g_r < 0.0))
        # If hardness is specified, find area where force exceeds hardness
        # but gap is positive
        if hardness is not None:
            mask_flowing = f_r <= -hardness_r
            np.logical_or(nc_r, restrict(np.logical_and(mask_flowing, g_r > 0.0)), out=nc_r)

        # For nonperiodic calculations: Maximum force in pad region. This is
        # zero by construction and only reported to the callback.
        pad_pres = 0

        # Find maximum force outside contacting region and the deviation
        # from hardness inside the flowing regions. This should go to zero.
        max_pres = 0
        if count(mask_tensile) > 0:
            max_pres = reduction.max(np.max(f_r, where=mask_tensile, initial=-np.inf))
        if hardness is not None:
            A_fl = count(mask_flowing)
            if A_fl > 0:
                max_pres = max(max_pres, -reduction.min(f_r[mask_flowing] + hardness_r[mask_flowing]))

        # Set all tensile stresses to zero
        f_r[mask_tensile] = 0.0
        del mask_tensile

        # Adjust force
        if external_force is not None:
            total_force = -reduction.sum(f_r)
            if total_force != 0:
                f_r *= external_force / total_force
            elif valid is None:
                f_r.fill(-external_force / nb_surface_pts)
            else:
                f_r[...] = np.where(valid, -external_force / nb_surface_pts, 0.0)

        # If hardness is specified, set all stress larger than hardness to the
        # hardness value (i.e. truncate force)
        if hardness is not None:
            f_r[mask_flowing] = -hardness_r[mask_flowing]

        nb_nc_pts = count(nc_r)
        if delta_str == 'mix':
            delta = 0
            G = 0
        else:
            if nb_nc_pts > 0:
                # The contact area has changed! nc_r contains area that
                # penetrate but have zero (or tensile) force. They hence
                # violate the contact constraint. Update their forces and
                # reset the CG iteration.
                np.multiply(nc_r, tau, out=s_r)
                s_r *= g_r
                f_r += s_r
                delta = 0
                delta_str = 'sd'
            else:
                delta = 1
                delta_str = 'cg'
        del nc_r

        # Compute new displacements from updated forces
        # u_r = -np.fft.ifft2(gf_q*np.fft.fft2(f_r)).real
        new_u_r = substrate.evaluate_disp(f_r, out=s_r)
        u_r -= new_u_r
        maxdu = reduction.max(np.abs(u_r, out=u_r))
        u_r, s_r = new_u_r, u_r
        result.nfev += 1

        # Store G for next step
        G_old = G

        # Compute root-mean square penetration, max penetration and max force
        # difference between the steps
        if A_cg > 0:
            rms_pen = sqrt(G / A_cg)
        else:
            rms_pen = sqrt(G)
        np.add(surface_r, offset, out=s_r)
        s_r -= u_r
        s_r *= c_r
        max_pen = max(0.0, reduction.max(s_r))
        result.maxcv = {"max_pen": max_pen,
                        "max_pres": max_pres}

        # Elastic energy would be
        # e_el = -0.5*reduction.sum(f_r*u_r)

        # Check for change in total force (only at constant offset) or
        # deviation from the external force (at constant force)
        converged = True
        total_force = -reduction.sum(f_r)
        if external_force is not None:
            converged = converged and abs(total_force - external_force) <= thermotol * abs(external_force)
        elif last_total_force is not None:
            converged = converged and abs(total_force - last_total_force) <= thermotol * abs(total_force)
        last_total_force = total_force

        # Check for movement of rigid surface (only at constant force)
        if external_force is not None and last_offset is not None:
            converged = converged and abs(offset - last_offset) <= thermotol * length_scale
        last_offset = offset

        if delta_str == 'mix':
            # Don't check for penetration as the rigid surface penetrates where the contact is plastic
            converged = converged and maxdu < pentol and max_pres < forcetol
        else:
            converged = converged and rms_pen < pentol and max_pen < pentol and maxdu < pentol and \
                        max_pres < forcetol

        log_headers = ['status', 'it', 'area', 'frac. area', 'cg area', 'total force', 'offset']
        log_values = [delta_str, it, A_contact, A_contact / nb_surface_pts, A_cg, total_force, offset]

        if hardness is not None:
            log_headers += ['plast. area', 'frac.plast. area']
            log_values += [A_fl, A_fl / nb_surface_pts]
        if verbose:
            log_headers += ['rms pen.', 'max. pen.', 'max. force', 'max. du', 'CG area',
                            'frac. CG area', 'sum(nc_r)']
            log_values += [rms_pen, max_pen, max_pres, maxdu, A_cg, A_cg / nb_surface_pts,
                           nb_nc_pts]
            if delta_str == 'mix':
                log_headers += ['mixfac']
                log_values += [current_mixfac]
            else:
                log_headers += ['tau']
                log_values += [tau]

        if converged:
            log_values[0] = 'CONVERGED'
            logger.st(log_headers, log_values, force_print=True)
            finalize()
            result.success = True
            result.message = "Polonsky converged"
            return result

        if it < maxiter:
            logger.st(log_headers, log_values)
        if callback is not None:
            d = dict(area=np.int64(A_contact).item(),
                     fractional_area=np.float64(
                         A_contact / nb_surface_pts).item(),
                     rms_penetration=np.float64(rms_pen).item(),
                     max_penetration=np.float64(max_pen).item(),
                     max_pressure=np.float64(max_pres).item(),
                     pad_pressure=np.float64(pad_pres).item(),
                     penetration_tol=np.float64(pentol).item(),
                     pressure_tol=np.float64(forcetol).item())
            # The callback receives the forces on the grid of the substrate
            callback(it, padded(f_r), d)

        if isnan(G) or isnan(rms_pen):
            raise RuntimeError('nan encountered.')

    log_values[0] = 'NOT CONVERGED'
    logger.st(log_headers, log_values, force_print=True)

    finalize()
    result.message = "Reached maxiter = {}".format(maxiter)
    warnings.warn("Polonsky & Keer did not converge within maxiter = {} iterations (max. penetration = {}, "
                  "pentol = {}, max. force violation = {}, forcetol = {}).".format(maxiter, max_pen, pentol,
                                                                                   max_pres, forcetol),
                  ConvergenceWarning)
    return result
