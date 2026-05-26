
import numpy as np


class PolarFDMSolver:

    def __init__(
        self,
        radius,
        nr=40,
        ntheta=240,
        eps=1e-8,
        max_iter=10000
    ):

        self.radius = radius

        self.nr = nr
        self.ntheta = ntheta

        self.eps = eps
        self.max_iter = max_iter

        # =====================================================
        # GRID
        # =====================================================

        self.dr = radius / (nr - 1)

        self.dtheta = (
            2 * np.pi / ntheta
        )

        self.r_coords = np.linspace(
            0,
            radius,
            nr
        )

        self.theta_coords = np.linspace(
            0,
            2 * np.pi,
            ntheta,
            endpoint=False
        )

    # =========================================================
    # SOLVER
    # =========================================================
    def solve(
        self,
        rhs_func,
        boundary_func,
        omega=1.5
    ):

        nr = self.nr
        ntheta = self.ntheta

        dr = self.dr
        dtheta = self.dtheta

        r_coords = self.r_coords
        theta_coords = self.theta_coords

        # =====================================================
        # SOLUTION ARRAY
        # =====================================================

        u = np.zeros((nr, ntheta))

        # =====================================================
        # BOUNDARY CONDITION
        # =====================================================

        r_outer = self.radius

        for j, theta in enumerate(theta_coords):

            x = r_outer * np.cos(theta)
            y = r_outer * np.sin(theta)

            u[-1, j] = boundary_func(x, y)

        # =====================================================
        # ITERATIONS
        # =====================================================

        iterations = 0

        while iterations < self.max_iter:

            max_err = 0.0

            # =================================================
            # INTERNAL POINTS
            # =================================================

            for i in range(1, nr - 1):

                r = r_coords[i]

                # =============================================
                # CONSERVATIVE RADIAL COEFFICIENTS
                # =============================================

                rp = r + 0.5 * dr
                rm = r - 0.5 * dr

                Ar_p = rp / (r * dr * dr)
                Ar_m = rm / (r * dr * dr)

                # =============================================
                # ANGULAR COEFFICIENT
                # =============================================

                Atheta = (
                    1.0 /
                    (r * r * dtheta * dtheta)
                )

                # =============================================
                # DIAGONAL
                # =============================================

                denom = (
                    Ar_p +
                    Ar_m +
                    2.0 * Atheta
                )

                for j in range(ntheta):

                    jm = (j - 1) % ntheta
                    jp = (j + 1) % ntheta

                    theta = theta_coords[j]

                    x = r * np.cos(theta)
                    y = r * np.sin(theta)

                    f = rhs_func(x, y)

                    # =========================================
                    # CONSERVATIVE POLAR UPDATE
                    # =========================================

                    u_new = (
                        Ar_p * u[i + 1, j] +
                        Ar_m * u[i - 1, j] +
                        Atheta * u[i, jp] +
                        Atheta * u[i, jm] -
                        f
                    ) / denom

                    # =========================================
                    # SOR
                    # =========================================

                    updated = (
                        (1.0 - omega) * u[i, j] +
                        omega * u_new
                    )

                    err = abs(
                        updated - u[i, j]
                    )

                    if err > max_err:
                        max_err = err

                    u[i, j] = updated

            # =================================================
            # CENTER REGULARITY CONDITION
            # =================================================

            u[0, :] = u[1, :]

            iterations += 1

            if max_err < self.eps:
                break

        return iterations, max_err, u

    # =========================================================
    # TO CARTESIAN
    # =========================================================

    def get_cartesian_grid(self):

        R, Theta = np.meshgrid(
            self.r_coords,
            self.theta_coords,
            indexing='ij'
        )

        X = R * np.cos(Theta)
        Y = R * np.sin(Theta)

        return X, Y
