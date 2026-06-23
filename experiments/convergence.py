import numpy as np
import time

from core.ellip_solver import ELLIP_SOLVER
from core.polar_solver import PolarFDMSolver


def run_convergence_experiment(
    task_id,
    data_path,
    relaxation
):

    print("\n" + "=" * 70)
    print("FAST CONVERGENCE EXPERIMENT")
    print("=" * 70)

    # =====================================================
    # SETTINGS
    # =====================================================

    grid_sizes = [
        10,
        20,
        #40,
        #60
    ]

    meshless_sizes = [
        100,
        200,
        #400,
        #600
    ]

    is_circle_task = (
        task_id == 11
    )

    # =====================================================
    # FD / POLAR FD
    # =====================================================

    fd_points = []

    fd_errors = []

    fd_iterations = []

    fd_times = []

    # =====================================================
    # meshless
    # =====================================================

    meshless_points = []

    meshless_errors = []

    meshless_iterations = []

    meshless_times = []

    # =====================================================
    # FD OR POLAR FD
    # =====================================================

    if is_circle_task:

        print("\n--- POLAR FD ---")

    else:

        print("\n--- FD ---")

    for n in grid_sizes:

        # =================================================
        # POLAR FD
        # =================================================

        if is_circle_task:

            solver_ref = ELLIP_SOLVER(
                task_id,
                data_path,
                n,
                n
            )

            fd_solver = PolarFDMSolver(
                radius=1.0,
                nr=n,
                ntheta=n,
                eps=1e-6,
                max_iter=6000
            )

            start = time.perf_counter()

            it, err, u = fd_solver.solve(
                rhs_func=solver_ref.task.rhs,
                boundary_func=solver_ref.task.boundary_value,
                omega=relaxation
            )

            elapsed = (
                time.perf_counter() - start
            )

            X, Y = (
                fd_solver.get_cartesian_grid()
            )

            true = np.array([

                solver_ref.task.true_sol(x, y)

                for x, y in zip(
                    X.flatten(),
                    Y.flatten()
                )

            ]).reshape(u.shape)

        # =================================================
        # RECTANGLE FD
        # =================================================

        else:

            fd_solver = ELLIP_SOLVER(
                task_id,
                data_path,
                n,
                n
            )

            start = time.perf_counter()

            it, err, u = fd_solver.solve_fd(
                scheme_type=3,
                w=relaxation,
                save_every=1000000
            )

            elapsed = (
                time.perf_counter() - start
            )

            X, Y = np.meshgrid(
                fd_solver._x_coords,
                fd_solver._y_coords
            )

            true = fd_solver.task.true_sol(
                X,
                Y
            )

        # =================================================
        # ERROR
        # =================================================

        max_error = np.max(
            np.abs(u - true)
        )

        fd_points.append(
            n * n
        )

        fd_errors.append(
            max_error
        )

        fd_iterations.append(
            it
        )

        fd_times.append(
            elapsed
        )

        label = (
            "PolarFD"
            if is_circle_task
            else "FD"
        )

        print(
            f"{label} "
            f"N={n*n:5d} | "
            f"iter={it:4d} | "
            f"err={max_error:.3e} | "
            f"time={elapsed:.2f}s"
        )

    # =====================================================
    # meshless
    # =====================================================

    print("\n--- meshless ---")

    np.random.seed(42)

    for npts in meshless_sizes:

        solver = ELLIP_SOLVER(
            task_id,
            data_path,
            40,
            40
        )

        # =================================================
        # CLOUD
        # =================================================

        solver.cloud.generate_random_cloud(
            n_points=npts
        )

        solver.boundary_detector.detect_boundary()

        # =================================================
        # BUILD OPERATOR
        # =================================================

        start_build = time.perf_counter()

        solver._build_meshless_operator(
            radius=None,
            max_neighbors=30,
            min_angle_deg=10
        )

        build_time = (
            time.perf_counter() - start_build
        )

        # =================================================
        # SOLVE
        # =================================================

        start = time.perf_counter()

        it, err, u = solver.solve_meshless(
            scheme_type=3,
            w=relaxation,
            save_every=1000000
        )

        elapsed = (
            time.perf_counter() - start
        )

        total_time = (
            build_time + elapsed
        )

        # =================================================
        # TRUE SOLUTION
        # =================================================

        true = np.array([

            solver.task.true_sol(x, y)

            for x, y in solver.points
        ])

        max_error = np.max(
            np.abs(u - true)
        )

        meshless_points.append(
            solver.n_points
        )

        meshless_errors.append(
            max_error
        )

        meshless_iterations.append(
            it
        )

        meshless_times.append(
            total_time
        )

        print(
            f"meshless "
            f"N={solver.n_points:5d} | "
            f"iter={it:4d} | "
            f"err={max_error:.3e} | "
            f"time={total_time:.2f}s"
        )

    # =====================================================
    # RETURN
    # =====================================================

    return {

        # =============================================
        # FD / POLAR FD
        # =============================================

        "fd_points": fd_points,

        "fd_errors": fd_errors,

        "fd_iterations": fd_iterations,

        "fd_times": fd_times,

        # =============================================
        # meshless
        # =============================================

        "meshless_points": meshless_points,

        "meshless_errors": meshless_errors,

        "meshless_iterations": meshless_iterations,

        "meshless_times": meshless_times
    }