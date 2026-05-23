import os
import time

from core.ellip_solver import ELLIP_SOLVER

from core.polar_solver import PolarFDMSolver
def run_rectangle_experiment(
    task_id,
    methods,
    paths,
    x_steps,
    y_steps,
    relaxation
):

    print("\n" + "=" * 70)
    print(f"TASK {task_id} : RECTANGULAR DOMAIN")
    print("=" * 70)

    results = []

    solvers_fd = {}
    solvers_meshless = {}

    solutions_fd = {}
    solutions_meshless = {}

    for display_name, key, scheme in methods:

        print(f"\n--- {display_name} ---")

        # =====================================================
        # FD
        # =====================================================

        solver_fd = ELLIP_SOLVER(
            task_id,
            paths[f"FD {key}"],
            x_steps,
            y_steps
        )

        start = time.perf_counter()

        it_fd, err_fd, u_fd = solver_fd.solve_fd(
            scheme_type=scheme,
            w=relaxation
        )

        fd_time = time.perf_counter() - start

        # =====================================================
        # meshless
        # =====================================================

        solver_meshless = ELLIP_SOLVER(
            task_id,
            paths[f"meshless {key}"],
            x_steps,
            y_steps
        )

        start = time.perf_counter()

        it_meshless, err_meshless, u_meshless = (
            solver_meshless.solve_meshless(
                scheme_type=scheme,
                w=relaxation
            )
        )

        meshless_time = time.perf_counter() - start

        # =====================================================
        # LOG
        # =====================================================

        print(
            f"FD : iter={it_fd}, "
            f"err={err_fd:.2e}, "
            f"time={fd_time:.3f}s"
        )

        print(
            f"meshless : iter={it_meshless}, "
            f"err={err_meshless:.2e}, "
            f"time={meshless_time:.3f}s"
        )

        # =====================================================
        # RESULTS
        # =====================================================

        results.extend([

            {
                "task": task_id,
                "method": "FD-SOR",
                "geometry": "rectangle",
                "points": (x_steps + 1) * (y_steps + 1),
                "iterations": it_fd,
                "error": err_fd,
                "time": fd_time
            },

            {
                "task": task_id,
                "method": "meshless-SOR",
                "geometry": "rectangle",
                "points": solver_meshless.n_points,
                "iterations": it_meshless,
                "error": err_meshless,
                "time": meshless_time
            }
        ])

        # =====================================================
        # SAVE
        # =====================================================

        solvers_fd[display_name] = solver_fd
        solvers_meshless[display_name] = solver_meshless

        solutions_fd[display_name] = u_fd
        solutions_meshless[display_name] = u_meshless

    return {

        "results": results,

        "solvers_fd": solvers_fd,
        "solvers_meshless": solvers_meshless,

        "solutions_fd": solutions_fd,
        "solutions_meshless": solutions_meshless
    }


def run_circle_experiment(
    methods,
    data_path,
    x_steps,
    y_steps,
    relaxation
):

    print("\n" + "=" * 70)
    print("TASK 11 : CIRCLE")
    print("=" * 70)

    results = []

    task11_results = {}

    # =====================================================
    # STORAGE
    # =====================================================

    solvers_fd = {}
    solutions_fd = {}

    solvers_meshless = {}
    solutions_meshless = {}

    # =====================================================
    # METHODS LOOP
    # =====================================================

    for display_name, key, scheme in methods:

        print(f"\n--- {display_name} ---")

        task11_path = os.path.join(
            data_path,
            f"task11_meshless_{key.lower()}"
        )

        os.makedirs(task11_path, exist_ok=True)

        # =====================================================
        # BASE TASK HOLDER
        # =====================================================

        solver_base = ELLIP_SOLVER(
            11,
            task11_path,
            x_steps,
            y_steps
        )

        # =====================================================
        # POLAR FD SOLVER
        # =====================================================

        polar_solver = PolarFDMSolver(

            radius=1.0,

            nr=x_steps,

            ntheta=y_steps
        )

        start = time.perf_counter()

        it_fd, err_fd, u_fd = polar_solver.solve(

            rhs_func=solver_base.task.rhs,

            boundary_func=solver_base.task.true_sol,

            omega=relaxation
        )

        fd_time = time.perf_counter() - start

        # =====================================================
        # meshless SOLVER
        # =====================================================

        solver_meshless = ELLIP_SOLVER(
            11,
            task11_path,
            x_steps,
            y_steps
        )

        start = time.perf_counter()

        it_meshless, err_meshless, u_meshless = (
            solver_meshless.solve_meshless(
                scheme_type=scheme,
                w=relaxation
            )
        )

        meshless_time = time.perf_counter() - start

        # =====================================================
        # LOG
        # =====================================================

        print(
            f"polar FD : iter={it_fd}, "
            f"err={err_fd:.2e}, "
            f"time={fd_time:.3f}s"
        )

        print(
            f"meshless : iter={it_meshless}, "
            f"err={err_meshless:.2e}, "
            f"time={meshless_time:.3f}s"
        )

        # =====================================================
        # RESULTS
        # =====================================================

        results.extend([

            {
                "task": 11,

                "method": "polar-FD",

                "geometry": "circle",

                "points": u_fd.size,

                "iterations": it_fd,

                "error": err_fd,

                "time": fd_time
            },

            {
                "task": 11,

                "method": "meshless-SOR",

                "geometry": "circle",

                "points": solver_meshless.n_points,

                "iterations": it_meshless,

                "error": err_meshless,

                "time": meshless_time
            }
        ])

        # =====================================================
        # LEGACY STORAGE
        # =====================================================

        task11_results[display_name] = (
            solver_meshless,
            u_meshless
        )

        # =====================================================
        # FULL STORAGE
        # =====================================================

        solvers_fd[display_name] = polar_solver

        solutions_fd[display_name] = u_fd

        solvers_meshless[display_name] = (
            solver_meshless
        )

        solutions_meshless[display_name] = (
            u_meshless
        )

    # =====================================================
    # RETURN
    # =====================================================

    return {

        "results": results,

        "task11_results": task11_results,

        "solvers_fd": solvers_fd,
        "solutions_fd": solutions_fd,

        "solvers_meshless": solvers_meshless,
        "solutions_meshless": solutions_meshless
    }

def run_convergence_experiment(
    task_id,
    methods,
    paths,
    relaxation
):

    print("\n" + "=" * 70)
    print("CONVERGENCE EXPERIMENT")
    print("=" * 70)

    grid_sizes = [
        10,
        20,
        30,
        40
    ]

    convergence_results = {}

    # =====================================================
    # METHODS
    # =====================================================

    for display_name, key, scheme in methods:

        print(f"\n--- {display_name} ---")

        point_counts = []

        fd_errors = []

        meshless_errors = []

        # =================================================
        # GRID REFINEMENT
        # =================================================

        for n in grid_sizes:

            print(f"\n=== GRID {n}x{n} ===")

            # =============================================
            # FD
            # =============================================

            solver_fd = ELLIP_SOLVER(
                task_id,
                paths[f"FD {key}"],
                n,
                n
            )

            _, err_fd, _ = solver_fd.solve_fd(
                scheme_type=scheme,
                w=relaxation
            )

            # =============================================
            # meshless
            # =============================================

            solver_meshless = ELLIP_SOLVER(
                task_id,
                paths[f"meshless {key}"],
                n,
                n
            )

            _, err_meshless, _ = (
                solver_meshless.solve_meshless(
                    scheme_type=scheme,
                    w=relaxation
                )
            )

            # =============================================
            # SAVE
            # =============================================

            point_counts.append(
                (n + 1) * (n + 1)
            )

            fd_errors.append(err_fd)

            meshless_errors.append(err_meshless)

        # =================================================
        # METHOD RESULTS
        # =================================================

        convergence_results[display_name] = {

            "point_counts": point_counts,

            "fd_errors": fd_errors,

            "meshless_errors": meshless_errors
        }

    return convergence_results


def run_cloud_convergence_experiment(
    task_id,
    paths,
    relaxation
):

    print("\n" + "=" * 70)
    print("MESHLESS CLOUD CONVERGENCE")
    print("=" * 70)

    cloud_sizes = [
        100,
        200,
        400,
        800
    ]

    errors = []

    actual_points = []

    times = []

    iterations = []

    # =====================================================
    # LOOP OVER CLOUD SIZES
    # =====================================================

    for n_cloud in cloud_sizes:

        print(f"\n=== CLOUD {n_cloud} ===")

        solver = ELLIP_SOLVER(
            task_id,
            paths["meshless SOR"],
            20,
            20
        )

        # -------------------------------------------------
        # GENERATE CUSTOM CLOUD
        # -------------------------------------------------

        solver.cloud.generate_random_cloud(
            n_points=n_cloud
        )

        # -------------------------------------------------
        # SOLVE
        # -------------------------------------------------

        start = time.perf_counter()

        iters, err, _ = solver.solve_meshless(
            scheme_type=3,
            eps=1e-8,
            w=relaxation,
            generate_cloud=False
        )

        elapsed = (
            time.perf_counter() - start
        )

        # -------------------------------------------------
        # STORE
        # -------------------------------------------------

        errors.append(err)

        actual_points.append(
            solver.n_points
        )

        times.append(elapsed)

        iterations.append(iters)

        # -------------------------------------------------
        # LOG
        # -------------------------------------------------

        print(
            f"points={solver.n_points}, "
            f"iter={iters}, "
            f"err={err:.3e}, "
            f"time={elapsed:.3f}s"
        )

    # =====================================================
    # RETURN
    # =====================================================

    return {

        "points": actual_points,

        "errors": errors,

        "times": times,

        "iterations": iterations
    }
from utils.tasks import TaskConditions

def run_polar_convergence_experiment(
    relaxation
):
    task = TaskConditions(11)
    grid_sizes = [
        10,
        20,
        25
    ]

    errors = []

    points = []

    for n in grid_sizes:

        print(f"\n=== POLAR GRID {n} ===")

        solver = PolarFDMSolver(

            radius=1.0,

            nr=n,

            ntheta=4*n
        )

        _, err, _ = solver.solve(

            rhs_func=task.rhs,

            boundary_func=task.boundary_value,

            omega=relaxation
        )

        errors.append(err)

        points.append(
            n * 4 * n
        )

    return {
        "points": points,
        "errors": errors
    }