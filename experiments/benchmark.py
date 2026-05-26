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

    print("\n" + "="*70)
    print(f"TASK {task_id} : RECTANGULAR DOMAIN")
    print("="*70)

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

        results.extend([
            {
                "task": task_id,
                "method": "FD-SOR",
                "geometry": "rectangle",
                "points": (x_steps + 1)*(y_steps + 1),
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

    print("\n" + "="*70)
    print("TASK 11 : CIRCLE")
    print("="*70)

    results = []

    task11_results = {}

    # =====================================================
    # POLAR FD
    # =====================================================

    polar_path = os.path.join(
        data_path,
        "task11_polar"
    )

    os.makedirs(
        polar_path,
        exist_ok=True
    )

    solver_ref = ELLIP_SOLVER(
        11,
        polar_path,
        x_steps,
        y_steps
    )

    polar_solver = PolarFDMSolver(
        radius=1.0,
        nr=x_steps,
        ntheta=y_steps,
        eps=1e-8
    )

    start = time.perf_counter()

    it_polar, err_polar, u_polar = (
        polar_solver.solve(
            rhs_func=solver_ref.task.rhs,
            boundary_func=solver_ref.task.boundary_value,
            omega=relaxation
        )
    )

    polar_time = (
        time.perf_counter() - start
    )

    print(
        f"polar FD : iter={it_polar}, "
        f"err={err_polar:.2e}, "
        f"time={polar_time:.3f}s"
    )

    results.append({
        "task": 11,
        "method": "polar-FD",
        "geometry": "circle",
        "points": x_steps * y_steps,
        "iterations": it_polar,
        "error": err_polar,
        "time": polar_time
    })

    task11_results["polar"] = {
        "type": "polar",
        "solver": polar_solver,
        "u": u_polar,
        "task": solver_ref.task
    }

    # =====================================================
    # meshless
    # =====================================================

    for display_name, key, scheme in methods:

        meshless_path = os.path.join(
            data_path,
            f"task11_meshless_{key.lower()}"
        )

        os.makedirs(
            meshless_path,
            exist_ok=True
        )

        solver_meshless = ELLIP_SOLVER(
            11,
            meshless_path,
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

        meshless_time = (
            time.perf_counter() - start
        )

        print(
            f"meshless : iter={it_meshless}, "
            f"err={err_meshless:.2e}, "
            f"time={meshless_time:.3f}s"
        )

        results.append({
            "task": 11,
            "method": f"meshless-{key}",
            "geometry": "circle",
            "points": solver_meshless.n_points,
            "iterations": it_meshless,
            "error": err_meshless,
            "time": meshless_time
        })

        task11_results[
            f"meshless_{key}"
        ] = {
            "type": "meshless",
            "solver": solver_meshless,
            "u": u_meshless
        }

    return {
        "results": results,
        "task11_results": task11_results
    }