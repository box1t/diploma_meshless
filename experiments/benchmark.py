import os
import time

from core.ellip_solver import ELLIP_SOLVER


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
    solvers_meshfree = {}

    solutions_fd = {}
    solutions_meshfree = {}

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
        # MESHFREE
        # =====================================================

        solver_meshfree = ELLIP_SOLVER(
            task_id,
            paths[f"meshfree {key}"],
            x_steps,
            y_steps
        )

        start = time.perf_counter()

        it_meshfree, err_meshfree, u_meshfree = (
            solver_meshfree.solve_meshfree(
                scheme_type=scheme,
                w=relaxation
            )
        )

        meshfree_time = time.perf_counter() - start

        print(
            f"FD : iter={it_fd}, "
            f"err={err_fd:.2e}, "
            f"time={fd_time:.3f}s"
        )

        print(
            f"meshfree : iter={it_meshfree}, "
            f"err={err_meshfree:.2e}, "
            f"time={meshfree_time:.3f}s"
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
                "method": "meshfree-SOR",
                "geometry": "rectangle",
                "points": solver_meshfree.n_points,
                "iterations": it_meshfree,
                "error": err_meshfree,
                "time": meshfree_time
            }
        ])

        solvers_fd[display_name] = solver_fd
        solvers_meshfree[display_name] = solver_meshfree

        solutions_fd[display_name] = u_fd
        solutions_meshfree[display_name] = u_meshfree

    return {
        "results": results,

        "solvers_fd": solvers_fd,
        "solvers_meshfree": solvers_meshfree,

        "solutions_fd": solutions_fd,
        "solutions_meshfree": solutions_meshfree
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

    for display_name, key, scheme in methods:

        task11_path = os.path.join(
            data_path,
            f"task11_meshfree_{key.lower()}"
        )

        os.makedirs(task11_path, exist_ok=True)

        solver_circle = ELLIP_SOLVER(
            11,
            task11_path,
            x_steps,
            y_steps
        )

        start = time.perf_counter()

        it_meshfree, err_meshfree, u_meshfree = (
            solver_circle.solve_meshfree(
                scheme_type=scheme,
                w=relaxation
            )
        )

        meshfree_time = time.perf_counter() - start

        print(
            f"meshfree : iter={it_meshfree}, "
            f"err={err_meshfree:.2e}, "
            f"time={meshfree_time:.3f}s"
        )

        results.append({
            "task": 11,
            "method": "meshfree-SOR",
            "geometry": "circle",
            "points": solver_circle.n_points,
            "iterations": it_meshfree,
            "error": err_meshfree,
            "time": meshfree_time
        })

        task11_results[display_name] = (
            solver_circle,
            u_meshfree
        )

    return {
        "results": results,
        "task11_results": task11_results
    }