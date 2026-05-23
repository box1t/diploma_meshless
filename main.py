import matplotlib.pyplot as plt

from config import *

from experiments.runner import build_paths

from experiments.benchmark import (
    run_rectangle_experiment,
    run_circle_experiment,
    run_convergence_experiment,
    run_cloud_convergence_experiment,
    run_polar_convergence_experiment
)

from experiments.visualizer import (
    visualize_rectangle_experiment,
    visualize_circle_experiment,
    visualize_final_figures,
    visualize_clouds_from_solver,
    visualize_circle_clouds,
    visualize_circle_solution_comparison,
    visualize_convergence,
    visualize_cloud_convergence,
    visualize_polar_convergence
)

from experiments.report import (
    print_benchmark_table, 
    print_extended_benchmark
)


def main():

    # =====================================================
    # PATHS
    # =====================================================

    paths = build_paths(
        DATA_PATH,
        METHODS
    )

    # =====================================================
    # RECTANGLE EXPERIMENT
    # =====================================================

    rectangle_data = run_rectangle_experiment(
        task_id=7,
        methods=METHODS,
        paths=paths,
        x_steps=X_STEPS,
        y_steps=Y_STEPS,
        relaxation=RELAXATION
    )

    # =====================================================
    # RECTANGLE GRID COMPARISON
    # =====================================================

    visualize_clouds_from_solver(

        rectangle_data["solvers_fd"]["SOR"],

        rectangle_data["solvers_meshless"]["SOR"]
    )

    # =====================================================
    # RECTANGLE SOLUTION VISUALIZATION
    # =====================================================

    visualize_rectangle_experiment(
        rectangle_data
    )

    # =====================================================
    # FD vs meshless CONVERGENCE
    # =====================================================

    convergence_data = run_convergence_experiment(
        task_id=7,
        methods=METHODS,
        paths=paths,
        relaxation=RELAXATION
    )

    conv = convergence_data["SOR"]

    visualize_convergence(

        conv["point_counts"],

        conv["fd_errors"],

        conv["meshless_errors"],

        title="Rectangle convergence"
    )

    # =====================================================
    # meshless CLOUD CONVERGENCE
    # =====================================================

    cloud_conv = run_cloud_convergence_experiment(
        task_id=7,
        paths=paths,
        relaxation=RELAXATION
    )

    visualize_cloud_convergence(

        cloud_conv["points"],

        cloud_conv["errors"]
    )

    # =====================================================
    # POLAR FD CONVERGENCE
    # =====================================================

    polar_conv = run_polar_convergence_experiment(
        relaxation=RELAXATION
    )

    visualize_polar_convergence(

        polar_conv["points"],

        polar_conv["errors"]
    )

    # =====================================================
    # CIRCLE EXPERIMENT
    # =====================================================

    circle_data = run_circle_experiment(
        methods=METHODS,
        data_path=DATA_PATH,
        x_steps=X_STEPS,
        y_steps=Y_STEPS,
        relaxation=RELAXATION
    )

    # =====================================================
    # CIRCLE SOLVERS
    # =====================================================

    solver_circle_fd = (
        circle_data["solvers_fd"]["SOR"]
    )

    u_circle_fd = (
        circle_data["solutions_fd"]["SOR"]
    )

    solver_circle_meshless = (
        circle_data["solvers_meshless"]["SOR"]
    )

    u_circle_meshless = (
        circle_data["solutions_meshless"]["SOR"]
    )

    # =====================================================
    # CIRCLE GRID COMPARISON
    # =====================================================

    visualize_circle_clouds(
        solver_circle_fd,
        solver_circle_meshless
    )

    # =====================================================
    # CIRCLE SOLUTION COMPARISON
    # =====================================================

    visualize_circle_solution_comparison(
        solver_circle_fd,
        u_circle_fd,
        solver_circle_meshless,
        u_circle_meshless
    )

    # =====================================================
    # CIRCLE VISUALIZATION
    # =====================================================

    visualize_circle_experiment(
        circle_data
    )

    # =====================================================
    # FINAL FIGURES
    # =====================================================

    visualize_final_figures(
        rectangle_data,
        paths,
        METHODS
    )

    # =====================================================
    # REPORT
    # =====================================================

    all_results = (

        rectangle_data["results"]

        +

        circle_data["results"]
    )

    print_benchmark_table(
        all_results
    )
    print_extended_benchmark(

    rectangle_data,

    circle_data,

    convergence_data,

    cloud_conv,

    polar_conv
    )
    # =====================================================
    # SHOW
    # =====================================================

    plt.show()


if __name__ == "__main__":

    main()