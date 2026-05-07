import numpy as np
import matplotlib.pyplot as plt

from utils.meshfree_verifier import meshfreeVerifier
from utils.visual import plot_final_figure

def visualize_rectangle_experiment(experiment):

    solver_fd = experiment["solvers_fd"]["SOR"]

    solver_meshfree = (
        experiment["solvers_meshfree"]["SOR"]
    )

    u_fd = experiment["solutions_fd"]["SOR"]

    u_meshfree = (
        experiment["solutions_meshfree"]["SOR"]
    )

    # =====================================================
    # VERIFICATION
    # =====================================================

    verifier = meshfreeVerifier(solver_meshfree)

    verifier.run_all_tests(u_meshfree)

    # =====================================================
    # FD ERROR
    # =====================================================

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    true_fd = solver_fd.task.true_sol(X, Y)

    plt.figure()

    plt.title("FD error")

    plt.imshow(
        np.abs(u_fd - true_fd),
        origin='lower'
    )

    plt.colorbar()

    # =====================================================
    # MESHFREE SOLUTION
    # =====================================================

    pts = solver_meshfree.points

    plt.figure()

    plt.title("meshfree solution")

    plt.scatter(
        pts[:, 0],
        pts[:, 1],
        c=u_meshfree,
        cmap='viridis',
        s=20
    )

    plt.colorbar()

    # =====================================================
    # INTERPOLATED ERROR
    # =====================================================

    xg, yg, U_grid = (
        solver_meshfree.meshfree_to_grid(
            u_meshfree
        )
    )

    Xg, Yg = np.meshgrid(xg, yg)

    true_grid = solver_meshfree.task.true_sol(
        Xg,
        Yg
    )

    plt.figure()

    plt.title("meshfree interpolated error")

    plt.imshow(
        np.abs(U_grid - true_grid),
        origin='lower'
    )

    plt.colorbar()


def visualize_circle_experiment(circle_data):

    print("\n=== TASK 11 VISUALIZATION ===")

    task11_results = (
        circle_data["task11_results"]
    )

    for display_name in task11_results:

        solver_circle, u_meshfree = (
            task11_results[display_name]
        )

        pts = solver_circle.points

        true_meshfree = np.array([
            solver_circle.task.true_sol(x, y)
            for x, y in pts
        ])

        # ============================================
        # SOLUTION
        # ============================================

        plt.figure()

        plt.title("T11 meshfree solution")

        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            c=u_meshfree,
            cmap='viridis',
            s=20
        )

        plt.colorbar()

        plt.gca().set_aspect('equal')

        # ============================================
        # ERROR
        # ============================================

        plt.figure()

        plt.title("T11 meshfree error")

        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            c=np.abs(
                u_meshfree - true_meshfree
            ),
            cmap='inferno',
            s=20
        )

        plt.colorbar()

        plt.gca().set_aspect('equal')
    

def visualize_final_figures(
    rectangle_data,
    paths,
    methods
):

    print("\n=== FINAL FIGURES ===")

    for display_name, _, _ in methods:

        plot_final_figure(
            rectangle_data["solvers_fd"][display_name],

            rectangle_data["solvers_meshfree"][
                display_name
            ],

            rectangle_data["solutions_fd"][
                display_name
            ],

            rectangle_data["solutions_meshfree"][
                display_name
            ],

            paths
        )