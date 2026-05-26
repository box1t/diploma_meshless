import numpy as np
import matplotlib.pyplot as plt

from utils.meshless_verifier import meshlessVerifier
from utils.visual import plot_final_figure

def visualize_rectangle_experiment(experiment):

    solver_fd = experiment["solvers_fd"]["SOR"]

    solver_meshless = (
        experiment["solvers_meshless"]["SOR"]
    )

    u_fd = experiment["solutions_fd"]["SOR"]

    u_meshless = (
        experiment["solutions_meshless"]["SOR"]
    )

    # =====================================================
    # VERIFICATION
    # =====================================================

    verifier = meshlessVerifier(solver_meshless)

    verifier.run_all_tests(u_meshless)

    # =====================================================
    # FD GRID
    # =====================================================

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    true_fd = solver_fd.task.true_sol(X, Y)

    fd_error = np.abs(
        u_fd - true_fd
    )

    # =====================================================
    # meshless DATA
    # =====================================================

    pts = solver_meshless.points

    xg, yg, U_grid = (
        solver_meshless.meshless_to_grid(
            u_meshless
        )
    )

    Xg, Yg = np.meshgrid(xg, yg)

    true_grid = solver_meshless.task.true_sol(
        Xg,
        Yg
    )

    meshless_error = np.abs(
        U_grid - true_grid
    )

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 10)
    )

    # =====================================================
    # FD SOLUTION
    # =====================================================

    fd_sol_plot = axes[0, 0].imshow(
        u_fd,
        origin='lower',
        extent=[
            solver_fd._x_coords.min(),
            solver_fd._x_coords.max(),
            solver_fd._y_coords.min(),
            solver_fd._y_coords.max()
        ]
    )

    axes[0, 0].set_title(
        "FD solution",
        pad=15
    )

    plt.colorbar(
        fd_sol_plot,
        ax=axes[0, 0]
    )

    # =====================================================
    # FD ERROR
    # =====================================================

    fd_err_plot = axes[0, 1].imshow(
        fd_error,
        origin='lower',
        extent=[
            solver_fd._x_coords.min(),
            solver_fd._x_coords.max(),
            solver_fd._y_coords.min(),
            solver_fd._y_coords.max()
        ]
    )

    axes[0, 1].set_title(
        "FD error",
        pad=15
    )

    plt.colorbar(
        fd_err_plot,
        ax=axes[0, 1]
    )

    # =====================================================
    # meshless SOLUTION
    # =====================================================

    mesh_sol_plot = axes[1, 0].scatter(
        pts[:, 0],
        pts[:, 1],
        c=u_meshless,
        cmap='viridis',
        s=20
    )

    axes[1, 0].set_title(
        "meshless solution",
        pad=15
    )

    axes[1, 0].set_aspect('equal')

    plt.colorbar(
        mesh_sol_plot,
        ax=axes[1, 0]
    )

    # =====================================================
    # meshless ERROR
    # =====================================================

    mesh_err_plot = axes[1, 1].imshow(
        meshless_error,
        origin='lower',
        extent=[
            xg.min(),
            xg.max(),
            yg.min(),
            yg.max()
        ]
    )

    axes[1, 1].set_title(
        "meshless interpolated error",
        pad=15
    )

    plt.colorbar(
        mesh_err_plot,
        ax=axes[1, 1]
    )

    # =====================================================
    # SPACING
    # =====================================================

    plt.subplots_adjust(
        hspace=0.35,
        wspace=0.25
    )

    plt.tight_layout(
        pad=2.0
    )

def visualize_circle_solution_comparison(
    task,
    solver_circle_fd,
    u_fd,
    solver_circle_meshless,
    u_meshless
):

    # print("\n=== CIRCLE SOLUTION COMPARISON ===")

    # =====================================================
    # FD POLAR GRID
    # =====================================================

    r_vals = solver_circle_fd.r_coords

    theta_vals = (
        solver_circle_fd.theta_coords
    )

    R, Theta = np.meshgrid(
        r_vals,
        theta_vals,
        indexing='ij'
    )

    X = R * np.cos(Theta)

    Y = R * np.sin(Theta)

    # =====================================================
    # TRUE SOLUTION FOR FD GRID
    # =====================================================

    true_fd = np.array([
        task.true_sol(x, y)
        for x, y in zip(
            X.flatten(),
            Y.flatten()
        )
    ]).reshape(u_fd.shape)

    fd_error = np.abs(
        u_fd - true_fd
    )

    # =====================================================
    # meshless POINTS
    # =====================================================

    pts = solver_circle_meshless.points

    # =====================================================
    # TRUE SOLUTION FOR meshless
    # =====================================================

    true_meshless = np.array([
        task.true_sol(x, y)
        for x, y in pts
    ])

    meshless_error = np.abs(
        u_meshless - true_meshless
    )

    # =====================================================
    # COMMON COLOR LIMITS
    # =====================================================

    sol_min = min(
        np.min(u_fd),
        np.min(u_meshless)
    )

    sol_max = max(
        np.max(u_fd),
        np.max(u_meshless)
    )

    err_max = max(
        np.max(fd_error),
        np.max(meshless_error)
    )

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(14, 12)
    )

    # -----------------------------------------------------
    # FD SOLUTION
    # -----------------------------------------------------

    fd_sol_plot = axes[0, 0].scatter(
        X.flatten(),
        Y.flatten(),
        c=u_fd.flatten(),
        cmap='viridis',
        s=20,
        vmin=sol_min,
        vmax=sol_max
    )

    axes[0, 0].set_title(
        "Polar FD solution",
        pad=15
    )

    axes[0, 0].set_aspect('equal')

    axes[0, 0].grid(True)

    plt.colorbar(
        fd_sol_plot,
        ax=axes[0, 0]
    )

    # -----------------------------------------------------
    # FD ERROR
    # -----------------------------------------------------

    fd_err_plot = axes[0, 1].scatter(
        X.flatten(),
        Y.flatten(),
        c=fd_error.flatten(),
        cmap='inferno',
        s=20,
        vmin=0,
        vmax=err_max
    )

    axes[0, 1].set_title(
        "Polar FD error",
        pad=15
    )

    axes[0, 1].set_aspect('equal')

    axes[0, 1].grid(True)

    plt.colorbar(
        fd_err_plot,
        ax=axes[0, 1]
    )

    # -----------------------------------------------------
    # meshless SOLUTION
    # -----------------------------------------------------

    mesh_sol_plot = axes[1, 0].scatter(
        pts[:, 0],
        pts[:, 1],
        c=u_meshless,
        cmap='viridis',
        s=20,
        vmin=sol_min,
        vmax=sol_max
    )

    axes[1, 0].set_title(
        "meshless solution",
        pad=15
    )

    axes[1, 0].set_aspect('equal')

    axes[1, 0].grid(True)

    plt.colorbar(
        mesh_sol_plot,
        ax=axes[1, 0]
    )

    # -----------------------------------------------------
    # meshless ERROR
    # -----------------------------------------------------

    mesh_err_plot = axes[1, 1].scatter(
        pts[:, 0],
        pts[:, 1],
        c=meshless_error,
        cmap='inferno',
        s=20,
        vmin=0,
        vmax=err_max
    )

    axes[1, 1].set_title(
        "meshless error",
        pad=15
    )

    axes[1, 1].set_aspect('equal')

    axes[1, 1].grid(True)

    plt.colorbar(
        mesh_err_plot,
        ax=axes[1, 1]
    )

    # =====================================================
    # SPACING
    # =====================================================

    plt.subplots_adjust(
        hspace=0.35,
        wspace=0.25
    )

    plt.tight_layout(
        pad=2.0
    )
def visualize_circle_experiment(circle_data):

    # print("\n=== TASK 11 VISUALIZATION ===")

    task11_results = (
        circle_data["task11_results"]
    )

    polar_data = task11_results["polar"]

    solver_fd = polar_data["solver"]

    u_fd = polar_data["u"]

    task = polar_data["task"]

    # =====================================================
    # FIRST meshless
    # =====================================================

    mesh_key = None

    for key in task11_results:

        if "meshless" in key:

            mesh_key = key

            break

    if mesh_key is None:

        print("No meshless results found")

        return

    mesh_data = task11_results[mesh_key]

    solver_meshless = (
        mesh_data["solver"]
    )

    u_meshless = (
        mesh_data["u"]
    )

    visualize_circle_solution_comparison(
        task,
        solver_fd,
        u_fd,
        solver_meshless,
        u_meshless
    )
    
def visualize_final_figures(

    rectangle_data,

    convergence_data,

    methods
):

    print("\n=== FINAL FIGURES ===")


    for display_name, _, _ in methods:

        plot_final_figure(

            rectangle_data["solvers_fd"][
                display_name
            ],

            rectangle_data["solvers_meshless"][
                display_name
            ],

            rectangle_data["solutions_fd"][
                display_name
            ],

            rectangle_data["solutions_meshless"][
                display_name
            ],

            convergence_data["fd_points"],
            
            convergence_data["meshless_points"],

            convergence_data["fd_iterations"],

            convergence_data["meshless_iterations"]
        )

def visualize_convergence(

    convergence_data,

    title="Convergence"
):

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))

    # =====================================================
    # FD / POLAR FD
    # =====================================================

    plt.loglog(

        convergence_data["fd_points"],

        convergence_data["fd_errors"],

        marker='o',

        linewidth=2,

        label='FD / Polar FD'
    )

    # =====================================================
    # meshless
    # =====================================================

    plt.loglog(

        convergence_data["meshless_points"],

        convergence_data["meshless_errors"],

        marker='s',

        linewidth=2,

        label='meshless'
    )

    # =====================================================
    # STYLE
    # =====================================================

    plt.xlabel(
        "Number of points"
    )

    plt.ylabel(
        "Error"
    )

    plt.title(
        title
    )

    plt.grid(
        True,
        which='both'
    )

    plt.legend()

    plt.tight_layout()

def visualize_all_convergence(

    task_id,

    convergence_data
):

    import matplotlib.pyplot as plt

    is_circle = (
        "polar_points" in convergence_data
    )

    # =====================================================
    # FIGURE
    # =====================================================

    if is_circle:

        fig, axes = plt.subplots(
            1,
            2,
            figsize=(14, 5)
        )

    else:

        fig, axes = plt.subplots(
            1,
            1,
            figsize=(7, 5)
        )

        axes = [axes]

    fig.suptitle(

        f"Convergence analysis (task {task_id})",

        fontsize=18
    )

    # =====================================================
    # meshless
    # =====================================================

    ax1 = axes[0]

    ax1.loglog(

        convergence_data["meshless_points"],

        convergence_data["meshless_errors"],

        marker='o',

        linewidth=2
    )

    ax1.set_title(
        "meshless convergence"
    )

    ax1.set_xlabel(
        "Cloud points"
    )

    ax1.set_ylabel(
        "Error"
    )

    ax1.grid(
        True,
        which='both'
    )

    # =====================================================
    # POLAR
    # =====================================================

    if is_circle:

        ax2 = axes[1]

        ax2.loglog(

            convergence_data["polar_points"],

            convergence_data["polar_errors"],

            marker='s',

            linewidth=2
        )

        ax2.set_title(
            "Polar FD convergence"
        )

        ax2.set_xlabel(
            "Polar grid points"
        )

        ax2.set_ylabel(
            "Error"
        )

        ax2.grid(
            True,
            which='both'
        )

    plt.tight_layout()

    plt.show()

def visualize_iteration_comparison(

    point_counts,

    fd_iterations,

    meshless_iterations,

    task_id
):

    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 6))

    # =============================================
    # FD
    # =============================================

    plt.plot(

        point_counts,

        fd_iterations,

        '-o',

        linewidth=2,

        label='FD'
    )

    # =============================================
    # meshless
    # =============================================

    plt.plot(

        point_counts,

        meshless_iterations,

        '-s',

        linewidth=2,

        label='meshless'
    )

    # =============================================
    # STYLE
    # =============================================

    plt.xlabel(
        "Number of points"
    )

    plt.ylabel(
        "Iterations"
    )

    plt.title(
        f"Iteration convergence comparison (task {task_id})"
    )

    plt.grid(True)

    plt.legend()

    plt.tight_layout()

# def visualize_iteration_history(

#     fd_path,

#     meshless_path,

#     title="SOR convergence"
# ):

#     import os
#     import numpy as np
#     import matplotlib.pyplot as plt

#     # =============================================
#     # LOAD
#     # =============================================

#     fd_history = np.loadtxt(
#         os.path.join(fd_path, "p.txt")
#     )

#     meshless_history = np.loadtxt(
#         os.path.join(meshless_path, "p.txt")
#     )

#     # =============================================
#     # FIGURE
#     # =============================================

#     plt.figure(figsize=(8, 6))

#     # =============================================
#     # FD
#     # =============================================

#     plt.semilogy(

#         fd_history[:, 0],

#         fd_history[:, 1],

#         linewidth=2,

#         label='FD'
#     )

#     # =============================================
#     # meshless
#     # =============================================

#     plt.semilogy(

#         meshless_history[:, 0],

#         meshless_history[:, 1],

#         linewidth=2,

#         label='meshless'
#     )

#     # =============================================
#     # STYLE
#     # =============================================

#     plt.xlabel(
#         "Iteration"
#     )

#     plt.ylabel(
#         "Error"
#     )

#     plt.title(
#         title
#     )

#     plt.grid(True)

#     plt.legend()

#     plt.tight_layout()


def visualize_iteration_history(fd_history, meshless_history, title="SOR convergence history"):
    import numpy as np
    import matplotlib.pyplot as plt

    fd_history = np.atleast_2d(fd_history)
    meshless_history = np.atleast_2d(meshless_history)

    plt.figure(figsize=(8, 6))

    plt.semilogy(
        fd_history[:, 0],
        fd_history[:, 1],
        '-o',
        linewidth=2,
        label='FD'
    )

    plt.semilogy(
        meshless_history[:, 0],
        meshless_history[:, 1],
        '-s',
        linewidth=2,
        label='meshless'
    )

    plt.xlabel("Iteration")
    plt.ylabel("Error")
    plt.title(title)
    plt.grid(True, which='both')
    plt.legend()
    plt.tight_layout()


def visualize_two_convergences(

    rectangle_convergence,

    circle_convergence
):

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(

        1, 2,

        figsize=(14, 5)
    )

    # =====================================================
    # RECTANGLE
    # =====================================================

    ax = axes[0]

    ax.plot(

        rectangle_convergence["fd_points"],

        rectangle_convergence["fd_errors"],

        '-o',

        label="FD"
    )

    ax.plot(

        rectangle_convergence["meshless_points"],

        rectangle_convergence["meshless_errors"],

        '-s',

        label="meshless"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_title("Rectangle convergence")

    ax.set_xlabel("Number of points")

    ax.set_ylabel("Error")

    ax.grid(True, which='both')

    ax.legend()

    # =====================================================
    # CIRCLE
    # =====================================================

    ax = axes[1]

    ax.plot(

        circle_convergence["fd_points"],

        circle_convergence["fd_errors"],

        '-o',

        label="FD / Polar FD"
    )

    ax.plot(

        circle_convergence["meshless_points"],

        circle_convergence["meshless_errors"],

        '-s',

        label="meshless"
    )

    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_title("Circle convergence")

    ax.set_xlabel("Number of points")

    ax.set_ylabel("Error")

    ax.grid(True, which='both')

    ax.legend()

    # =====================================================

    plt.tight_layout()