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


# def visualize_circle_experiment(circle_data):

#     print("\n=== TASK 11 VISUALIZATION ===")

#     task11_results = (
#         circle_data["task11_results"]
#     )

#     for display_name in task11_results:

#         solver_circle, u_meshless = (
#             task11_results[display_name]
#         )

#         pts = solver_circle.points

#         true_meshless = np.array([
#             solver_circle.task.true_sol(x, y)
#             for x, y in pts
#         ])

#         # ============================================
#         # SOLUTION
#         # ============================================

#         plt.figure()

#         plt.title("T11 meshless solution")

#         plt.scatter(
#             pts[:, 0],
#             pts[:, 1],
#             c=u_meshless,
#             cmap='viridis',
#             s=20
#         )

#         plt.colorbar()

#         plt.gca().set_aspect('equal')

#         # ============================================
#         # ERROR
#         # ============================================

#         plt.figure()

#         plt.title("T11 meshless error")

#         plt.scatter(
#             pts[:, 0],
#             pts[:, 1],
#             c=np.abs(
#                 u_meshless - true_meshless
#             ),
#             cmap='inferno',
#             s=20
#         )

#         plt.colorbar()

#         plt.gca().set_aspect('equal')
    

def visualize_final_figures(
    rectangle_data,
    paths,
    methods
):

    print("\n=== FINAL FIGURES ===")

    for display_name, _, _ in methods:

        plot_final_figure(
            rectangle_data["solvers_fd"][display_name],

            rectangle_data["solvers_meshless"][
                display_name
            ],

            rectangle_data["solutions_fd"][
                display_name
            ],

            rectangle_data["solutions_meshless"][
                display_name
            ],

            paths
        )
        
def visualize_clouds_from_solver(
    solver_fd,
    solver_meshless
):

    print("\n=== RECTANGLE CLOUD VISUALIZATION ===")

    # =====================================================
    # CARTESIAN FD GRID
    # =====================================================

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    # =====================================================
    # meshless CLOUD
    # =====================================================

    pts = solver_meshless.points

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    # -----------------------------------------------------
    # FD GRID
    # -----------------------------------------------------

    axes[0].scatter(
        X.flatten(),
        Y.flatten(),
        s=12
    )

    axes[0].set_title(
        f"Cartesian FD grid ({X.size} pts)"
    )

    axes[0].set_aspect('equal')

    axes[0].grid(True)

    # -----------------------------------------------------
    # meshless CLOUD
    # -----------------------------------------------------

    axes[1].scatter(
        pts[:, 0],
        pts[:, 1],
        s=12
    )

    axes[1].set_title(
        f"meshless cloud ({len(pts)} pts)"
    )

    axes[1].set_aspect('equal')

    axes[1].grid(True)

    plt.tight_layout()


def visualize_circle_clouds(
    solver_circle_fd,
    solver_circle_meshless
):

    print("\n=== CIRCLE CLOUD VISUALIZATION ===")

    # =====================================================
    # POLAR FD GRID
    # =====================================================

    X, Y = solver_circle_fd.get_cartesian_grid()

    # =====================================================
    # meshless CLOUD
    # =====================================================

    pts = solver_circle_meshless.points

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    # -----------------------------------------------------
    # POLAR FD GRID
    # -----------------------------------------------------

    axes[0].scatter(
        X.flatten(),
        Y.flatten(),
        s=10
    )

    axes[0].set_title(
        f"Polar FD grid ({X.size} pts)"
    )

    axes[0].set_aspect('equal')

    axes[0].grid(True)

    # -----------------------------------------------------
    # meshless CLOUD
    # -----------------------------------------------------

    axes[1].scatter(
        pts[:, 0],
        pts[:, 1],
        s=10
    )

    axes[1].set_title(
        f"meshless cloud ({len(pts)} pts)"
    )

    axes[1].set_aspect('equal')

    axes[1].grid(True)

    plt.tight_layout()


def visualize_circle_solution_comparison(
    solver_circle_fd,
    u_fd,
    solver_circle_meshless,
    u_meshless
):

    print("\n=== CIRCLE SOLUTION COMPARISON ===")

    # =====================================================
    # FD POLAR GRID
    # =====================================================

    r_vals = solver_circle_fd.r_coords
    theta_vals = solver_circle_fd.theta_coords

    R, Theta = np.meshgrid(
        r_vals,
        theta_vals
    )

    X = R * np.cos(Theta)
    Y = R * np.sin(Theta)

    # =====================================================
    # TRUE SOLUTION FOR FD GRID
    # =====================================================

    true_fd = np.array([
        solver_circle_meshless.task.true_sol(x, y)
        for x, y in zip(
            X.flatten(),
            Y.flatten()
        )
    ])

    fd_error = np.abs(
        u_fd.flatten() - true_fd
    )

    # =====================================================
    # meshless POINTS
    # =====================================================

    pts = solver_circle_meshless.points

    # =====================================================
    # TRUE SOLUTION FOR MESHLESS
    # =====================================================

    true_meshless = np.array([
        solver_circle_meshless.task.true_sol(x, y)
        for x, y in pts
    ])

    meshless_error = np.abs(
        u_meshless - true_meshless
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
        s=20
    )

    axes[0, 0].set_title(
        "FD solution (polar grid)",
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
        c=fd_error,
        cmap='inferno',
        s=20
    )

    axes[0, 1].set_title(
        "FD error (polar grid)",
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
        s=20
    )

    axes[1, 0].set_title(
        "meshless solution (circle area)",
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
        s=20
    )

    axes[1, 1].set_title(
        "meshless error (circle area)",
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

def generate_polar_grid(
    radius,
    nr=25,
    ntheta=60
):

    rs = np.linspace(0, radius, nr)

    thetas = np.linspace(
        0,
        2 * np.pi,
        ntheta,
        endpoint=False
    )

    points = []

    for r in rs:
        for theta in thetas:

            x = r * np.cos(theta)
            y = r * np.sin(theta)

            points.append((x, y))

    return np.array(points)

def visualize_circle_clouds(
    solver_circle_fd,
    solver_circle_meshless
):

    print("\n=== CIRCLE CLOUD VISUALIZATION ===")

    # =====================================================
    # POLAR FD GRID
    # =====================================================

    X, Y = solver_circle_fd.get_cartesian_grid()

    # =====================================================
    # meshless CLOUD
    # =====================================================

    pts = solver_circle_meshless.points

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    # -----------------------------------------------------
    # POLAR FD GRID
    # -----------------------------------------------------

    axes[0].scatter(
        X.flatten(),
        Y.flatten(),
        s=10
    )

    axes[0].set_title(
        f"Polar FD grid ({X.size} pts)"
    )

    axes[0].set_aspect('equal')

    axes[0].grid(True)

    # -----------------------------------------------------
    # meshless CLOUD
    # -----------------------------------------------------

    axes[1].scatter(
        pts[:, 0],
        pts[:, 1],
        s=10
    )

    axes[1].set_title(
        f"meshless cloud ({len(pts)} pts)"
    )

    axes[1].set_aspect('equal')

    axes[1].grid(True)

    plt.tight_layout()

def visualize_convergence(
    point_counts,
    fd_errors,
    meshless_errors,
    title="Convergence"
):

    plt.figure(figsize=(7, 5))

    # =====================================================
    # FD
    # =====================================================

    plt.loglog(
        point_counts,
        fd_errors,
        marker='o',
        label='FD'
    )

    # =====================================================
    # meshless
    # =====================================================

    plt.loglog(
        point_counts,
        meshless_errors,
        marker='s',
        label='meshless meshless'
    )

    # =====================================================
    # STYLE
    # =====================================================

    plt.xlabel("Number of points")

    plt.ylabel("Error")

    plt.title(title)

    plt.grid(True, which='both')

    plt.legend()

def visualize_cloud_convergence(
    point_counts,
    errors
):

    plt.figure(figsize=(7, 5))

    plt.loglog(
        point_counts,
        errors,
        marker='o'
    )

    plt.xlabel("Cloud points")

    plt.ylabel("Error")

    plt.title("meshless cloud convergence")

    plt.grid(True, which='both')

def visualize_polar_convergence(
    point_counts,
    errors
):

    plt.figure(figsize=(7, 5))

    plt.loglog(
        point_counts,
        errors,
        marker='s'
    )

    plt.xlabel("Polar grid points")

    plt.ylabel("Error")

    plt.title("Polar FD convergence")

    plt.grid(True, which='both')


def visualize_all_convergence(
    rect_point_counts,
    rect_fd_errors,
    rect_meshless_errors,
    cloud_point_counts,
    cloud_errors,
    polar_point_counts,
    polar_errors
):

    # =====================================================
    # FIGURE
    # =====================================================

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    # =====================================================
    # RECTANGLE CONVERGENCE
    # =====================================================

    axes[0].loglog(
        rect_point_counts,
        rect_fd_errors,
        marker='o',
        label='FD'
    )

    axes[0].loglog(
        rect_point_counts,
        rect_meshless_errors,
        marker='s',
        label='meshless'
    )

    axes[0].set_xlabel(
        "Number of points"
    )

    axes[0].set_ylabel(
        "Error"
    )

    axes[0].set_title(
        "Rectangle convergence",
        pad=15
    )

    axes[0].grid(
        True,
        which='both'
    )

    axes[0].legend()

    # =====================================================
    # meshless CLOUD CONVERGENCE
    # =====================================================

    axes[1].loglog(
        cloud_point_counts,
        cloud_errors,
        marker='o'
    )

    axes[1].set_xlabel(
        "Cloud points"
    )

    axes[1].set_ylabel(
        "Error"
    )

    axes[1].set_title(
        "meshless cloud convergence",
        pad=15
    )

    axes[1].grid(
        True,
        which='both'
    )

    # =====================================================
    # POLAR FD CONVERGENCE
    # =====================================================

    axes[2].loglog(
        polar_point_counts,
        polar_errors,
        marker='s'
    )

    axes[2].set_xlabel(
        "Polar grid points"
    )

    axes[2].set_ylabel(
        "Error"
    )

    axes[2].set_title(
        "Polar FD convergence",
        pad=15
    )

    axes[2].grid(
        True,
        which='both'
    )

    # =====================================================
    # SPACING
    # =====================================================

    plt.subplots_adjust(
        wspace=0.35
    )

    plt.tight_layout(
        pad=2.0
    )