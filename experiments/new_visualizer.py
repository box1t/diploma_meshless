import matplotlib.pyplot as plt
import numpy as np
import os

# =========================================================
# MAIN RECTANGLE DASHBOARD
# =========================================================

def visualize_main_dashboard(rectangle_data):

    solver_fd = rectangle_data["solvers_fd"]["SOR"]

    solver_meshless = (
        rectangle_data["solvers_meshless"]["SOR"]
    )

    u_fd = rectangle_data["solutions_fd"]["SOR"]

    u_meshless = (
        rectangle_data["solutions_meshless"]["SOR"]
    )

    # -----------------------------------------------------
    # TRUE SOLUTION
    # -----------------------------------------------------

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    true_fd = solver_fd.task.true_sol(X, Y)

    # -----------------------------------------------------
    # meshless interpolation
    # -----------------------------------------------------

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

    # =====================================================
    # FIGURE
    # =====================================================

    fig = plt.figure(figsize=(18, 10))

    fig.suptitle(
        "Rectangle benchmark dashboard",
        fontsize=18
    )

    # =====================================================
    # FD SOLUTION
    # =====================================================

    ax1 = fig.add_subplot(2, 3, 1, projection='3d')

    ax1.plot_surface(
        X,
        Y,
        u_fd,
        cmap='Blues'
    )

    ax1.set_title("FD solution")

    # =====================================================
    # meshless SOLUTION
    # =====================================================

    ax2 = fig.add_subplot(2, 3, 2, projection='3d')

    pts = solver_meshless.points

    ax2.scatter(
        pts[:, 0],
        pts[:, 1],
        u_meshless,
        c=u_meshless,
        cmap='plasma',
        s=10
    )

    ax2.set_title("meshless solution")

    # =====================================================
    # TRUE SOLUTION
    # =====================================================

    ax3 = fig.add_subplot(2, 3, 3, projection='3d')

    ax3.plot_surface(
        X,
        Y,
        true_fd,
        cmap='viridis'
    )

    ax3.set_title("True solution")

    # =====================================================
    # FD ERROR
    # =====================================================

    ax4 = fig.add_subplot(2, 3, 4)

    fd_err = np.abs(u_fd - true_fd)

    im4 = ax4.imshow(
        fd_err,
        origin='lower',
        cmap='inferno'
    )

    ax4.set_title("FD error")

    fig.colorbar(im4, ax=ax4)

    # =====================================================
    # meshless ERROR
    # =====================================================

    ax5 = fig.add_subplot(2, 3, 5)

    mesh_err = np.abs(
        U_grid - true_grid
    )

    im5 = ax5.imshow(
        mesh_err,
        origin='lower',
        cmap='inferno'
    )

    ax5.set_title("meshless error")

    fig.colorbar(im5, ax=ax5)

    # =====================================================
    # CONVERGENCE
    # =====================================================

    ax6 = fig.add_subplot(2, 3, 6)


    fd_hist = []

    fd_path = os.path.join(
        solver_fd._path,
        "p.txt"
    )

    with open(fd_path) as f:

        for line in f:

            parts = line.split()

            if len(parts) >= 2:

                fd_hist.append(
                    float(parts[1])
                )

    # =====================================================
    # READ meshless HISTORY
    # =====================================================

    mesh_hist = []

    mesh_path = os.path.join(
        solver_meshless._path,
        "p.txt"
    )

    with open(mesh_path) as f:

        for line in f:

            parts = line.split()

            if len(parts) >= 2:

                mesh_hist.append(
                    float(parts[1])
                )

    ax6.semilogy(
        fd_hist,
        label='FD'
    )

    ax6.semilogy(
        mesh_hist,
        label='meshless'
    )

    ax6.set_title("Convergence")

    ax6.set_xlabel("Iteration")

    ax6.set_ylabel("Error")

    ax6.grid(True)

    ax6.legend()

    plt.tight_layout()

# =========================================================
# CLOUD DASHBOARD
# =========================================================

def visualize_cloud_dashboard(
    rectangle_data,
    circle_data
):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    fig.suptitle(
        "Cloud and grid comparison",
        fontsize=18
    )

    # =====================================================
    # RECTANGLE FD GRID
    # =====================================================

    solver_fd = (
        rectangle_data["solvers_fd"]["SOR"]
    )

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    axes[0, 0].scatter(
        X.flatten(),
        Y.flatten(),
        s=10
    )

    axes[0, 0].set_title(
        f"FD grid ({X.size} pts)"
    )

    axes[0, 0].set_aspect('equal')

    axes[0, 0].grid(True)

    # =====================================================
    # RECTANGLE meshless
    # =====================================================

    solver_mesh = (
        rectangle_data["solvers_meshless"]["SOR"]
    )

    pts = solver_mesh.points

    axes[0, 1].scatter(
        pts[:, 0],
        pts[:, 1],
        s=10
    )

    axes[0, 1].set_title(
        f"meshless cloud ({len(pts)} pts)"
    )

    axes[0, 1].set_aspect('equal')

    axes[0, 1].grid(True)

    # =====================================================
    # CIRCLE FD
    # =====================================================

    solver_circle_fd = (
        circle_data["solvers_fd"]["SOR"]
    )

    Xc, Yc = (
        solver_circle_fd.get_cartesian_grid()
    )

    axes[1, 0].scatter(
        Xc.flatten(),
        Yc.flatten(),
        s=10
    )

    axes[1, 0].set_title(
        "Polar FD grid"
    )

    axes[1, 0].set_aspect('equal')

    axes[1, 0].grid(True)

    # =====================================================
    # CIRCLE meshless
    # =====================================================

    solver_circle_mesh = (
        circle_data["solvers_meshless"]["SOR"]
    )

    pts_c = solver_circle_mesh.points

    axes[1, 1].scatter(
        pts_c[:, 0],
        pts_c[:, 1],
        s=10
    )

    axes[1, 1].set_title(
        "Circle meshless cloud"
    )

    axes[1, 1].set_aspect('equal')

    axes[1, 1].grid(True)

    plt.tight_layout()
# =========================================================
# CONVERGENCE DASHBOARD
# =========================================================

def visualize_convergence_dashboard(
    convergence_data,
    cloud_conv,
    polar_conv
):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    fig.suptitle(
        "Convergence studies",
        fontsize=18
    )

    # =====================================================
    # FD vs meshless
    # =====================================================

    conv = convergence_data["SOR"]

    axes[0].loglog(
        conv["point_counts"],
        conv["fd_errors"],
        marker='o',
        label='FD'
    )

    axes[0].loglog(
        conv["point_counts"],
        conv["meshless_errors"],
        marker='s',
        label='meshless'
    )

    axes[0].set_title(
        "FD vs meshless"
    )

    axes[0].grid(True)

    axes[0].legend()

    # =====================================================
    # CLOUD refinement
    # =====================================================

    axes[1].loglog(
        cloud_conv["points"],
        cloud_conv["errors"],
        marker='o'
    )

    axes[1].set_title(
        "Cloud refinement"
    )

    axes[1].grid(True)

    # =====================================================
    # POLAR refinement
    # =====================================================

    axes[2].loglog(
        polar_conv["points"],
        polar_conv["errors"],
        marker='s'
    )

    axes[2].set_title(
        "Polar FD refinement"
    )

    axes[2].grid(True)

    plt.tight_layout()
