import os
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch
from natsort import natsorted

import numpy as np
import matplotlib.pyplot as plt



def plot_final_figure(

    solver_fd,

    solver_meshless,

    u_fd,

    u_meshless,

    fd_points,

    meshless_points,

    fd_iterations,

    meshless_iterations
):

    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D

    # =====================================================
    # FIGURE
    # =====================================================

    fig = plt.figure(
        figsize=(16, 10)
    )

    # =====================================================
    # FD / TRUE
    # =====================================================

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    true_fd = solver_fd.task.true_sol(
        X,
        Y
    )

    # =====================================================
    # meshless TRUE
    # =====================================================

    pts = solver_meshless.points

    true_meshless = np.array([

        solver_meshless.task.true_sol(x, y)

        for x, y in pts
    ])

    # =====================================================
    # 1. FD SOLUTION
    # =====================================================

    ax1 = fig.add_subplot(
        2,
        3,
        1,
        projection='3d'
    )

    ax1.plot_surface(
        X,
        Y,
        u_fd,
        cmap='Blues'
    )

    ax1.set_title(
        "FD solution"
    )

    # =====================================================
    # 2. meshless SOLUTION
    # =====================================================

    ax2 = fig.add_subplot(
        2,
        3,
        2,
        projection='3d'
    )

    ax2.scatter(

        pts[:, 0],

        pts[:, 1],

        u_meshless,

        c=u_meshless,

        cmap='plasma',

        s=15
    )

    ax2.set_title(
        "meshless solution"
    )

    # =====================================================
    # 3. TRUE SOLUTION
    # =====================================================

    ax3 = fig.add_subplot(
        2,
        3,
        3,
        projection='3d'
    )

    ax3.plot_surface(

        X,

        Y,

        true_fd,

        cmap='viridis'
    )

    ax3.set_title(
        "True solution"
    )

    # =====================================================
    # 4. FD ERROR
    # =====================================================

    err_fd = np.abs(
        u_fd - true_fd
    )

    ax4 = fig.add_subplot(
        2,
        3,
        4
    )

    im1 = ax4.imshow(

        err_fd,

        origin='lower',

        cmap='hot'
    )

    ax4.set_title(
        "FD error"
    )

    fig.colorbar(
        im1,
        ax=ax4
    )

    # =====================================================
    # 5. meshless ERROR
    # =====================================================

    err_meshless = np.abs(
        u_meshless - true_meshless
    )

    ax5 = fig.add_subplot(
        2,
        3,
        5
    )

    sc = ax5.scatter(

        pts[:, 0],

        pts[:, 1],

        c=err_meshless,

        cmap='hot',

        s=20
    )

    ax5.set_title(
        "meshless error"
    )

    fig.colorbar(
        sc,
        ax=ax5
    )

    # =====================================================
    # 6. ITERATION CONVERGENCE
    # =====================================================

    # =========================
    # 6. Convergence history
    # =========================

    ax6 = fig.add_subplot(2, 3, 6)

    fd_hist = np.loadtxt(
        os.path.join(
            solver_fd._path,
            "p.txt"
        )
    )

    meshless_hist = np.loadtxt(
        os.path.join(
            solver_meshless._path,
            "p.txt"
        )
    )

    fd_hist = np.atleast_2d(fd_hist)
    meshless_hist = np.atleast_2d(meshless_hist)

    ax6.plot(

        fd_hist[:, 0],

        fd_hist[:, 1],

        label="FD"
    )

    ax6.plot(

        meshless_hist[:, 0],

        meshless_hist[:, 1],

        label="meshless"
    )

    ax6.set_yscale("log")

    ax6.set_title("Convergence")

    ax6.set_xlabel("Iteration")

    ax6.set_ylabel("Error")

    ax6.grid()

    ax6.legend()

    # =====================================================
    # LAYOUT
    # =====================================================

    plt.tight_layout()

    plt.show()

def plot_randomized_cloud(x, y, z, jitter=0.0, title=""):

    import numpy as np
    import matplotlib.pyplot as plt

    x = np.array(x)
    y = np.array(y)
    z = np.array(z)

    # --- определяем тип данных ---
    is_grid = (x.ndim == 1 and y.ndim == 1 and z.ndim == 2)

    plt.figure(figsize=(6, 5))

    if is_grid:
        # --- сетка (FD) ---
        X, Y = np.meshgrid(x, y)

        if jitter > 0:
            X = X + jitter * (np.random.rand(*X.shape) - 0.5)
            Y = Y + jitter * (np.random.rand(*Y.shape) - 0.5)

        plt.scatter(X.flatten(), Y.flatten(), c=z.flatten(), s=10)

    else:
        # --- облако (meshless) ---
        if jitter > 0:
            x = x + jitter * (np.random.rand(len(x)) - 0.5)
            y = y + jitter * (np.random.rand(len(y)) - 0.5)

        plt.scatter(x, y, c=z, s=10)

    plt.colorbar()
    plt.title(title)
    plt.show()




def visualise_convergence_all(paths: dict, title="Сходимость всех методов"):

    import os
    import matplotlib.pyplot as plt

    plt.figure(figsize=(9, 6))

    for name, path in paths.items():
        p_path = os.path.join(path, "p.txt")

        if not os.path.exists(p_path):
            print(f"{name}: нет p.txt")
            continue

        x_vals, y_vals = [], []

        with open(p_path) as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2:
                    x_vals.append(float(parts[0]))
                    y_vals.append(float(parts[1]))

        if not x_vals:
            continue

        plt.plot(x_vals, y_vals, label=name)

    plt.yscale("log")
    plt.xlabel("Итерация")
    plt.ylabel("Ошибка")
    plt.title(title)
    plt.grid(True)
    plt.legend()

    plt.show()


def visualise_final(fd_path: str, meshless_path: str, title="Сравнение методов"):

    import os
    import numpy as np
    import matplotlib.pyplot as plt

    # =========================
    # === ЗАГРУЗКА ПОСЛЕДНЕГО ФАЙЛА ===
    # =========================
    def load_last_solution(path):
        files = [f for f in os.listdir(path) if f.endswith(".txt") and f != "p.txt"]
        if not files:
            print(f"{path}: нет данных")
            return None

        files.sort(key=lambda x: int(x.split('.')[0]))
        file = files[-1]

        ys, xs, u, u_true = [], [], [], []

        with open(os.path.join(path, file)) as f:
            lines = f.readlines()[1:]

        for line in lines:
            parts = line.split()
            ys.append(float(parts[0]))
            xs.append(float(parts[1]))
            u.append(float(parts[2]))
            u_true.append(float(parts[3]))

        ys_unique = sorted(set(ys))
        xs_unique = sorted(set(xs))

        ny, nx = len(ys_unique), len(xs_unique)

        Z = np.zeros((ny, nx))
        Z_true = np.zeros((ny, nx))

        y_map = {y: i for i, y in enumerate(ys_unique)}
        x_map = {x: i for i, x in enumerate(xs_unique)}

        for k in range(len(ys)):
            j = y_map[ys[k]]
            i = x_map[xs[k]]
            Z[j, i] = u[k]
            Z_true[j, i] = u_true[k]

        XX, YY = np.meshgrid(xs_unique, ys_unique)

        return XX, YY, Z, Z_true

    fd_data = load_last_solution(fd_path)
    meshless_data = load_last_solution(meshless_path)

    if fd_data is None or meshless_data is None:
        return

    XX, YY, Z_fd, Z_true = fd_data
    _, _, Z_meshless, _ = meshless_data

    # =========================
    # === ОШИБКИ ===
    # =========================
    err_fd = np.abs(Z_fd - Z_true)
    err_meshless = np.abs(Z_meshless - Z_true)

    # =========================
    # === ГРАФИК СХОДИМОСТИ ===
    # =========================
    def load_p(path):
        x, y = [], []
        p_path = os.path.join(path, "p.txt")
        if not os.path.exists(p_path):
            return [], []
        with open(p_path) as f:
            for line in f:
                parts = line.split()
                x.append(float(parts[0]))
                y.append(float(parts[1]))
        return x, y

    x_fd, y_fd = load_p(fd_path)
    x_meshless, y_meshless = load_p(meshless_path)

    # =========================
    # === ПОСТРОЕНИЕ ===
    # =========================
    fig = plt.figure(figsize=(18, 10))

    # --- FD ---
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot_surface(XX, YY, Z_fd, cmap='Blues')
    ax1.set_title("FD solution")

    # --- meshless ---
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    ax2.plot_surface(XX, YY, Z_meshless, cmap='plasma')
    ax2.set_title("meshless solution")

    # --- TRUE ---
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    ax3.plot_surface(XX, YY, Z_true, cmap='summer')
    ax3.set_title("True solution")

    # --- ERROR FD ---
    ax4 = fig.add_subplot(2, 3, 4)
    im1 = ax4.imshow(err_fd, cmap='hot', origin='lower')
    ax4.set_title("Error FD")
    plt.colorbar(im1, ax=ax4)

    # --- ERROR meshless ---
    ax5 = fig.add_subplot(2, 3, 5)
    im2 = ax5.imshow(err_meshless, cmap='hot', origin='lower')
    ax5.set_title("Error meshless")
    plt.colorbar(im2, ax=ax5)

    # --- CONVERGENCE ---
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(x_fd, y_fd, label="FD", marker='o')
    ax6.plot(x_meshless, y_meshless, label="meshless", marker='x')
    ax6.set_yscale("log")
    ax6.set_title("Convergence")
    ax6.set_xlabel("Iteration")
    ax6.set_ylabel("Error")
    ax6.grid(True)
    ax6.legend()

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()
