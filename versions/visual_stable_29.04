import os
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.patches import Patch
from natsort import natsorted

import numpy as np
import matplotlib.pyplot as plt

def plot_randomized_cloud(x_coords, y_coords, u, jitter=0.3, title="Randomized cloud"):
    X, Y = np.meshgrid(x_coords, y_coords)

    hx = (x_coords[-1] - x_coords[0]) / (len(x_coords) - 1)
    hy = (y_coords[-1] - y_coords[0]) / (len(y_coords) - 1)

    # --- рандомный сдвиг ---
    X_rand = X + (np.random.rand(*X.shape) - 0.5) * jitter * hx
    Y_rand = Y + (np.random.rand(*Y.shape) - 0.5) * jitter * hy

    plt.figure(figsize=(6, 5))
    plt.scatter(
        X_rand.flatten(),
        Y_rand.flatten(),
        c=u.flatten(),
        cmap='viridis',
        s=30
    )

    plt.colorbar(label='u(x,y)')
    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.grid(True)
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


def visualise_final(fd_path: str, mls_path: str, title="Сравнение методов"):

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
    mls_data = load_last_solution(mls_path)

    if fd_data is None or mls_data is None:
        return

    XX, YY, Z_fd, Z_true = fd_data
    _, _, Z_mls, _ = mls_data

    # =========================
    # === ОШИБКИ ===
    # =========================
    err_fd = np.abs(Z_fd - Z_true)
    err_mls = np.abs(Z_mls - Z_true)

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
    x_mls, y_mls = load_p(mls_path)

    # =========================
    # === ПОСТРОЕНИЕ ===
    # =========================
    fig = plt.figure(figsize=(18, 10))

    # --- FD ---
    ax1 = fig.add_subplot(2, 3, 1, projection='3d')
    ax1.plot_surface(XX, YY, Z_fd, cmap='Blues')
    ax1.set_title("FD solution")

    # --- MLS ---
    ax2 = fig.add_subplot(2, 3, 2, projection='3d')
    ax2.plot_surface(XX, YY, Z_mls, cmap='plasma')
    ax2.set_title("MLS solution")

    # --- TRUE ---
    ax3 = fig.add_subplot(2, 3, 3, projection='3d')
    ax3.plot_surface(XX, YY, Z_true, cmap='summer')
    ax3.set_title("True solution")

    # --- ERROR FD ---
    ax4 = fig.add_subplot(2, 3, 4)
    im1 = ax4.imshow(err_fd, cmap='hot', origin='lower')
    ax4.set_title("Error FD")
    plt.colorbar(im1, ax=ax4)

    # --- ERROR MLS ---
    ax5 = fig.add_subplot(2, 3, 5)
    im2 = ax5.imshow(err_mls, cmap='hot', origin='lower')
    ax5.set_title("Error MLS")
    plt.colorbar(im2, ax=ax5)

    # --- CONVERGENCE ---
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(x_fd, y_fd, label="FD", marker='o')
    ax6.plot(x_mls, y_mls, label="MLS", marker='x')
    ax6.set_yscale("log")
    ax6.set_title("Convergence")
    ax6.set_xlabel("Iteration")
    ax6.set_ylabel("Error")
    ax6.grid(True)
    ax6.legend()

    plt.suptitle(title, fontsize=16)
    plt.tight_layout()
    plt.show()
