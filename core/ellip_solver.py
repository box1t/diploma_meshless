# core/ellip_solver.py
import numpy as np
import os
from utils.tasks import TaskConditions
from core.approximator import Approximator
from utils.result_handler import ResultHandler
from core.cloud import PointCloud

# --- Класс решателя ---
class ELLIP_SOLVER:
    def __init__(self, task_id, saving_path, x_steps=10, y_steps=10):
        self.task = TaskConditions(task_id)

        self._path, self._nx, self._ny = saving_path, x_steps, y_steps
        self._xd = (self.task.x_range[1] - self.task.x_range[0]) / self._nx
        self._yd = (self.task.y_range[1] - self.task.y_range[0]) / self._ny

        self._x_coords = np.linspace(self.task.x_range[0], self.task.x_range[1], self._nx + 1)
        self._y_coords = np.linspace(self.task.y_range[0], self.task.y_range[1], self._ny + 1)

        self._meshfree = {}   # (i,j) -> dict(neigh, alpha, beta, gamma)
        self.result_handler = ResultHandler(self._path)
        self.cloud = PointCloud(self)
        self.boundary_detector = Approximator(self)
        
    def meshfree_to_grid(self, u_meshfree, nx=None, ny=None, power=2):

        if nx is None:
            nx = self._nx
        if ny is None:
            ny = self._ny

        xg = np.linspace(self.task.x_range[0], self.task.x_range[1], nx + 1)
        yg = np.linspace(self.task.y_range[0], self.task.y_range[1], ny + 1)

        U = np.zeros((ny + 1, nx + 1))

        for j, y in enumerate(yg):
            for i, x in enumerate(xg):

                dx = self.points[:, 0] - x
                dy = self.points[:, 1] - y
                dist = np.sqrt(dx*dx + dy*dy)

                # защита от нуля
                near = dist < 1e-12
                if np.any(near):
                    U[j, i] = u_meshfree[near][0]
                    continue

                w = 1.0 / (dist**power)

                # нормировка
                w /= np.sum(w)

                U[j, i] = np.sum(w * u_meshfree)

        return xg, yg, U

    def _build_meshfree_operator(
        self,
        radius=None,
        max_neighbors=20,
        min_angle_deg=20
    ):
        self._meshfree.clear()

        for k in range(self.n_points):

            # =====================================
            # центр
            # =====================================
            x0, y0 = self.points[k]

            # =====================================
            # соседи (radius + angular filtering)
            # =====================================
            neigh_idx = self.cloud.get_neighbors_cloud(
                k,
                radius=radius,
                max_neighbors=max_neighbors,
                min_angle_deg=min_angle_deg
            )

            if len(neigh_idx) < 6:
                continue

            # =====================================
            # геометрия
            # =====================================
            dx_all = self.points[neigh_idx, 0] - x0
            dy_all = self.points[neigh_idx, 1] - y0

            dists = np.hypot(dx_all, dy_all)

            # characteristic length
            h = np.mean(dists)

            if h < 1e-12:
                continue

            # =====================================
            # нормировка координат
            # =====================================
            dx_all /= h
            dy_all /= h

            # =====================================
            # веса Wendland
            # =====================================
            weights = []

            for r in dists:

                q = r / (2.5 * h)

                if q < 1.0:
                    w = ((1 - q)**6) * (35*q*q + 18*q + 3)
                else:
                    w = 0.0

                weights.append(w)

            weights = np.array(weights)

            if np.sum(weights) < 1e-14:
                continue

            W = np.diag(weights)

            # =====================================
            # quadratic basis
            # =====================================
            P = []

            for dx, dy in zip(dx_all, dy_all):

                P.append([
                    dx,
                    dy,
                    0.5 * dx*dx,
                    dx * dy,
                    0.5 * dy*dy
                ])

            P = np.array(P)

            # =====================================
            # meshfree matrix
            # =====================================
            try:

                A = P.T @ W @ P

                # Tikhonov stabilization
                A += np.eye(A.shape[0]) * 1e-12

                cond = np.linalg.cond(A)

                if cond > 1e8:
                    continue

                C = np.linalg.inv(A) @ P.T @ W

            except np.linalg.LinAlgError:
                continue

            # =====================================
            # производные
            # =====================================
            alpha = C[0] / h
            beta  = C[1] / h

            # scaling обратно в физические координаты
            gamma = (C[2] + C[4]) / (h*h)

            # =====================================
            # consistency diagnostics
            # =====================================
            sum_alpha = np.sum(alpha)
            sum_beta  = np.sum(beta)
            sum_gamma = np.sum(gamma)

            # =====================================
            # защита от мусора
            # =====================================
            if (
                np.max(np.abs(gamma)) > 1e6 or
                not np.all(np.isfinite(gamma))
            ):
                continue

            # =====================================
            # сохраняем
            # =====================================
            self._meshfree[k] = {
                'neigh': neigh_idx,

                'alpha': alpha,
                'beta': beta,
                'gamma': gamma,

                'sum_weights': (
                    sum_gamma,
                    sum_alpha,
                    sum_beta
                ),

                'h': h,
                'cond': cond
            }




    def solve_fd(self, scheme_type=3, eps=1e-5, w=1.2, interpol=True, save_every=50):

        # --- подготовка ---
        self.result_handler.cleanup_dir()
        pogr_path = os.path.join(self._path, "p.txt")
        if os.path.exists(pogr_path):
            os.remove(pogr_path)

        u = np.zeros((self._ny + 1, self._nx + 1))
        u = Approximator.apply_boundary_conditions(u, self.task, self._xd, self._yd)

        if interpol:
            u = Approximator.interpolate_initial(u, self._nx, self._ny)

        u_prev = u.copy()

        hx, hy = self._xd, self._yd
        denom = 2/hx**2 + 2/hy**2 - self.task.k_coeff

        cur_iter = 0
        end = 1e9

        X, Y = np.meshgrid(self._x_coords, self._y_coords)
        true = self.task.true_sol(X, Y)

        while end > eps and cur_iter < 5000:
            cur_iter += 1
            max_diff = 0.0

            for j in range(1, self._ny):
                for i in range(1, self._nx):

                    ul = u[j, i-1] if scheme_type > 1 else u_prev[j, i-1]
                    ub = u[j-1, i] if scheme_type > 1 else u_prev[j-1, i]
                    ur = u_prev[j, i+1]
                    ut = u_prev[j+1, i]

                    rhs = (ul + ur)/hx**2 + (ub + ut)/hy**2 \
                        + self.task.a*(ur-ul)/(2*hx) \
                        + self.task.b*(ut-ub)/(2*hy)

                    u_star = rhs / denom

                    u_new = (1 - w) * u_prev[j, i] + w * u_star if scheme_type == 3 else u_star

                    diff = abs(u_new - u_prev[j, i])
                    max_diff = max(max_diff, diff)

                    u[j, i] = u_new

            u = Approximator.apply_boundary_conditions(u, self.task, hx, hy)
            end = max_diff
            u_prev[:] = u

            # --- погрешность ---
            pogr = np.max(np.abs(u - true))
            with open(pogr_path, "a") as f:
                f.write(f"{cur_iter} {pogr}\n")

            # --- сохранение сетки ---
            if cur_iter % save_every == 0 or cur_iter == 1:
                file_path = os.path.join(self._path, f"{cur_iter}.txt")
                with open(file_path, "w") as f:
                    f.write(f"{cur_iter}\n")
                    for j in range(self._ny + 1):
                        for i in range(self._nx + 1):
                            f.write(f"{self._y_coords[j]} {self._x_coords[i]} {u[j,i]} {true[j,i]}\n")

        return cur_iter, end, u

    def solve_meshfree(self, scheme_type=3, eps=1e-5, w=1.2, save_every=50):

        # --- подготовка ---
        self.result_handler.cleanup_dir()


        pogr_path = os.path.join(self._path, "p.txt")
        if os.path.exists(pogr_path):
            os.remove(pogr_path)

        # --- создаём облако ---
        self.cloud.generate_random_cloud(n_points=400)

        # --- детект границы ---
        self.boundary_detector.detect_boundary()

        # --- решение ---
        u = np.zeros(self.n_points)

        # --- применяем граничные условия ---
        for side, k in self.boundary:
            x, y = self.points[k]

            if side == "circle":
                u[k] = self.task.boundary_value(x, y)
            elif side == 'left':
                u[k] = self.task.left(y)
            elif side == 'right':
                u[k] = self.task.right(y)
            elif side == 'bottom':
                u[k] = self.task.bottom(x)
            elif side == 'top':
                u[k] = self.task.top(x)

        # --- строим meshfree ---
        self._build_meshfree_operator(
            radius=None,
            max_neighbors=20,
            min_angle_deg=20
        )

        u_prev = u.copy()
        valid_nodes = set(self._meshfree.keys())

        cur_iter = 0
        end = 1e9

        # --- точное решение ---
        true = np.array([self.task.true_sol(x, y) for x, y in self.points])

        # --- определяем внутренние точки ---
        boundary_indices = set(k for _, k in self.boundary)
        interior = [k for k in range(self.n_points) if k not in boundary_indices]
        interior = [k for k in interior if k in valid_nodes]

        while end > eps and cur_iter < 5000:
            cur_iter += 1
            max_diff = 0.0

            for k in interior:

                if k not in self._meshfree:
                    continue

                data = self._meshfree[k]

                sum_lapl = 0.0
                rhs_acc = 0.0

                for idx, ii in enumerate(data['neigh']):

                    # схема (Jacobi / GS)
                    if scheme_type > 1 and ii < k:
                        u_val = u[ii]
                    else:
                        u_val = u_prev[ii]

                    g = data['gamma'][idx]


                    # 🔥 защита коэффициента
                    if not np.isfinite(g) or abs(g) > 1e6:
                        continue

                    # 🔥 защита значения
                    if not np.isfinite(u_val) or abs(u_val) > 1e6:
                        continue

                    sum_lapl += g
                    rhs_acc += g * u_val


                denom = sum_lapl - self.task.k_coeff
                if abs(denom) < 1e-12:
                    denom = 1e-12


                x0, y0 = self.points[k]

                f_val = self.task.rhs(x0, y0)

                u_star = (f_val - rhs_acc) / (-denom)
                #u_star = rhs_acc / denom

                if scheme_type == 3:  # SOR
                    u_new = (1 - w) * u_prev[k] + w * u_star
                else:
                    u_new = u_star

                diff = abs(u_new - u_prev[k])
                max_diff = max(max_diff, diff)

                u[k] = u_new

            # --- снова применяем граничные условия ---
            for side, k in self.boundary:
                x, y = self.points[k]

                if side == "circle":
                    u[k] = self.task.boundary_value(x, y)
                elif side == 'left':
                    u[k] = self.task.left(y)
                elif side == 'right':
                    u[k] = self.task.right(y)
                elif side == 'bottom':
                    u[k] = self.task.bottom(x)
                elif side == 'top':
                    u[k] = self.task.top(x)

            end = max_diff
            u_prev[:] = u

            # --- ошибка ---
            valid_idx = list(valid_nodes)
            pogr = np.max(np.abs(u[valid_idx] - true[valid_idx]))
            with open(pogr_path, "a") as f:
                f.write(f"{cur_iter} {pogr}\n")

            # --- сохранение ---
            if cur_iter % save_every == 0 or cur_iter == 1:
                file_path = os.path.join(self._path, f"{cur_iter}.txt")
                with open(file_path, "w") as f:
                    f.write(f"{cur_iter}\n")
                    for k in range(self.n_points):
                        x, y = self.points[k]
                        f.write(f"{y} {x} {u[k]} {true[k]}\n")

        return cur_iter, end, u