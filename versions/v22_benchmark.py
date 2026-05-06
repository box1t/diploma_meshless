
import os
import math
import numpy as np

try:
    from visual import visualise_final, visualise_convergence_all, plot_randomized_cloud, plot_final_figure
except ImportError:
    def visualise(path, title):
        print(f"Визуализация вызвана для {path} ({title}), но модуль visual не найден.")

# --- Класс условий задач (Наследование по ID) ---
class TaskConditions:
    def __init__(self, task_id):
        self.task_id = task_id
        # Типы: 1 - Дирихле, 2 - Нейман, 3 - Робен (u' - u = 0)
        self.bc_types = {'left': 1, 'right': 1, 'bottom': 1, 'top': 1}
        self.x_range, self.y_range = (0, 1), (0, 1)
        # Коэффициенты уравнения: d2u/dx2 + d2u/dy2 + a*du/dx + b*du/dy + k*u = 0
        self.a, self.b, self.k_coeff = 0, 0, 0
        self.rhs = lambda x, y: 0.0
        self.setup_task()

    def setup_task(self):
        if self.task_id == 1:
            self.left, self.right = lambda y: y, lambda y: 1 + y
            self.bottom, self.top = lambda x: x, lambda x: 1 + x
            self.true_sol = lambda x, y: x + y #

        elif self.task_id == 2:
            self.bc_types.update({'left': 2, 'bottom': 2})
            self.left, self.right = lambda y: 0, lambda y: 1 - y**2
            self.bottom, self.top = lambda x: 0, lambda x: x**2 - 1
            self.true_sol = lambda x, y: x**2 - y**2 #

        elif self.task_id == 3:
            self.y_range = (0, np.pi/2)
            self.bc_types.update({'bottom': 2, 'top': 2})
            self.left, self.right = lambda y: np.cos(y), lambda y: np.exp(1)*np.cos(y)
            self.bottom, self.top = lambda x: 0, lambda x: -np.exp(x)
            self.true_sol = lambda x, y: np.exp(x)*np.cos(y) #

        elif self.task_id == 4:
            self.x_range = (0, np.pi)
            self.bc_types.update({'left': 2, 'right': 2})
            self.left, self.right = lambda y: np.exp(y), lambda y: -np.exp(y)
            self.bottom, self.top = lambda x: np.sin(x), lambda x: np.exp(1)*np.sin(x)
            self.true_sol = lambda x, y: np.sin(x)*np.exp(y) #

        elif self.task_id == 5:
            self.y_range, self.k_coeff = (0, np.pi/2), 1
            self.bc_types.update({'left': 2, 'right': 3})
            self.left, self.right = lambda y: np.cos(y), lambda y: 0 
            self.bottom, self.top = lambda x: x, lambda x: 0
            self.true_sol = lambda x, y: x*np.cos(y) #

        elif self.task_id == 6:
            self.x_range, self.k_coeff = (0, np.pi/2), 1
            self.bc_types.update({'bottom': 2, 'top': 3})
            self.left, self.right = lambda y: 0, lambda y: y
            self.bottom, self.top = lambda x: np.sin(x), lambda x: 0
            self.true_sol = lambda x, y: y*np.sin(x) #

        elif self.task_id == 7:
            self.x_range, self.y_range, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2
            self.left, self.right = lambda y: np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.cos(x)*np.cos(y) #

        elif self.task_id == 8:
            self.x_range, self.y_range, self.a, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2, 3
            self.left, self.right = lambda y: np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.exp(-x)*np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.exp(-x)*np.cos(x)*np.cos(y) #

        elif self.task_id == 9:
            self.x_range, self.y_range, self.b, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2, 3
            self.left, self.right = lambda y: np.exp(-y)*np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.exp(-y)*np.cos(x)*np.cos(y) #

        elif self.task_id == 10:
            self.x_range, self.y_range, self.a, self.b, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2, 2, 4
            self.left, self.right = lambda y: np.exp(-y)*np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.exp(-x)*np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.exp(-x-y)*np.cos(x)*np.cos(y) #
        elif self.task_id == 11:

            # =========================
            # КРУГ
            # =========================

            self.geometry = "circle"

            self.center = (0.0, 0.0)
            self.radius = 1.0

            self.x_range = (-1.0, 1.0)
            self.y_range = (-1.0, 1.0)

            self.a = 0
            self.b = 0
            self.k_coeff = 0

            # =========================
            # аналитическое решение
            # =========================
            # u = x² + y²
            # Δu = 4
            #
            # => Δu - 4 = 0
            #
            # поэтому в solver добавим rhs = 4
            # =========================

            self.rhs = lambda x, y: 4.0

            self.true_sol = lambda x, y: x**2 + y**2

            # Dirichlet на окружности
            self.boundary_value = lambda x, y: x**2 + y**2
# --- Класс аппроксимаций ---
class Approximator:
    @staticmethod
    def interpolate_initial(u, nx, ny):
        """ Линейная интерполяция по формуле взвешенного среднего (Рис. 1) """
        for j in range(1, ny):
            for i in range(1, nx):
                u_x = (u[j, 0] * (nx - i) + u[j, nx] * i) / nx
                u_y = (u[0, i] * (ny - j) + u[ny, i] * j) / ny
                u[j, i] = (u_x + u_y) / 2
        return u
    
    @staticmethod
    def apply_boundary_conditions(u, task, hx, hy):
        nx, ny = u.shape[1]-1, u.shape[0]-1
        y_pts = np.linspace(task.y_range[0], task.y_range[1], ny+1)
        x_pts = np.linspace(task.x_range[0], task.x_range[1], nx+1)

        # Лево (x=0)
        if task.bc_types['left'] == 2: 
            u[:, 0] = u[:, 1] - hx * task.left(y_pts)
        else: 
            u[:, 0] = task.left(y_pts)

        # Право (x=L)
        if task.bc_types['right'] == 2: 
            u[:, nx] = u[:, nx-1] + hx * task.right(y_pts)
        elif task.bc_types['right'] == 3: 
            u[:, nx] = u[:, nx-1] / (1 - hx) # Для u_x - u = 0
        else: 
            u[:, nx] = task.right(y_pts)

        # Низ (y=0)
        if task.bc_types['bottom'] == 2: 
            u[0, :] = u[1, :] - hy * task.bottom(x_pts)
        else: 
            u[0, :] = task.bottom(x_pts)

        # Верх (y=H)
        if task.bc_types['top'] == 2: 
            u[ny, :] = u[ny-1, :] + hy * task.top(x_pts)
        elif task.bc_types['top'] == 3: 
            u[ny, :] = u[ny-1, :] / (1 - hy) # Для u_y - u = 0
        else: 
            u[ny, :] = task.top(x_pts)
        
        return u

# --- Класс решателя ---
class ELLIP_SOLVER(TaskConditions):
    def __init__(self, task_id, saving_path, x_steps=10, y_steps=10):
        super().__init__(task_id)

        self._path, self._nx, self._ny = saving_path, x_steps, y_steps
        self._xd = (self.x_range[1] - self.x_range[0]) / self._nx
        self._yd = (self.y_range[1] - self.y_range[0]) / self._ny

        self._x_coords = np.linspace(self.x_range[0], self.x_range[1], self._nx + 1)
        self._y_coords = np.linspace(self.y_range[0], self.y_range[1], self._ny + 1)

        self._mls = {}   # (i,j) -> dict(neigh, alpha, beta, gamma)

    def _cleanup_dir(self):
        if not os.path.exists(self._path): os.makedirs(self._path, exist_ok=True)
        for f in os.listdir(self._path):
            if f.endswith('.txt'): os.remove(os.path.join(self._path, f))

    def _pogr_step(self, u: np.ndarray, ts: np.ndarray):
        """ Рассчитать максимальную абсолютную погрешность """
        return np.max(np.abs(u - ts))

    def _write_res(self, u: np.ndarray, ts: np.ndarray, iter: int, pogr: float):
        """ Запись результатов в файлы """
        ind_path = os.path.join(self._path, f"{iter}.txt")
        with open(ind_path, "w") as f:
            f.write(f"{iter}\n")
            for j in range(self._ny + 1):
                for i in range(self._nx + 1):
                    f.write(f"{self._y_coords[j]} {self._x_coords[i]} {u[j,i]} {ts[j,i]}\n")
        
        pogr_path = os.path.join(self._path, "p.txt")
        with open(pogr_path, "a") as f:
            f.write(f"{iter} {pogr}\n")

    def _post_solution(self, u: np.ndarray, iter: int):
        """ Действия после шага решения: вычисление точного решения и запись """
        X, Y = np.meshgrid(self._x_coords, self._y_coords)
        cur_true = self.true_sol(X, Y)
        pogr = self._pogr_step(u, cur_true)
        self._write_res(u, cur_true, iter, pogr)

    def _get_neighbors_cloud(
        self,
        k,
        radius=None,
        max_neighbors=20,
        min_angle_deg=20
    ):
        x0, y0 = self.points[k]

        # =====================================
        # расстояния
        # =====================================
        dx = self.points[:, 0] - x0
        dy = self.points[:, 1] - y0

        dists = np.hypot(dx, dy)

        # =====================================
        # кандидаты по радиусу
        # =====================================
        if radius is None:
            # адаптивный радиус
            mean_h = np.mean(np.sort(dists)[1:10])
            radius = 2.5 * mean_h

        candidates = np.where(
            (dists > 1e-12) &
            (dists < radius)
        )[0]

        # =====================================
        # сортировка по расстоянию
        # =====================================
        candidates = sorted(candidates, key=lambda j: dists[j])

        # =====================================
        # angular filtering
        # =====================================
        min_angle = np.deg2rad(min_angle_deg)

        selected = []
        selected_angles = []

        for j in candidates:

            angle = np.arctan2(
                self.points[j, 1] - y0,
                self.points[j, 0] - x0
            )

            good = True

            for a in selected_angles:

                diff = abs(angle - a)

                # periodic angle correction
                diff = min(diff, 2*np.pi - diff)

                if diff < min_angle:
                    good = False
                    break

            if good:
                selected.append(j)
                selected_angles.append(angle)

            if len(selected) >= max_neighbors:
                break

        return np.array(selected)
    
    def _generate_random_cloud(self, n_points, min_dist=None):

        points = []

        geometry = getattr(self, "geometry", "square")

        # =========================================================
        # КРУГЛАЯ ГЕОМЕТРИЯ
        # =========================================================
        if geometry == "circle":

            cx, cy = self.center
            R = self.radius

            # -----------------------------------------
            # characteristic spacing
            # -----------------------------------------
            if min_dist is None:

                area = np.pi * R * R

                min_dist = math.sqrt(area / n_points) * 0.75

            attempts = 0
            max_attempts = n_points * 100

            # =====================================================
            # ВНУТРЕННИЕ ТОЧКИ
            # =====================================================
            while len(points) < n_points and attempts < max_attempts:

                attempts += 1

                # bounding box
                x = np.random.uniform(cx - R, cx + R)
                y = np.random.uniform(cy - R, cy + R)

                # inside circle
                if (x - cx)**2 + (y - cy)**2 > R**2:
                    continue

                good = True

                for px, py in points:

                    if (x - px)**2 + (y - py)**2 < min_dist**2:
                        good = False
                        break

                if good:
                    points.append((x, y))

            # =====================================================
            # ГРАНИЦА КРУГА
            # =====================================================
            n_boundary = max(50, int(0.2 * n_points))

            angles = np.linspace(
                0,
                2 * np.pi,
                n_boundary,
                endpoint=False
            )

            for theta in angles:

                x = cx + R * np.cos(theta)
                y = cy + R * np.sin(theta)

                points.append((x, y))

        # =========================================================
        # ПРЯМОУГОЛЬНАЯ ГЕОМЕТРИЯ (СТАРАЯ ВЕРСИЯ)
        # =========================================================
        else:

            if min_dist is None:

                area = (
                    (self.x_range[1] - self.x_range[0]) *
                    (self.y_range[1] - self.y_range[0])
                )

                min_dist = math.sqrt(area / n_points) * 0.8

            attempts = 0
            max_attempts = n_points * 50

            # =====================================================
            # ВНУТРЕННИЕ ТОЧКИ
            # =====================================================
            while len(points) < n_points and attempts < max_attempts:

                attempts += 1

                x = np.random.uniform(
                    self.x_range[0],
                    self.x_range[1]
                )

                y = np.random.uniform(
                    self.y_range[0],
                    self.y_range[1]
                )

                good = True

                for px, py in points:

                    if (x - px)**2 + (y - py)**2 < min_dist**2:
                        good = False
                        break

                if good:
                    points.append((x, y))

            # =====================================================
            # ГРАНИЦА ПРЯМОУГОЛЬНИКА
            # =====================================================
            n_edge = max(20, int(0.1 * n_points))

            x_min, x_max = self.x_range
            y_min, y_max = self.y_range

            xs = np.linspace(x_min, x_max, n_edge)
            ys = np.linspace(y_min, y_max, n_edge)

            for x in xs:

                points.append((x, y_min))
                points.append((x, y_max))

            for y in ys:

                points.append((x_min, y))
                points.append((x_max, y))

        # =========================================================
        # POSTPROCESS
        # =========================================================

        points = np.array(points)

        # удаление дублей
        points = np.unique(points, axis=0)

        # защита от NaN
        mask = np.all(np.isfinite(points), axis=1)
        points = points[mask]

        self.points = points
        self.n_points = len(points)

        # =========================================================
        # DIAGNOSTICS
        # =========================================================
        print("\n=== CLOUD GENERATED ===")
        print("Geometry:", geometry)
        print("Points:", self.n_points)

        if self.n_points > 1:

            dists = []

            for i in range(self.n_points):
                for j in range(i + 1, self.n_points):

                    d = np.linalg.norm(
                        self.points[i] - self.points[j]
                    )

                    dists.append(d)

            dists = np.array(dists)

            print("Min dist:", np.min(dists))
            print("Mean dist:", np.mean(dists))
            print("Max dist:", np.max(dists))


    def _check_cloud(self):
        dists = []

        for i in range(self.n_points):
            for j in range(i+1, self.n_points):
                d = np.linalg.norm(self.points[i] - self.points[j])
                dists.append(d)

        dists = np.array(dists)

        print("\n=== Cloud diagnostics ===")
        print("Points:", self.n_points)
        print("Min dist:", np.min(dists))
        print("Mean dist:", np.mean(dists))
        print("Max dist:", np.max(dists))

    def _build_mls_operator(
        self,
        radius=None,
        max_neighbors=20,
        min_angle_deg=20
    ):
        self._mls.clear()

        for k in range(self.n_points):

            # =====================================
            # центр
            # =====================================
            x0, y0 = self.points[k]

            # =====================================
            # соседи (radius + angular filtering)
            # =====================================
            neigh_idx = self._get_neighbors_cloud(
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
            # MLS matrix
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
            self._mls[k] = {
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

    def _detect_boundary(self, tol=1e-2):

        self.boundary = []

        if getattr(self, "geometry", "square") == "circle":

            R = self.radius
            cx, cy = self.center

            for k, (x, y) in enumerate(self.points):

                r = np.sqrt((x-cx)**2 + (y-cy)**2)

                if abs(r - R) < tol:
                    self.boundary.append(("circle", k))

        else:

            x_min, x_max = self.x_range
            y_min, y_max = self.y_range

            for k, (x, y) in enumerate(self.points):

                if abs(x - x_min) < tol:
                    self.boundary.append(('left', k))

                elif abs(x - x_max) < tol:
                    self.boundary.append(('right', k))

                elif abs(y - y_min) < tol:
                    self.boundary.append(('bottom', k))

                elif abs(y - y_max) < tol:
                    self.boundary.append(('top', k))

    def _post_solution_dual(self, u_fd, u_mls, iter):

        ind_path = os.path.join(self._path, f"{iter}.txt")

        with open(ind_path, "w") as f:
            f.write(f"{iter}\n")

            # =========================
            # FD (сеточная часть)
            # =========================
            X, Y = np.meshgrid(self._x_coords, self._y_coords)
            true_fd = self.true_sol(X, Y)

            for j in range(self._ny + 1):
                for i in range(self._nx + 1):
                    f.write(f"FD {self._y_coords[j]} {self._x_coords[i]} "
                            f"{u_fd[j,i]} {true_fd[j,i]}\n")

            # =========================
            # MLS (облако)
            # =========================
            true_mls = np.array([
                self.true_sol(x, y)
                for x, y in self.points
            ])

            for k in range(self.n_points):
                x, y = self.points[k]
                f.write(f"MLS {y} {x} {u_mls[k]} {true_mls[k]}\n")

        # =========================
        # ошибки
        # =========================
        pogr_fd = np.max(np.abs(u_fd - true_fd))
        pogr_mls = np.max(np.abs(u_mls - true_mls))

        with open(os.path.join(self._path, "p.txt"), "a") as f:
            f.write(f"{iter} {pogr_fd} {pogr_mls}\n")

    def solve_fd(self, scheme_type=3, eps=1e-5, w=1.2, interpol=True, save_every=50):

        # --- подготовка ---
        self._cleanup_dir()
        pogr_path = os.path.join(self._path, "p.txt")
        if os.path.exists(pogr_path):
            os.remove(pogr_path)

        u = np.zeros((self._ny + 1, self._nx + 1))
        u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)

        if interpol:
            u = Approximator.interpolate_initial(u, self._nx, self._ny)

        u_prev = u.copy()

        hx, hy = self._xd, self._yd
        denom = 2/hx**2 + 2/hy**2 - self.k_coeff

        cur_iter = 0
        end = 1e9

        X, Y = np.meshgrid(self._x_coords, self._y_coords)
        true = self.true_sol(X, Y)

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
                        + self.a*(ur-ul)/(2*hx) \
                        + self.b*(ut-ub)/(2*hy)

                    u_star = rhs / denom

                    u_new = (1 - w) * u_prev[j, i] + w * u_star if scheme_type == 3 else u_star

                    diff = abs(u_new - u_prev[j, i])
                    max_diff = max(max_diff, diff)

                    u[j, i] = u_new

            u = Approximator.apply_boundary_conditions(u, self, hx, hy)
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

    def solve_mls(self, scheme_type=3, eps=1e-5, w=1.2, save_every=50):

        # --- подготовка ---
        self._cleanup_dir()

        pogr_path = os.path.join(self._path, "p.txt")
        if os.path.exists(pogr_path):
            os.remove(pogr_path)

        # --- создаём облако ---
        self._generate_random_cloud(n_points=400)

        # --- детект границы ---
        self._detect_boundary()

        # --- решение ---
        u = np.zeros(self.n_points)

        # --- применяем граничные условия ---
        for side, k in self.boundary:
            x, y = self.points[k]

            if side == "circle":
                u[k] = self.boundary_value(x, y)
            elif side == 'left':
                u[k] = self.left(y)
            elif side == 'right':
                u[k] = self.right(y)
            elif side == 'bottom':
                u[k] = self.bottom(x)
            elif side == 'top':
                u[k] = self.top(x)

        # --- строим MLS ---
        self._build_mls_operator(
            radius=None,
            max_neighbors=20,
            min_angle_deg=20
        )

        u_prev = u.copy()
        valid_nodes = set(self._mls.keys())

        cur_iter = 0
        end = 1e9

        # --- точное решение ---
        true = np.array([self.true_sol(x, y) for x, y in self.points])

        # --- определяем внутренние точки ---
        boundary_indices = set(k for _, k in self.boundary)
        interior = [k for k in range(self.n_points) if k not in boundary_indices]
        interior = [k for k in interior if k in valid_nodes]

        while end > eps and cur_iter < 5000:
            cur_iter += 1
            max_diff = 0.0

            for k in interior:

                if k not in self._mls:
                    continue

                data = self._mls[k]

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


                denom = sum_lapl - self.k_coeff
                if abs(denom) < 1e-12:
                    denom = 1e-12


                x0, y0 = self.points[k]

                f_val = self.rhs(x0, y0)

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
                    u[k] = self.boundary_value(x, y)
                elif side == 'left':
                    u[k] = self.left(y)
                elif side == 'right':
                    u[k] = self.right(y)
                elif side == 'bottom':
                    u[k] = self.bottom(x)
                elif side == 'top':
                    u[k] = self.top(x)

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

    def mls_to_grid(self, u_mls, nx=None, ny=None, power=2):

        if nx is None:
            nx = self._nx
        if ny is None:
            ny = self._ny

        xg = np.linspace(self.x_range[0], self.x_range[1], nx + 1)
        yg = np.linspace(self.y_range[0], self.y_range[1], ny + 1)

        U = np.zeros((ny + 1, nx + 1))

        for j, y in enumerate(yg):
            for i, x in enumerate(xg):

                dx = self.points[:, 0] - x
                dy = self.points[:, 1] - y
                dist = np.sqrt(dx*dx + dy*dy)

                # защита от нуля
                near = dist < 1e-12
                if np.any(near):
                    U[j, i] = u_mls[near][0]
                    continue

                w = 1.0 / (dist**power)

                # нормировка
                w /= np.sum(w)

                U[j, i] = np.sum(w * u_mls)

        return xg, yg, U

import numpy as np

class MLSVerifier:
    def __init__(self, solver):
        self.solver = solver
        self.points = solver.points
        self.mls = solver._mls

    # =========================
    # PATCH TESTS
    # =========================

    def test_constant(self):
        errors = []
        for k, data in self.mls.items():
            val = 0.0
            for idx, j in enumerate(data['neigh']):
                val += data['gamma'][idx] * (1 - 1)
            errors.append(abs(val))
        print("CONST error:", np.max(errors))

    def test_linear(self):
        err_x = []
        err_y = []

        for k, data in self.mls.items():
            x0, y0 = self.points[k]

            val_x = 0.0
            val_y = 0.0

            for idx, j in enumerate(data['neigh']):
                xj, yj = self.points[j]
                g = data['gamma'][idx]

                val_x += g * (xj - x0)
                val_y += g * (yj - y0)

            err_x.append(abs(val_x))
            err_y.append(abs(val_y))

        print("LINEAR x error:", np.max(err_x))
        print("LINEAR y error:", np.max(err_y))

    def test_quadratic(self):
        errors = []

        for k, data in self.mls.items():
            x0, y0 = self.points[k]

            val = 0.0
            for idx, j in enumerate(data['neigh']):
                xj, yj = self.points[j]
                g = data['gamma'][idx]

                uj = xj**2 + yj**2
                ui = x0**2 + y0**2

                val += g * (uj - ui)

            errors.append(abs(val - 4.0))

        print("QUADRATIC error:", np.max(errors))

    # =========================
    # STRUCTURE TESTS
    # =========================

    def check_sum_gamma(self):
        vals = [np.sum(data['gamma']) for data in self.mls.values()]
        print("mean sum gamma:", np.mean(vals))
        print("max |sum gamma|:", np.max(np.abs(vals)))

    def check_symmetry(self):
        asym = []

        for i, data in self.mls.items():
            for idx, j in enumerate(data['neigh']):
                g_ij = data['gamma'][idx]

                if j not in self.mls:
                    continue

                data_j = self.mls[j]

                if i in data_j['neigh']:
                    j_idx = list(data_j['neigh']).index(i)
                    g_ji = data_j['gamma'][j_idx]
                    asym.append(abs(g_ij - g_ji))

        if len(asym) > 0:
            print("symmetry error (mean):", np.mean(asym))
            print("symmetry error (max):", np.max(asym))
        else:
            print("symmetry check: not enough reciprocal neighbors")

    # =========================
    # ENERGY TEST
    # =========================

    def check_energy(self, u):
        energy = 0.0
        for k, data in self.mls.items():
            for idx, j in enumerate(data['neigh']):
                g = data['gamma'][idx]
                energy += u[k] * g * (u[j] - u[k])
        print("energy:", energy)

    # =========================
    # RUN ALL
    # =========================

    def run_all_tests(self, u=None):
        print("\n=== MLS STRICT VERIFICATION ===")

        print("\n--- Patch tests ---")
        self.test_constant()
        self.test_linear()
        self.test_quadratic()

        print("\n--- Operator structure ---")
        self.check_sum_gamma()
        self.check_symmetry()

        if u is not None:
            print("\n--- Energy test ---")
            self.check_energy(u)
    

if __name__ == "__main__":

    import matplotlib.pyplot as plt
    import time

    data_folder = "results"

    DATA_PATH = os.path.join(
        os.path.split(os.path.realpath(__file__))[0],
        data_folder
    )

    # =========================================================
    # GLOBAL PARAMETERS
    # =========================================================

    x_steps_val = 20
    y_steps_val = 20

    relaxation_param = 1.1

    # =========================================================
    # ONLY SOR BENCHMARK
    # =========================================================

    methods = [
        ("SOR", "SOR", 3),
    ]

    # =========================================================
    # PATHS
    # =========================================================

    paths = {}

    for _, key, _ in methods:

        paths[f"FD {key}"] = os.path.join(
            DATA_PATH,
            f"fd_{key.lower()}"
        )

        paths[f"MLS {key}"] = os.path.join(
            DATA_PATH,
            f"mls_{key.lower()}"
        )

    for p in paths.values():
        os.makedirs(p, exist_ok=True)

    # =========================================================
    # STORAGE
    # =========================================================

    results = []

    solvers_fd = {}
    solvers_mls = {}

    solutions_fd = {}
    solutions_mls = {}

    # =========================================================
    # TASK 10 : RECTANGLE
    # =========================================================

    task_id = 10

    print("\n" + "="*70)
    print(f"TASK {task_id} : RECTANGULAR DOMAIN")
    print("="*70)

    for display_name, key, scheme in methods:

        print(f"\n--- {display_name} ---")

        # -----------------------------------------------------
        # FD
        # -----------------------------------------------------

        solver_fd = ELLIP_SOLVER(
            task_id,
            paths[f"FD {key}"],
            x_steps_val,
            y_steps_val
        )

        start = time.perf_counter()

        it_fd, err_fd, u_fd = solver_fd.solve_fd(
            scheme_type=3,
            w=relaxation_param
        )

        fd_time = time.perf_counter() - start

        # -----------------------------------------------------
        # MLS
        # -----------------------------------------------------

        solver_mls = ELLIP_SOLVER(
            task_id,
            paths[f"MLS {key}"],
            x_steps_val,
            y_steps_val
        )

        start = time.perf_counter()

        it_mls, err_mls, u_mls = solver_mls.solve_mls(
            scheme_type=3,
            w=relaxation_param
        )

        mls_time = time.perf_counter() - start

        # -----------------------------------------------------
        # OUTPUT
        # -----------------------------------------------------

        print(
            f"FD : iter={it_fd}, "
            f"err={err_fd:.2e}, "
            f"time={fd_time:.3f}s"
        )

        print(
            f"MLS: iter={it_mls}, "
            f"err={err_mls:.2e}, "
            f"time={mls_time:.3f}s"
        )

        # -----------------------------------------------------
        # RESULTS TABLE
        # -----------------------------------------------------

        results.append({
            "task": task_id,
            "method": "FD-SOR",
            "geometry": "rectangle",
            "nx": x_steps_val,
            "ny": y_steps_val,
            "points": (x_steps_val + 1)*(y_steps_val + 1),
            "iterations": it_fd,
            "error": err_fd,
            "time": fd_time
        })

        results.append({
            "task": task_id,
            "method": "MLS-SOR",
            "geometry": "rectangle",
            "nx": "-",
            "ny": "-",
            "points": solver_mls.n_points,
            "iterations": it_mls,
            "error": err_mls,
            "time": mls_time
        })

        # -----------------------------------------------------
        # SAVE
        # -----------------------------------------------------

        solvers_fd[display_name] = solver_fd
        solvers_mls[display_name] = solver_mls

        solutions_fd[display_name] = u_fd
        solutions_mls[display_name] = u_mls

    # =========================================================
    # DETAILED VISUALIZATION
    # =========================================================

    solver_fd_sor = solvers_fd["SOR"]
    solver_mls_sor = solvers_mls["SOR"]

    u_fd = solutions_fd["SOR"]
    u_mls = solutions_mls["SOR"]

    # =========================================================
    # MLS VERIFICATION
    # =========================================================

    verifier = MLSVerifier(solver_mls_sor)

    verifier.run_all_tests(u_mls)

    # =========================================================
    # FD ERROR
    # =========================================================

    X, Y = np.meshgrid(
        solver_fd_sor._x_coords,
        solver_fd_sor._y_coords
    )

    true_fd = solver_fd_sor.true_sol(X, Y)

    plt.figure()

    plt.title(f"T{task_id} FD error")

    plt.imshow(
        np.abs(u_fd - true_fd),
        origin='lower'
    )

    plt.colorbar()

    # =========================================================
    # MLS SOLUTION
    # =========================================================

    pts = solver_mls_sor.points

    plt.figure()

    plt.title(f"T{task_id} MLS solution")

    plt.scatter(
        pts[:, 0],
        pts[:, 1],
        c=u_mls,
        cmap='viridis',
        s=20
    )

    plt.colorbar()

    # =========================================================
    # MLS INTERPOLATED ERROR
    # =========================================================

    xg, yg, U_mls_grid = solver_mls_sor.mls_to_grid(u_mls)

    Xg, Yg = np.meshgrid(xg, yg)

    true_grid = solver_mls_sor.true_sol(Xg, Yg)

    plt.figure()

    plt.title(f"T{task_id} MLS interpolated error")

    plt.imshow(
        np.abs(U_mls_grid - true_grid),
        origin='lower'
    )

    plt.colorbar()

    # =========================================================
    # TASK 11 : CIRCLE
    # =========================================================

    task11_results = {}

    print("\n" + "="*70)
    print("TASK 11 : MLS ON CIRCULAR DOMAIN")
    print("="*70)

    for display_name, key, scheme in methods:

        print(f"\n--- {display_name} ---")

        task11_path = os.path.join(
            DATA_PATH,
            f"task11_mls_{key.lower()}"
        )

        os.makedirs(task11_path, exist_ok=True)

        solver_circle = ELLIP_SOLVER(
            11,
            task11_path,
            x_steps_val,
            y_steps_val
        )

        start = time.perf_counter()

        it_mls, err_mls, u_mls = solver_circle.solve_mls(
            scheme_type=3,
            w=relaxation_param
        )

        mls_time = time.perf_counter() - start

        print(
            f"MLS: iter={it_mls}, "
            f"err={err_mls:.2e}, "
            f"time={mls_time:.3f}s"
        )

        # -----------------------------------------------------
        # RESULTS
        # -----------------------------------------------------

        results.append({
            "task": 11,
            "method": "MLS-SOR",
            "geometry": "circle",
            "nx": "-",
            "ny": "-",
            "points": solver_circle.n_points,
            "iterations": it_mls,
            "error": err_mls,
            "time": mls_time
        })

        task11_results[display_name] = (
            solver_circle,
            u_mls
        )

    # =========================================================
    # TASK 11 VISUALIZATION
    # =========================================================

    print("\n=== TASK 11 VISUALIZATION ===")

    for display_name in task11_results:

        solver_circle, u_mls = task11_results[display_name]

        pts = solver_circle.points

        true_mls = np.array([
            solver_circle.true_sol(x, y)
            for x, y in pts
        ])

        # -----------------------------------------------------
        # SOLUTION
        # -----------------------------------------------------

        plt.figure()

        plt.title(f"T11 MLS solution")

        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            c=u_mls,
            cmap='viridis',
            s=20
        )

        plt.colorbar()

        plt.gca().set_aspect('equal')

        # -----------------------------------------------------
        # ERROR
        # -----------------------------------------------------

        plt.figure()

        plt.title(f"T11 MLS error")

        plt.scatter(
            pts[:, 0],
            pts[:, 1],
            c=np.abs(u_mls - true_mls),
            cmap='inferno',
            s=20
        )

        plt.colorbar()

        plt.gca().set_aspect('equal')

    # =========================================================
    # FINAL FIGURES
    # =========================================================

    print("\n=== FINAL FIGURES ===")

    for display_name, _, _ in methods:

        plot_final_figure(
            solvers_fd[display_name],
            solvers_mls[display_name],
            solutions_fd[display_name],
            solutions_mls[display_name],
            paths
        )

    # =========================================================
    # NUMERICAL BENCHMARK TABLE
    # =========================================================

    print("\n" + "="*130)
    print("NUMERICAL BENCHMARK")
    print("="*130)

    header = (
        f"{'Task':<8}"
        f"{'Method':<15}"
        f"{'Geometry':<15}"
        f"{'Nx':<8}"
        f"{'Ny':<8}"
        f"{'Points':<12}"
        f"{'Iterations':<15}"
        f"{'Error':<20}"
        f"{'Time (s)':<15}"
    )

    print(header)

    print("-"*130)

    for r in results:

        print(
            f"{r['task']:<8}"
            f"{r['method']:<15}"
            f"{r['geometry']:<15}"
            f"{str(r['nx']):<8}"
            f"{str(r['ny']):<8}"
            f"{r['points']:<12}"
            f"{r['iterations']:<15}"
            f"{r['error']:<20.3e}"
            f"{r['time']:<15.4f}"
        )

    # =========================================================
    # SHOW
    # =========================================================

    plt.tight_layout()

    plt.show()