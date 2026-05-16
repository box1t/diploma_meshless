
import os
import math
import numpy as np

try:
    from utils.visual import visualise_final, visualise_convergence_all, plot_randomized_cloud, plot_final_figure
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

            self.true_dx   = lambda x, y: 1.0
            self.true_dy   = lambda x, y: 1.0

            self.true_dxx  = lambda x, y: 0.0
            self.true_dyy  = lambda x, y: 0.0

            self.true_lapl = lambda x, y: 0.0

        elif self.task_id == 2:
            self.bc_types.update({'left': 2, 'bottom': 2})
            self.left, self.right = lambda y: 0, lambda y: 1 - y**2
            self.bottom, self.top = lambda x: 0, lambda x: x**2 - 1
            self.true_sol = lambda x, y: x**2 - y**2 #

            self.true_dx   = lambda x, y: 2*x
            self.true_dy   = lambda x, y: -2*y

            self.true_dxx  = lambda x, y: 2.0
            self.true_dyy  = lambda x, y: -2.0

            self.true_lapl = lambda x, y: 0.0

        elif self.task_id == 3:
            self.y_range = (0, np.pi/2)
            self.bc_types.update({'bottom': 2, 'top': 2})
            self.left, self.right = lambda y: np.cos(y), lambda y: np.exp(1)*np.cos(y)
            self.bottom, self.top = lambda x: 0, lambda x: -np.exp(x)
            self.true_sol = lambda x, y: np.exp(x)*np.cos(y) #

            self.true_dx = lambda x, y: np.exp(x)*np.cos(y)
            self.true_dy = lambda x, y: -np.exp(x)*np.sin(y)

            self.true_dxx = lambda x, y: np.exp(x)*np.cos(y)
            self.true_dyy = lambda x, y: -np.exp(x)*np.cos(y)

            self.true_lapl = lambda x, y: 0.0

        elif self.task_id == 4:
            self.x_range = (0, np.pi)
            self.bc_types.update({'left': 2, 'right': 2})
            self.left, self.right = lambda y: np.exp(y), lambda y: -np.exp(y)
            self.bottom, self.top = lambda x: np.sin(x), lambda x: np.exp(1)*np.sin(x)
            self.true_sol = lambda x, y: np.sin(x)*np.exp(y) #

            self.true_dx = lambda x, y: np.cos(x)*np.exp(y)
            self.true_dy = lambda x, y: np.sin(x)*np.exp(y)

            self.true_dxx = lambda x, y: -np.sin(x)*np.exp(y)
            self.true_dyy = lambda x, y: np.sin(x)*np.exp(y)

            self.true_lapl = lambda x, y: 0.0

        elif self.task_id == 5:
            self.y_range, self.k_coeff = (0, np.pi/2), 1
            self.bc_types.update({'left': 2, 'right': 3})
            self.left, self.right = lambda y: np.cos(y), lambda y: 0 
            self.bottom, self.top = lambda x: x, lambda x: 0
            self.true_sol = lambda x, y: x*np.cos(y) #

            self.true_dx = lambda x, y: np.cos(y)
            self.true_dy = lambda x, y: -x*np.sin(y)

            self.true_dxx = lambda x, y: 0.0
            self.true_dyy = lambda x, y: -x*np.cos(y)

            self.true_lapl = lambda x, y: -x*np.cos(y)

        elif self.task_id == 6:
            self.x_range, self.k_coeff = (0, np.pi/2), 1
            self.bc_types.update({'bottom': 2, 'top': 3})
            self.left, self.right = lambda y: 0, lambda y: y
            self.bottom, self.top = lambda x: np.sin(x), lambda x: 0
            self.true_sol = lambda x, y: y*np.sin(x) #

            self.true_dx = lambda x, y: y*np.cos(x)
            self.true_dy = lambda x, y: np.sin(x)

            self.true_dxx = lambda x, y: -y*np.sin(x)
            self.true_dyy = lambda x, y: 0.0

            self.true_lapl = lambda x, y: -y*np.sin(x)

        elif self.task_id == 7:
            self.x_range, self.y_range, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2
            self.left, self.right = lambda y: np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.cos(x)*np.cos(y) #

            self.true_dx = lambda x, y: -np.sin(x)*np.cos(y)
            self.true_dy = lambda x, y: -np.cos(x)*np.sin(y)

            self.true_dxx = lambda x, y: -np.cos(x)*np.cos(y)
            self.true_dyy = lambda x, y: -np.cos(x)*np.cos(y)

            self.true_lapl = lambda x, y: -2*np.cos(x)*np.cos(y)

        elif self.task_id == 8:
            self.x_range, self.y_range, self.a, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2, 3
            self.left, self.right = lambda y: np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.exp(-x)*np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.exp(-x)*np.cos(x)*np.cos(y) #

            self.true_dx = lambda x, y: (
                -np.exp(-x)*np.cos(y)*(np.cos(x)+np.sin(x))
            )

            self.true_dy = lambda x, y: (
                -np.exp(-x)*np.cos(x)*np.sin(y)
            )

            self.true_dxx = lambda x, y: (
                2*np.exp(-x)*np.sin(x)*np.cos(y)
            )

            self.true_dyy = lambda x, y: (
                -np.exp(-x)*np.cos(x)*np.cos(y)
            )

            self.true_lapl = lambda x, y: (
                2*np.exp(-x)*np.sin(x)*np.cos(y)
                - np.exp(-x)*np.cos(x)*np.cos(y)
            )

        elif self.task_id == 9:
            self.x_range, self.y_range, self.b, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2, 3
            self.left, self.right = lambda y: np.exp(-y)*np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.exp(-y)*np.cos(x)*np.cos(y) #

            self.true_dx = lambda x, y: (
                -np.exp(-y)*np.sin(x)*np.cos(y)
            )

            self.true_dy = lambda x, y: (
                -np.exp(-y)*np.cos(x)*(np.cos(y)+np.sin(y))
            )

            self.true_dxx = lambda x, y: (
                -np.exp(-y)*np.cos(x)*np.cos(y)
            )

            self.true_dyy = lambda x, y: (
                2*np.exp(-y)*np.cos(x)*np.sin(y)
            )

            self.true_lapl = lambda x, y: (
                -np.exp(-y)*np.cos(x)*np.cos(y)
                + 2*np.exp(-y)*np.cos(x)*np.sin(y)
            )

        elif self.task_id == 10:
            self.x_range, self.y_range, self.a, self.b, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2, 2, 4
            self.left, self.right = lambda y: np.exp(-y)*np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.exp(-x)*np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.exp(-x-y)*np.cos(x)*np.cos(y) #

            self.true_dx = lambda x, y: (
                -np.exp(-x-y)*np.cos(y)*(np.cos(x)+np.sin(x))
            )

            self.true_dy = lambda x, y: (
                -np.exp(-x-y)*np.cos(x)*(np.cos(y)+np.sin(y))
            )

            self.true_dxx = lambda x, y: (
                2*np.exp(-x-y)*np.sin(x)*np.cos(y)
            )

            self.true_dyy = lambda x, y: (
                2*np.exp(-x-y)*np.cos(x)*np.sin(y)
            )

            self.true_lapl = lambda x, y: (
                2*np.exp(-x-y)*(
                    np.sin(x)*np.cos(y)
                    + np.cos(x)*np.sin(y)
                )
            )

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


            self.true_dx = lambda x, y: 2*x
            self.true_dy = lambda x, y: 2*y

            self.true_dxx = lambda x, y: 2.0
            self.true_dyy = lambda x, y: 2.0

            self.true_lapl = lambda x, y: 4.0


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

    def fd_first_derivatives(self, u):

        ux = np.zeros_like(u)
        uy = np.zeros_like(u)

        hx = self._xd
        hy = self._yd

        # central differences
        ux[:,1:-1] = (u[:,2:] - u[:,:-2]) / (2*hx)
        uy[1:-1,:] = (u[2:,:] - u[:-2,:]) / (2*hy)

        return ux, uy
    
    def fd_laplacian(self, u):

        lapl = np.zeros_like(u)

        hx2 = self._xd**2
        hy2 = self._yd**2

        lapl[1:-1,1:-1] = (
            (u[1:-1,2:] - 2*u[1:-1,1:-1] + u[1:-1,:-2]) / hx2
            +
            (u[2:,1:-1] - 2*u[1:-1,1:-1] + u[:-2,1:-1]) / hy2
        )

        return lapl

    def mls_first_derivatives(self, u):

        ux = np.zeros(self.n_points)
        uy = np.zeros(self.n_points)

        for k, data in self._mls.items():

            uk = u[k]

            for idx, j in enumerate(data['neigh']):

                ux[k] += data['alpha'][idx] * (u[j] - uk)
                uy[k] += data['beta'][idx]  * (u[j] - uk)

        return ux, uy

    def mls_laplacian(self, u):

        lapl = np.zeros(self.n_points)

        for k, data in self._mls.items():

            uk = u[k]

            for idx, j in enumerate(data['neigh']):

                lapl[k] += data['gamma'][idx] * (u[j] - uk)

        return lapl
    
    def fd_second_derivatives(self, u):

        uxx = np.zeros_like(u)
        uyy = np.zeros_like(u)

        hx2 = self._xd**2
        hy2 = self._yd**2

        uxx[:,1:-1] = (
            u[:,2:]
            - 2*u[:,1:-1]
            + u[:,:-2]
        ) / hx2

        uyy[1:-1,:] = (
            u[2:,:]
            - 2*u[1:-1,:]
            + u[:-2,:]
        ) / hy2

        return uxx, uyy

    def mls_second_derivatives(self, u):

        uxx = np.zeros(self.n_points)
        uyy = np.zeros(self.n_points)

        for k, data in self._mls.items():

            uk = u[k]

            for idx, j in enumerate(data['neigh']):

                diff = u[j] - uk

                uxx[k] += data['gamma_xx'][idx] * diff
                uyy[k] += data['gamma_yy'][idx] * diff

        return uxx, uyy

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

    def _generate_regular_cloud(self, nx=25, ny=25):

        geometry = getattr(self, "geometry", "square")

        points = []

        # =====================================================
        # RECTANGULAR DOMAIN
        # =====================================================

        if geometry == "square":

            xs = np.linspace(
                self.x_range[0],
                self.x_range[1],
                nx
            )

            ys = np.linspace(
                self.y_range[0],
                self.y_range[1],
                ny
            )

            for y in ys:
                for x in xs:
                    points.append((x, y))

        # =====================================================
        # CIRCULAR DOMAIN
        # =====================================================

        elif geometry == "circle":

            cx, cy = self.center
            R = self.radius

            xs = np.linspace(cx - R, cx + R, nx)
            ys = np.linspace(cy - R, cy + R, ny)

            for y in ys:
                for x in xs:

                    if (x - cx)**2 + (y - cy)**2 <= R**2:
                        points.append((x, y))

        # =====================================================
        # SAVE
        # =====================================================

        self.points = np.array(points)

        self.n_points = len(points)

        print("\n=== REGULAR CLOUD GENERATED ===")

        print("Geometry:", geometry)

        print("Points:", self.n_points)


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
            gamma_xx = C[2] / (h*h)
            gamma_yy = C[4] / (h*h)

            gamma = gamma_xx + gamma_yy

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
                'gamma_xx': gamma_xx,
                'gamma_yy': gamma_yy,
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

    import os
    import time
    import numpy as np
    import matplotlib.pyplot as plt

    data_folder = "results"

    DATA_PATH = os.path.join(
        os.path.split(os.path.realpath(__file__))[0],
        data_folder
    )

    # =========================================================
    # GLOBAL PARAMETERS
    # =========================================================

    task_id = 10

    x_steps_val = 20
    y_steps_val = 20

    relaxation_param = 1.1

    # =========================================================
    # PATHS
    # =========================================================

    fd_path = os.path.join(DATA_PATH, "fd")
    mls_path = os.path.join(DATA_PATH, "mls")
    circle_path = os.path.join(DATA_PATH, "circle")

    os.makedirs(fd_path, exist_ok=True)
    os.makedirs(mls_path, exist_ok=True)
    os.makedirs(circle_path, exist_ok=True)

    # =========================================================
    # FD SOLVER
    # =========================================================

    print("\n" + "="*70)
    print("FD SOLVER")
    print("="*70)

    solver_fd = ELLIP_SOLVER(
        task_id,
        fd_path,
        x_steps_val,
        y_steps_val
    )

    start = time.perf_counter()

    it_fd, err_fd, u_fd = solver_fd.solve_fd(
        scheme_type=3,
        w=relaxation_param
    )

    fd_time = time.perf_counter() - start

    print(
        f"FD : iter={it_fd}, "
        f"err={err_fd:.2e}, "
        f"time={fd_time:.3f}s"
    )

    # =========================================================
    # MLS SOLVER
    # =========================================================

    print("\n" + "="*70)
    print("MLS SOLVER")
    print("="*70)

    solver_mls = ELLIP_SOLVER(
        task_id,
        mls_path,
        x_steps_val,
        y_steps_val
    )

    start = time.perf_counter()

    it_mls, err_mls, u_mls = solver_mls.solve_mls(
        scheme_type=3,
        w=relaxation_param
    )

    mls_time = time.perf_counter() - start

    print(
        f"MLS : iter={it_mls}, "
        f"err={err_mls:.2e}, "
        f"time={mls_time:.3f}s"
    )

    # =========================================================
    # MLS VERIFICATION
    # =========================================================

    verifier = MLSVerifier(solver_mls)

    verifier.run_all_tests(u_mls)

    # =========================================================
    # ANALYTICAL FD GRID
    # =========================================================

    X, Y = np.meshgrid(
        solver_fd._x_coords,
        solver_fd._y_coords
    )

    true_fd = solver_fd.true_sol(X, Y)

    # =========================================================
    # FD ERROR
    # =========================================================

    plt.figure(figsize=(7,6))

    plt.title(f"T{task_id} FD error")

    plt.imshow(
        np.abs(u_fd - true_fd),
        origin='lower',
        extent=[
            solver_fd.x_range[0],
            solver_fd.x_range[1],
            solver_fd.y_range[0],
            solver_fd.y_range[1]
        ]
    )

    plt.colorbar()

    # =========================================================
    # FD SOLUTION
    # =========================================================

    plt.figure(figsize=(7,6))

    plt.title(f"T{task_id} FD solution")

    plt.imshow(
        u_fd,
        origin='lower',
        extent=[
            solver_fd.x_range[0],
            solver_fd.x_range[1],
            solver_fd.y_range[0],
            solver_fd.y_range[1]
        ]
    )

    plt.colorbar()

    # =========================================================
    # MLS SOLUTION
    # =========================================================

    pts = solver_mls.points

    plt.figure(figsize=(7,6))

    plt.title(f"T{task_id} MLS solution")

    plt.scatter(
        pts[:,0],
        pts[:,1],
        c=u_mls,
        cmap='viridis',
        s=20
    )

    plt.colorbar()

    plt.gca().set_aspect('equal')

    # =========================================================
    # MLS TRUE
    # =========================================================

    true_mls = np.array([
        solver_mls.true_sol(x, y)
        for x, y in pts
    ])

    # =========================================================
    # MLS ERROR
    # =========================================================

    plt.figure(figsize=(7,6))

    plt.title(f"T{task_id} MLS error")

    plt.scatter(
        pts[:,0],
        pts[:,1],
        c=np.abs(u_mls - true_mls),
        cmap='inferno',
        s=20
    )

    plt.colorbar()

    plt.gca().set_aspect('equal')

    # =========================================================
    # MLS INTERPOLATION TO GRID
    # =========================================================

    xg, yg, U_mls_grid = solver_mls.mls_to_grid(u_mls)

    Xg, Yg = np.meshgrid(xg, yg)

    true_grid = solver_mls.true_sol(Xg, Yg)

    # =========================================================
    # MLS INTERPOLATED ERROR
    # =========================================================

    plt.figure(figsize=(7,6))

    plt.title(f"T{task_id} MLS interpolated error")

    plt.imshow(
        np.abs(U_mls_grid - true_grid),
        origin='lower',
        extent=[
            solver_mls.x_range[0],
            solver_mls.x_range[1],
            solver_mls.y_range[0],
            solver_mls.y_range[1]
        ]
    )

    plt.colorbar()

    # =========================================================
    # REGULAR GRID VISUALIZATION
    # =========================================================

    solver_regular = ELLIP_SOLVER(
        task_id,
        mls_path,
        x_steps_val,
        y_steps_val
    )

    solver_regular._generate_regular_cloud(
        nx=25,
        ny=25
    )

    pts_reg = solver_regular.points

    plt.figure(figsize=(7,7))

    plt.title("Regular distributed nodes")

    plt.scatter(
        pts_reg[:,0],
        pts_reg[:,1],
        s=10
    )

    plt.gca().set_aspect('equal')

    # =========================================================
    # CIRCLE CLOUD
    # =========================================================

    solver_circle = ELLIP_SOLVER(
        11,
        circle_path,
        x_steps_val,
        y_steps_val
    )

    solver_circle._generate_random_cloud(
        n_points=400
    )

    pts_circle = solver_circle.points

    plt.figure(figsize=(7,7))

    plt.title("Circular MLS cloud")

    plt.scatter(
        pts_circle[:,0],
        pts_circle[:,1],
        s=10
    )

    plt.gca().set_aspect('equal')

    # =========================================================
    # FD DERIVATIVES
    # =========================================================

    ux_fd, uy_fd = solver_fd.fd_first_derivatives(u_fd)

    uxx_fd, uyy_fd = solver_fd.fd_second_derivatives(u_fd)

    lapl_fd = solver_fd.fd_laplacian(u_fd)

    # =========================================================
    # MLS DERIVATIVES
    # =========================================================

    ux_mls, uy_mls = solver_mls.mls_first_derivatives(u_mls)

    uxx_mls, uyy_mls = solver_mls.mls_second_derivatives(u_mls)

    lapl_mls = solver_mls.mls_laplacian(u_mls)

    # =========================================================
    # COMPARISON LINE
    # =========================================================

    mid_j = solver_fd._ny // 2

    y0 = solver_fd._y_coords[mid_j]

    x_fd = solver_fd._x_coords

    # =========================================================
    # ANALYTICAL
    # =========================================================

    ux_true_line = np.array([
        solver_fd.true_dx(x, y0)
        for x in x_fd
    ])

    uxx_true_line = np.array([
        solver_fd.true_dxx(x, y0)
        for x in x_fd
    ])

    uyy_true_line = np.array([
        solver_fd.true_dyy(x, y0)
        for x in x_fd
    ])

    lapl_true_line = np.array([
        solver_fd.true_lapl(x, y0)
        for x in x_fd
    ])

    # =========================================================
    # FD LINES
    # =========================================================

    ux_fd_line = ux_fd[mid_j,:]

    uxx_fd_line = uxx_fd[mid_j,:]

    uyy_fd_line = uyy_fd[mid_j,:]

    lapl_fd_line = lapl_fd[mid_j,:]

    # =========================================================
    # MLS LINES
    # =========================================================

    mask = np.abs(pts[:,1] - y0) < 0.03

    x_mls = pts[mask,0]

    ux_mls_line = ux_mls[mask]

    uxx_mls_line = uxx_mls[mask]

    uyy_mls_line = uyy_mls[mask]

    lapl_mls_line = lapl_mls[mask]

    # sorting

    order = np.argsort(x_mls)

    x_mls = x_mls[order]

    ux_mls_line = ux_mls_line[order]

    uxx_mls_line = uxx_mls_line[order]

    uyy_mls_line = uyy_mls_line[order]

    lapl_mls_line = lapl_mls_line[order]

    # =========================================================
    # FIRST DERIVATIVE
    # =========================================================

    plt.figure(figsize=(10,6))

    plt.plot(
        x_fd,
        ux_true_line,
        linewidth=3,
        label='Analytical'
    )

    plt.plot(
        x_fd,
        ux_fd_line,
        '--',
        linewidth=2,
        label='FD'
    )

    plt.plot(
        x_mls,
        ux_mls_line,
        'o-',
        label='MLS'
    )

    plt.title("Comparison of first derivative du/dx")

    plt.xlabel("x")

    plt.ylabel("du/dx")

    plt.grid(True)

    plt.legend()

    # =========================================================
    # SECOND DERIVATIVE d²u/dx²
    # =========================================================

    plt.figure(figsize=(10,6))

    plt.plot(
        x_fd,
        uxx_true_line,
        linewidth=3,
        label='Analytical'
    )

    plt.plot(
        x_fd,
        uxx_fd_line,
        '--',
        linewidth=2,
        label='FD'
    )

    plt.plot(
        x_mls,
        uxx_mls_line,
        'o-',
        label='MLS'
    )

    plt.title("Comparison of second derivative d²u/dx²")

    plt.xlabel("x")

    plt.ylabel("d²u/dx²")

    plt.grid(True)

    plt.legend()

    # =========================================================
    # SECOND DERIVATIVE d²u/dy²
    # =========================================================

    plt.figure(figsize=(10,6))

    plt.plot(
        x_fd,
        uyy_true_line,
        linewidth=3,
        label='Analytical'
    )

    plt.plot(
        x_fd,
        uyy_fd_line,
        '--',
        linewidth=2,
        label='FD'
    )

    plt.plot(
        x_mls,
        uyy_mls_line,
        'o-',
        label='MLS'
    )

    plt.title("Comparison of second derivative d²u/dy²")

    plt.xlabel("x")

    plt.ylabel("d²u/dy²")

    plt.grid(True)

    plt.legend()

    # =========================================================
    # LAPLACIAN
    # =========================================================

    plt.figure(figsize=(10,6))

    plt.plot(
        x_fd,
        lapl_true_line,
        linewidth=3,
        label='Analytical'
    )

    plt.plot(
        x_fd,
        lapl_fd_line,
        '--',
        linewidth=2,
        label='FD'
    )

    plt.plot(
        x_mls,
        lapl_mls_line,
        'o-',
        label='MLS'
    )

    plt.title("Comparison of Laplacian")

    plt.xlabel("x")

    plt.ylabel("Δu")

    plt.grid(True)

    plt.legend()

    # =========================================================
    # BENCHMARK TABLE
    # =========================================================

    print("\n" + "="*80)
    print("NUMERICAL BENCHMARK")
    print("="*80)

    print(
        f"{'Method':<15}"
        f"{'Iterations':<15}"
        f"{'Error':<20}"
        f"{'Time(s)':<15}"
    )

    print("-"*80)

    print(
        f"{'FD-SOR':<15}"
        f"{it_fd:<15}"
        f"{err_fd:<20.3e}"
        f"{fd_time:<15.4f}"
    )

    print(
        f"{'MLS-SOR':<15}"
        f"{it_mls:<15}"
        f"{err_mls:<20.3e}"
        f"{mls_time:<15.4f}"
    )

        # =========================================================
    # TASK 11 : CIRCLE SOLVER
    # =========================================================

    print("\n" + "="*70)
    print("TASK 11 : MLS ON CIRCULAR DOMAIN")
    print("="*70)

    solver_circle = ELLIP_SOLVER(
        11,
        circle_path,
        x_steps_val,
        y_steps_val
    )

    start = time.perf_counter()

    it_circle, err_circle, u_circle = solver_circle.solve_mls(
        scheme_type=3,
        w=relaxation_param
    )

    circle_time = time.perf_counter() - start

    print(
        f"MLS circle : "
        f"iter={it_circle}, "
        f"err={err_circle:.2e}, "
        f"time={circle_time:.3f}s"
    )

    # =========================================================
    # CIRCLE DATA
    # =========================================================

    pts_circle = solver_circle.points

    true_circle = np.array([
        solver_circle.true_sol(x, y)
        for x, y in pts_circle
    ])

    # =========================================================
    # CIRCLE SOLUTION
    # =========================================================

    plt.figure(figsize=(7,7))

    plt.title("T11 meshfree solution")

    plt.scatter(
        pts_circle[:,0],
        pts_circle[:,1],
        c=u_circle,
        cmap='viridis',
        s=20
    )

    plt.colorbar(
        label='u(x,y)'
    )

    plt.gca().set_aspect('equal')

    # =========================================================
    # CIRCLE ERROR
    # =========================================================

    plt.figure(figsize=(7,7))

    plt.title("T11 meshfree error")

    plt.scatter(
        pts_circle[:,0],
        pts_circle[:,1],
        c=np.abs(u_circle - true_circle),
        cmap='inferno',
        s=20
    )

    plt.colorbar(
        label='|error|'
    )

    plt.gca().set_aspect('equal')

    # =========================================================
    # CIRCLE POINT DISTRIBUTION
    # =========================================================

    plt.figure(figsize=(7,7))

    plt.title("T11 circular cloud distribution")

    plt.scatter(
        pts_circle[:,0],
        pts_circle[:,1],
        c=np.arange(len(pts_circle)),
        cmap='plasma',
        s=15
    )

    plt.colorbar(
        label='Point index'
    )

    plt.gca().set_aspect('equal')

    # =========================================================
    # SHOW
    # =========================================================

    plt.show()