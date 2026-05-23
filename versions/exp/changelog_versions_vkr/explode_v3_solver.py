import os
import math
import numpy as np

try:
    from utils.visual import visualise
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

    def _get_neighbors(self, i, j, r=1):
        neigh = []
        for dj in range(-r, r+1):
            for di in range(-r, r+1):
                if di == 0 and dj == 0:
                    continue
                ii, jj = i + di, j + dj
                if 0 <= ii <= self._nx and 0 <= jj <= self._ny:
                    neigh.append((ii, jj))
        return neigh

    def _build_mls_operator(self, r=1, power=2):
        self._mls.clear()

        for j in range(1, self._ny):
            for i in range(1, self._nx):
                neigh = self._get_neighbors(i, j, r)

                x0, y0 = self._x_coords[i], self._y_coords[j]
                P, W = [], []

                for ii, jj in neigh:
                    dx = self._x_coords[ii] - x0
                    dy = self._y_coords[jj] - y0
                    P.append([dx, dy])
                    dist = np.hypot(dx, dy) + 1e-12
                    W.append(1.0 / dist**power)

                P = np.asarray(P)
                W = np.diag(W)

                A = P.T @ W @ P
                try:
                    C = np.linalg.inv(A) @ P.T @ W
                except np.linalg.LinAlgError:
                    continue

                self._mls[(i, j)] = {
                    'neigh': neigh,
                    'alpha': C[0],
                    'beta':  C[1]
                }


    def solve(
        self,
        scheme_type: int = 3,     # 1: Jacobi, 2: GS, 3: SOR
        use_mls: bool = True,
        eps: float = 1e-5,
        interpol: bool = True,
        w: float = 1.5
    ):
        self._cleanup_dir()

        # --- инициализация ---
        u = np.zeros((self._ny + 1, self._nx + 1))
        u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)

        if interpol:
            u = Approximator.interpolate_initial(u, self._nx, self._ny)

        # --- предобработка MLS ---
        if use_mls:
            self._build_mls_operator()

        u_prev = u.copy()
        cur_iter = 1
        end_crit = 1e9

        hx, hy = self._xd, self._yd
        hx2, hy2 = hx * hx, hy * hy
        denom = 2 / hx2 + 2 / hy2 - self.k_coeff

        # --- итерационный процесс ---
        while end_crit > eps and cur_iter < 5000:

            for j in range(1, self._ny):
                for i in range(1, self._nx):

                    # ---------- вычисление оператора ----------
                    if not use_mls:
                        # ===== СЕТОЧНЫЙ ОПЕРАТОР =====
                        if scheme_type == 1:  # Jacobi
                            ux = (u_prev[j, i+1] - u_prev[j, i-1]) / (2 * hx)
                            uy = (u_prev[j+1, i] - u_prev[j-1, i]) / (2 * hy)

                            lapl = (
                                (u_prev[j, i+1] + u_prev[j, i-1]) / hx2 +
                                (u_prev[j+1, i] + u_prev[j-1, i]) / hy2
                            )

                        else:  # GS / SOR
                            ux = (u_prev[j, i+1] - u[j, i-1]) / (2 * hx)
                            uy = (u_prev[j+1, i] - u[j-1, i]) / (2 * hy)

                            lapl = (
                                (u_prev[j, i+1] + u[j, i-1]) / hx2 +
                                (u_prev[j+1, i] + u[j-1, i]) / hy2
                            )

                    else:
                        # ===== MLS ОПЕРАТОР =====
                        data = self._mls[(i, j)]
                        u_c = u_prev[j, i]

                        ux = uy = lapl = 0.0

                        for a, b, (ii, jj) in zip(
                            data['alpha'],
                            data['beta'],
                            data['neigh']
                        ):
                            if scheme_type == 1:  # Jacobi
                                u_nb = u_prev[jj, ii]
                            else:  # GS / SOR
                                if (jj < j) or (jj == j and ii < i):
                                    u_nb = u[jj, ii]
                                else:
                                    u_nb = u_prev[jj, ii]

                            du = u_nb - u_c
                            ux   += a * du
                            uy   += b * du
                            lapl += du

                        # простая нормировка лапласиана
                        lapl /= (hx2 + hy2)

                    # ---------- итерационный шаг ----------
                    u_star = (lapl + self.a * ux + self.b * uy) / denom

                    if scheme_type == 1:            # Jacobi
                        u[j, i] = u_star
                    elif scheme_type == 2:          # Gauss–Seidel
                        u[j, i] = u_star
                    else:                           # SOR
                        u[j, i] = (1.0 - w) * u_prev[j, i] + w * u_star

            # --- пересчёт граничных условий ---
            u = Approximator.apply_boundary_conditions(u, self, hx, hy)

            # --- критерий остановки ---
            end_crit = np.max(np.abs(u - u_prev))

            if cur_iter % 50 == 0 or end_crit <= eps:
                self._post_solution(u, cur_iter)

            u_prev[:] = u
            cur_iter += 1

        print(
            f"Task {self.task_id}: завершено на итерации {cur_iter-1}, "
            f"||u(k)-u(k-1)|| = {end_crit:.6e}"
        )


# --- ОРИГИНАЛЬНЫЙ MAIN БЛОК ---
if __name__ == "__main__":
    data_folder = "results"
    DATA_PATH = os.path.join(os.path.split(os.path.realpath(__file__))[0], data_folder)
    
    path_mpi = os.path.join(DATA_PATH, 'mpi_np')
    path_zeidel = os.path.join(DATA_PATH, 'zeidel_np')
    path_relax = os.path.join(DATA_PATH, 'relax_np')
    
    os.makedirs(path_mpi, exist_ok=True)
    os.makedirs(path_zeidel, exist_ok=True)
    os.makedirs(path_relax, exist_ok=True)

    x_steps_val = 20
    y_steps_val = 20
    relaxation_param = 1.5

    # Выбран таск 7 согласно вашему оригинальному коду
    solver_mpi = ELLIP_SOLVER(task_id=7, saving_path=path_mpi, x_steps=x_steps_val, y_steps=y_steps_val)
    solver_zeidel = ELLIP_SOLVER(task_id=7, saving_path=path_zeidel, x_steps=x_steps_val, y_steps=y_steps_val)
    solver_relax = ELLIP_SOLVER(task_id=7, saving_path=path_relax, x_steps=x_steps_val, y_steps=y_steps_val)

    print("--- Решение методом МПИ (Jacobi) ---")
    solver_mpi.solve(scheme_type=1) 

    print("\n--- Решение методом Зейделя (Gauss-Seidel) ---")
    solver_zeidel.solve(scheme_type=2)

    print(f"\n--- Решение методом Верхней Релаксации (SOR, w={relaxation_param}) ---")
    solver_relax.solve(scheme_type=3, w=relaxation_param)
    
    visual_paths = {'МПИ': path_mpi, 'Зейдель': path_zeidel, 'SOR': path_relax}   

    for name, path in visual_paths.items():
        print(f"\nВизуализация для: {name}")
        visualise(path=path, title=name)