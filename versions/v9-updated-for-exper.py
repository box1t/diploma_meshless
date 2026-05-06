
import os
import math
import numpy as np

try:
    from versions.visual import visualise_final, visualise_convergence_all, plot_randomized_cloud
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

    def _build_mls_operator(self, r=2, power=4):
        self._mls.clear()
        
        for j in range(1, self._ny):
            for i in range(1, self._nx):
                # Для квадратичного базиса нужно минимум 6-9 соседей
                neigh = self._get_neighbors(i, j, r)
                if len(neigh) < 9:
                    neigh = self._get_neighbors(i, j, r + 1)

                x0, y0 = self._x_coords[i], self._y_coords[j]
                
                # 1. Формирование матрицы моментов Ai (согласно [cite: 188, 194])
                Ai = np.zeros((2, 2))
                coords_rel = []
                weights = []

                for ii, jj in neigh:
                    dx = self._x_coords[ii] - x0
                    dy = self._y_coords[jj] - y0
                    dist = np.hypot(dx, dy)
                    
                    # Вес согласно формуле (7) из статьи 
                    w = 1.0 / (dist**power + 1e-12)
                    
                    Ai[0, 0] += w * dx * dx
                    Ai[0, 1] += w * dx * dy
                    Ai[1, 0] += w * dx * dy
                    Ai[1, 1] += w * dy * dy
                    
                    coords_rel.append([dx, dy])
                    weights.append(w)

                # 2. Поиск собственных векторов для базиса C' 
                evals, evecs = np.linalg.eigh(Ai)
                # Матрица поворота R (столбцы - собственные векторы)
                R = evecs 

                # 3. Переход в локальную систему координат [cite: 216]
                P_loc = []
                for dx, dy in coords_rel:
                    # Проецирование на новые оси: loc = R^T * glob
                    loc = R.T @ np.array([dx, dy])
                    dx_l, dy_l = loc[0], loc[1]
                    
                    # Квадратичный базис в локальных координатах
                    P_loc.append([dx_l, dy_l, 0.5*dx_l**2, dx_l*dy_l, 0.5*dy_l**2])

                P_loc = np.array(P_loc)
                W = np.diag(weights)

                # 4. Решение МНК в локальной системе координат [cite: 171, 172]
                try:
                    lhs = P_loc.T @ W @ P_loc
                    lhs += np.eye(5) * 1e-12 
                    C_loc = np.linalg.inv(lhs) @ P_loc.T @ W
                except np.linalg.LinAlgError:
                    continue

                # Извлекаем веса для локальных производных
                w_ux_loc = C_loc[0]  # для du/dx'
                w_uy_loc = C_loc[1]  # для du/dy'
                w_lapl   = C_loc[2] + C_loc[4] # Лапласиан (инвариант)

                # 5. Обратное преобразование градиента в систему C [cite: 214, 255]
                # glob_grad = R * loc_grad
                alpha = R[0, 0] * w_ux_loc + R[0, 1] * w_uy_loc
                beta  = R[1, 0] * w_ux_loc + R[1, 1] * w_uy_loc

                self._mls[(i, j)] = {
                    'neigh': neigh,
                    'alpha': alpha,
                    'beta':  beta,
                    'gamma': w_lapl,
                    'sum_weights': (np.sum(w_lapl), np.sum(alpha), np.sum(beta))
                }

    def _post_solution_dual(self, u_fd, u_mls, iter):
        X, Y = np.meshgrid(self._x_coords, self._y_coords)
        true = self.true_sol(X, Y)

        ind_path = os.path.join(self._path, f"{iter}.txt")
        with open(ind_path, "w") as f:
            f.write(f"{iter}\n")
            for j in range(self._ny + 1):
                for i in range(self._nx + 1):
                    f.write(f"{self._y_coords[j]} {self._x_coords[i]} "
                            f"{u_fd[j,i]} {u_mls[j,i]} {true[j,i]}\n")

        pogr_fd = np.max(np.abs(u_fd - true))
        pogr_mls = np.max(np.abs(u_mls - true))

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

    def solve_mls(self, scheme_type=3, eps=1e-5, w=1.2, interpol=True, save_every=50):

        # --- подготовка ---
        self._cleanup_dir()
        pogr_path = os.path.join(self._path, "p.txt")
        if os.path.exists(pogr_path):
            os.remove(pogr_path)

        u = np.zeros((self._ny + 1, self._nx + 1))
        u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)

        if interpol:
            u = Approximator.interpolate_initial(u, self._nx, self._ny)

        self._build_mls_operator(r=2)

        u_prev = u.copy()

        cur_iter = 0
        end = 1e9

        X, Y = np.meshgrid(self._x_coords, self._y_coords)
        true = self.true_sol(X, Y)

        while end > eps and cur_iter < 5000:
            cur_iter += 1
            max_diff = 0.0

            for j in range(1, self._ny):
                for i in range(1, self._nx):

                    if (i, j) not in self._mls:
                        continue

                    data = self._mls[(i, j)]

                    sum_lapl = 0.0
                    sum_x = 0.0
                    sum_y = 0.0
                    rhs_acc = 0.0

                    for k, (ii, jj) in enumerate(data['neigh']):
                        u_val = u[jj, ii] if (scheme_type > 1 and ((jj < j) or (jj == j and ii < i))) else u_prev[jj, ii]

                        g = data['gamma'][k]
                        a_w = data['alpha'][k]
                        b_w = data['beta'][k]

                        sum_lapl += g
                        sum_x += a_w
                        sum_y += b_w
                        rhs_acc += (g + self.a*a_w + self.b*b_w) * u_val

                    denom = (sum_lapl + self.a*sum_x + self.b*sum_y) - self.k_coeff
                    denom = denom if abs(denom) > 1e-12 else 1e-12

                    u_star = rhs_acc / denom
                    u_new = (1 - w) * u_prev[j, i] + w * u_star if scheme_type == 3 else u_star

                    diff = abs(u_new - u_prev[j, i])
                    max_diff = max(max_diff, diff)

                    u[j, i] = u_new

            u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)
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

if __name__ == "__main__":
    data_folder = "results"
    DATA_PATH = os.path.join(os.path.split(os.path.realpath(__file__))[0], data_folder)

    x_steps_val = 20
    y_steps_val = 20
    relaxation_param = 1.5

    # =========================
    # ПАПКИ
    # =========================
    paths = {
        "FD Jacobi": os.path.join(DATA_PATH, "fd_jacobi"),
        "FD GS": os.path.join(DATA_PATH, "fd_gs"),
        "FD SOR": os.path.join(DATA_PATH, "fd_sor"),
        "MLS Jacobi": os.path.join(DATA_PATH, "mls_jacobi"),
        "MLS GS": os.path.join(DATA_PATH, "mls_gs"),
        "MLS SOR": os.path.join(DATA_PATH, "mls_sor"),
    }

    for p in paths.values():
        os.makedirs(p, exist_ok=True)

    results = []

    task_id = 7

    # =========================
    # Jacobi
    # =========================
    print("\n--- Jacobi (МПИ) ---")

    solver_fd_j = ELLIP_SOLVER(task_id, paths["FD Jacobi"], x_steps_val, y_steps_val)
    solver_mls_j = ELLIP_SOLVER(task_id, paths["MLS Jacobi"], x_steps_val, y_steps_val)

    it_fd_j, err_fd_j, _ = solver_fd_j.solve_fd(scheme_type=1)
    it_mls_j, err_mls_j, _ = solver_mls_j.solve_mls(scheme_type=1)

    print(f"FD (Jacobi): итерации={it_fd_j}, ошибка={err_fd_j:.2e}")
    print(f"MLS (Jacobi): итерации={it_mls_j}, ошибка={err_mls_j:.2e}")

    results.append(("FD (Jacobi)", it_fd_j, err_fd_j))
    results.append(("MLS (Jacobi)", it_mls_j, err_mls_j))

    # =========================
    # Gauss-Seidel
    # =========================
    print("\n--- Gauss-Seidel ---")

    solver_fd_gs = ELLIP_SOLVER(task_id, paths["FD GS"], x_steps_val, y_steps_val)
    solver_mls_gs = ELLIP_SOLVER(task_id, paths["MLS GS"], x_steps_val, y_steps_val)

    it_fd_gs, err_fd_gs, _ = solver_fd_gs.solve_fd(scheme_type=2)
    it_mls_gs, err_mls_gs, _ = solver_mls_gs.solve_mls(scheme_type=2)

    print(f"FD (GS): итерации={it_fd_gs}, ошибка={err_fd_gs:.2e}")
    print(f"MLS (GS): итерации={it_mls_gs}, ошибка={err_mls_gs:.2e}")

    results.append(("FD (GS)", it_fd_gs, err_fd_gs))
    results.append(("MLS (GS)", it_mls_gs, err_mls_gs))

    # =========================
    # SOR
    # =========================
    print(f"\n--- SOR (w={relaxation_param}) ---")

    solver_fd_sor = ELLIP_SOLVER(task_id, paths["FD SOR"], x_steps_val, y_steps_val)
    solver_mls_sor = ELLIP_SOLVER(task_id, paths["MLS SOR"], x_steps_val, y_steps_val)

    it_fd_sor, err_fd_sor, u_fd = solver_fd_sor.solve_fd(scheme_type=3, w=relaxation_param)
    it_mls_sor, err_mls_sor, u_mls = solver_mls_sor.solve_mls(scheme_type=3, w=relaxation_param)

    print(f"FD (SOR): итерации={it_fd_sor}, ошибка={err_fd_sor:.2e}")
    print(f"MLS (SOR): итерации={it_mls_sor}, ошибка={err_mls_sor:.2e}")

    results.append(("FD (SOR)", it_fd_sor, err_fd_sor))
    results.append(("MLS (SOR)", it_mls_sor, err_mls_sor))

    # =========================
    # ТОЛЬКО ОШИБКИ 
    # =========================
    print("\n=== Error visualization ===")

    X, Y = np.meshgrid(solver_fd_sor._x_coords, solver_fd_sor._y_coords)
    true = solver_fd_sor.true_sol(X, Y)

    fd_error = np.abs(u_fd - true)
    mls_error = np.abs(u_mls - true)

    plot_randomized_cloud(
        solver_fd_sor._x_coords,
        solver_fd_sor._y_coords,
        fd_error,
        jitter=0.8,
        title="FD error"
    )

    plot_randomized_cloud(
        solver_mls_sor._x_coords,
        solver_mls_sor._y_coords,
        mls_error,
        jitter=0.8,
        title="MLS error"
    )

    # =========================
    # стандартные визуализации (оставим)
    # =========================
    print("\n=== Финальная визуализация ===")

    methods = [
        ("Jacobi", "FD Jacobi", "MLS Jacobi"),
        ("Gauss-Seidel", "FD GS", "MLS GS"),
        ("SOR", "FD SOR", "MLS SOR"),
    ]

    for name, fd_key, mls_key in methods:
        visualise_final(
            paths[fd_key],
            paths[mls_key],
            title=f"{name}: FD vs MLS"
        )

    print("\n=== Общая сходимость ===")

    visualise_convergence_all(paths)

    # =========================
    # таблица
    # =========================
    print("\n" + "="*50)
    print("СРАВНИТЕЛЬНАЯ ТАБЛИЦА")
    print("="*50)
    print(f"{'Метод':20} | {'Итерации':10} | {'Ошибка'}")
    print("-"*50)

    for name, iters, err in results:
        print(f"{name:20} | {iters:<10} | {err:.2e}")