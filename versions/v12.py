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

    def _build_mls_operator(self, r=2, power=4): # r увеличили до 2 (нужно больше соседей для квадратичного базиса)
        self._mls.clear()
        
        # Для квадратичного базиса нужно минимум 6 точек (1+x+y+x^2+xy+y^2). 
        # r=1 (3x3=9 точек) может быть маловато на границах, лучше r=2.

        for j in range(1, self._ny):
            for i in range(1, self._nx):
                neigh = self._get_neighbors(i, j, r)
                # Если соседей слишком мало для квадратичной аппроксимации, берем больше
                if len(neigh) < 6:
                    neigh = self._get_neighbors(i, j, r + 1)

                x0, y0 = self._x_coords[i], self._y_coords[j]
                P, W = [], []
                
                # Базис: [dx, dy, 0.5*dx^2, dx*dy, 0.5*dy^2]
                # (Константу 1 и u_c мы исключаем, работая с разностями u_nb - u_c, 
                #  это эквивалентно требованию точного восстановления константы)

                for ii, jj in neigh:
                    dx = self._x_coords[ii] - x0
                    dy = self._y_coords[jj] - y0
                    
                    dist = np.hypot(dx, dy)
                    weight = 1.0 / (dist**power + 1e-12)
                    
                    # Формируем строку матрицы P для квадратичного базиса
                    # Коэффициенты при 0.5*dx^2 дадут сразу вторую производную
                    row = [dx, dy, 0.5 * dx**2, dx * dy, 0.5 * dy**2]
                    
                    P.append(row)
                    W.append(weight)

                P = np.array(P)
                W = np.diag(W)

                # MLS: C = (P.T * W * P)^(-1) * P.T * W
                # C будет матрицей 5 x N_neighbors
                try:
                    lhs = P.T @ W @ P
                    # Добавляем регуляризацию, чтобы избежать вырожденности
                    lhs += np.eye(lhs.shape[0]) * 1e-12 
                    C = np.linalg.inv(lhs) @ P.T @ W
                except np.linalg.LinAlgError:
                    print(f"Singular matrix at {i},{j}")
                    continue

                # C[0] -> вектор весов для dx (u_x)
                # C[1] -> вектор весов для dy (u_y)
                # C[2] -> вектор весов для 0.5*dx^2 (u_xx)
                # C[4] -> вектор весов для 0.5*dy^2 (u_yy)
                
                # Сохраняем веса. 
                # Для Лапласиана (u_xx + u_yy) просто складываем веса строк 2 и 4.
                alpha = C[0] # u_x
                beta  = C[1] # u_y
                gamma = C[2] + C[4] # u_xx + u_yy

                # ВАЖНО: Вычисляем "Sum of Weights" для диагонального элемента.
                # Уравнение: Sum(w_k * (u_k - u_c)) + k*u_c = 0
                # => Sum(w_k * u_k) - u_c * Sum(w_k) + k*u_c = 0
                # => u_c * (Sum(w_k) - k) = Sum(w_k * u_k)
                # Значит эффективный знаменатель: Sum(gamma) + a*Sum(alpha) + b*Sum(beta) - k
                
                sum_w_lapl = np.sum(gamma)
                sum_w_x = np.sum(alpha)
                sum_w_y = np.sum(beta)
                
                self._mls[(i, j)] = {
                    'neigh': neigh,
                    'alpha': alpha, # веса для Ux
                    'beta':  beta,  # веса для Uy
                    'gamma': gamma, # веса для Lapl
                    'sum_weights': (sum_w_lapl, sum_w_x, sum_w_y) # суммы весов
                }
    def _build_mls_matrix(self, r=2, power=4):
        N = (self._nx + 1) * (self._ny + 1)
        A = np.zeros((N, N))
        b = np.zeros(N)

        def idx(i, j):
            return j * (self._nx + 1) + i

        for j in range(self._ny + 1):
            for i in range(self._nx + 1):

                row = idx(i, j)

                # --- ГРАНИЦЫ ---
                if i == 0 or i == self._nx or j == 0 or j == self._ny:
                    x, y = self._x_coords[i], self._y_coords[j]

                    # Дирихле
                    if (
                        (i == 0 and self.bc_types['left'] == 1) or
                        (i == self._nx and self.bc_types['right'] == 1) or
                        (j == 0 and self.bc_types['bottom'] == 1) or
                        (j == self._ny and self.bc_types['top'] == 1)
                    ):
                        A[row, row] = 1.0

                        if i == 0:
                            b[row] = self.left(y)
                        elif i == self._nx:
                            b[row] = self.right(y)
                        elif j == 0:
                            b[row] = self.bottom(x)
                        else:
                            b[row] = self.top(x)

                        continue

                # --- ВНУТРЕННИЕ УЗЛЫ ---
                neigh = self._get_neighbors(i, j, r)
                x0, y0 = self._x_coords[i], self._y_coords[j]

                P, W = [], []

                for ii, jj in neigh:
                    dx = self._x_coords[ii] - x0
                    dy = self._y_coords[jj] - y0
                    dist = np.hypot(dx, dy)

                    w = 1.0 / (dist**power + 1e-12)

                    # ПРАВИЛЬНЫЙ БАЗИС (с константой!)
                    P.append([1, dx, dy, dx*dx, dx*dy, dy*dy])
                    W.append(w)

                P = np.array(P)
                W = np.diag(W)

                try:
                    C = np.linalg.inv(P.T @ W @ P + 1e-12*np.eye(6)) @ P.T @ W
                except np.linalg.LinAlgError:
                    continue

                # производные
                alpha = C[1]
                beta  = C[2]
                gamma = C[3] + C[5]

                # 🔥 НОРМИРОВКА (критично!)
                alpha -= np.sum(alpha)/len(alpha)
                beta  -= np.sum(beta)/len(beta)
                gamma -= np.sum(gamma)/len(gamma)

                weights = gamma + self.a * alpha + self.b * beta

                sum_w = np.sum(weights)

                # диагональ
                A[row, row] = self.k_coeff - sum_w

                # соседи
                for k, (ii, jj) in enumerate(neigh):
                    col = idx(ii, jj)
                    A[row, col] = weights[k]

        return A, b

    def solve_mls(self):
        A, b = self._build_mls_matrix()

        print("Собрана матрица MLS")

        # Можно любой метод:

        # 1️⃣ Прямой
        u_vec = np.linalg.solve(A, b)

        # 2️⃣ Или итерационный:
        # u_vec = self._gauss_seidel(A, b)

        u = u_vec.reshape((self._ny + 1, self._nx + 1))

        return u

    def _gauss_seidel(self, A, b, max_iter=5000, eps=1e-6):
        x = np.zeros_like(b)

        for it in range(max_iter):
            x_new = x.copy()

            for i in range(len(b)):
                s1 = np.dot(A[i, :i], x_new[:i])
                s2 = np.dot(A[i, i+1:], x[i+1:])
                x_new[i] = (b[i] - s1 - s2) / A[i,i]

            if np.linalg.norm(x_new - x) < eps:
                print(f"Сошлось за {it}")
                break

            x = x_new

        return x

    def solve(
        self,
        scheme_type: int = 3,
        use_mls: bool = False,
        eps: float = 1e-5,
        interpol: bool = True,
        w: float = 1.5 # Для начала лучше w=1.0 (Зейдель), 1.5 может быть много для MLS
    ):
        self._cleanup_dir()

        u = np.zeros((self._ny + 1, self._nx + 1))
        u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)
        if interpol: u = Approximator.interpolate_initial(u, self._nx, self._ny)

        if use_mls:
            self._build_mls_operator(r=2) # r=2 обязательно

        u_prev = u.copy()
        cur_iter = 0
        end_crit = 1e9
        
        # Знаменатель для FD (используется только если use_mls=False)
        hx, hy = self._xd, self._yd
        denom_fd = 2/hx**2 + 2/hy**2 - self.k_coeff

        while end_crit > eps and cur_iter < 5000:
            cur_iter += 1
            max_diff = 0.0

            for j in range(1, self._ny):
                for i in range(1, self._nx):

                    if not use_mls:
                        # --- СТАНДАРТНЫЙ FD (работает стабильно) ---
                        # Выбираем соседей в зависимости от схемы (Seidel берет новые)
                        ul = u[j, i-1] if scheme_type > 1 else u_prev[j, i-1]
                        ub = u[j-1, i] if scheme_type > 1 else u_prev[j-1, i]
                        ur = u_prev[j, i+1]
                        ut = u_prev[j+1, i]

                        lapl = (ul + ur - 2*u_prev[j,i])/hx**2 + (ub + ut - 2*u_prev[j,i])/hy**2
                        ux = (ur - ul)/(2*hx)
                        uy = (ut - ub)/(2*hy)
                        
                        # Выражаем u_new из уравнения: Lapl + a*Ux + ... = 0
                        # u_new = (Sum_Neigh + ...) / denom
                        rhs = (ul + ur)/hx**2 + (ub + ut)/hy**2 + self.a*(ur-ul)/(2*hx) + self.b*(ut-ub)/(2*hy)
                        u_star = rhs / denom_fd

                    else:
                        # --- ИСПРАВЛЕННЫЙ MLS ---
                        data = self._mls[(i, j)]
                        
                        # Мы решаем уравнение: u_xx + u_yy + a*u_x + b*u_y + k*u = 0
                        # Аппроксимация: L(u) = Sum( coeff_k * (u_k - u_c) )
                        # Это можно переписать как: u_c * (-Sum(coeff)) + Sum(coeff * u_k)
                        
                        sum_weights_lapl = 0.0
                        sum_weights_x = 0.0
                        sum_weights_y = 0.0
                        
                        rhs_acc = 0.0

                        # Проход по соседям
                        for k, (ii, jj) in enumerate(data['neigh']):
                            # Выбор значения (Seidel vs Jacobi)
                            if scheme_type > 1 and ((jj < j) or (jj == j and ii < i)):
                                u_val = u[jj, ii] # Новое значение
                            else:
                                u_val = u_prev[jj, ii] # Старое значение
                            
                            g = data['gamma'][k]
                            a_w = data['alpha'][k]
                            b_w = data['beta'][k]

                            # Накапливаем сумму весов (это пойдет в знаменатель)
                            sum_weights_lapl += g
                            sum_weights_x    += a_w
                            sum_weights_y    += b_w
                            
                            # Накапливаем правую часть: Sum(weights * u_neighbor)
                            rhs_acc += (g + self.a * a_w + self.b * b_w) * u_val

                        # Эффективный знаменатель для u_center
                        # Из уравнения: Sum(w*(u_nb - u_c)) + k*u_c = 0
                        # => Sum(w*u_nb) - u_c*Sum(w) + k*u_c = 0
                        # => u_c * (Sum(w) - k) = Sum(w*u_nb)
                        
                        effective_denom = (sum_weights_lapl + self.a * sum_weights_x + self.b * sum_weights_y) - self.k_coeff
                        
                        if abs(effective_denom) < 1e-12: effective_denom = 1e-12
                        u_star = rhs_acc / effective_denom

                    # Релаксация
                    if scheme_type == 3: # SOR
                        u_new = (1 - w) * u_prev[j, i] + w * u_star
                    else:
                        u_new = u_star

                    diff = abs(u_new - u_prev[j, i])
                    if diff > max_diff: max_diff = diff
                    u[j, i] = u_new

            u = Approximator.apply_boundary_conditions(u, self, hx, hy)
            
            end_crit = max_diff
            if np.isnan(end_crit) or end_crit > 1e10:
                print(f"Разрыв решения на итерации {cur_iter}!")
                break
            
            if cur_iter % 5 == 0:
                self._post_solution(u, cur_iter)

            u_prev[:] = u
        
        print(f"Задача {self.task_id}: завершено итераций {cur_iter}, ошибка {end_crit:.2e}")
        return u


if __name__ == "__main__":
    import os
    import numpy as np

    data_folder = "results"
    DATA_PATH = os.path.join(os.path.split(os.path.realpath(__file__))[0], data_folder)
    
    path_mpi    = os.path.join(DATA_PATH, 'mpi_np')
    path_zeidel = os.path.join(DATA_PATH, 'zeidel_np')
    path_relax  = os.path.join(DATA_PATH, 'relax_np')
    path_mls    = os.path.join(DATA_PATH, 'mls_np')  # 🔥 новый путь
    
    os.makedirs(path_mpi, exist_ok=True)
    os.makedirs(path_zeidel, exist_ok=True)
    os.makedirs(path_relax, exist_ok=True)
    os.makedirs(path_mls, exist_ok=True)

    x_steps_val = 20
    y_steps_val = 20
    relaxation_param = 1.5

    task_id = 7

    # =========================
    # 🔹 FD РЕШАТЕЛИ
    # =========================

    solver_mpi = ELLIP_SOLVER(task_id=task_id, saving_path=path_mpi, x_steps=x_steps_val, y_steps=y_steps_val)
    solver_zeidel = ELLIP_SOLVER(task_id=task_id, saving_path=path_zeidel, x_steps=x_steps_val, y_steps=y_steps_val)
    solver_relax = ELLIP_SOLVER(task_id=task_id, saving_path=path_relax, x_steps=x_steps_val, y_steps=y_steps_val)

    print("--- Решение методом МПИ (Jacobi) ---")
    u_mpi = solver_mpi.solve(scheme_type=1)

    print("\n--- Решение методом Зейделя (Gauss-Seidel) ---")
    u_zeidel = solver_zeidel.solve(scheme_type=2)

    print(f"\n--- Решение методом Верхней Релаксации (SOR, w={relaxation_param}) ---")
    u_relax = solver_relax.solve(scheme_type=3, w=relaxation_param)

    # =========================
    # 🔹 MLS (ЧИСТЫЙ)
    # =========================

    print("\n--- Решение методом MLS (матрица A) ---")
    solver_mls = ELLIP_SOLVER(task_id=task_id, saving_path=path_mls, x_steps=x_steps_val, y_steps=y_steps_val)

    u_mls = solver_mls.solve_mls()

    # --- считаем точное решение ---
    X, Y = np.meshgrid(solver_mls._x_coords, solver_mls._y_coords)
    u_true = solver_mls.true_sol(X, Y)

    error_mls = np.max(np.abs(u_mls - u_true))
    print(f"MLS ошибка: {error_mls:.3e}")

    # --- сохраняем MLS в том же формате ---
    solver_mls._cleanup_dir()

    for j in range(y_steps_val + 1):
        for i in range(x_steps_val + 1):
            pass  # просто чтобы стиль совпадал

    out_file = os.path.join(path_mls, "0.txt")
    with open(out_file, "w") as f:
        f.write("0\n")
        for j in range(y_steps_val + 1):
            for i in range(x_steps_val + 1):
                f.write(f"{solver_mls._y_coords[j]} {solver_mls._x_coords[i]} {u_mls[j,i]} {u_true[j,i]}\n")

    # =========================
    # 🔹 ВИЗУАЛИЗАЦИЯ
    # =========================

    visual_paths = {
        'МПИ': path_mpi,
        'Зейдель': path_zeidel,
        'SOR': path_relax,
        'MLS': path_mls   # 🔥 добавили
    }

    for name, path in visual_paths.items():
        print(f"\nВизуализация для: {name}")
        visualise(path=path, title=name)