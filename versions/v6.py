
import os
import math
import numpy as np

try:
    from versions.visual import visualise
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

        elif self.task_id == 11:
            # Тестовая задача для эксперимента с поворотом
            self.x_range, self.y_range = (0, 1), (0, 1)
            self.a, self.b, self.k_coeff = 0, 0, 2
            self.left = lambda y: np.exp(0) * np.sin(y)
            self.right = lambda y: np.exp(1) * np.sin(y)
            self.bottom = lambda x: 0 # sin(0) = 0
            self.top = lambda x: np.exp(x) * np.sin(1)
            self.true_sol = lambda x, y: np.exp(x) * np.sin(y)

class Approximator:
    @staticmethod
    def interpolate_initial(u, nx, ny):
        """ Линейная интерполяция по формуле взвешенного среднего """
        for j in range(1, ny):
            for i in range(1, nx):
                u_x = (u[j, 0] * (nx - i) + u[j, nx] * i) / nx
                u_y = (u[0, i] * (ny - j) + u[ny, i] * j) / ny
                u[j, i] = (u_x + u_y) / 2
        return u
    
    @staticmethod
    def apply_boundary_conditions(u, task, hx, hy):
        nx, ny = u.shape[1]-1, u.shape[0]-1
        
        # пределяем актуальные координаты границ
        if hasattr(task, '_x_coords_mesh'):
            # Координаты для левой/правой и верхней/нижней границ из меша
            x_left, y_left = task._x_coords_mesh[:, 0], task._y_coords_mesh[:, 0]
            x_right, y_right = task._x_coords_mesh[:, nx], task._y_coords_mesh[:, nx]
            x_bottom, y_bottom = task._x_coords_mesh[0, :], task._y_coords_mesh[0, :]
            x_top, y_top = task._x_coords_mesh[ny, :], task._y_coords_mesh[ny, :]
        else:
            # вариант для обычной прямой сетки
            x_pts = np.linspace(task.x_range[0], task.x_range[1], nx+1)
            y_pts = np.linspace(task.y_range[0], task.y_range[1], ny+1)

            x_left, y_left = task.x_range[0], y_pts
            x_right, y_right = task.x_range[1], y_pts
            x_bottom, y_bottom = x_pts, task.y_range[0]
            x_top, y_top = x_pts, task.y_range[1]

        if task.bc_types['left'] == 2: 
            u[:, 0] = u[:, 1] - hx * task.left(y_left)
        else: 
            u[:, 0] = task.true_sol(x_left, y_left)

        if task.bc_types['right'] == 2: 
            u[:, nx] = u[:, nx-1] + hx * task.right(y_right)
        elif task.bc_types['right'] == 3: 
            u[:, nx] = u[:, nx-1] / (1 - hx)
        else: 
            u[:, nx] = task.true_sol(x_right, y_right)

        if task.bc_types['bottom'] == 2: 
            u[0, :] = u[1, :] - hy * task.bottom(x_bottom)
        else: 
            u[0, :] = task.true_sol(x_bottom, y_bottom)

        if task.bc_types['top'] == 2: 
            u[ny, :] = u[ny-1, :] + hy * task.top(x_top)
        elif task.bc_types['top'] == 3: 
            u[ny, :] = u[ny-1, :] / (1 - hy)
        else: 
            u[ny, :] = task.true_sol(x_top, y_top)
        
        return u
        
    @staticmethod
    def rotate_area(x_mesh, y_mesh, angle_deg):
        """ Поворот двумерной сетки координат на заданный угол """
        theta = np.radians(angle_deg)
        c, s = np.cos(theta), np.sin(theta)
        R = np.array([[c, -s], [s, c]])
        
        X_rot = np.zeros_like(x_mesh)
        Y_rot = np.zeros_like(y_mesh)
        
        for j in range(x_mesh.shape[0]):
            for i in range(x_mesh.shape[1]):
                res = R @ np.array([x_mesh[j,i], y_mesh[j,i]])
                X_rot[j,i], Y_rot[j,i] = res[0], res[1]
        return X_rot, Y_rot

# --- Класс решателя ---
class ELLIP_SOLVER(TaskConditions):
    def __init__(self, task_id, saving_path, x_steps=10, y_steps=10, rotated_coords=None):
        super().__init__(task_id)

        self._path, self._nx, self._ny = saving_path, x_steps, y_steps
        self._xd = (self.x_range[1] - self.x_range[0]) / self._nx
        self._yd = (self.y_range[1] - self.y_range[0]) / self._ny

        if rotated_coords is not None:
            # Сетка с повернутыми внешними координатами
            self._x_coords_mesh, self._y_coords_mesh = rotated_coords
        else:
            # Стандартная сетка
            x = np.linspace(self.x_range[0], self.x_range[1], self._nx + 1)
            y = np.linspace(self.y_range[0], self.y_range[1], self._ny + 1)
            self._x_coords_mesh, self._y_coords_mesh = np.meshgrid(x, y)


        self._mls = {}   # (i,j) -> dict(neigh, alpha, beta, gamma)

    def _cleanup_dir(self):
        if not os.path.exists(self._path): os.makedirs(self._path, exist_ok=True)
        for f in os.listdir(self._path):
            if f.endswith('.txt'): os.remove(os.path.join(self._path, f))

    def _pogr_step(self, u: np.ndarray, ts: np.ndarray):
        """ Рассчитать максимальную абсолютную погрешность """
        return np.max(np.abs(u - ts))

    def _write_res(self, u: np.ndarray, ts: np.ndarray, iter: int, pogr: float):
        """ Запись результатов в файлы с использованием актуальной сетки """
        ind_path = os.path.join(self._path, f"{iter}.txt")
        with open(ind_path, "w") as f:
            f.write(f"{iter}\n")
            for j in range(self._ny + 1):
                for i in range(self._nx + 1):
                    # взяты координаты из меша, так как они могут быть повернуты
                    cur_x = self._x_coords_mesh[j, i]
                    cur_y = self._y_coords_mesh[j, i]
                    f.write(f"{cur_y} {cur_x} {u[j,i]} {ts[j,i]}\n")
        
        pogr_path = os.path.join(self._path, "p.txt")
        with open(pogr_path, "a") as f:
            f.write(f"{iter} {pogr}\n")

    def _post_solution(self, u: np.ndarray, iter: int):
        """ Действия после шага решения: вычисление точного решения и запись """
        cur_true = self.true_sol(self._x_coords_mesh, self._y_coords_mesh)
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
                neigh = self._get_neighbors(i, j, r)
                # Координата текущего узла берется из меша
                x0 = self._x_coords_mesh[j, i]
                y0 = self._y_coords_mesh[j, i]
                
                Ai = np.zeros((2, 2))
                coords_rel, weights = [], []

                for ii, jj in neigh:
                    dx = self._x_coords_mesh[jj, ii] - x0
                    dy = self._y_coords_mesh[jj, ii] - y0
                    dist = np.hypot(dx, dy)
                    w = 1.0 / (dist**power + 1e-12)
                    
                    Ai[0, 0] += w * dx * dx
                    Ai[0, 1] += w * dx * dy
                    Ai[1, 0] += w * dx * dy
                    Ai[1, 1] += w * dy * dy
                    coords_rel.append([dx, dy]); weights.append(w)

                evals, evecs = np.linalg.eigh(Ai)
                R = evecs 
                #R = np.eye(2)

                P_loc = []
                for dx, dy in coords_rel:
                    loc = R.T @ np.array([dx, dy])
                    dx_l, dy_l = loc[0], loc[1]
                    P_loc.append([dx_l, dy_l, 0.5*dx_l**2, dx_l*dy_l, 0.5*dy_l**2])

                P_loc = np.array(P_loc); W = np.diag(weights)
                try:
                    lhs = P_loc.T @ W @ P_loc + np.eye(5) * 1e-12
                    C_loc = np.linalg.inv(lhs) @ P_loc.T @ W
                except: continue

                w_ux_loc, w_uy_loc = C_loc[0], C_loc[1]
                w_lapl = C_loc[2] + C_loc[4]

                alpha = R[0,0]*w_ux_loc + R[0,1]*w_uy_loc
                beta  = R[1,0]*w_ux_loc + R[1,1]*w_uy_loc

                self._mls[(i, j)] = {
                    'neigh': neigh, 'alpha': alpha, 'beta': beta, 'gamma': w_lapl,
                    'sum_weights': (np.sum(w_lapl), np.sum(alpha), np.sum(beta))
                }


    def solve(
        self,
        scheme_type: int = 3,
        use_mls: bool = True,
        eps: float = 1e-5,
        interpol: bool = True,
        w: float = 1.5
    ):
        self._cleanup_dir()

        u = np.zeros((self._ny + 1, self._nx + 1))
        u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)
        if interpol: u = Approximator.interpolate_initial(u, self._nx, self._ny)

        if use_mls:
            self._build_mls_operator(r=2)

        u_prev = u.copy()
        cur_iter = 0
        end_crit = 1e9
        
        # Знаменатель для finife-difference (используется только если use_mls=False)
        hx, hy = self._xd, self._yd
        denom_fd = 2/hx**2 + 2/hy**2 - self.k_coeff

        while end_crit > eps and cur_iter < 5000:
            cur_iter += 1
            max_diff = 0.0

            for j in range(1, self._ny):
                for i in range(1, self._nx):

                    if not use_mls:
                        # Выбор соседних узлов в зависимости от схемы (Seidel берет новые)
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
                    if diff > max_diff: 
                        max_diff = diff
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
    data_folder = "results"
    DATA_PATH = os.path.join(os.path.split(os.path.realpath(__file__))[0], data_folder)

    # ПАРАМЕТРЫ ЭКСПЕРИМЕНТА
    nx, ny = 60, 10
    angle = 45.0 # Угол поворота всей области
    
    # 1. Создаем базовую сетку
    x = np.linspace(0, 1, nx + 1)
    y = np.linspace(0, 1, ny + 1)
    X, Y = np.meshgrid(x, y)
    
    # 2. Поворачиваем сетку
    X_rot, Y_rot = Approximator.rotate_area(X, Y, angle)

    noise_level = 0.005 
    X_rot += (np.random.rand(*X_rot.shape) - 0.5) * noise_level
    Y_rot += (np.random.rand(*Y_rot.shape) - 0.5) * noise_level

    # 3. Пути для сохранения
    path_normal = os.path.join(DATA_PATH, 'normal_grid')
    path_rotated = os.path.join(DATA_PATH, 'rotated_grid')
    
    # 4. Запуск на ОБЫЧНОЙ сетке
    print(f"--- Расчет на ОБЫЧНОЙ сетке (0 град) ---")
    solver_0 = ELLIP_SOLVER(task_id=11, saving_path=path_normal, x_steps=nx, y_steps=ny)
    solver_0.solve(use_mls=True, scheme_type=3, w=1.3)

    # 5. Запуск на ПОВЕРНУТОЙ сетке
    print(f"\n--- Расчет на ПОВЕРНУТОЙ сетке ({angle} град) ---")
    # Передаем повернутые координаты в конструктор
    solver_rot = ELLIP_SOLVER(task_id=11, saving_path=path_rotated, 
                              x_steps=nx, y_steps=ny, rotated_coords=(X_rot, Y_rot))
    solver_rot.solve(use_mls=True, scheme_type=3, w=1.3)

    print("\nЭКСПЕРИМЕНТ ЗАВЕРШЕН.")
    print("Сравните файлы p.txt в обеих папках. Ошибки должны быть идентичны.")
    
    path_mpi = os.path.join(DATA_PATH, 'mpi_np')
    path_zeidel = os.path.join(DATA_PATH, 'zeidel_np')
    path_relax = os.path.join(DATA_PATH, 'relax_np')
    
    os.makedirs(path_mpi, exist_ok=True)
    os.makedirs(path_zeidel, exist_ok=True)
    os.makedirs(path_relax, exist_ok=True)

    x_steps_val = 20
    y_steps_val = 20
    relaxation_param = 1.5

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
    
    import matplotlib.pyplot as plt

    def plot_grids(X_old, Y_old, X_new, Y_new):
        plt.figure(figsize=(12, 5))

        # Левый график: Стандартная сетка
        plt.subplot(1, 2, 1)
        plt.scatter(X_old, Y_old, s=10, c='blue', alpha=0.5)
        plt.title("Стандартная сетка (0°)")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.axis('equal')
        plt.grid(True)

        # Правый график: Повернутая сетка с шумом
        plt.subplot(1, 2, 2)
        plt.scatter(X_new, Y_new, s=10, c='red', alpha=0.5)
        plt.title("Повернутая сетка (45°) + Шум")
        plt.xlabel("X'")
        plt.ylabel("Y'")
        plt.axis('equal')
        plt.grid(True)

        plt.tight_layout()
        plt.show()

    # Вызов функции (вставь это в main после генерации X_rot, Y_rot)
    plot_grids(X, Y, X_rot, Y_rot)


