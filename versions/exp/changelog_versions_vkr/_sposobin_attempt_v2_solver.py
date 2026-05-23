import os
import math
import numpy as np

# Попробуем импортировать визуализацию, если она есть в вашей среде
try:
    from utils.visual import visualise
except ImportError:
    def visualise(path, title):
        print(f"Визуализация вызвана для {path} ({title}), но модуль visual не найден.")

# --- Класс условий задач (Наследование по ID) ---
class TaskConditions:
    def __init__(self, task_id):
        self.task_id = task_id
        # Типы: 1 - Дирихле, 2 - Нейман, 3 - Смешанные (u' - u = 0)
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
    # @staticmethod
    # def interpolate_initial(u, nx, ny):
    #     for j in range(1, ny):
    #         for i in range(1, nx):
    #             u_b = (u[0, 0]*(nx-i) + u[0, nx]*i) / nx
    #             u_t = (u[ny, 0]*(nx-i) + u[ny, nx]*i) / nx
    #             u[j, i] = (u_b*(ny-j) + u_t*j) / ny
    #     return u
    
    @staticmethod
    def interpolate_initial(u, nx, ny):
        """ Линейная интерполяция по формуле взвешенного среднего (Рис. 1) """
        for j in range(1, ny):
            for i in range(1, nx):
                # Формула (3.1.6): пропорционально расстоянию до границ
                u_x = (u[j, 0] * (nx - i) + u[j, nx] * i) / nx
                u_y = (u[0, i] * (ny - j) + u[ny, i] * j) / ny
                u[j, i] = (u_x + u_y) / 2
        return u
    
    @staticmethod
    def mnk_sposobin(u, i, j, hx, hy):
        """
        Аппроксимация производных в узле (j, i) методом МНК (Способин).
        В 2D случае используется 4 ближайших соседа.
        """
        # Координаты центрального узла (i - x, j - y)
        xi, yi = i * hx, j * hy
        phi_i = u[j, i]

        # Список соседей (индексы j, i)
        neighbors = [(j, i+1), (j, i-1), (j+1, i), (j-1, i)]
        
        sum_w_dx2 = 0
        sum_w_dxdy = 0
        sum_w_dy2 = 0
        sum_w_dx_dphi = 0
        sum_w_dy_dphi = 0

        for nj, ni in neighbors:
            # Смещение и разность значений
            dx = (ni - i) * hx
            dy = (nj - j) * hy
            d_phi = u[nj, ni] - phi_i
            
            # Вес по формуле: 1 / sqrt(dx^2 + dy^2)
            dist = math.sqrt(dx**2 + dy**2)
            if dist == 0: continue
            w = 1.0 / dist
            
            # Накопление сумм для матрицы 2x2
            sum_w_dx2 += w * dx**2
            sum_w_dxdy += w * dx * dy
            sum_w_dy2 += w * dy**2
            sum_w_dx_dphi += w * dx * d_phi
            sum_w_dy_dphi += w * dy * d_phi

        # Матрица системы A * X = B
        det = sum_w_dx2 * sum_w_dy2 - sum_w_dxdy**2
        
        if abs(det) < 1e-15:
            return 0.0, 0.0 # Вырожденный случай
            
        # Решение системы 2x2 через обратную матрицу
        # du/dx = alpha, du/dy = beta
        du_dx = (sum_w_dy2 * sum_w_dx_dphi - sum_w_dxdy * sum_w_dy_dphi) / det
        du_dy = (-sum_w_dxdy * sum_w_dx_dphi + sum_w_dx2 * sum_w_dy_dphi) / det
        
        return du_dx, du_dy

    @staticmethod
    def get_gradient(u, i, j, hx, hy, method='central'):
        if method == 'central':
            ux = (u[j, i+1] - u[j, i-1]) / (2 * hx)
            uy = (u[j+1, i] - u[j-1, i]) / (2 * hy)
            return ux, uy
            
        elif method == 'mnk_sposobin':
            # Метод Способина по 4-м или 8-ми соседям
            xi, yi = i * hx, j * hy
            phi_i = u[j, i]
            
            # Берем 8 соседей для точности МНК (включая диагонали)
            neighbors = [
                (j, i+1), (j, i-1), (j+1, i), (j-1, i),
                (j+1, i+1), (j+1, i-1), (j-1, i+1), (j-1, i-1)
            ]
            
            s_dx2, s_dxdy, s_dy2, s_dx_df, s_dy_df = 0, 0, 0, 0, 0
            
            for nj, ni in neighbors:
                dx = (ni - i) * hx
                dy = (nj - j) * hy
                w = 1.0 / math.sqrt(dx**2 + dy**2)
                df = u[nj, ni] - phi_i
                
                s_dx2 += w * dx**2
                s_dxdy += w * dx * dy
                s_dy2 += w * dy**2
                s_dx_df += w * dx * df
                s_dy_df += w * dy * df
            
            det = s_dx2 * s_dy2 - s_dxdy**2
            ux = (s_dy2 * s_dx_df - s_dxdy * s_dy_df) / det
            uy = (-s_dxdy * s_dx_df + s_dx2 * s_dy_df) / det
            return ux, uy


        elif method == 'wls_poly':
            # Метод взвешенных наименьших квадратов (WLS) с полиномом 1-го порядка
            xi, yi = i * hx, j * hy
            
            # Собираем облако соседей (8 точек вокруг)
            neighbors = [
                (j, i+1), (j, i-1), (j+1, i), (j-1, i),
                (j+1, i+1), (j+1, i-1), (j-1, i+1), (j-1, i-1)
            ]
            
            # Матрица P и вектор phi (включая центральный узел i)
            # Согласно тексту: центральный узел - индекс 0, соседи - 1..n
            nodes = [(j, i)] + neighbors
            n_total = len(nodes)
            
            P = np.zeros((n_total, 3)) # [1, x, y]
            phi = np.zeros(n_total)
            W = np.zeros((n_total, n_total))
            
            for k, (nj, ni) in enumerate(nodes):
                dx = (ni - i) * hx
                dy = (nj - j) * hy
                P[k] = [1, dx, dy] # Локальная система координат (x0=0, y0=0)
                phi[k] = u[nj, ni]
                
                if k == 0:
                    W[k, k] = 1.0 # Вес центрального узла w0 = 1
                else:
                    dist = np.sqrt(dx**2 + dy**2)
                    W[k, k] = 1.0 / (dist**2) # r=2 для эллиптических задач
            
            # Решение системы: a = (P^T * W * P)^-1 * P^T * W * phi
            try:
                PTW = P.T @ W
                A_mat = PTW @ P
                B_vec = PTW @ phi
                coeffs = np.linalg.solve(A_mat, B_vec)
                
                # coeffs[0] - это аппроксимированное значение u в узле
                # coeffs[1] - du/dx, coeffs[2] - du/dy
                return coeffs[1], coeffs[2]
            except np.linalg.LinAlgError:
                return 0.0, 0.0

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

    def solve(self, scheme_type: int = 3, eps: float = 1e-5, interpol: bool = True, w: float = 1.5):
        self._cleanup_dir()

        u = np.zeros((self._ny + 1, self._nx + 1))
        # Первичное наложение граничных условий
        u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)

        if interpol:
            u = Approximator.interpolate_initial(u, self._nx, self._ny)

        u_prev = u.copy()
        cur_iter = 1
        end_crit = 1e9

        hx, hy = self._xd, self._yd
        hx2, hy2 = self._xd**2, self._yd**2
        denom = 2/hx2 + 2/hy2 - self.k_coeff

        while end_crit > eps and cur_iter < 5000:
            # Внутренние узлы
            for j in range(1, self._ny):
                for i in range(1, self._nx):
                    if scheme_type == 1: # МПИ
                        # Центральные разности по u_prev
                        ux = (u_prev[j, i+1] - u_prev[j, i-1]) / (2 * hx)
                        uy = (u_prev[j+1, i] - u_prev[j-1, i]) / (2 * hy)
                        # Вторые производные по u_prev
                        lapl = (u_prev[j, i+1] + u_prev[j, i-1])/hx2 + (u_prev[j+1, i] + u_prev[j-1, i])/hy2
                        
                        u[j, i] = (lapl + self.a * ux + self.b * uy) / denom

                    else: # Зейдель (2) / SOR (3)
                        ux = (u_prev[j, i+1] - u[j, i-1]) / (2 * hx)
                        uy = (u_prev[j+1, i] - u[j-1, i]) / (2 * hy)
                        lapl = (u_prev[j, i+1] + u[j, i-1])/hx2 + (u_prev[j+1, i] + u[j-1, i])/hy2
                        
                        u_star = (lapl + self.a * ux + self.b * uy) / denom

                        param = w if scheme_type == 3 else 1.0
                        u[j, i] = (1.0 - param) * u_prev[j, i] + param * u_star

            # Пересчет границ (важно для 2 и 3 рода)
            u = Approximator.apply_boundary_conditions(u, self, self._xd, self._yd)

            # Критерий остановки — разность между итерациями
            end_crit = self._pogr_step(u, u_prev)
            
            # Запись данных (раз в 50 итераций или на последней)
            if cur_iter % 50 == 0 or end_crit <= eps:
                self._post_solution(u, cur_iter)

            u_prev = u.copy()
            cur_iter += 1

        print(f"Task {self.task_id}: Завершено на итерации {cur_iter-1}. Погрешность итераций: {end_crit:.6e}")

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