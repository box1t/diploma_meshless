import os
import numpy as np

class ResultHandler:
    def __init__(self, path):

        self.path = path

    def cleanup_dir(self):
        if not os.path.exists(self.path): os.makedirs(self.path, exist_ok=True)
        for f in os.listdir(self.path):
            if f.endswith('.txt'): os.remove(os.path.join(self.path, f))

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

    def _post_solution_dual(self, u_fd, u_meshfree, iter):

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
            # meshfree (облако)
            # =========================
            true_meshfree = np.array([
                self.true_sol(x, y)
                for x, y in self.points
            ])

            for k in range(self.n_points):
                x, y = self.points[k]
                f.write(f"meshfree {y} {x} {u_meshfree[k]} {true_meshfree[k]}\n")

        # =========================
        # ошибки
        # =========================
        pogr_fd = np.max(np.abs(u_fd - true_fd))
        pogr_meshfree = np.max(np.abs(u_meshfree - true_meshfree))

        with open(os.path.join(self._path, "p.txt"), "a") as f:
            f.write(f"{iter} {pogr_fd} {pogr_meshfree}\n")
