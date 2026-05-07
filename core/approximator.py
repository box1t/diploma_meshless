import numpy as np

# --- Класс аппроксимаций ---
class Approximator:
    def __init__(self, solver):

        self.solver = solver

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
    
    def detect_boundary(self, tol=1e-2):

        self.solver.boundary = []

        geometry = getattr(
            self.solver.task,
            "geometry",
            "square"
        )

        if geometry == "circle":

            R = self.solver.task.radius
            cx, cy = self.solver.task.center

            for k, (x, y) in enumerate(self.solver.points):

                r = np.sqrt((x - cx)**2 + (y - cy)**2)

                if abs(r - R) < tol:
                    self.solver.boundary.append(("circle", k))

        else:

            x_min, x_max = self.solver.task.x_range
            y_min, y_max = self.solver.task.y_range

            for k, (x, y) in enumerate(self.solver.points):

                if abs(x - x_min) < tol:
                    self.solver.boundary.append(('left', k))

                elif abs(x - x_max) < tol:
                    self.solver.boundary.append(('right', k))

                elif abs(y - y_min) < tol:
                    self.solver.boundary.append(('bottom', k))

                elif abs(y - y_max) < tol:
                    self.solver.boundary.append(('top', k))