import numpy as np
import matplotlib.pyplot as plt

# =========================
# TASK CONDITIONS
# =========================
class TaskConditions:
    def __init__(self, task_id):
        self.task_id = task_id
        self.bc_types = {'left': 1, 'right': 1, 'bottom': 1, 'top': 1}
        self.x_range, self.y_range = (0, 1), (0, 1)
        self.a, self.b, self.k_coeff = 0, 0, 0
        self.setup_task()

    def setup_task(self):
        if self.task_id == 7:
            self.x_range, self.y_range, self.k_coeff = (0, np.pi/2), (0, np.pi/2), 2
            self.left, self.right = lambda y: np.cos(y), lambda y: 0
            self.bottom, self.top = lambda x: np.cos(x), lambda x: 0
            self.true_sol = lambda x, y: np.cos(x)*np.cos(y)

# =========================
# POINT CLOUD
# =========================
def generate_points(N, x_range, y_range):
    x = np.random.uniform(*x_range, N)
    y = np.random.uniform(*y_range, N)
    return np.column_stack((x, y))

def add_boundary(points, n, x_range, y_range):
    xb = np.linspace(*x_range, n)
    yb = np.linspace(*y_range, n)

    boundary = []

    for x in xb:
        boundary.append([x, y_range[0]])
        boundary.append([x, y_range[1]])
    for y in yb:
        boundary.append([x_range[0], y])
        boundary.append([x_range[1], y])

    return np.vstack([points, np.array(boundary)])

# =========================
# GEOMETRY
# =========================
def classify_point(x, y, task, eps=1e-3):
    x0, x1 = task.x_range
    y0, y1 = task.y_range

    if abs(x - x0) < eps: return 'left'
    if abs(x - x1) < eps: return 'right'
    if abs(y - y0) < eps: return 'bottom'
    if abs(y - y1) < eps: return 'top'

    return 'inner'

# =========================
# NEIGHBORS
# =========================
def find_neighbors_adaptive(points, i, k_min):
    d = np.linalg.norm(points - points[i], axis=1)
    idx = np.argsort(d)[1:]  # remove itself
    return idx[:k_min]

def angular_filter(points, i, neigh, n_sectors=8):
    x0, y0 = points[i]

    data = []
    for j in neigh:
        dx = points[j][0] - x0
        dy = points[j][1] - y0
        angle = np.arctan2(dy, dx)
        dist = np.hypot(dx, dy)
        data.append((j, angle, dist))

    data.sort(key=lambda x: x[1])

    sector_size = 2*np.pi / n_sectors
    selected = []

    for s in range(n_sectors):
        a_min = -np.pi + s*sector_size
        a_max = a_min + sector_size

        candidates = [(j, d) for j, ang, d in data if a_min <= ang < a_max]

        if candidates:
            selected.append(min(candidates, key=lambda x: x[1])[0])

    return np.array(selected)

# =========================
# MLS
# =========================
def build_mls(points, power=4):

    N = len(points)
    mls = {}

    for i in range(N):

        for k in [10, 15, 20, 30, 40]:

            neigh = find_neighbors_adaptive(points, i, k)

            if len(neigh) < 6:
                continue

            neigh = angular_filter(points, i, neigh)

            if len(neigh) < 6:
                continue

            x0, y0 = points[i]

            coords = []
            weights = []

            for j in neigh:
                dx = points[j][0] - x0
                dy = points[j][1] - y0
                dist = np.hypot(dx, dy)

                w = 1.0 / (dist**power + 1e-12)

                coords.append([dx, dy])
                weights.append(w)

            coords = np.array(coords)
            W = np.diag(weights)

            P = np.array([
                [dx, dy, 0.5*dx**2, dx*dy, 0.5*dy**2]
                for dx, dy in coords
            ])

            M = P.T @ W @ P
            cond = np.linalg.cond(M)

            if cond > 1e8:
                continue

            try:
                C = np.linalg.inv(M + 1e-12*np.eye(5)) @ P.T @ W
            except:
                continue

            mls[i] = {
                'neigh': neigh,
                'alpha': C[0],
                'beta':  C[1],
                'gamma': C[2] + C[4]
            }

            break

    return mls

# =========================
# SYSTEM
# =========================
def build_system(points, mls, task):

    N = len(points)
    A = np.zeros((N, N))
    b = np.zeros(N)

    for i in range(N):
        x, y = points[i]
        side = classify_point(x, y, task)

        if side == 'inner':

            if i not in mls:
                A[i, i] = 1
                continue

            data = mls[i]

            for k, j in enumerate(data['neigh']):
                w = data['gamma'][k] + task.a*data['alpha'][k] + task.b*data['beta'][k]
                A[i, j] += w
                A[i, i] -= w

            A[i, i] += task.k_coeff

        else:
            g = getattr(task, side)
            val = g(y if side in ['left','right'] else x)

            A[i, i] = 1
            b[i] = val

    return A, b

# =========================
# MAIN
# =========================
np.random.seed(0)

task = TaskConditions(task_id=7)

points = generate_points(400, task.x_range, task.y_range)
points = add_boundary(points, 40, task.x_range, task.y_range)

mls = build_mls(points)

print("Valid MLS nodes:", len(mls))

A, b = build_system(points, mls, task)

u = np.linalg.solve(A, b)

true_vals = np.array([task.true_sol(x,y) for x,y in points])
error = np.abs(u - true_vals)

print("Max error:", np.max(error))

# =========================
# PLOT
# =========================
def plot_error_heatmap(points, u, task):

    x = points[:, 0]
    y = points[:, 1]

    true_vals = np.array([task.true_sol(xi, yi) for xi, yi in points])
    error = np.abs(u - true_vals)

    plt.figure(figsize=(6,5))

    sc = plt.scatter(x, y, c=error, s=15)
    plt.colorbar(sc, label="|error|")

    plt.title("MLS Error Heatmap")
    plt.xlabel("x")
    plt.ylabel("y")

    plt.gca().set_aspect('equal')
    plt.tight_layout()
    plt.show()
plot_error_heatmap(points, u, task)