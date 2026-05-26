import math
import numpy as np
from scipy.spatial import cKDTree
class PointCloud:
    def __init__(self, solver):
        self.solver = solver
    def get_neighbors_cloud(
        self,
        k,
        radius=None,
        max_neighbors=20,
        min_angle_deg=20
    ):

        center = self.solver.points[k]

        # =====================================================
        # adaptive radius
        # =====================================================

        if radius is None:

            dists, _ = self.tree.query(
                center,
                k=min(10, self.solver.n_points)
            )

            mean_h = np.mean(dists[1:])

            radius = 2.5 * mean_h

        # =====================================================
        # KDTree radius query
        # =====================================================

        candidates = self.tree.query_ball_point(
            center,
            r=radius
        )

        # remove self
        candidates = [
            j for j in candidates
            if j != k
        ]

        if len(candidates) == 0:
            return np.array([], dtype=int)

        # =====================================================
        # distances
        # =====================================================

        candidate_points = (
            self.solver.points[candidates]
        )

        dx = candidate_points[:, 0] - center[0]

        dy = candidate_points[:, 1] - center[1]

        dists = np.hypot(dx, dy)

        # =====================================================
        # sort by distance
        # =====================================================

        order = np.argsort(dists)

        candidates = np.array(candidates)[order]

        dx = dx[order]
        dy = dy[order]

        # =====================================================
        # angular filtering
        # =====================================================

        min_angle = np.deg2rad(
            min_angle_deg
        )

        selected = []

        selected_angles = []

        for idx, j in enumerate(candidates):

            angle = np.arctan2(
                dy[idx],
                dx[idx]
            )

            good = True

            for a in selected_angles:

                diff = abs(angle - a)

                diff = min(
                    diff,
                    2*np.pi - diff
                )

                if diff < min_angle:

                    good = False
                    break

            if good:

                selected.append(j)

                selected_angles.append(angle)

            if len(selected) >= max_neighbors:
                break

        return np.array(
            selected,
            dtype=int
        )
    
    def generate_random_cloud(self, n_points, min_dist=None):

        points = []

        geometry = getattr(self.solver.task, "geometry", "square")

        # =========================================================
        # КРУГЛАЯ ГЕОМЕТРИЯ
        # =========================================================
        if geometry == "circle":

            cx, cy = self.solver.task.center
            R = self.solver.task.radius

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
                    (self.solver.task.x_range[1] - self.solver.task.x_range[0]) *
                    (self.solver.task.y_range[1] - self.solver.task.y_range[0])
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
                    self.solver.task.x_range[0],
                    self.solver.task.x_range[1]
                )

                y = np.random.uniform(
                    self.solver.task.y_range[0],
                    self.solver.task.y_range[1]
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

            x_min, x_max = self.solver.task.x_range
            y_min, y_max = self.solver.task.y_range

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

        self.solver.points = points
        self.solver.n_points = len(points)
        self.tree = cKDTree(points)
        # =========================================================
        # DIAGNOSTICS
        # =========================================================
        # print("\n=== CLOUD GENERATED ===")
        # print("Geometry:", geometry)
        # print("Points:", self.solver.n_points)

        if self.solver.n_points > 1:

            # =====================================================
            # nearest-neighbor distances
            # =====================================================

            dists, _ = self.tree.query(
                self.solver.points,
                k=2
            )

            # first column = distance to self (=0)
            # nearest = dists[:, 1]

            # print(
            #     "Min NN dist:",
            #     np.min(nearest)
            # )

            # print(
            #     "Mean NN dist:",
            #     np.mean(nearest)
            # )

            # print(
            #     "Max NN dist:",
            #     np.max(nearest)
            # )

            # print("Min dist:", np.min(dists))
            # print("Mean dist:", np.mean(dists))
            # print("Max dist:", np.max(dists))


    def _check_cloud(self):
        dists = []

        for i in range(self.solver.n_points):
            for j in range(i+1, self.solver.n_points):
                d = np.linalg.norm(self.solver.points[i] - self.solver.points[j])
                dists.append(d)

        dists = np.array(dists)

        print("\n=== Cloud diagnostics ===")
        print("Points:", self.solver.n_points)
        print("Min dist:", np.min(dists))
        print("Mean dist:", np.mean(dists))
        print("Max dist:", np.max(dists))
