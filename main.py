import os
import time
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from scipy.optimize import minimize


# ============================================================
# Utility
# ============================================================

def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


def safe_name(name):
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
        .replace("+", "plus")
    )


def nearest_ref_index(pos, trajectory):
    d = trajectory[:, 0:2] - pos.reshape(1, 2)
    return int(np.argmin(np.sum(d * d, axis=1)))


def path_length(path):
    if len(path) < 2:
        return 0.0
    p = np.asarray(path)
    return float(np.sum(np.linalg.norm(np.diff(p[:, 0:2], axis=0), axis=1)))


def point_segment_distance(p, a, b):
    ab = b - a
    den = float(np.dot(ab, ab))
    if den < 1e-9:
        return float(np.linalg.norm(p - a)), a.copy()

    t = np.clip(np.dot(p - a, ab) / den, 0.0, 1.0)
    q = a + t * ab
    return float(np.linalg.norm(p - q)), q


# ============================================================
# Reference trajectory
# ============================================================

def generate_reference_trajectory(n=800):
    """
    Smooth reference trajectory.

    Obstacles are placed close to this reference path.
    Therefore, trajectory tracking alone is unsafe.
    """
    x = np.linspace(0.0, 9.0, n)
    y = 0.40 * x + 0.25 * np.sin(1.35 * x)

    dx = np.gradient(x)
    dy = np.gradient(y)
    theta = np.arctan2(dy, dx)

    return np.vstack([x, y, theta]).T


# ============================================================
# Environment
# ============================================================

class MobileRobotEnv:
    """
    Unicycle mobile robot.

    State:
        [x, y, theta]

    Control:
        [v, omega]

    Dynamics:
        x_dot     = v cos(theta)
        y_dot     = v sin(theta)
        theta_dot = omega
    """

    def __init__(self, dt=0.05):
        self.dt = dt
        self.trajectory = generate_reference_trajectory()

        self.start = np.array([
            self.trajectory[0, 0],
            self.trajectory[0, 1],
            self.trajectory[0, 2],
        ])

        self.goal = self.trajectory[-1, 0:2].copy()

        self.robot_radius = 0.18
        self.obstacle_radius = 0.35

        # 3 fixed circular obstacles, diameter = 0.70 m
        self.obstacles = np.array([
            [2.25, 0.95],
            [4.65, 1.85],
            [6.85, 2.75],
        ], dtype=float)

        self.v_min = 0.0
        self.v_max = 0.85
        self.w_max = 2.20

        self.max_steps = 560
        self.goal_tolerance = 0.35

        self.state = self.start.copy()

    def reset(self):
        self.state = self.start.copy()
        return self.state.copy()

    def clip_control(self, u):
        return np.array([
            clamp(float(u[0]), self.v_min, self.v_max),
            clamp(float(u[1]), -self.w_max, self.w_max),
        ], dtype=float)

    def step(self, u):
        u = self.clip_control(u)

        x, y, th = self.state
        v, w = u

        x_next = x + v * math.cos(th) * self.dt
        y_next = y + v * math.sin(th) * self.dt
        th_next = wrap_angle(th + w * self.dt)

        self.state = np.array([x_next, y_next, th_next], dtype=float)

        margin = self.true_min_safety_margin(self.state)
        collision = margin <= 0.0

        goal_dist = float(np.linalg.norm(self.state[0:2] - self.goal))
        success = goal_dist <= self.goal_tolerance

        return self.state.copy(), {
            "collision": collision,
            "success": success,
            "goal_dist": goal_dist,
            "min_margin": margin,
        }

    def true_min_safety_margin(self, state):
        pos = state[0:2]
        dists = np.linalg.norm(self.obstacles - pos.reshape(1, 2), axis=1)
        margins = dists - (self.robot_radius + self.obstacle_radius)
        return float(np.min(margins))

    def tracking_error(self, state):
        idx = nearest_ref_index(state[0:2], self.trajectory)
        ref = self.trajectory[idx, 0:2]
        return float(np.linalg.norm(state[0:2] - ref))


# ============================================================
# Faulty LiDAR
# ============================================================

class FaultyLidar:
    """
    Simulated LiDAR / obstacle detector.

    Fault modes:
        no_fault
        gaussian_noise
        dropout
        sector_dead_false_negative
        delay
        stuck_lidar
        biased_range
        intermittent_blackout
    """

    def __init__(self, mode, env, seed=1):
        self.mode = mode
        self.env = env
        self.rng = np.random.default_rng(seed)

        self.scan_range = 3.2
        self.delay_steps = 12
        self.buffer = []

        self.stuck_start = 150
        self.frozen_scan = None

    def true_scan(self, state):
        pos = state[0:2]
        th = state[2]

        scan = []

        for i, obs in enumerate(self.env.obstacles):
            dx, dy = obs - pos
            r = math.hypot(dx, dy)

            if r <= self.scan_range:
                bearing = wrap_angle(math.atan2(dy, dx) - th)
                scan.append({
                    "id": i,
                    "range": float(r),
                    "bearing": float(bearing),
                })

        return scan

    def scan_to_world(self, state, scan):
        pos = state[0:2]
        th = state[2]

        dets = []

        for m in scan:
            ang = th + m["bearing"]
            center = pos + m["range"] * np.array([math.cos(ang), math.sin(ang)])

            dets.append({
                "id": m["id"],
                "center": center,
                "range": float(m["range"]),
                "bearing": float(m["bearing"]),
            })

        return dets

    def sense(self, state, step):
        true_scan = self.true_scan(state)
        true_ids = set([m["id"] for m in true_scan])

        confidence = 1.0
        sensor_age = 0

        if self.mode == "no_fault":
            used_scan = true_scan
            confidence = 1.0

        elif self.mode == "gaussian_noise":
            used_scan = []
            for m in true_scan:
                used_scan.append({
                    "id": m["id"],
                    "range": max(0.05, m["range"] + self.rng.normal(0.0, 0.10)),
                    "bearing": m["bearing"] + self.rng.normal(0.0, 0.06),
                })
            confidence = 0.78

        elif self.mode == "dropout":
            if self.rng.random() < 0.35:
                used_scan = []
                confidence = 0.22
            else:
                used_scan = true_scan
                confidence = 0.75

        elif self.mode == "sector_dead_false_negative":
            dead_angle = math.radians(55.0)
            used_scan = []

            for m in true_scan:
                if abs(m["bearing"]) < dead_angle:
                    continue
                used_scan.append(m)

            confidence = 0.35

        elif self.mode == "delay":
            self.buffer.append(true_scan)

            if len(self.buffer) <= self.delay_steps:
                used_scan = self.buffer[0]
                sensor_age = len(self.buffer)
            else:
                used_scan = self.buffer[-self.delay_steps]
                sensor_age = self.delay_steps

            confidence = 0.58

        elif self.mode == "stuck_lidar":
            if step < self.stuck_start:
                used_scan = true_scan
                confidence = 0.82
            else:
                if self.frozen_scan is None:
                    self.frozen_scan = true_scan
                used_scan = self.frozen_scan
                confidence = 0.32
                sensor_age = step - self.stuck_start

        elif self.mode == "biased_range":
            # Dangerous case: obstacle appears farther than it is
            used_scan = []
            for m in true_scan:
                used_scan.append({
                    "id": m["id"],
                    "range": max(0.05, m["range"] + 0.35),
                    "bearing": m["bearing"],
                })
            confidence = 0.55

        elif self.mode == "intermittent_blackout":
            if 120 <= step <= 180 or 320 <= step <= 380:
                used_scan = []
                confidence = 0.15
            else:
                used_scan = true_scan
                confidence = 0.85

        else:
            raise ValueError(self.mode)

        detections = self.scan_to_world(state, used_scan)
        detected_ids = set([d["id"] for d in detections])

        if len(true_ids) == 0:
            false_negative_rate = 0.0
        else:
            false_negative_rate = len(true_ids - detected_ids) / len(true_ids)

        return {
            "detections": detections,
            "confidence": confidence,
            "false_negative_rate": float(false_negative_rate),
            "sensor_age_steps": float(sensor_age),
        }


# ============================================================
# Sensor confidence + local replanner
# ============================================================

class LocalReplanner:
    """
    Fault-aware local safe waypoint generator.

    If an obstacle is detected near the line from the robot
    to the nominal tracking target, generate a lateral bypass waypoint.

    This is the missing layer from the previous prototype.
    """

    def __init__(self):
        self.replan_count = 0

    def adjust_target(self, state, nominal_target, sensor_data, env):
        pos = state[0:2]
        confidence = sensor_data["confidence"]

        # Low confidence -> larger bypass clearance
        clearance = (
            env.robot_radius
            + env.obstacle_radius
            + 0.55
            + 0.35 * (1.0 - confidence)
        )

        best_target = nominal_target.copy()
        active = False

        for det in sensor_data["detections"]:
            obs = det["center"]

            dist_to_segment, _ = point_segment_distance(
                obs,
                pos,
                nominal_target,
            )

            ahead = np.dot(obs - pos, nominal_target - pos) > 0.0

            if ahead and dist_to_segment < clearance:
                direction = nominal_target - pos
                norm_dir = np.linalg.norm(direction)

                if norm_dir < 1e-6:
                    continue

                direction = direction / norm_dir
                perp = np.array([-direction[1], direction[0]])

                cand1 = obs + perp * clearance * 1.25
                cand2 = obs - perp * clearance * 1.25

                def score(c):
                    min_obs_dist = np.min(np.linalg.norm(env.obstacles - c, axis=1))
                    goal_dist = np.linalg.norm(c - env.goal)
                    move_dist = np.linalg.norm(c - pos)

                    # prefer: close to goal, reachable, far from obstacles
                    return goal_dist + 0.35 * move_dist - 2.5 * min_obs_dist

                best_target = cand1 if score(cand1) < score(cand2) else cand2
                active = True
                self.replan_count += 1
                break

        return best_target, active


# ============================================================
# Nominal Controllers
# ============================================================

class BaseController:
    name = "Base"

    def get_nominal_target(self, state, env, lookahead_index=25):
        idx = nearest_ref_index(state[0:2], env.trajectory)
        target_idx = min(idx + lookahead_index, len(env.trajectory) - 1)
        return env.trajectory[target_idx, 0:2].copy(), idx


class GoToGoalController(BaseController):
    name = "Go-to-Goal"

    def compute(self, state, env, target, ref_idx):
        dx, dy = target - state[0:2]
        rho = math.hypot(dx, dy)
        desired = math.atan2(dy, dx)
        e = wrap_angle(desired - state[2])

        v = 0.90 * rho
        w = 2.30 * e

        return env.clip_control([v, w])


class PurePursuitController(BaseController):
    name = "Pure Pursuit"

    def compute(self, state, env, target, ref_idx):
        dx, dy = target - state[0:2]
        dist = max(0.55, math.hypot(dx, dy))
        alpha = wrap_angle(math.atan2(dy, dx) - state[2])

        v = 0.65
        w = 2.0 * v * math.sin(alpha) / dist

        if abs(alpha) > 1.1:
            v *= 0.35

        return env.clip_control([v, w])


class PIDTrackingController(BaseController):
    name = "PID Tracking"

    def __init__(self):
        self.prev_e = 0.0
        self.int_e = 0.0

    def compute(self, state, env, target, ref_idx):
        dx, dy = target - state[0:2]
        rho = math.hypot(dx, dy)
        desired = math.atan2(dy, dx)

        e = wrap_angle(desired - state[2])
        de = wrap_angle(e - self.prev_e) / env.dt
        self.int_e += e * env.dt
        self.prev_e = e

        kp = 2.10
        ki = 0.04
        kd = 0.10

        v = 0.80 * rho
        w = kp * e + ki * self.int_e + kd * de

        if abs(e) > 1.1:
            v *= 0.30

        return env.clip_control([v, w])


class StanleyController(BaseController):
    name = "Stanley Tracking"

    def compute(self, state, env, target, ref_idx):
        ref = env.trajectory[min(ref_idx + 15, len(env.trajectory) - 1)]

        dx, dy = ref[0:2] - state[0:2]
        heading_error = wrap_angle(ref[2] - state[2])

        # cross-track error in robot frame
        cross_track = -math.sin(state[2]) * dx + math.cos(state[2]) * dy

        v = 0.62
        k = 1.10

        w = 1.40 * heading_error + math.atan2(k * cross_track, v + 0.1)

        return env.clip_control([v, w])


class LQRLikeController(BaseController):
    name = "LQR-like Tracking"

    def compute(self, state, env, target, ref_idx):
        dx, dy = target - state[0:2]

        c = math.cos(state[2])
        s = math.sin(state[2])

        # body-frame error
        ex = c * dx + s * dy
        ey = -s * dx + c * dy

        ref_th = env.trajectory[min(ref_idx + 15, len(env.trajectory) - 1), 2]
        eth = wrap_angle(ref_th - state[2])

        v_ref = 0.50

        kx = 0.80
        ky = 1.70
        kth = 1.20

        v = v_ref + kx * ex
        w = ky * ey + kth * eth

        if abs(eth) > 1.2:
            v *= 0.35

        return env.clip_control([v, w])


class MPCTrackingController(BaseController):
    """
    Finite-horizon shooting MPC.

    This is a model-predictive controller:
        - predicts future unicycle motion
        - evaluates candidate controls over a horizon
        - chooses the first control with minimum cost

    It is intentionally lightweight for real-time/mobile-robot prototyping.
    """

    name = "MPC Tracking"

    def compute(self, state, env, target, ref_idx):
        v_candidates = [0.15, 0.35, 0.55, 0.75]
        w_candidates = [-1.8, -0.9, 0.0, 0.9, 1.8]

        horizon = 14
        best_cost = 1e18
        best_u = np.array([0.0, 0.0])

        for v in v_candidates:
            for w in w_candidates:
                sim = state.copy()
                cost = 0.0

                for h in range(horizon):
                    sim[0] += v * math.cos(sim[2]) * env.dt
                    sim[1] += v * math.sin(sim[2]) * env.dt
                    sim[2] = wrap_angle(sim[2] + w * env.dt)

                    ref_i = min(ref_idx + h * 3 + 10, len(env.trajectory) - 1)
                    ref = env.trajectory[ref_i, 0:2]

                    ref_error = np.linalg.norm(sim[0:2] - ref)
                    target_error = np.linalg.norm(sim[0:2] - target)

                    cost += 1.2 * ref_error**2
                    cost += 2.0 * target_error**2
                    cost += 0.03 * v**2 + 0.02 * w**2

                if cost < best_cost:
                    best_cost = cost
                    best_u = np.array([v, w])

        return env.clip_control(best_u)


def make_controller(name):
    if name == "Go-to-Goal":
        return GoToGoalController()
    if name == "Pure Pursuit":
        return PurePursuitController()
    if name == "PID Tracking":
        return PIDTrackingController()
    if name == "Stanley Tracking":
        return StanleyController()
    if name == "LQR-like Tracking":
        return LQRLikeController()
    if name == "MPC Tracking":
        return MPCTrackingController()
    raise ValueError(name)


# ============================================================
# Safety Layers
# ============================================================

class NoSafetyLayer:
    name = "No Safety"

    def filter(self, u_nom, state, target, sensor_data, env):
        u = env.clip_control(u_nom)
        return u, 0.0


class ConfidenceSpeedLayer:
    name = "Confidence Speed"

    def filter(self, u_nom, state, target, sensor_data, env):
        u0 = env.clip_control(u_nom)
        u = u0.copy()

        c = sensor_data["confidence"]

        # lower confidence -> lower maximum speed
        u[0] = min(u[0], env.v_max * (0.20 + 0.80 * c))

        # if LiDAR blackout: crawl slowly
        if c < 0.25 and len(sensor_data["detections"]) == 0:
            u[0] = min(u[0], 0.08)

        return env.clip_control(u), float(np.linalg.norm(u - u0))


class CBFLikeLayer:
    name = "CBF-like"

    def filter(self, u_nom, state, target, sensor_data, env):
        u0 = env.clip_control(u_nom)
        v, w = u0

        c = sensor_data["confidence"]

        d_safe = (
            env.robot_radius
            + env.obstacle_radius
            + 0.32
            + 0.70 * (1.0 - c)
        )

        v = min(v, env.v_max * (0.20 + 0.80 * c))

        if c < 0.30 and len(sensor_data["detections"]) == 0:
            v = min(v, 0.10)

        pos = state[0:2]
        th = state[2]

        for det in sensor_data["detections"]:
            obs = det["center"]
            rel = obs - pos
            dist = max(np.linalg.norm(rel), 1e-6)
            bearing = wrap_angle(math.atan2(rel[1], rel[0]) - th)

            h = dist - d_safe
            closing = v * math.cos(bearing)

            if h < 0.85 and abs(bearing) < math.radians(140.0):
                if closing > 0:
                    v *= clamp(h / 0.85, 0.02, 1.0)

                turn_sign = -np.sign(math.sin(bearing))
                if turn_sign == 0:
                    turn_sign = 1.0

                strength = clamp((0.85 - h) / 0.85, 0.0, 1.0)
                w += turn_sign * env.w_max * 0.85 * strength

        u = env.clip_control([v, w])
        return u, float(np.linalg.norm(u - u0))


class CLFCBFQPLayer:
    """
    CLF-CBF-QP safety layer.

    Objective:
        minimize ||u - u_nom||^2 + p delta^2

    CLF condition:
        V_dot + lambda V <= delta

    CBF condition:
        h_dot + alpha h >= 0

    where:
        V = 0.5 ||p - p_target||^2
        h = distance_to_obstacle - dynamic_safe_distance
    """

    name = "CLF-CBF-QP"

    def filter(self, u_nom, state, target, sensor_data, env):
        u0 = env.clip_control(u_nom)

        c = sensor_data["confidence"]
        u0[0] = min(u0[0], env.v_max * (0.25 + 0.75 * c))

        pos = state[0:2]
        th = state[2]

        d_safe = (
            env.robot_radius
            + env.obstacle_radius
            + 0.30
            + 0.65 * (1.0 - c)
        )

        def objective(z):
            v, w, delta = z
            return (
                8.0 * (v - u0[0]) ** 2
                + 2.0 * (w - u0[1]) ** 2
                + 50.0 * delta ** 2
            )

        constraints = []

        # CLF: Vdot + lambda V <= delta
        lambda_clf = 0.80

        def clf_constraint(z):
            v, w, delta = z

            e = pos - target
            V = 0.5 * float(np.dot(e, e))

            p_dot = np.array([
                v * math.cos(th),
                v * math.sin(th),
            ])

            V_dot = float(np.dot(e, p_dot))

            return delta - (V_dot + lambda_clf * V)

        constraints.append({
            "type": "ineq",
            "fun": clf_constraint,
        })

        # CBF constraints for detected obstacles
        alpha_cbf = 1.80

        for det in sensor_data["detections"]:
            obs = det["center"].copy()

            def cbf_constraint(z, obs=obs):
                v, w, delta = z

                rel = pos - obs
                dist = max(np.linalg.norm(rel), 1e-6)

                h = dist - d_safe

                grad_h = rel / dist
                p_dot = np.array([
                    v * math.cos(th),
                    v * math.sin(th),
                ])

                h_dot = float(np.dot(grad_h, p_dot))

                return h_dot + alpha_cbf * h

            constraints.append({
                "type": "ineq",
                "fun": cbf_constraint,
            })

        bounds = [
            (0.0, env.v_max),
            (-env.w_max, env.w_max),
            (0.0, 10.0),
        ]

        z0 = np.array([u0[0], u0[1], 0.10])

        result = minimize(
            objective,
            z0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={
                "maxiter": 30,
                "ftol": 1e-4,
                "disp": False,
            },
        )

        if result.success:
            u = env.clip_control(result.x[0:2])
        else:
            # fallback to CBF-like if QP fails
            u, _ = CBFLikeLayer().filter(u0, state, target, sensor_data, env)

        return u, float(np.linalg.norm(u - env.clip_control(u_nom)))


class VOLightweightLayer:
    name = "VO-lightweight"

    def filter(self, u_nom, state, target, sensor_data, env):
        u0 = env.clip_control(u_nom)
        v, w = u0

        c = sensor_data["confidence"]

        d_safe = (
            env.robot_radius
            + env.obstacle_radius
            + 0.25
            + 0.55 * (1.0 - c)
        )

        v = min(v, env.v_max * (0.25 + 0.75 * c))

        pos = state[0:2]
        th = state[2]
        horizon = 2.20

        for det in sensor_data["detections"]:
            obs = det["center"]
            rel = obs - pos
            dist = max(np.linalg.norm(rel), 1e-6)
            bearing = wrap_angle(math.atan2(rel[1], rel[0]) - th)

            forward_speed = v * math.cos(bearing)
            lateral_distance = dist * abs(math.sin(bearing))

            if forward_speed <= 0:
                continue

            ttc = dist / max(forward_speed, 1e-6)

            if lateral_distance < d_safe and ttc < horizon:
                severity = clamp((horizon - ttc) / horizon, 0.0, 1.0)

                v *= (1.0 - 0.80 * severity)

                turn_sign = -np.sign(math.sin(bearing))
                if turn_sign == 0:
                    turn_sign = 1.0

                w += turn_sign * env.w_max * 0.70 * severity

        u = env.clip_control([v, w])
        return u, float(np.linalg.norm(u - u0))


class FailSafeLayer:
    name = "Fail-Safe"

    def filter(self, u_nom, state, target, sensor_data, env):
        u0 = env.clip_control(u_nom)
        v, w = u0

        c = sensor_data["confidence"]
        pos = state[0:2]
        th = state[2]

        danger = False
        turn_sum = 0.0

        for det in sensor_data["detections"]:
            obs = det["center"]
            rel = obs - pos
            dist = np.linalg.norm(rel)
            bearing = wrap_angle(math.atan2(rel[1], rel[0]) - th)

            if dist < 1.0 and abs(bearing) < math.radians(90.0):
                danger = True
                sign = -np.sign(math.sin(bearing))
                if sign == 0:
                    sign = 1.0
                turn_sum += sign

        if c < 0.25 and len(sensor_data["detections"]) == 0:
            v = 0.05
            w = 0.80

        elif danger:
            v = 0.0
            w = clamp(turn_sum, -1.0, 1.0) * 1.20

        u = env.clip_control([v, w])
        return u, float(np.linalg.norm(u - u0))


class PredictiveMPCSafetyLayer:
    """
    Predictive safety filter.

    It samples candidate controls and predicts future positions.
    The selected control should remain outside inflated obstacle margins.

    This is a lightweight MPC safety filter.
    """

    name = "Predictive MPC Safety"

    def filter(self, u_nom, state, target, sensor_data, env):
        u0 = env.clip_control(u_nom)

        c = sensor_data["confidence"]
        detections = sensor_data["detections"]

        d_safe = (
            env.robot_radius
            + env.obstacle_radius
            + 0.28
            + 0.55 * (1.0 - c)
        )

        max_v = env.v_max * (0.25 + 0.75 * c)

        candidates = []

        for v in np.linspace(0.0, max_v, 5):
            for w in np.linspace(-env.w_max, env.w_max, 7):
                candidates.append(np.array([v, w]))

        best_cost = 1e18
        best_u = np.array([0.0, 0.0])

        horizon = 16

        for cand in candidates:
            sim = state.copy()
            min_margin = 1e9

            for _ in range(horizon):
                sim[0] += cand[0] * math.cos(sim[2]) * env.dt
                sim[1] += cand[0] * math.sin(sim[2]) * env.dt
                sim[2] = wrap_angle(sim[2] + cand[1] * env.dt)

                for det in detections:
                    margin = np.linalg.norm(sim[0:2] - det["center"]) - d_safe
                    min_margin = min(min_margin, margin)

            predicted_point = state[0:2] + cand[0] * np.array([
                math.cos(state[2]),
                math.sin(state[2]),
            ]) * 0.5

            target_cost = np.linalg.norm(predicted_point - target)

            safety_penalty = 0.0
            if min_margin < 0.0:
                safety_penalty = 1000.0 * (-min_margin + 1e-3) ** 2

            cost = (
                4.0 * np.linalg.norm(cand - u0) ** 2
                + 1.5 * target_cost
                + safety_penalty
                + 0.02 * cand[1] ** 2
            )

            if cost < best_cost:
                best_cost = cost
                best_u = cand

        u = env.clip_control(best_u)
        return u, float(np.linalg.norm(u - u0))


def make_safety_layer(name):
    if name == "No Safety":
        return NoSafetyLayer()
    if name == "Confidence Speed":
        return ConfidenceSpeedLayer()
    if name == "CBF-like":
        return CBFLikeLayer()
    if name == "CLF-CBF-QP":
        return CLFCBFQPLayer()
    if name == "VO-lightweight":
        return VOLightweightLayer()
    if name == "Fail-Safe":
        return FailSafeLayer()
    if name == "Predictive MPC Safety":
        return PredictiveMPCSafetyLayer()

    raise ValueError(name)


# ============================================================
# Experiment
# ============================================================

def run_experiment(controller_name, safety_name, fault_mode, seed=0, save_trace=False):
    env = MobileRobotEnv()
    controller = make_controller(controller_name)
    safety_layer = make_safety_layer(safety_name)
    sensor = FaultyLidar(fault_mode, env, seed=seed)
    replanner = LocalReplanner()

    state = env.reset()

    path = [state.copy()]
    controls = []
    targets = []
    detections_history = []

    tracking_errors = []
    margins = []
    interventions = []
    compute_times = []
    confidences = []
    false_negative_rates = []
    sensor_ages = []

    success = False
    collision = False

    energy_proxy = 0.0
    smoothness = 0.0
    prev_u = np.array([0.0, 0.0])

    replan_count = 0

    for k in range(env.max_steps):
        t0 = time.perf_counter()

        nominal_target, ref_idx = controller.get_nominal_target(state, env)

        sensor_data = sensor.sense(state, k)

        local_target, replan_active = replanner.adjust_target(
            state,
            nominal_target,
            sensor_data,
            env,
        )

        if replan_active:
            replan_count += 1

        u_nom = controller.compute(state, env, local_target, ref_idx)

        u_safe, intervention = safety_layer.filter(
            u_nom,
            state,
            local_target,
            sensor_data,
            env,
        )

        compute_ms = (time.perf_counter() - t0) * 1000.0

        state, info = env.step(u_safe)

        path.append(state.copy())
        controls.append(u_safe.copy())
        targets.append(local_target.copy())

        if save_trace:
            detections_history.append([d["center"].copy() for d in sensor_data["detections"]])

        tracking_errors.append(env.tracking_error(state))
        margins.append(info["min_margin"])
        interventions.append(intervention)
        compute_times.append(compute_ms)
        confidences.append(sensor_data["confidence"])
        false_negative_rates.append(sensor_data["false_negative_rate"])
        sensor_ages.append(sensor_data["sensor_age_steps"])

        energy_proxy += (u_safe[0] ** 2 + 0.20 * u_safe[1] ** 2) * env.dt
        smoothness += float(np.sum((u_safe - prev_u) ** 2))
        prev_u = u_safe.copy()

        if info["collision"]:
            collision = True
            break

        if info["success"]:
            success = True
            break

    path_arr = np.asarray(path)
    controls_arr = np.asarray(controls) if len(controls) else np.zeros((0, 2))
    targets_arr = np.asarray(targets) if len(targets) else np.zeros((0, 2))

    result = {
        "controller": controller_name,
        "safety_layer": safety_name,
        "fault_mode": fault_mode,

        "success": success,
        "collision": collision,
        "timeout": (not success and not collision),

        "steps": len(path_arr) - 1,
        "sim_time_s": (len(path_arr) - 1) * env.dt,
        "final_distance_to_goal": float(np.linalg.norm(state[0:2] - env.goal)),

        "path_length": path_length(path_arr),
        "tracking_rmse": float(np.sqrt(np.mean(np.square(tracking_errors)))) if tracking_errors else np.nan,
        "tracking_mean": float(np.mean(tracking_errors)) if tracking_errors else np.nan,
        "min_safety_margin": float(np.min(margins)) if margins else np.nan,

        "energy_proxy": float(energy_proxy),
        "smoothness": float(smoothness),

        "intervention_count": int(np.sum(np.asarray(interventions) > 1e-3)),
        "avg_intervention_norm": float(np.mean(interventions)) if interventions else 0.0,

        "avg_compute_ms": float(np.mean(compute_times)) if compute_times else 0.0,
        "max_compute_ms": float(np.max(compute_times)) if compute_times else 0.0,

        "avg_sensor_confidence": float(np.mean(confidences)) if confidences else 0.0,
        "avg_false_negative_rate": float(np.mean(false_negative_rates)) if false_negative_rates else 0.0,
        "avg_sensor_age_steps": float(np.mean(sensor_ages)) if sensor_ages else 0.0,

        "replan_count": int(replan_count),
    }

    trace = None

    if save_trace:
        trace = {
            "env": env,
            "path": path_arr,
            "controls": controls_arr,
            "targets": targets_arr,
            "detections": detections_history,
            "controller": controller_name,
            "safety_layer": safety_name,
            "fault_mode": fault_mode,
        }

    return result, trace


# ============================================================
# Plotting
# ============================================================

def draw_world(ax, env):
    ax.plot(
        env.trajectory[:, 0],
        env.trajectory[:, 1],
        "k--",
        linewidth=1.4,
        label="Reference trajectory",
    )

    for i, obs in enumerate(env.obstacles):
        circ = plt.Circle(obs, env.obstacle_radius, alpha=0.45)
        ax.add_patch(circ)
        ax.text(obs[0], obs[1], f"O{i+1}", ha="center", va="center", fontsize=9)

    ax.plot(env.start[0], env.start[1], "go", markersize=8, label="Start")
    ax.plot(env.goal[0], env.goal[1], "r*", markersize=12, label="Goal")

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True)
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")


def plot_trace(trace, output_dir):
    env = trace["env"]
    path = trace["path"]
    targets = trace["targets"]

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_world(ax, env)

    ax.plot(path[:, 0], path[:, 1], linewidth=2.2, label="Executed robot path")

    if len(targets) > 0:
        ax.plot(targets[:, 0], targets[:, 1], ".", markersize=2, alpha=0.45, label="Local replanner targets")

    ax.set_title(
        f"{trace['controller']} + {trace['safety_layer']} | Fault: {trace['fault_mode']}"
    )
    ax.legend()
    fig.tight_layout()

    fname = (
        f"trajectory_{safe_name(trace['controller'])}_"
        f"{safe_name(trace['safety_layer'])}_"
        f"{safe_name(trace['fault_mode'])}.png"
    )

    fig.savefig(os.path.join(output_dir, fname), dpi=300)
    plt.close(fig)


def plot_metric_by_fault(df, metric, output_dir):
    grouped = df.groupby("fault_mode")[metric].mean().sort_index()

    fig, ax = plt.subplots(figsize=(11, 5))
    grouped.plot(kind="bar", ax=ax)

    ax.set_title(f"Average {metric} by Sensor Fault Mode")
    ax.set_ylabel(metric)
    ax.grid(True, axis="y")
    fig.tight_layout()

    fig.savefig(os.path.join(output_dir, f"{metric}_by_fault.png"), dpi=300)
    plt.close(fig)


def plot_metric_by_controller(df, metric, output_dir):
    grouped = df.groupby("controller")[metric].mean().sort_values()

    fig, ax = plt.subplots(figsize=(11, 5))
    grouped.plot(kind="bar", ax=ax)

    ax.set_title(f"Average {metric} by Controller")
    ax.set_ylabel(metric)
    ax.grid(True, axis="y")
    fig.tight_layout()

    fig.savefig(os.path.join(output_dir, f"{metric}_by_controller.png"), dpi=300)
    plt.close(fig)


def plot_controller_safety_heatmap(df, metric, output_dir):
    pivot = df.pivot_table(
        index="controller",
        columns="safety_layer",
        values=metric,
        aggfunc="mean",
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    im = ax.imshow(pivot.values, aspect="auto")

    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns, rotation=25, ha="right")
    ax.set_yticklabels(pivot.index)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            ax.text(
                j,
                i,
                f"{pivot.values[i, j]:.2f}",
                ha="center",
                va="center",
                color="black",
            )

    ax.set_title(f"{metric}: Controller vs Safety Layer")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()

    fig.savefig(os.path.join(output_dir, f"heatmap_{metric}_controller_safety.png"), dpi=300)
    plt.close(fig)


def create_animation(trace, output_dir):
    env = trace["env"]
    path = trace["path"]
    targets = trace["targets"]
    detections = trace["detections"]

    fig, ax = plt.subplots(figsize=(9, 6))
    draw_world(ax, env)

    path_line, = ax.plot([], [], linewidth=2.0, label="Executed path")
    robot_point, = ax.plot([], [], "bo", markersize=7, label="Robot")
    target_point, = ax.plot([], [], "mo", markersize=5, label="Local target")
    detection_scatter = ax.scatter([], [], marker="x", s=80, label="LiDAR detections")

    ax.legend(loc="upper left")

    ax.set_title(
        f"Fault-Tolerant CLF-CBF/MPC Safe Tracking\n"
        f"{trace['controller']} + {trace['safety_layer']} | Fault: {trace['fault_mode']}"
    )

    def update(frame):
        idx = min(frame, len(path) - 1)

        path_line.set_data(path[:idx + 1, 0], path[:idx + 1, 1])
        robot_point.set_data([path[idx, 0]], [path[idx, 1]])

        if len(targets) > 0:
            tidx = min(idx, len(targets) - 1)
            target_point.set_data([targets[tidx, 0]], [targets[tidx, 1]])

        if idx < len(detections):
            dets = detections[idx]
            if len(dets) > 0:
                arr = np.asarray(dets)
                detection_scatter.set_offsets(arr)
            else:
                detection_scatter.set_offsets(np.empty((0, 2)))

        return path_line, robot_point, target_point, detection_scatter

    anim = FuncAnimation(
        fig,
        update,
        frames=len(path),
        interval=65,
        blit=True,
    )

    anim.save(
        os.path.join(output_dir, "fault_tolerant_clf_cbf_mpc_tracking_animation.gif"),
        writer=PillowWriter(fps=15),
    )

    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    output_dir = "results"
    os.makedirs(output_dir, exist_ok=True)

    controllers = [
        "Go-to-Goal",
        "Pure Pursuit",
        "PID Tracking",
        "Stanley Tracking",
        "LQR-like Tracking",
        "MPC Tracking",
    ]

    safety_layers = [
        "No Safety",
        "Confidence Speed",
        "CBF-like",
        "CLF-CBF-QP",
        "VO-lightweight",
        "Fail-Safe",
        "Predictive MPC Safety",
    ]

    fault_modes = [
        "no_fault",
        "gaussian_noise",
        "dropout",
        "sector_dead_false_negative",
        "delay",
        "stuck_lidar",
        "biased_range",
        "intermittent_blackout",
    ]

    print("\n============================================================")
    print("Fault-Tolerant CLF-CBF/MPC Safe Tracking Benchmark")
    print("============================================================")
    print(f"Controllers: {len(controllers)}")
    print(f"Safety layers: {len(safety_layers)}")
    print(f"Fault modes: {len(fault_modes)}")
    print(f"Total experiments: {len(controllers) * len(safety_layers) * len(fault_modes)}")
    print("Obstacles: 3 fixed circular obstacles")
    print("Obstacle diameter: 0.70 m")
    print("============================================================\n")

    all_results = []
    traces = {}

    exp_id = 0

    for controller in controllers:
        for safety in safety_layers:
            for fault in fault_modes:
                exp_id += 1

                save_trace = (
                    (controller == "MPC Tracking" and safety in ["CLF-CBF-QP", "Predictive MPC Safety"])
                    or (controller == "Pure Pursuit" and safety == "CLF-CBF-QP")
                )

                print(
                    f"[{exp_id:03d}] "
                    f"Controller={controller:18s} | "
                    f"Safety={safety:22s} | "
                    f"Fault={fault}"
                )

                result, trace = run_experiment(
                    controller_name=controller,
                    safety_name=safety,
                    fault_mode=fault,
                    seed=1000 + exp_id,
                    save_trace=save_trace,
                )

                all_results.append(result)

                if trace is not None:
                    key = f"{controller}_{safety}_{fault}"
                    traces[key] = trace

    df = pd.DataFrame(all_results)
    df.to_csv(os.path.join(output_dir, "benchmark_summary.csv"), index=False)

    matrix = df.groupby(["controller", "safety_layer"]).agg({
        "success": "mean",
        "collision": "mean",
        "timeout": "mean",
        "tracking_rmse": "mean",
        "min_safety_margin": "mean",
        "energy_proxy": "mean",
        "avg_compute_ms": "mean",
        "avg_false_negative_rate": "mean",
        "replan_count": "mean",
    }).reset_index()

    matrix.to_csv(os.path.join(output_dir, "controller_safety_matrix.csv"), index=False)

    # Fault plots
    for metric in [
        "success",
        "collision",
        "timeout",
        "tracking_rmse",
        "min_safety_margin",
        "energy_proxy",
        "avg_compute_ms",
        "avg_false_negative_rate",
        "replan_count",
    ]:
        plot_metric_by_fault(df, metric, output_dir)

    # Controller plots
    for metric in [
        "success",
        "collision",
        "tracking_rmse",
        "energy_proxy",
        "avg_compute_ms",
        "replan_count",
    ]:
        plot_metric_by_controller(df, metric, output_dir)

    # Heatmaps
    for metric in [
        "success",
        "collision",
        "timeout",
        "tracking_rmse",
        "min_safety_margin",
        "energy_proxy",
        "avg_compute_ms",
        "replan_count",
    ]:
        plot_controller_safety_heatmap(df, metric, output_dir)

    # Trajectory plots
    for _, trace in traces.items():
        plot_trace(trace, output_dir)

    # Pick one animation: MPC + CLF-CBF-QP under false-negative if available
    preferred_key = "MPC Tracking_CLF-CBF-QP_sector_dead_false_negative"

    if preferred_key in traces:
        create_animation(traces[preferred_key], output_dir)
    elif len(traces) > 0:
        create_animation(list(traces.values())[0], output_dir)

    print("\n============================================================")
    print("Saved results")
    print("============================================================")
    print("results/benchmark_summary.csv")
    print("results/controller_safety_matrix.csv")
    print("results/heatmap_success_controller_safety.png")
    print("results/heatmap_collision_controller_safety.png")
    print("results/heatmap_timeout_controller_safety.png")
    print("results/heatmap_tracking_rmse_controller_safety.png")
    print("results/heatmap_min_safety_margin_controller_safety.png")
    print("results/heatmap_energy_proxy_controller_safety.png")
    print("results/heatmap_avg_compute_ms_controller_safety.png")
    print("results/fault_tolerant_clf_cbf_mpc_tracking_animation.gif")
    print("============================================================\n")

    print("\nTop 15 runs:")
    ranking = df.sort_values(
        by=["success", "collision", "timeout", "tracking_rmse", "min_safety_margin"],
        ascending=[False, True, True, True, False],
    ).head(15)

    print(ranking[[
        "controller",
        "safety_layer",
        "fault_mode",
        "success",
        "collision",
        "timeout",
        "tracking_rmse",
        "min_safety_margin",
        "energy_proxy",
        "avg_compute_ms",
        "replan_count",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
