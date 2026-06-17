# Python Fault-Tolerant CLF-CBF-MPC Safe Tracking for Mobile Robots

This project implements a fault-tolerant safe trajectory tracking framework for a unicycle mobile robot under degraded LiDAR sensing.

It extends the previous safe-tracking prototype by adding stronger safety and control layers, including:

* CLF-CBF-QP safety filtering
* CBF-like reactive safety
* Predictive MPC safety
* Fail-Safe supervisory control
* Sensor confidence estimation
* Local replanning
* Multiple trajectory tracking controllers
* Multiple LiDAR fault modes
* Benchmark tables, heatmaps, trajectory plots, and animation

The main research question is:

```text
Can a mobile robot maintain safe trajectory tracking when LiDAR measurements become noisy, delayed, missing, or partially corrupted?
```

The main conclusion is:

```text
Advanced safety layers reduce collisions under faulty sensing, but safety filtering alone is not enough when the reference trajectory is not globally planned around obstacles.
```

This project is an intermediate research prototype between simple safe tracking and the later global-planner-based architecture.

---

## 1. Project Motivation

Mobile robots are expected to navigate safely in environments with obstacles.

However, real sensing is not perfect. A LiDAR sensor may suffer from:

```text
Gaussian noise
random dropout
dead sensing sectors
delayed measurements
stuck readings
biased ranges
temporary blackout
```

If the controller blindly trusts the reference trajectory or the sensor measurements, the robot may collide.

Therefore, this project studies how to combine:

```text
trajectory tracking control
sensor confidence estimation
fault-aware local replanning
CLF-CBF safety filtering
predictive safety control
fail-safe behavior
```

The goal is not only to make the robot track a path, but to track it safely under degraded perception.

---

## 2. System Architecture

The implemented architecture is:

```text
Reference trajectory
        ↓
Nominal tracking controller
        ↓
Faulty LiDAR sensor model
        ↓
Sensor confidence estimator
        ↓
Local replanner
        ↓
Safety layer
        ↓
Safe command
        ↓
Unicycle mobile robot
        ↓
Metrics, plots, heatmaps, and animation
```

The nominal controller computes:

```text
u_nom = [v, omega]
```

where:

```text
v     = linear velocity
omega = angular velocity
```

The safety layer modifies the command:

```text
u_safe = safety_filter(u_nom)
```

The robot receives `u_safe`, not the original unsafe command.

---

## 3. Mobile Robot Model

The robot is modeled as a unicycle system.

The continuous-time model is:

```text
x_dot     = v cos(theta)
y_dot     = v sin(theta)
theta_dot = omega
```

where:

```text
x, y  = robot position
theta = robot heading
v     = linear velocity
omega = angular velocity
```

The discrete-time simulation model is:

```text
x(k+1)     = x(k) + v(k) cos(theta(k)) dt
y(k+1)     = y(k) + v(k) sin(theta(k)) dt
theta(k+1) = theta(k) + omega(k) dt
```

This model is lightweight and suitable for mobile robot control experiments.

---

## 4. Reference Trajectory

The project uses a predefined smooth reference trajectory.

The trajectory is represented as:

```text
x_ref(k), y_ref(k), theta_ref(k)
```

The controllers attempt to follow this trajectory while the safety layers try to avoid obstacles.

A key finding of this project is that:

```text
If the reference trajectory itself is not globally feasible, safety layers may reduce collision but often cause timeout.
```

This limitation motivates the next project, where an A* global planner is introduced.

---

## 5. Obstacles and Safety Margin

The environment contains fixed circular obstacles.

The robot must avoid them while tracking the desired trajectory.

The safety margin is defined as:

```text
safety_margin = distance(robot, obstacle) - (robot_radius + obstacle_radius)
```

Interpretation:

```text
safety_margin > 0   safe separation
safety_margin = 0   contact
safety_margin < 0   collision or overlap
```

The metric `min_safety_margin` measures the closest approach to an obstacle.

---

## 6. Sensor Fault Model

The project simulates several LiDAR fault modes.

The fault modes used in this version are:

```text
1. no_fault
2. gaussian_noise
3. dropout
4. sector_dead_false_negative
5. delay
6. stuck_lidar
7. biased_range
8. intermittent_blackout
```

---

### 6.1 no_fault

The LiDAR returns correct obstacle measurements.

This is the baseline case.

---

### 6.2 gaussian_noise

Gaussian noise is added to range and bearing measurements.

This represents normal sensor uncertainty.

---

### 6.3 dropout

The LiDAR randomly loses detections.

This represents temporary missing data.

---

### 6.4 sector_dead_false_negative

A sector of the LiDAR becomes blind.

Obstacles inside this sector are not detected.

This is dangerous because the robot may believe the path is free.

---

### 6.5 delay

The LiDAR returns old measurements.

The robot reacts to outdated obstacle information.

---

### 6.6 stuck_lidar

The LiDAR becomes frozen after a certain time.

The robot receives repeated stale measurements.

---

### 6.7 biased_range

A constant range bias is added.

This makes obstacles appear farther or closer than they really are.

---

### 6.8 intermittent_blackout

The LiDAR becomes unavailable during specific time intervals.

This tests temporary sensor failure.

---

## 7. Sensor Confidence

Each fault mode is associated with a confidence value.

The confidence is:

```text
c = 1.0     healthy LiDAR
c < 1.0     degraded LiDAR
```

The safety margin is inflated when confidence decreases:

```text
d_safe = d_0 + k(1 - c)
```

where:

```text
d_0 = nominal safety distance
k   = confidence inflation gain
c   = sensor confidence
```

This means:

```text
lower sensor confidence → larger safety margin
lower sensor confidence → slower robot motion
lower sensor confidence → more conservative behavior
```

---

## 8. Controllers

This project compares several trajectory tracking controllers.

---

### 8.1 Go-to-Goal Controller

The Go-to-Goal controller drives the robot toward a target point.

It uses:

```text
distance error
heading error
```

It is simple and fast, but it may cut corners and does not explicitly consider path geometry.

---

### 8.2 Pure Pursuit Controller

Pure Pursuit selects a lookahead point on the reference trajectory.

The robot turns toward that point and moves forward.

The concept is:

```text
select future point on trajectory
steer toward it
move forward
```

Pure Pursuit is smooth, but it may deviate when obstacles force strong avoidance.

---

### 8.3 PID Tracking Controller

PID Tracking regulates heading error using proportional, integral, and derivative terms.

The general structure is:

```text
omega = Kp e + Ki integral(e) + Kd derivative(e)
```

where:

```text
e = heading error
```

PID is lightweight and easy to implement, but it does not directly encode obstacle constraints.

---

### 8.4 Stanley Tracking Controller

Stanley Tracking uses both heading error and cross-track error.

The control law is:

```text
omega = k_psi psi_e + atan(k_e e_y / (v + epsilon))
```

where:

```text
psi_e   = heading error
e_y     = lateral cross-track error
v       = linear speed
k_psi   = heading correction gain
k_e     = lateral error gain
epsilon = small constant to avoid division by zero
```

Stanley is strong for path tracking because it corrects:

```text
orientation error
lateral deviation from the path
```

This makes it more path-aware than a simple Go-to-Goal controller.

---

### 8.5 LQR-like Tracking Controller

The LQR-like controller uses local body-frame tracking errors:

```text
e_x     = longitudinal error
e_y     = lateral error
e_theta = heading error
```

The controller uses a local feedback form:

```text
v     = v_ref + k_x e_x
omega = k_y e_y + k_theta e_theta
```

It behaves like a lightweight state-feedback tracking controller.

---

### 8.6 MPC Tracking Controller

The MPC Tracking controller predicts future robot motion for several candidate control commands.

It selects the command that minimizes future tracking error.

This version is a lightweight predictive controller, not a full nonlinear optimization-based MPC.

Its role is to compare predictive tracking against simpler feedback controllers.

---

## 9. Safety Layers

The project compares several safety configurations.

---

### 9.1 No Safety

The nominal controller command is used directly:

```text
u_safe = u_nom
```

This is the baseline.

It answers the question:

```text
Can tracking control alone avoid collision?
```

The results show that tracking alone is not sufficient.

---

### 9.2 Confidence Speed

This layer reduces robot speed when sensor confidence is low.

The idea is:

```text
low confidence → lower speed
```

This is simple and computationally cheap.

However, it does not actively steer around obstacles.

Therefore, it can reduce risk but cannot guarantee safety.

---

### 9.3 CBF-like Safety Layer

The CBF-like layer is inspired by Control Barrier Functions.

A safety function is defined as:

```text
h(x) = distance_to_obstacle - d_safe
```

The robot is safe when:

```text
h(x) > 0
```

The CBF-like layer modifies the command by:

```text
reducing forward speed near obstacles
turning away from dangerous obstacles
increasing the safety distance under low confidence
```

This is a rule-based approximation of CBF behavior.

It is fast and suitable for real-time prototyping.

---

### 9.4 CLF-CBF-QP Safety Layer

This layer combines:

```text
CLF = Control Lyapunov Function
CBF = Control Barrier Function
QP  = Quadratic Program
```

The CLF encourages progress toward the target.

The CBF enforces safety around obstacles.

The QP chooses a control input close to the nominal controller while satisfying safety and progress constraints.

The optimization objective is:

```text
minimize ||u - u_nom||^2 + p delta^2
```

subject to:

```text
CLF: V_dot + lambda V <= delta
CBF: h_dot + alpha h >= 0
```

where:

```text
u       = safe control input
u_nom   = nominal controller input
V       = Lyapunov function for progress
h       = barrier function for safety
delta   = relaxation variable
lambda  = CLF convergence gain
alpha   = CBF safety gain
```

Interpretation:

```text
CLF tries to reach the target
CBF prevents collision
QP balances tracking and safety
```

---

### 9.5 Velocity Obstacle Lightweight Layer

The velocity-obstacle layer checks whether the current velocity points toward an obstacle.

If the robot is moving toward a collision cone, the layer:

```text
reduces forward velocity
turns away from the obstacle
```

It is reactive and computationally light.

However, it is less reliable than CBF-like and CLF-CBF-QP layers in this prototype.

---

### 9.6 Fail-Safe Layer

The Fail-Safe layer is a supervisory safety behavior.

It activates when:

```text
sensor confidence is very low
an obstacle is very close
the robot is moving into danger
```

The fail-safe action may:

```text
slow down
stop
turn away
crawl cautiously
```

This layer is not optimal, but it is useful as a practical safety fallback.

---

### 9.7 Predictive MPC Safety Layer

Predictive MPC Safety evaluates candidate control actions over a short horizon.

It predicts future robot positions and checks the predicted safety margin.

The selected command minimizes:

```text
tracking deviation
control deviation from u_nom
predicted obstacle risk
control effort
```

This layer is useful because it looks ahead, but it can become conservative and cause timeout if the reference path is infeasible.

---

## 10. Local Replanning

A local replanner modifies the temporary target when an obstacle is detected near the nominal path.

The local replanner tries to generate a bypass target around the detected obstacle.

This improves safety compared with direct tracking.

However, the local replanner in this project is still simple.

It may cause:

```text
frequent target switching
oscillation
timeout
safe but stuck behavior
```

This limitation motivates the later use of:

```text
stateful replanning
global A*
local A*
obstacle memory
```

---

## 11. Experimental Setup

The benchmark evaluates:

```text
6 controllers
×
7 safety layers
×
8 LiDAR fault modes
=
336 experiments
```

The evaluated controllers are:

```text
Go-to-Goal
Pure Pursuit
PID Tracking
Stanley Tracking
LQR-like Tracking
MPC Tracking
```

The evaluated safety layers are:

```text
No Safety
Confidence Speed
CBF-like
CLF-CBF-QP
VO-lightweight
Fail-Safe
Predictive MPC Safety
```

The evaluated LiDAR fault modes are:

```text
no_fault
gaussian_noise
dropout
sector_dead_false_negative
delay
stuck_lidar
biased_range
intermittent_blackout
```

---

## 12. Metrics

The project computes the following metrics.

---

### success

Indicates whether the robot reached the goal.

```text
success = 1 means the robot reached the goal
success = 0 means the robot failed
```

---

### collision

Indicates whether the robot collided with an obstacle.

```text
collision = 1 means collision occurred
collision = 0 means no collision occurred
```

---

### timeout

Indicates that the robot avoided collision but did not reach the goal.

This means:

```text
safe but stuck
```

---

### tracking_rmse

Root-mean-square tracking error between robot path and reference trajectory.

Low tracking error is good only if there is no collision.

A robot can track accurately and still collide if the reference trajectory is unsafe.

---

### min_safety_margin

Minimum distance margin to obstacles.

```text
positive = safe
zero     = contact
negative = collision
```

---

### energy_proxy

Approximate control effort:

```text
energy_proxy = sum(v^2 + 0.2 omega^2) dt
```

This is not exact battery energy, but it is useful for comparing aggressive and smooth behavior.

---

### avg_compute_ms

Average computation time per control step.

This is important for real-time feasibility.

---

### avg_false_negative_rate

Average rate of missed obstacle detections.

This is important for evaluating degraded LiDAR sensing.

---

### replan_count

Number of local replanning actions.

A very high value may indicate oscillatory local behavior.

---

## 13. Main Results

The benchmark shows three important findings.

---

### Finding 1: No Safety is unsafe

The No Safety configuration often leads to collision.

This confirms that trajectory tracking alone is not enough in obstacle environments.

---

### Finding 2: CBF-like, CLF-CBF-QP, Predictive MPC Safety, and Fail-Safe reduce collision

Safety layers reduce collision compared with direct tracking.

The CBF-like layer is fast and effective in many cases.

The CLF-CBF-QP layer provides a more formal safety-progress formulation.

Predictive MPC Safety reduces risk by checking future motion.

Fail-Safe can help when the sensor is unreliable.

---

### Finding 3: Strong safety can cause timeout

Several safety layers reduce collision but increase timeout.

This means the robot becomes:

```text
safe but unable to complete the task
```

This happens because the reference trajectory is not globally planned around the obstacles.

The safety layer can prevent collision, but it cannot always produce a complete alternative path.

---

## 14. Interpretation of Heatmaps

The project generates heatmaps for:

```text
success
collision
timeout
tracking_rmse
min_safety_margin
energy_proxy
avg_compute_ms
replan_count
```

---

### Success heatmap

The success heatmap shows which controller-safety combinations reached the goal.

Low success with low collision means the method is conservative but not task-complete.

---

### Collision heatmap

The collision heatmap shows how often each controller-safety pair collided.

It demonstrates the benefit of safety layers over No Safety.

---

### Timeout heatmap

The timeout heatmap is important because it shows when safety prevents motion.

A high timeout rate indicates that the robot avoids collision but fails to complete the mission.

---

### Tracking RMSE heatmap

Tracking error must be interpreted carefully.

Low tracking error does not always mean safe behavior.

A robot can track an unsafe path very accurately and collide.

---

### Minimum safety margin heatmap

This heatmap shows how close the robot came to obstacles.

Higher positive margin means safer behavior.

---

### Energy proxy heatmap

This heatmap compares approximate control effort.

High energy can indicate aggressive avoidance or oscillatory behavior.

---

### Computation time heatmap

This plot compares real-time feasibility.

Rule-based layers are faster.

QP-based and predictive layers are heavier.

---

## 15. Visual Results

### Success Heatmap

This heatmap compares the success rate for each controller and safety-layer combination.

![Success Heatmap](results/heatmap_success_controller_safety.png)

---

### Collision Heatmap

This heatmap compares the collision rate for each controller and safety-layer combination.

![Collision Heatmap](results/heatmap_collision_controller_safety.png)

---

### Timeout Heatmap

This heatmap shows when the robot avoided collision but failed to reach the goal.

![Timeout Heatmap](results/heatmap_timeout_controller_safety.png)

---

### Tracking RMSE Heatmap

This heatmap shows the trajectory tracking error.

![Tracking RMSE Heatmap](results/heatmap_tracking_rmse_controller_safety.png)

---

### Minimum Safety Margin Heatmap

This heatmap shows the closest distance margin to obstacles.

![Minimum Safety Margin Heatmap](results/heatmap_min_safety_margin_controller_safety.png)

---

### Energy Proxy Heatmap

This heatmap compares approximate control effort.

![Energy Proxy Heatmap](results/heatmap_energy_proxy_controller_safety.png)

---

### Computation Time Heatmap

This heatmap compares average computation time per control step.

![Computation Time Heatmap](results/heatmap_avg_compute_ms_controller_safety.png)

---

### Success by Fault Mode

This plot shows how LiDAR fault modes affect task success.

![Success by Fault](results/success_by_fault.png)

---

### Collision by Fault Mode

This plot shows how LiDAR fault modes affect collision.

![Collision by Fault](results/collision_by_fault.png)

---

### Timeout by Fault Mode

This plot shows which LiDAR faults cause safe-but-stuck behavior.

![Timeout by Fault](results/timeout_by_fault.png)

---

### False Negative Rate by Fault Mode

This plot shows how often obstacle detections were missed.

![False Negative Rate](results/avg_false_negative_rate_by_fault.png)

---

### Replanning Count by Fault Mode

This plot shows how often local replanning was triggered.

![Replanning Count](results/replan_count_by_fault.png)

---

### Animation

The animation visualizes the robot tracking the reference trajectory while responding to obstacles, sensor degradation, and safety-layer modifications.

![Fault-Tolerant CLF-CBF-MPC Tracking Animation](results/fault_tolerant_clf_cbf_mpc_tracking_animation.gif)

---

## 16. Why This Method Was Used

This project uses multiple controllers and safety layers because safe robot navigation is not solved by one component.

A tracking controller answers:

```text
How should the robot follow the path?
```

A safety layer answers:

```text
How should the robot avoid collision right now?
```

A sensor confidence module answers:

```text
How much should the robot trust the LiDAR?
```

A local replanner answers:

```text
Can the robot temporarily modify the target to avoid an obstacle?
```

This separation is important because it allows each module to be analyzed independently.

---

## 17. Difference Between Controller and Safety Layer

A controller tries to achieve the motion objective.

Examples:

```text
follow the path
reach the target
reduce tracking error
```

A safety layer modifies the controller output to prevent danger.

Examples:

```text
reduce speed near obstacles
turn away from obstacles
increase safety distance under sensor faults
solve a CLF-CBF-QP
```

Therefore:

```text
controller = performance objective
safety layer = constraint enforcement
```

This project shows that both are needed.

---

## 18. Limitations

This project is an important intermediate prototype, but it has limitations.

The main limitations are:

```text
the reference trajectory is not generated by a global planner
the local replanner is waypoint-based, not full local A*
the CBF-like layer is rule-based
the MPC tracking controller is lightweight, not full nonlinear MPC
there is no obstacle memory
there is no unknown obstacle scenario
high safety can cause timeout
known obstacles and unknown obstacles are not separated yet
```

These limitations directly motivate the next projects.

---

## 19. Research Lessons Learned

This project produced several important research lessons:

```text
Tracking alone is unsafe.
Safety filtering reduces collision.
Sensor confidence is important under LiDAR faults.
CLF-CBF-QP provides a formal progress-safety structure.
Predictive MPC Safety can reduce short-horizon risk.
Fail-Safe behavior is useful under severe sensing degradation.
Safety alone cannot replace planning.
A global planner is needed when the reference path is infeasible.
```

---

## 20. Connection to the Next Project

The results show that safety layers can prevent collision but may cause timeout when the trajectory is infeasible.

Therefore, the next research step is to add a global planner.

This motivates the next project:

```text
Python-Global-Planner-Fault-Tolerant-CLF-CBF-Safe-Tracking
```

In that project, an A* global planner is used to generate a safe reference trajectory before tracking begins.

The research progression is:

```text
RL GridWorld basics
        ↓
Stochastic GridWorld RL
        ↓
Safe tracking under faulty sensing
        ↓
CLF-CBF-MPC safe tracking
        ↓
A* global planner + safe tracking
        ↓
Unknown obstacle + faulty LiDAR
        ↓
Obstacle memory + local A*
```

---

## 21. Generated Files

The project generates:

```text
results/benchmark_summary.csv
results/controller_safety_matrix.csv
results/heatmap_success_controller_safety.png
results/heatmap_collision_controller_safety.png
results/heatmap_timeout_controller_safety.png
results/heatmap_tracking_rmse_controller_safety.png
results/heatmap_min_safety_margin_controller_safety.png
results/heatmap_energy_proxy_controller_safety.png
results/heatmap_avg_compute_ms_controller_safety.png
results/success_by_fault.png
results/collision_by_fault.png
results/timeout_by_fault.png
results/avg_false_negative_rate_by_fault.png
results/replan_count_by_fault.png
results/fault_tolerant_clf_cbf_mpc_tracking_animation.gif
```

---

## 22. How to Run

Create and activate a virtual environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the benchmark:

```bash
python main.py
```

Open the main CSV results:

```bash
xdg-open results/benchmark_summary.csv
xdg-open results/controller_safety_matrix.csv
```

Open the main heatmaps:

```bash
xdg-open results/heatmap_success_controller_safety.png
xdg-open results/heatmap_collision_controller_safety.png
xdg-open results/heatmap_timeout_controller_safety.png
```

Open the animation:

```bash
xdg-open results/fault_tolerant_clf_cbf_mpc_tracking_animation.gif
```

---

## 23. Project Structure

```text
python-fault-tolerant-clf-cbf-mpc-safe-tracking/
│
├── main.py
├── requirements.txt
├── README.md
│
└── results/
    ├── benchmark_summary.csv
    ├── controller_safety_matrix.csv
    ├── heatmap_success_controller_safety.png
    ├── heatmap_collision_controller_safety.png
    ├── heatmap_timeout_controller_safety.png
    ├── heatmap_tracking_rmse_controller_safety.png
    ├── heatmap_min_safety_margin_controller_safety.png
    ├── heatmap_energy_proxy_controller_safety.png
    ├── heatmap_avg_compute_ms_controller_safety.png
    ├── success_by_fault.png
    ├── collision_by_fault.png
    ├── timeout_by_fault.png
    ├── avg_false_negative_rate_by_fault.png
    ├── replan_count_by_fault.png
    └── fault_tolerant_clf_cbf_mpc_tracking_animation.gif
```

---

## 24. Conclusion

This project demonstrates a fault-tolerant safe tracking framework for a unicycle mobile robot under LiDAR degradation.

The project shows that advanced safety layers such as CBF-like filtering, CLF-CBF-QP, Predictive MPC Safety, and Fail-Safe supervision can reduce collision risk under faulty sensing.

However, it also shows a key limitation:

```text
Safety filtering alone cannot guarantee task completion when the reference trajectory is not globally feasible.
```

This is the main reason why the next project introduces A* global planning.

The most important conclusion is:

```text
Safe mobile robot navigation requires both planning and control.
Tracking controllers improve path following.
Safety layers reduce collision risk.
Sensor confidence improves fault awareness.
But global planning is required to generate a feasible path before tracking.
```

---

## Author

sueliman Diabat
