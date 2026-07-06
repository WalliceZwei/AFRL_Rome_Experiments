import numpy as np


def noisy(observation, sigma=0.2):
    return observation + np.random.normal(0, sigma, size=3)


def Survey(t, xStart=0.0, speed=60.0, dist=200.0, altitude=500.0):
    t_scale = t * speed
    x = xStart + t_scale
    y = dist * np.sin(t_scale)
    z = np.full_like(t_scale, altitude)
    return np.array([x, y, z])


def drone_path_linear_sine(t, SpeedFactor=0.25):
    t_scale = t * SpeedFactor

    x = -100 + 10 * t_scale
    y = 75 * np.sin(t_scale)
    z = 50 + 0 * t_scale  # constant altitude

    return np.array([x, y, z])


def drone_path_circular(t):
    radius = 200
    omega = 0.05
    x = radius * np.cos(omega * t)
    y = radius * np.sin(omega * t)

    if t < 10:
        z = 0.5 * t
    elif t < 40:
        z = 5 + (100 - 5) * (t - 10) / 30  # ramp from 5 to 100 over cruise phase
    else:
        z = max(0, 100 - 1.0 * (t - 40))

    return np.array([x, y, z])


waypoints = np.array(
    [[0, 0, 0], [200, 0, 100], [100, 100, 180], [0, 100, 50], [0, 0, 0]]
)


def lerp(a, b, u):
    return (1 - u) * a + u * b


def drone_path_waypoint(t):
    segment_time = 10
    i = int(t // segment_time)
    u = (t % segment_time) / segment_time
    i = min(i, len(waypoints) - 2)

    return lerp(waypoints[i], waypoints[i + 1], u)


def drone_path_realistic(t):
    x = 5 * np.sin(0.3 * t) + 0.5 * np.sin(1.7 * t)
    y = 5 * np.cos(0.2 * t) + 0.5 * np.sin(1.3 * t)
    z = 2 + 0.5 * np.sin(0.1 * t)

    return np.array([x, y, z])


def drone_path_figure8(t):
    """Figure-8 / lemniscate path"""
    scale = 150
    omega = 0.04
    x = scale * np.sin(omega * t)
    y = scale * np.sin(omega * t) * np.cos(omega * t)
    z = 50 + 20 * np.sin(0.02 * t)
    return np.array([x, y, z])


def drone_path_helix(t):
    """Upward spiral helix"""
    radius = 100
    omega = 0.1
    climb_rate = 2.0
    x = radius * np.cos(omega * t)
    y = radius * np.sin(omega * t)
    z = min(climb_rate * t, 300)
    return np.array([x, y, z])


def drone_path_lawnmower(t):
    """Back-and-forth survey/search pattern"""
    row_width = 50
    speed = 10
    row_duration = 20
    row = int(t // row_duration)
    local_t = t % row_duration
    x = speed * local_t if row % 2 == 0 else speed * (row_duration - local_t)
    y = row * row_width
    z = 80
    return np.array([x, y, z])


def drone_path_orbit_target(t):
    """Tightening spiral orbit around a ground target"""
    target = np.array([100, 100, 0])
    radius = max(20, 200 - 1.5 * t)
    omega = 0.08
    x = target[0] + radius * np.cos(omega * t)
    y = target[1] + radius * np.sin(omega * t)
    z = 30 + 0.3 * t
    return np.array([x, y, z])


def drone_path_hover_with_drift(t):
    """Mostly stationary hover with realistic wind drift"""
    base = np.array([50, 50, 100])
    drift = np.array(
        [
            0.5 * np.sin(0.05 * t) + 0.1 * np.sin(0.31 * t),
            0.4 * np.cos(0.07 * t) + 0.1 * np.sin(0.47 * t),
            0.2 * np.sin(0.03 * t),
        ]
    )
    return base + drift


def drone_path_pop_up(t):
    """Rapid vertical pop-up, dash, then descent — like a nap-of-earth profile"""
    if t < 5:
        z = 20 * t  # rapid climb
    elif t < 15:
        z = 100  # dash phase
    elif t < 20:
        z = max(0, 100 - 20 * (t - 15))  # rapid descent
    else:
        z = 0
    x = 8 * t
    y = 0.0
    return np.array([x, y, z])


def drone_path_random_walk(t, dt=0.1, seed=42):
    """Brownian-motion-style random walk (deterministic via seed)"""
    rng = np.random.default_rng(seed)
    steps = int(t / dt)
    pos = np.array([0.0, 0.0, 50.0])
    for _ in range(steps):
        pos += rng.normal(0, 0.5, size=3) * np.array([1, 1, 0.2])
        pos[2] = np.clip(pos[2], 10, 200)
    return pos


def drone_path_race_track(t):
    """Oval racetrack — two straights + two semicircles"""
    straight_len = 300
    radius = 75
    perimeter = 2 * straight_len + 2 * np.pi * radius
    speed = 15
    s = (speed * t) % perimeter  # arc-length position around track
    if s < straight_len:
        x, y = s, 0.0
    elif s < straight_len + np.pi * radius:
        theta = (s - straight_len) / radius
        x = straight_len + radius * np.sin(theta)
        y = radius * (1 - np.cos(theta))
    elif s < 2 * straight_len + np.pi * radius:
        x = straight_len - (s - straight_len - np.pi * radius)
        y = 2 * radius
    else:
        theta = np.pi + (s - 2 * straight_len - np.pi * radius) / radius
        x = radius * np.sin(theta)
        y = radius * (1 - np.cos(theta))

    z = 60 + 10 * np.sin(0.05 * t)  # slight altitude variation
    return np.array([x, y, z])


def drone_path_vertical_zigzag(t):
    """Ascending staircase — horizontal dash, vertical climb, repeat"""
    phase_duration = 10
    phase = int(t // phase_duration) % 2
    local_t = t % phase_duration
    base_x = (int(t // (2 * phase_duration))) * 100
    base_z = (int(t // (2 * phase_duration))) * 50

    if phase == 0:  # horizontal dash
        x = base_x + 10 * local_t
        z = base_z
    else:  # vertical climb
        x = base_x + 100
        z = base_z + 5 * local_t
    return np.array([x, 0.0, z])


def drone_path_sinusoidal_terrain_follow(t):
    """Follows undulating terrain at fixed AGL height"""
    agl = 30  # metres above ground level
    speed = 12
    x = speed * t
    ground_z = 40 * np.sin(0.02 * x) + 20 * np.sin(0.05 * x)
    z = ground_z + agl
    y = 20 * np.sin(0.015 * x)
    return np.array([x, y, z])


def drone_path_loiter_then_go(t):
    """Loiter in a holding circle, then break out on a straight intercept"""
    loiter_radius = 80
    loiter_omega = 0.1
    breakout_time = 40

    if t < breakout_time:
        x = loiter_radius * np.cos(loiter_omega * t)
        y = loiter_radius * np.sin(loiter_omega * t)
        z = 100
    else:
        dt = t - breakout_time
        x = loiter_radius + 15 * dt  # straight dash east
        y = 0.0
        z = max(0, 100 - 1.5 * dt)
    return np.array([x, y, z])
