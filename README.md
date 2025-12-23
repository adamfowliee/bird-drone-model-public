# Bird–Drone Interaction Model

# Aim

This project implements an agent-based model to study how autonomous drones can influence and control the movement of bird flocks around a protected zone.

The primary goal is to compare different drone behaviour strategies and evaluate how effectively they reduce bird presence within a specified exclusion area, while accounting for both frequency and intensity of incursions.

# Strategies

Drone behaviour is defined through strategy bundles, where each bundle specifies weighted combinations of basic behaviours such as:

- Attack – direct pursuit of birds approaching the zone

- Perimeter – patrolling the boundary of the protected region

- Circle / Base-to-base – structured motion patterns

- Random – stochastic movement

- Return-to-base – regrouping behaviour

Different bundles represent qualitatively distinct approaches, for example:

- Aggressive – strong, direct repulsion

- Passive / Defensive – perimeter-focused and low-intervention

- Balanced – mixed behaviours

- Friendly / Attractive – drones that attract and lead birds

- Mixed – combinations of repelling and attracting drones

Strategies are evaluated statistically across multiple trials with different random seeds.

# Single-Drone Model

In the single-drone-type model, only one class of drone is active:

Repelling (scarecrow) drones
Birds actively avoid these drones and are pushed away from the protected zone.

This setup is used to isolate the effectiveness of repulsion-based strategies.

# Dual-Drone Model

In the dual-drone model, two drone types operate simultaneously:

- Repelling drones – prevent birds from entering the zone

- Attracting drones – draw birds away by leading or herding

This allows exploration of cooperative strategies where attraction and repulsion are combined to manage flock behaviour more subtly.

# Methods

- Birds and drones are represented as agents with positions and velocities in a 2D domain.

- Bird motion follows simple interaction rules (alignment, attraction, collision avoidance) modified by drone influence.

- Drones follow strategy-dependent control laws.

- Performance is measured using time-series metrics such as:

  -total bird-time spent inside the protected zone

  -peak number of birds in the zone

  -breach frequency and duration

  -convex disturbance measures penalising large incursions

Each strategy is evaluated over multiple stochastic trials and compared using aggregated statistics.
