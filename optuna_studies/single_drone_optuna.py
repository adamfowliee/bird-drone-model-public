from whole_model import initialize_birds, initialize_drone, bird_step, drone_step, birds_in_zone
import optuna
import logging
import sys
import numpy as np
import pandas as pd


# --- Real-world (SI) scaled simulation parameters ---
# Units: meters (m) for distances, seconds (s) for time, radians for angles

# Bird and drone speeds (user request):
v0 = 23.0            # bird speed in m/s (requested)
# keep the same drone-to-bird speed ratio as original (v0_d/v0 ≈ 1.0/1.5 ≈ 0.6667)
v0_d = v0 * 0.667  # drone nominal speed in m/s (~15.33 m/s)

# Domain size
L = 1000.0          # box size in meters (requested)

# Interaction / sensor radii scaled proportionally to original setup (original L=10)
# original proportions: R=1 (0.1 L), Ar=0.05 (0.005 L), DAr=1.5 (0.15 L), Rd=3 (0.3 L)
R = 0.1 * L         # bird interaction radius (m) -> 100 m
Rsq = R**2
Ar = 0.005 * L      # bird avoidance radius (m) -> 5 m
Arsq = Ar**2

DAr = 0.05 * L      # drone avoidance radius (m) -> 50 m  (how far the drones react with eachotehr)
DArsq = DAr**2

Rd = 0.05 * L        # drone reaction radius (m) -> 50 m (how far the birds react to the drones)
Rdsq = Rd**2

# how far from the point will the birds be attracted to the point
FoodAttract = 2.4     # a multiple of the radius

# migration effect
MIGRATION = -3


# perturbation amount for when they leave the boundary
perturbation = 1

# Time stepping: keep original temporal resolution (seconds) unless you want to change it
dt = 0.30            # time step in seconds
Nt = 400             # number of time steps (total simulated time = Nt*dt = 12 s)

# Population sizes (unchanged)
N = 1000           # number of birds
Nd = 3             # number of drones

# Maximum speeds (set to the nominal values above)
vmax = v0
vmax_d = v0_d

# Dimensionless flocking weights (keep as originally chosen)
l_c = 0.2
l_a = 0.3
l_m = 0.4
l_ct = 0.02


# Notes/assumptions:
# - Kept angle-noise `eta` as originally specified in radians (changeable).
# - Kept dt and Nt so total simulated time remains ~12 s; change dt or Nt if you want longer simulations or different temporal resolution.
# - If you prefer drones faster/slower than the ~0.667 ratio used here, tell me and I will update `v0_d` and `vmax_d`.


# create a perimeter for the drones to protect
# radii scaled to the domain `L` so they are visible when `L` is large
perimeter2 = pd.DataFrame({'x': [400, 400, 520], 'y': [400, 520, 520], 'radius': [75, 100, 75]})


Nd = 6           # number of drones

def objective(trial):

    np.random.seed(0)

    attack_w = trial.suggest_float("attack_w", 0, 0.85)
    random_w = trial.suggest_float("random_w", 0, 0.85)
    perimeter_w = trial.suggest_float("perimeter_w", 0, 0.85)
    return_to_base_w = trial.suggest_float("return_to_base_w", 0, 0.85)
    circle_w = trial.suggest_float("circle_w", 0,0.85)
    
    lead_flock_w = 0 #trial.suggest_float("lead_flock_w", 0, 0.85)
    orbit_perimeter_w = 0 #trial.suggest_float("orbit_perimeter_w", 0, 0.85)
    lead_flock_n = 0 #trial.suggest_int("lead_flock_n", 20, 800)


    
    # get the initial configuration
    x, y, vx, vy, theta = initialize_birds(N,L, perimeter=perimeter2)
    xd, yd, vxd, vyd, drone_theta = initialize_drone(Nd, L, perimeter=perimeter2)


    # choose the strategies you want to use
    strategies = [ 'attack', 'random', 'circle', 'lead_flock_away', 'orbit_perimeter']

    # assign different weights to them
    # this does not need to add up to one
    # it just makes the impact of one strategy different
    # you don't have to use this, the drone_step function
    #   will just asign a weight of 1 to all strats that don't
    #   have a weight

    #weights = {'attack': 0.35, 'circle': 0.9, 'random': 0.30, 'perimeter': 0.30, 'return_to_base': 0.2}

    # pass in the specific parameters needed by each strategy function
    # strength here is kind of the same as weight, may be useful for other strats,
    #    but right now it is a bit redundant.
    params = {'attack': {'strength': attack_w},
                'circle': {'strength': circle_w}, 
                'perimeter': {'perimeter': perimeter2, 'strength': perimeter_w}, 
                'random': {'strength': random_w},
                'return_to_base': {'strength': return_to_base_w, 'perimeter': perimeter2},
                'lead_flock_away': {'strength': lead_flock_w, 'perimeter': perimeter2, 'follow_limit': lead_flock_n},
                'orbit_perimeter': {'strength': orbit_perimeter_w, 'perimeter': perimeter2}}
    zone_breach = []


    for iT in range(Nt):
        x,y,vx,vy = bird_step(x,y,xd,yd,vx,vy,Rsq,Arsq,vmax,N, Nd,dt,L,l_c,l_a,l_m,Rdsq,perimeter=perimeter2, repel=True)
        xd,yd,vxd,vyd = drone_step(x,y,xd,yd,vxd,vyd,dt, strategies=strategies, strategy_weights=None, strategy_params=params)

        # count the number of birds in the zone at each timestep
        zone_breach.append(birds_in_zone(x,y,perimeter2))

    return np.sum(zone_breach)


# Add stream handler of stdout to show the messages
optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
study_name = "6_drone_study"  # Unique identifier of the study.
storage_name = "sqlite:///{}.db".format(study_name)
study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=True)
study.optimize(objective, n_trials=120)













