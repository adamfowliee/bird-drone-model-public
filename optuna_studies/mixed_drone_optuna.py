from mixed_drone_model import initialize_birds, initialize_drone, bird_step, drone_step, birds_in_zone
import optuna
import logging
import sys
import numpy as np
import pandas as pd

# %%
# --- Real-world (SI) scaled simulation parameters ---
# Units: meters (m) for distances, seconds (s) for time, radians for angles

# Bird and drone speeds (user request):
v0 = 23.0            # bird speed in m/s (requested)
# keep the same drone-to-bird speed ratio as original (v0_d/v0 ≈ 1.0/1.5 ≈ 0.6667)
v0_d_attract = v0 * 1.1  # drone nominal speed in m/s (~15.33 m/s)
v0_d_scarecrow = 0.667 * v0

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


# Maximum speeds (set to the nominal values above)
vmax = v0
vmax_d = v0
vmax_d_attract = v0_d_attract
vmax_d_scare = v0_d_scarecrow

# Dimensionless flocking weights (keep as originally chosen)
l_c = 0.2
l_a = 0.3
l_m = 0.4
l_ct = 0.02


# create a perimeter for the drones to protect
# radii scaled to the domain `L` so they are visible when `L` is large


# initialise birds to stay out of a certain perimeter
perimeter2 = pd.DataFrame({'x': [400, 400, 520], 'y': [400, 520, 520], 'radius': [75, 100, 75]})

def objective(trial):
    # attractive drone parameters
    #attack_w = trial.suggest_float("attack_w", 0, 0.85)
    #lead_flock_w = trial.suggest_float("lead_flock_w", 0, 0.85)
    #orbit_perimeter_w = trial.suggest_float("orbit_perimeter_w", 0, 0.85)
    #lead_flock_n = trial.suggest_int("lead_flock_n", 20, 800)
    
    # scary drone parameters
    attack_w_scarecrow = trial.suggest_float("attack_w_scarecrow", 0, 0.85)
    circle_w = trial.suggest_float("circle_w", 0, 0.85)
    perimeter_w = trial.suggest_float("perimeter_w", 0, 0.85)
    #return_to_base_w = trial.suggest_float("return_to_base_w", 0, 0.85)
    base_to_base_w = trial.suggest_float("base_to_base_w", 0, 0.85)
    random_w = trial.suggest_float('random_w', 0, 0.85)
    
    
    # number of attractive drones
    Nd_attract = 0#trial.suggest_int("Nd_attract", 1,5)
    
    # number of scarecrow drones
    Nd_scarecrow = 6# - Nd_attract
    
    
    # get the initial configuration
    x, y, vx, vy, theta = initialize_birds(N,L, perimeter=perimeter2)
    xd, yd, vxd, vyd, drone_theta = initialize_drone(Nd_attract, L, perimeter=perimeter2)
    xd_a, yd_a, vxd_a, vyd_a, drone_theta_a = initialize_drone(Nd_scarecrow, L, perimeter=perimeter2)
    
    
    # choose the strategies you want to use
    strategies_attract = [ 'attack', 'lead_flock_away', 'orbit_perimeter']
    strategies_scarecrow = [ 'attack', 'random', 'perimeter', 'return_to_base', 'circle']
    
    # pass in the specific parameters needed by each strategy function
    # strength here is kind of the same as weight, may be useful for other strats,
    #    but right now it is a bit redundant.
    # params_attract = {'attack': {'strength': attack_w},
    #                 'lead_flock_away': {'strength': lead_flock_w, 'perimeter': perimeter2, 'follow_limit': lead_flock_n},
    #                 'orbit_perimeter': {'strength': orbit_perimeter_w, 'perimeter': perimeter2}}
    
    
    params_scarecrow = {'attack': {'strength': attack_w_scarecrow},
                    'circle': {'strength': circle_w}, 
                    'perimeter': {'perimeter': perimeter2, 'strength': perimeter_w}, 
                    'return_to_base': {'strength': return_to_base_w, 'perimeter': perimeter2},
                    'base_to_base': {'strength': base_to_base_w, 'perimeter': perimeter2},
                       'random': random_w}
    
    
    zone_breach = []
    
    for iT in range(Nt):
        x,y,vx,vy = bird_step(x,y,xd_a,yd_a,vx,vy,Rsq,Arsq,vmax,N, Nd_scarecrow,dt,L,l_c,l_a,l_m,Rdsq,perimeter=perimeter2, repel=True)
        xd_a,yd_a,vxd_a,vyd_a = drone_step(x,y,xd_a,yd_a,vxd_a,vyd_a,dt, vmax_d_scare, iT=iT, strategies=strategies_scarecrow, strategy_weights=None, strategy_params=params_scarecrow)
    
        x,y,vx,vy = bird_step(x,y,xd,yd,vx,vy,Rsq,Arsq,vmax,N, Nd_attract,dt,L,l_c,l_a,l_m,Rdsq,perimeter=perimeter2, repel=False)
        xd,yd,vxd,vyd = drone_step(x,y,xd,yd,vxd,vyd,dt,vmax_d_attract, iT, strategies=strategies_attract, strategy_weights=None, strategy_params=params_attract)
    
        # count the number of birds in the zone at each timestep
        zone_breach.append(birds_in_zone(x,y,perimeter2))

    return np.sum(zone_breach)



# Add stream handler of stdout to show the messages
optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
study_name = "final_db"  # Unique identifier of the study.
storage_name = "sqlite:///{}.db".format(study_name)
study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=True)
study.optimize(objective, n_trials=250)


























from mixed_drone_model import initialize_birds, initialize_drone, bird_step, drone_step, birds_in_zone
import optuna
import logging
import sys
import numpy as np
import pandas as pd

# %%
# --- Real-world (SI) scaled simulation parameters ---
# Units: meters (m) for distances, seconds (s) for time, radians for angles

# Bird and drone speeds (user request):
v0 = 23.0            # bird speed in m/s (requested)
# keep the same drone-to-bird speed ratio as original (v0_d/v0 ≈ 1.0/1.5 ≈ 0.6667)
v0_d_attract = v0 * 1.1  # drone nominal speed in m/s (~15.33 m/s)
v0_d_scarecrow = 0.667 * v0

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


# Maximum speeds (set to the nominal values above)
vmax = v0
vmax_d = v0
vmax_d_attract = v0_d_attract
vmax_d_scare = v0_d_scarecrow

# Dimensionless flocking weights (keep as originally chosen)
l_c = 0.2
l_a = 0.3
l_m = 0.4
l_ct = 0.02


# create a perimeter for the drones to protect
# radii scaled to the domain `L` so they are visible when `L` is large


# initialise birds to stay out of a certain perimeter
perimeter2 = pd.DataFrame({'x': [400, 400, 520], 'y': [400, 520, 520], 'radius': [75, 100, 75]})

def objective(trial):
    # attractive drone parameters
    attack_w = trial.suggest_float("attack_w", 0, 0.85)
    lead_flock_w = trial.suggest_float("lead_flock_w", 0, 0.85)
    orbit_perimeter_w = trial.suggest_float("orbit_perimeter_w", 0, 0.85)
    lead_flock_n = trial.suggest_int("lead_flock_n", 20, 800)
    
    # scary drone parameters
    attack_w_scarecrow = trial.suggest_float("attack_w_scarecrow", 0, 0.85)
    circle_w = trial.suggest_float("circle_w", 0, 0.85)
    perimeter_w = trial.suggest_float("perimeter_w", 0, 0.85)
    return_to_base_w = trial.suggest_float("return_to_base_w", 0, 0.85)
    base_to_base_w = trial.suggest_float("base_to_base_w", 0, 0.85)
    
    
    # number of attractive drones
    Nd_attract = trial.suggest_int("Nd_attract", 1,5)
    
    # number of scarecrow drones
    Nd_scarecrow = 6 - Nd_attract
    
    
    # get the initial configuration
    x, y, vx, vy, theta = initialize_birds(N,L, perimeter=perimeter2)
    xd, yd, vxd, vyd, drone_theta = initialize_drone(Nd_attract, L, perimeter=perimeter2)
    xd_a, yd_a, vxd_a, vyd_a, drone_theta_a = initialize_drone(Nd_scarecrow, L, perimeter=perimeter2)
    
    
    # choose the strategies you want to use
    strategies_attract = [ 'attack', 'random', 'lead_flock_away', 'orbit_perimeter']
    strategies_scarecrow = [ 'attack', 'random', 'perimeter', 'return_to_base', 'circle', 'base_to_base']
    
    # pass in the specific parameters needed by each strategy function
    # strength here is kind of the same as weight, may be useful for other strats,
    #    but right now it is a bit redundant.
    params_attract = {'attack': {'strength': attack_w},
                    'lead_flock_away': {'strength': lead_flock_w, 'perimeter': perimeter2, 'follow_limit': lead_flock_n},
                    'orbit_perimeter': {'strength': orbit_perimeter_w, 'perimeter': perimeter2}}
    
    
    params_scarecrow = {'attack': {'strength': attack_w_scarecrow},
                    'circle': {'strength': circle_w}, 
                    'perimeter': {'perimeter': perimeter2, 'strength': perimeter_w}, 
                    'return_to_base': {'strength': return_to_base_w, 'perimeter': perimeter2},
                    'base_to_base': {'strength': base_to_base_w, 'perimeter': perimeter2}}
    
    
    zone_breach = []
    
    for iT in range(Nt):
        x,y,vx,vy = bird_step(x,y,xd_a,yd_a,vx,vy,Rsq,Arsq,vmax,N, Nd_scarecrow,dt,L,l_c,l_a,l_m,Rdsq,perimeter=perimeter2, repel=True)
        xd_a,yd_a,vxd_a,vyd_a = drone_step(x,y,xd_a,yd_a,vxd_a,vyd_a,dt, vmax_d_scare, iT=iT, strategies=strategies_scarecrow, strategy_weights=None, strategy_params=params_scarecrow)
    
        x,y,vx,vy = bird_step(x,y,xd,yd,vx,vy,Rsq,Arsq,vmax,N, Nd_attract,dt,L,l_c,l_a,l_m,Rdsq,perimeter=perimeter2, repel=False)
        xd,yd,vxd,vyd = drone_step(x,y,xd,yd,vxd,vyd,dt,vmax_d_attract, iT, strategies=strategies_attract, strategy_weights=None, strategy_params=params_attract)
    
        # count the number of birds in the zone at each timestep
        zone_breach.append(birds_in_zone(x,y,perimeter2))

    return np.sum(zone_breach)



# Add stream handler of stdout to show the messages
optuna.logging.get_logger("optuna").addHandler(logging.StreamHandler(sys.stdout))
study_name = "final_db"  # Unique identifier of the study.
storage_name = "sqlite:///{}.db".format(study_name)
study = optuna.create_study(study_name=study_name, storage=storage_name, load_if_exists=True)
study.optimize(objective, n_trials=250)


























