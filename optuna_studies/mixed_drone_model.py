
import matplotlib.pyplot as plt
import numpy as np
from IPython.display import display, clear_output
import pandas as pd
import time
from random import randrange

# %%
# --- Real-world (SI) scaled simulation parameters ---
# Units: meters (m) for distances, seconds (s) for time, radians for angles

# Bird and drone speeds (user request):
v0 = 23.0            # bird speed in m/s (requested)
# keep the same drone-to-bird speed ratio as original (v0_d/v0 ≈ 1.0/1.5 ≈ 0.6667)
v0_d = v0    # drone nominal speed in m/s (~15.33 m/s)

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

# number of attractive drones
Nd_attract = 3

# number of scarecrow drones
Nd_scarecrow = 1

v0 = 23.0            # bird speed in m/s (requested)
# keep the same drone-to-bird speed ratio as original (v0_d/v0 ≈ 1.0/1.5 ≈ 0.6667)
v0_d_attract = v0 * 1.1  # drone nominal speed in m/s (~15.33 m/s)
v0_d_scarecrow = 0.667 * v0
# Maximum speeds (set to the nominal values above)
vmax = v0 # of birds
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

# Notes/assumptions:
# - Kept angle-noise `eta` as originally specified in radians (changeable).
# - Kept dt and Nt so total simulated time remains ~12 s; change dt or Nt if you want longer simulations or different temporal resolution.
# - If you prefer drones faster/slower than the ~0.667 ratio used here, tell me and I will update `v0_d` and `vmax_d`.


# %%
def norm(x, y):
    return np.sqrt(x**2 + y**2)

# %%
def initialize_birds(N,L, perimeter):
    '''
    Set initial positions, direction, and velocities for the birds
    '''
    # bird positions (initial uniform sample across the box)
    x = np.random.rand(N)*L
    y = np.random.rand(N)*L

    # Exclude birds from a perimeter
    # helper function
    def birds_in_perimeter(x,y,perimeter):
        mask = np.zeros_like(x, dtype=bool)
        for _, row in perimeter.iterrows():
            dx = x - row['x']
            dy = y - row['y']
            mask |= (dx*dx + dy*dy) <= ((row['radius']*1.1)**2)
        return mask

    # create the first mask
    mask = birds_in_perimeter(x,y,perimeter)

    while np.any(mask):
        n_bad = np.count_nonzero(mask)
        x[mask] = np.random.rand(n_bad) * L
        y[mask] = np.random.rand(n_bad) * L
        mask = birds_in_perimeter(x,y,perimeter)


    # bird velocities
    theta = 2 * np.pi * np.random.rand(N)
    vx = v0 * np.cos(theta)
    vy = v0 * np.sin(theta)

    return x, y, vx, vy, theta

# %%
# edited to make easier with multiple drones

def initialize_drone(Nd, L, perimeter):
    '''
    Set initial position, direction and velocities for the drones
    '''

    x = np.zeros(Nd, dtype='float64')
    y = np.zeros(Nd, dtype='float64')

    points, _ = perimeter.shape

    for i in range(Nd):
        x[i] = perimeter['x'][i%points]
        y[i] = perimeter['y'][i%points]

    # drone velocity
    theta = np.random.uniform(low=0, high=np.pi*2,size=Nd)
    vx = v0_d * np.cos(theta)
    vy = v0_d * np.sin(theta)

    return x, y, vx, vy, theta

# %%
def apply_boundary_conditions(x,y,L, perturbation=perturbation):
    '''
    Apply periodic boundary conditions
    ''' 

    # if the birds leave accross the y-axis
    # then put them in the other side with randomisation
    out_of_y = (x > L) | (x < 0) 
    out_of_x = (y > L) | (y < 0)

    # apply boundary conditinons
    x = x % L
    y = y % L

    # get the coordinates that we want to change
    y_change = y[out_of_y]
    x_change = x[out_of_x]

    # perturb by a random number between -perturb and perturb
    y_perturbation = np.random.uniform(low=-perturbation, high=perturbation, size=len(y_change))
    x_perturbation = np.random.uniform(low=-perturbation, high=perturbation, size=len(x_change))

    x_change += L * x_perturbation
    y_change += L * y_perturbation

    x[out_of_x] = x_change
    y[out_of_y] = y_change

    # apply boundary conditinons again
    x = x % L
    y = y % L

    return x, y

# %%
def update_positions(x,y,vx,vy,dt,L):
    '''
    Update the positions moving dt in the direction of the velocity
    and applying the boundary conditions
    '''
    
    # update positions
    x += vx*dt
    y += vy*dt
    
    # apply boundary conditions
    x, y = apply_boundary_conditions(x,y,L)
    return x, y

# %%
def get_cente_mass(x, y, Rsq):
    '''
    Compute the local center of mass in a circle of radius R around
    each bird
    '''
    N = len(x)
    com_x, com_y = np.zeros(N), np.zeros(N)
    for bird in range(N):
        neighbors = (x-x[bird])**2+(y-y[bird])**2 < Rsq
        com_x[bird] = np.mean(x[neighbors]) - x[bird]
        com_y[bird] = np.mean(y[neighbors]) - y[bird]
    return com_x, com_y

# %%
# get centre of mass of birds from drones perspective
# we should make the code for the drones vectorised.

def get_centre_mass_drone(x,y, xd, yd, Rdsq):
    """
    Compute the local centre of mass of birds from a drone's perspective.
    Returns the vector (dx, dy) from the drone to the centre of mass of birds
    within `Rdsq`. If no birds are within range, returns (0.0, 0.0) to avoid NaNs.
    """
    neighbors = (x - xd)**2 + (y - yd)**2 < Rdsq
    if np.any(neighbors):
        com_x = np.mean(x[neighbors]) - xd
        com_y = np.mean(y[neighbors]) - yd
    else:
        com_x, com_y = 0.0, 0.0
    return com_x, com_y

# %%
def avoid_collision(x, y, Arsq):
    '''
    Determine the velocity away from potential collisions
    '''
    N = len(x)
    col_vx, col_vy = np.zeros(N), np.zeros(N)
    for bird in range(N):
        neighbors = (x-x[bird])**2+(y-y[bird])**2 < Arsq
        col_vx[bird] = np.sum(x[bird] - x[neighbors])
        col_vy[bird] = np.sum(y[bird] - y[neighbors])
    return col_vx, col_vy
        

# %%
def towards_centre(x,y,perimeter):

    # if birds are within a radius of the perimeter points
    # then we add a vector towards that point to their velocity

    N = len(x)

    vx = np.zeros(N, dtype='float64')
    vy = np.zeros(N, dtype='float64')

    for _, row in perimeter.iterrows():
        dx = row['x'] - x
        dy = row['y'] - y

        mask = (dx*dx + dy*dy) <= ((row['radius'] * FoodAttract)**2)
        
        vx[mask] += dx[mask]
        vy[mask] += dy[mask]



    return vx, vy

# %%
def match_velocity(x, y, vx, vy, Rsq):
    '''
    Determine how to align to local velocities
    '''
    
    N = len(x)
    mat_x, mat_y = np.zeros(N), np.zeros(N)
    for i, bird in enumerate(range(N)):
        neighbors = (x-x[bird])**2+(y-y[bird])**2 < Rsq
        mat_x[i] = np.mean(vx[neighbors]) - vx[bird]
        mat_y[i] = np.mean(vy[neighbors]) - vy[bird]
    return mat_x, mat_y

# %%
def limit_speed(vx, vy, vmax):
    '''
    Imposes a maximum speed of the birds
    '''
    limit_x, limit_y = np.zeros_like(vx), np.zeros_like(vy)
    for i, (vel_x, vel_y) in enumerate(zip(vx, vy)):
        scale = min(1, vmax / norm(vel_x, vel_y))
        limit_x[i] = scale*vel_x
        limit_y[i] = scale*vel_y
    return limit_x, limit_y

# %% [markdown]
# <h3> Drone functions </h3>

# %%
def avoid_drone(x,y,xd,yd,Rdsq, Nd):

    # for each bird, find a vector to each drone if 
    # they are in a certain radius

    N = len(x)

    dx = np.zeros(N)
    dy = np.zeros(N)


    for d in range(Nd):

        # distance from bird to drone
        distance_from_drone = (x - xd[d])**2 + (y - yd[d])**2
        birds_near_drone = (distance_from_drone) < Rdsq

        x_birds_affected = x[birds_near_drone]
        y_birds_affected = y[birds_near_drone]

        # multiply the the effect by the inverse of the distance
        # this makes birds close to the drone very affraid of it
        close_distances = distance_from_drone[birds_near_drone] + 0.1 # stop division by 0


        x_bird_away_drone = x_birds_affected - xd[d]
        y_bird_away_drone = y_birds_affected - yd[d]

        dx[birds_near_drone] += (x_bird_away_drone * Rdsq) / close_distances
        dy[birds_near_drone] += (y_bird_away_drone * Rdsq) / close_distances


    return dx, dy

    

# %%
def attract_drone(x, y, xd, yd, Rdsq, Nd):


    N = len(x)
    dx = np.zeros(N)
    dy = np.zeros(N)

    for d in range(Nd):
        # distance from bird to drone
        dist_sq = (x - xd[d])**2 + (y - yd[d])**2

        # only near birds will follow the drones
        birds_near_drone = dist_sq < Rdsq

        x_birds_affected = x[birds_near_drone]
        y_birds_affected = y[birds_near_drone]

        x_bird_to_drone = xd[d] - x_birds_affected
        y_bird_to_drone = yd[d] - y_birds_affected

        dx[birds_near_drone] += x_bird_to_drone
        dy[birds_near_drone] += y_bird_to_drone

    return dx, dy

# %%
def update_theta(x,y,xd,yd,theta,Rsq,Rdsq,eta,N, Nd):
    '''
    Update theta to be the mean value plus a random amount between
    -eta/2 and eta/2
    '''
    #mean_theta = theta_away_from_drone(x,y,xd,yd,theta,Rdsq, N, Nd)
    theta = mean_theta + eta*(np.random.rand(N)-0.5)
    return theta

# %%
def update_velocities(vx,vy,theta):
    '''
    Update the velocities given theta
    '''
    vx = v0 * np.cos(theta)
    vy = v0 * np.sin(theta)

    return vx, vy

# %%
def step(x,y,vx,vy,Rsq,Arsq,vmax,N,dt,L, l_c, l_a, l_m):
    '''
    Compute a step in the dynamics:
    - update the positions
    - compute the new velocities
    '''
    x,y = update_positions(x,y,vx,vy,dt,L)
    x, y = apply_boundary_conditions(x, y, L)
    com_x, com_y =  get_cente_mass(x, y, Rsq)
    col_vx, col_vy =  avoid_collision(x, y, Arsq)
    mat_x, mat_y = match_velocity(x, y, vx, vy, Rsq)
    vx += l_c *com_x + l_a *col_vx + l_m * mat_x
    vy += l_c *com_y + l_a *col_vy + l_m * mat_y
    vx, vy = limit_speed(vx, vy, vmax)
    return x, y, vx, vy


## Attempt to incorporate both functions (above)
def bird_step(x,y,xd,yd,vx,vy,Rsq,Arsq,vmax,N, Nd,dt,L,l_c,l_a,l_m,Rdsq,perimeter,repel=True):

    # flock behaviours
    com_x, com_y = get_cente_mass(x, y, Rsq)
    vx += l_c * com_x
    vy += l_c * com_y

    col_vx, col_vy = avoid_collision(x, y, Arsq)
    vx += l_a * col_vx
    vy += l_a * col_vy

    mat_x, mat_y = match_velocity(x, y, vx, vy, Rsq)
    vx += l_m * mat_x
    vy += l_m * mat_x

    cent_x, cent_y = towards_centre(x,y,perimeter)
    vx += l_ct * cent_x
    vy += l_ct * cent_y

    # if we are testing scarecrow drone
    if repel:
        dr_x, dr_y = avoid_drone(x,y,xd,yd,Rdsq,Nd)
        vx += dr_x
        vy += dr_y

    # if we are testing friendly drone
    else:
        dr_x, dr_y = attract_drone(x,y,xd,yd,Rdsq,Nd)
        vx += dr_x
        vy += dr_y

    

    # add migration
    vx += MIGRATION
    
    # limit max speed
    vx, vy = limit_speed(vx, vy, vmax)

    eps = 0.05
    rand_x, rand_y = np.random.uniform(1-eps, 1+eps, size=N), np.random.uniform(1-eps, 1+eps, size=N)
    vx *= rand_x
    vy *= rand_y
    
    # update positions
    x, y = update_positions(x, y, vx, vy, dt, L)
    
    return x, y, vx, vy





# %% [markdown]
# ## Creating Strategies for Drones to Work

# %%
# Fly in Circles (strategy wrapper)
def strategy_circle(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=0.1):
    """
    Rotate drone heading by a small fixed `strength`. Returns (dvx, dvy, dtheta).
    """
    Nd = len(xd)

    # compute the new velocity components given a shift in theta
    new_vx = vx * np.cos(strength) - vy * np.sin(strength)
    new_vy = vx * np.sin(strength) + vy * np.cos(strength)

    # There is some double handling here since we add this back
    # to the original vectors again but it is needed for mixed strats
    dvx = new_vx - vx
    dvy = new_vy - vy
    dtheta = np.full(Nd, strength)
    return dvx, dvy

# Random movement (strategy wrapper)
def strategy_random(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=1.0):
    """
    Small random change in heading for each drone.
    """
    Nd = len(xd)

    dvx = 10 * strength*(np.random.rand(Nd) - 0.5)
    dvy = 10 * strength*(np.random.rand(Nd) - 0.5)


    return dvx, dvy



# Attack centre-of-mass (vectorised strategy)
def strategy_attack(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=1.0):
    """
    For each drone compute vector to local centre-of-mass of birds within Rdsq,
    return that as a velocity nudging vector (dvx, dvy). dtheta is left zero
    and actual heading is recomputed from velocities in the main step.
    """
    Nd = len(xd)
    dvx = np.zeros(Nd)
    dvy = np.zeros(Nd)
    for d in range(Nd):
        mask = (x - xd[d])**2 + (y - yd[d])**2 < Rdsq
        if np.any(mask):
            com_x = np.mean(x[mask]) - xd[d]
            com_y = np.mean(y[mask]) - yd[d]
            dvx[d] = strength * com_x
            dvy[d] = strength * com_y
    return dvx, dvy


def strategy_stay_in_perim(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=0.2, perimeter=perimeter2):
    '''
    gives a drone a signal to return to the closest base if the drone is outside of perimeter
    '''
    Nd = len(xd)
    dvx = np.zeros(Nd)
    dvy = np.zeros(Nd)

    for d in range(Nd): 
        # get all of the points in the perimeter
        px = perimeter['x'].to_numpy()
        py = perimeter['y'].to_numpy()
        pr = perimeter['radius'].to_numpy()

        # get the distance the drone is to each of those points
        distance = np.sqrt((px - xd[d]) ** 2 + (py - yd[d]) ** 2)


        # get how far out/inside the perimeter the drone is
        from_perimeter =  distance - pr

        # if the drone is further than the perimeter
        # distance from each of these points then we 
        # redirect the drone towards the perimeter
        if not (from_perimeter < 0).any():
            # get index of closest point
            i = np.argmin(from_perimeter)

            # get componenet of vector to that point
            dvx[d] = (px[i] - xd[d]) * strength
            dvy[d] = (py[i] - yd[d]) * strength



    return dvx, dvy


def strategy_retun_to_base(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=0.2, perimeter=perimeter2):
    '''
    assign each drone a base and update the drones velocity at each step to aim towards its base
    if there are too many bases for the drones then only update however many drones there are
        leave the other drones unchanged by this step
    if there not enough bases (more than one drone per base), then only update the first n drones
        where n is the number of bases
    '''
    
    Nd = len(xd)
    dvx = np.zeros(Nd)
    dvy = np.zeros(Nd)

    
    for i, (_idx, row) in enumerate(perimeter.iterrows()):
        if i >= Nd:
            break
        dvx[i] = (row['x'] - xd[i]) * strength
        dvy[i] = (row['y'] - yd[i]) * strength


    return dvx, dvy

def strategy_base_to_base(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=0.2, perimeter=perimeter2):
    '''
    change the base that the drone is attracted to every 60 seconds
    '''

    Nd = len(xd)
    dvx = np.zeros(Nd)
    dvy = np.zeros(Nd)

    row_nums = perimeter.shape[0]

    # get current time 
    current_time = iT * dt
    current_minute = current_time // 10

    for i in range(Nd):
        drone_base = (current_minute + i) % row_nums

        dvx[i] = (perimeter.iloc[int(drone_base)]['x'] - xd[i]) * strength
        dvy[i] = (perimeter.iloc[int(drone_base)]['y'] - yd[i]) * strength
        
    
    return dvx, dvy
    


def strategy_orbit_perimeter(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=0.2, perimeter=perimeter2, perim_factor=1.3):
    '''
    gives a drone a signal to straddle to the closest perimeter
    if the drone is outside of perimeter too close or too far 

    perim_factor tells the function how far from the perimeter we want to orbit
    if perim_factor = 1.2, then we stradle a path 1.2x the perimeter away form the centre point
    '''
    Nd = len(xd)
    dvx = np.zeros(Nd)
    dvy = np.zeros(Nd)

    # tolerance for path width (meters)
    path_width = 15

    for d in range(Nd): 
        # get all of the points in the perimeter
        px = perimeter['x'].to_numpy()
        py = perimeter['y'].to_numpy()
        pr = perimeter['radius'].to_numpy()

        # get the distance the drone is to each of those points
        distance = np.sqrt((px - xd[d]) ** 2 + (py - yd[d]) ** 2)

        # get how far out/inside the perimeter the drone is
        from_perimeter =  distance - pr * perim_factor

        # closest point
        i = np.argmin(from_perimeter)
        closest_perim = from_perimeter[i]


        # vector pointing to closest point
        rx = px[i] - xd[d]
        ry = py[i] - yd[d]

        # rx_ry_norm = np.linalg.norm((rx,ry))

        # rx = rx / rx_ry_norm
        # ry = ry / rx_ry_norm

        # vector components perpandicular (in clockwise direction) to closes point vector
        dvx[d] = ry * strength
        dvy[d] = -rx * strength


        # if the drone is outside the path then we need to nudge it in the right direction
        if abs(closest_perim) > path_width:
            # scaled by closest_perim repels if too close and attracts if too far
            dvx[d] = np.sign(closest_perim) * rx * strength
            dvy[d] = np.sign(closest_perim) * ry * strength


    return dvx, dvy


def strategy_lead_flock_away(x,y, xd, yd, vx, vy, Rdsq, vmax_d, iT, strength=0.2, perimeter=perimeter2, follow_limit=100):
    '''
    if there are a certain amount of birds following a drone,
    then make the drone fly directly away from the perimeter
    '''
    Nd = len(xd)
    dvx = np.zeros(Nd)
    dvy = np.zeros(Nd)
    for d in range(Nd):
        mask = (x - xd[d])**2 + (y - yd[d])**2 < Rdsq
        number_of_birds = int(np.count_nonzero(mask))
        
        if number_of_birds >= follow_limit:
            points = perimeter.shape[0]
            # choose random point to fly away from
            row = d % points

            dvx[d] = - (perimeter.iloc[row]['x'] - xd[d]) * strength
            dvy[d] = - (perimeter.iloc[row]['y'] - yd[d]) * strength


    return dvx, dvy

# Registry of available strategies
STRATEGY_REGISTRY = {
    'attack': strategy_attack,
    'circle': strategy_circle,
    'random': strategy_random,
    'perimeter': strategy_stay_in_perim,
    'return_to_base': strategy_retun_to_base,
    'lead_flock_away': strategy_lead_flock_away,
    'orbit_perimeter': strategy_orbit_perimeter,
    'base_to_base': strategy_base_to_base
}

# %% [markdown]
# ## Drone Step

# %%
def drone_step(x, y, xd, yd, vx, vy, dt, vmax_d, iT, strategies=None, strategy_weights=None, strategy_params=None):
    """
    Modular, vectorised drone update allowing multiple strategies.
    Parameters:
      - strategies: list of strategy names (strings) or callables. Default ['attack'].
      - strategy_weights: dict name->weight to scale each strategy's output.
      - strategy_params: dict name->dict of kwargs passed to that strategy.
    Each strategy callable must have signature
      fn(x,y,xd,yd,vx,vy,Rdsq,vmax_d, **params) -> (dvx, dvy)
    Returns updated (xd, yd, vx, vy).
    """
    if strategies is None:
        strategies = ['attack']
    if strategy_weights is None:
        strategy_weights = {}
    if strategy_params is None:
        strategy_params = {}
    vxd = vx.copy()
    vyd = vy.copy()
    Nd = len(xd)
    total_dvx = np.zeros(Nd)
    total_dvy = np.zeros(Nd)
    total_dtheta = np.zeros(Nd)


    for strat in strategies:
        if callable(strat):
            fn = strat
            name = getattr(strat, '__name__', 'callable')
        else:
            name = strat
            fn = STRATEGY_REGISTRY.get(name)
            if fn is None:
                raise ValueError(f"Unknown drone strategy: {name}")
        params = strategy_params.get(name, {})
        sdvx, sdvy = fn(x, y, xd, yd, vxd, vyd, Rdsq, vmax_d, iT, **params)
        weight = strategy_weights.get(name, 1.0)
        total_dvx += weight * sdvx
        total_dvy += weight * sdvy


    # avoid collisions with other drones
    ca_vx, ca_vy = avoid_collision(xd, yd, DArsq)

    # add the changes in velocities from strategies and avoid collision
    vxd = vxd + total_dvx + (ca_vx * 0.3)
    vyd = vyd + total_dvy + (ca_vy * 0.3)
    # enforce maximum drone speed safely
    speeds = np.sqrt(vxd**2 + vyd**2)
    scale = np.ones_like(speeds)
    nonzero = speeds > 1e-12
    scale[nonzero] = np.minimum(1.0, vmax_d / speeds[nonzero])
    vxd = vxd * scale
    vyd = vyd * scale


    # update positions with periodic boundary conditions
    xd, yd = update_positions(xd, yd, vxd, vyd, dt, L)
    return xd, yd, vxd, vyd

# %% [markdown]
# ## Count birds in perimeter

# %%

def birds_in_zone(x, y, perimeter):
    mask = np.zeros_like(x, dtype=bool)
    for _, row in perimeter.iterrows():
        dx = x - row['x']
        dy = y - row['y']
        mask |= (dx*dx + dy*dy) <= (row['radius']**2)
    return int(np.count_nonzero(mask))

# %%
def update_quiver(q,x,y,vx,vy):
    '''
    Update a quiver with new position and velocity information
    This is only used for plotting
    '''
    q.set_offsets(np.column_stack([x,y]))
    q.set_UVC(vx,vy)
    return q

# %%
 # Plot perimeter points and circles (if DataFrames exist)
from matplotlib.patches import Circle

def plot_perimeter(ax, df, edgecolor='red', facecolor='none', alpha=0.4):
    for _, row in df.iterrows():
        # plot centre point
        ax.plot(row['x'], row['y'], 'o', color=edgecolor)
        # add circle patch around the point
        circ = Circle((row['x'], row['y']), row['radius'], edgecolor=edgecolor, facecolor=facecolor, alpha=alpha)
        # make the perimeter circle more visible: thicker line and drawn on top
        circ.set_linewidth(2.0)
        circ.set_zorder(10)
        ax.add_patch(circ)






