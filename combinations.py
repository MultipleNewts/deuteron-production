# %%
from four_vectors import FourVector
import data_parser as dp
import dal_raklev_equations as dr
import numpy as np
import random

# define valid pairings of Hadrons to make deuterons
valid_combs = [
    [dp.Hadron.PROTON, dp.Hadron.NEUTRON],
    [dp.Hadron.NEUTRON, dp.Hadron.PROTON],
]

# expands the above for the Dal-Raklev model
DR_valid_combs = [
    [dp.Hadron.PROTON, dp.Hadron.NEUTRON],
    [dp.Hadron.NEUTRON, dp.Hadron.PROTON],
    [dp.Hadron.PROTON, dp.Hadron.PROTON],
    [dp.Hadron.NEUTRON, dp.Hadron.NEUTRON],
]

# constants used throughout code
deut_mass = 1.8756129
pi0_mass = 0.1349768
pi_pm_mass = 0.13957039


# finds the valid combinations of particles,
# ensuring they are a valid combo listed above and the same MatterType
def get_all_pairs(particles):
    pairs = []
    if pairs is not None:
        for i, p1 in enumerate(particles):
            for p2 in particles[i+1:]:
                combi = [p1.particle, p2.particle]
                if (p2.mat_type == p1.mat_type) and (combi in valid_combs):
                    pairs.append(dp.Pairing(p1.mat_type, np.array([p1, p2])))
        pairs_list = np.array(pairs)
        np.random.shuffle(pairs_list)
        return pairs_list
    else:
        return np.array([])


# computes k for a pair of particles
def find_k(particles):
    p1 = particles[0]
    p2 = particles[1]
    p_diff = (p1 - p2).p[1:]
    return np.sqrt(np.sum(np.power(p_diff, 2)))


# validates the pair using the k-cutoff method
def validate_pair(pair, cutoff):
    pair.com()
    k = find_k(pair.particles)
    pair.lab()
    if k <= cutoff:
        return True
    return False


# uses the Dal-Raklev model to determine the decay pathway based on k
def dr_validate(pair):
    pair.com()
    k = find_k(pair.particles)
    pair.lab()
    types = [pair.particles[0].particle, pair.particles[1].particle]
    sigmas = []
    sigmas.append(dr.pn_dg_cross(k))
    sigmas.append(dr.hh_pi0_cross(k, types))
    sigmas.append(dr.hh_dpi_cross(k))
    sigmas.append(dr.pn_pipm_cross(k))
    if (k < 0.3) or (k > 3):
        return 0
    else:
        sigmas = np.array(sigmas)
        weights = sigmas/np.sum(sigmas)
        total = np.sum(sigmas)
        sigmas /= total
        options = [1, 2, 3, 4]
        choice = random.choices(options, weights=weights)
        return choice


# forms valid particle pairs that could make deuterons using the coalescence model
def get_valid_pairs(event, max_depth, cutoff):
    particles = event.particles
    pairs = get_all_pairs(particles)
    valid_pairs = []
    itr = 0
    while (pairs.size != 0) and (itr < max_depth):
        itr += 1
        for pair in pairs:
            if validate_pair(pair, cutoff):
                valid_pairs.append(pair)
                for part in valid_pairs[-1].particles:
                    particles = np.delete(particles, np.where(particles == part))
                pairs = get_all_pairs(particles)
                np.random.shuffle(pairs)
                break
    return np.array(valid_pairs)


# forms valid particle pairs that could make deuterons using the Dal-Raklev model
def get_dr_valid_pairs(event, max_depth):
    particles = event.particles
    pairs = get_all_pairs(particles)
    valid_pairs = []
    itr = 0
    while (pairs.size != 0) and (itr < max_depth):
        itr += 1
        for pair in pairs:
            pathway = dr_validate(pair)
            if pathway != 0:
                pair.set_pathway(pathway)
                valid_pairs.append(pair)
                for part in valid_pairs[-1].particles:
                    particles = np.delete(particles, np.where(particles == part))
                pairs = get_all_pairs(particles)
                np.random.shuffle(pairs)
                break
    return np.array(valid_pairs)


# after the decay we consider the Deuteron and then all other products as a single combined system
# depending on the decay pathway, the common momentum of the Deuteron and Other Products in the CoM
# frame is calculated thusly
def get_common_p(invar_mass, path):
    m1 = deut_mass
    if path == 2:
        m2 = (2/3)*pi_pm_mass+(1/3)*pi0_mass + pi0_mass
    elif path == 3:
        m2 = (2/3)*pi_pm_mass+(1/3)*pi0_mass
    elif path == 4:
        m2 = 2*pi_pm_mass
    else:
        m2 = 0

    term1 = (np.power(invar_mass, 2) - np.power((m1+m2), 2))
    term2 = (np.power(invar_mass, 2) - np.power((m1-m2), 2))
    scale = 1/(2*invar_mass)
    return scale*np.sqrt(term1*term2)


# forms deuterons from valid pairings using the Dal-Raklev model
def form_dr_deuterons(event, max_depth=50):
    valid_pairs = get_dr_valid_pairs(event, max_depth)
    deuterons = []
    if valid_pairs.size != 0:
        for pair in valid_pairs:
            pair.com()
            X = pair.get_inter_particle()
            pair.lab()
            invar_mass = X.p[0]
            p_mag = get_common_p(invar_mass, pair.pathway)
            p_vect = p_mag * isotropic_sample()
            E = np.sqrt((invar_mass**2) + (np.sum(p_vect)**2))
            fv = FourVector([E, *p_vect])
            d = dp.Deuteron(pair.mat_type, fv, pair.cm_velo, pair.pathway)
            d.lab()
            deuterons.append(d)
        return deuterons
    return None


# samples isotropically on a unit sphere
def isotropic_sample():
    """
        Returns a uniformly random direction on a sphere

        Returns
        -------
        vct : `array`
            the coordinates of the unit vector (i.e. from origin to `vct`) of form `[x,y,z]`
    """
    phi = np.random.uniform(0, 2*np.pi)
    theta = np.arccos(np.random.uniform(-1, 1))
    coords = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
    return coords


# forms deuterons from valid pairings using the coalescence model
def form_deuterons(event, max_depth=50, cutoff=0.1):
    valid_pairs = get_valid_pairs(event, max_depth, cutoff)
    deuterons = []
    if valid_pairs.size != 0:
        for pair in valid_pairs:
            pair.com()
            X = pair.get_inter_particle()
            invar_mass = X.p[0]
            pair.lab()
            p_mag = ((invar_mass**2)-(deut_mass**2))/(2*invar_mass)
            p_vect = p_mag * isotropic_sample()
            E = np.sqrt((invar_mass**2) + (np.sum(p_vect)**2))
            fv = FourVector([E, *p_vect])
            d = dp.Deuteron(pair.mat_type, fv, pair.cm_velo)
            d.lab()
            deuterons.append(d)
        return deuterons
    return None

# %%
