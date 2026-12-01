import numpy as np
import matplotlib.pyplot as plt

"""F-16C Block 50 Aircraft Parameters"""
MTOW = 19200        # kg
OEW = 8600          # kg
payload = 7700      # kg
M_cruise = 0.9
M_max = 2.0
R_combat = 550e3    # m, approx
R_ferry = 4200e3    # m, approx
h_ceiling = 15200   # m


"""F100 ENGINE input data"""
# cycle
BPR = 0.36
m_corr = 100        # kg/s
PR_fan = 3.8
OPR = 32
PR_hpc = OPR / PR_fan
TIT = 1700          # K
T_ab = 2200         # K, wet only

# efficiencies
eta_c = 0.85
eta_t = 0.87
eta_m = 0.99
eta_cc = 0.99
eta_ab = 0.97
PR_cc = 0.95

# dry / wet
PR_ab = {'dry': 0.97, 'wet': 0.94}
eta_n = {'dry': 0.98, 'wet': 0.96}

# gas properties
cp_a, k_a = 1000, 1.4
cp_g, k_g = 1150, 1.33
R_a = cp_a * (k_a - 1) / k_a
R_g = cp_g * (k_g - 1) / k_g
LHV = 43e6          # J/kg

# reference for corrected mass flow
T_ref, p_ref = 288.15, 101325

cases = [(0.9, 'dry'), (0.9, 'wet'), (2.0, 'wet')]



"""1. Calculate engine parameters"""



"""2. Calculate the thrust"""




"""3. T-s diagrams"""




"""4. Calculate efficiencies and Sankey diagram"""