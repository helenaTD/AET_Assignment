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
#Functions definition for the stages of the engine
def inlet_cond(M, pa, Ta): # 0 - 2
    T_ta = Ta* (1 + (k_a-1)/2*M**2)
    p_ta = pa* (1 + (k_a-1)/2 *M**2)**(k_a/(k_a-1))
    #no inlet pressure loss specified
    T_t2 = T_ta
    p_t2 = p_ta
    m_inlet = m_corr * (p_t2/p_ref) / (T_t2/T_ref)**0.5
    m_core = m_inlet/(1+BPR)
    m_bp = m_inlet*BPR/(1+BPR)
    m_21 = float(m_core)
    m_13 = float(m_bp)
    return T_t2, p_t2, m_inlet, m_21, m_13

def fan_cond(p_t2, T_t2, m_inlet): # 2 - 21, 3 -13
    p_t21 = PR_fan * p_t2
    p_t13 = float(p_t21) 
    T_t21 = T_t2 * (1 + 1/eta_c* ((p_t21/p_t2)**((k_a-1)/k_a) - 1))
    T_t13 = float(T_t21)
    W_fan = m_inlet * cp_a * (T_t21 - T_t2)
    return p_t13, p_t21, T_t13, T_t21

def HPC_cond(p_t2, T_t21, p_t21, m_21): # 25 - 3, 21=25
    p_t3 = OPR * p_t2 #usinf overall pressure ratio, so from stage 2
    T_t25 = T_t21
    p_t25 = p_t21
    T_t3 = T_t25 * (1 + 1/eta_c *( (p_t3/p_t25)**((k_a-1)/k_a)- 1))
    m_3 = m_21
    m_25= float(m_3)
    W_HCP = m_3 * cp_a *(T_t3 - T_t25)
    return p_t3, T_t3, T_t25, p_t25, m_3, m_25, W_HCP

def CombC_cond(m_3, T_t3, p_t3): # 3 - 4
    T_t4 = TIT
    m_f = (m_3*cp_g *(T_t4 - T_t3))/(eta_cc*LHV)
    m_4 = m_3 + m_f
    p_t4 = PR_cc * p_t3
    return p_t4, T_t4, m_4, m_f

def HPT_cond(W_HCP, m_4, T_t4, p_t4): # 4 - 45
    #Drives the HPC
    T_t45 = T_t4 - (W_HCP/(eta_m* m_4* cp_g))
    p_t41 = p_t4
    p_t45 = p_t4 * (1 - 1/eta_t*(1 - T_t45/T_t4))**(k_g/(k_g-1))
    T_t41 = T_t45/ (1 - eta_t * (1 - (p_t45/p_t41)** ((k_g-1)/k_g)))
    m_45 = m_4
    return p_t45, T_t45, m_45, p_t41, T_t41

def LPT_cond(W_fan, T_t45, m_45, p_t45): #45 - 5
    # drives the whole fan 
    T_t5 = T_t45 - (W_fan)/(eta_m*m_45* cp_g)
    p_t5  = p_t45 * (1 - 1/eta_t*(1 - T_t5/T_t45))**(k_g/(k_g-1))
    m_5 = float(m_45)
    return p_t5, T_t5, m_5

# Bypass (13 - 16): unchanged (assumption)
# Core nozzle ( 5 - 6)  : unchanged (assumption)

def mixer(m_5, T_t5, p_t5, m_13, T_t13, p_t13):  # 6 + 16 - 64
    m_64 = m_5 + m_13
    T_t64 = (m_5*cp_g*T_t5 + m_13*cp_a*T_t13) / (m_5*cp_g + m_13*cp_a)
    p_t64 = (m_5*p_t5 + m_13*p_t13) / m_64   
    print("p_t6/p_t16 =", p_t5/p_t13)     # theres a mismatch in pressures  
    return m_64, T_t64, p_t64

def AB_cond(mode, m_64, T_t64, p_t64): # 64 - 7
    p_t7 = PR_ab[mode] * p_t64    
    if mode == 'dry':
        T_t7, m_f_ab = T_t64, 0
    else:
        T_t7 = float(T_ab)
        m_f_ab = m_64*cp_g*(T_t7 - T_t64) / (eta_ab*LHV)
    m_7 = m_64 + m_f_ab
    return p_t7, T_t7, m_7, m_f_ab

def nozzle_cond(mode, m_7, T_t7, p_t7, pa):  # 7 - 8
    en = eta_n[mode]
    PR_crit = (1 - 1/en*(k_g-1)/(k_g+1))**(-k_g/(k_g-1))
    if p_t7/pa > PR_crit:  # choked
        T_8 = 2*T_t7/(k_g+1)
        p_8 = p_t7/PR_crit
        v_8 = (k_g*R_g*T_8)**0.5
    else: # unchoked
        p_8 = pa
        T_8 = T_t7*(1 - en*(1 - (pa/p_t7)**((k_g-1)/k_g)))
        v_8 = (2*cp_g*(T_t7 - T_8))**0.5
    A_8 = m_7*R_g*T_8/(p_8*v_8)
    return T_8, p_8, v_8, A_8


#Dry mode and wet mode @ 0.9 Mach cruise 
#Wet mode @ 2.0 Mach cruise 

for case in cases:
    M = case[0]
    mode = case[1]

"""2. Calculate the thrust"""




"""3. T-s diagrams"""




"""4. Calculate efficiencies and Sankey diagram"""