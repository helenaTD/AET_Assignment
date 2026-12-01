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
T_a, p_a = 216.65, 22632   # ISA 11km (assumption)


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
    return p_t13, p_t21, T_t13, T_t21, W_fan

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
    p_t41, T_t41 = p_t4, T_t4   # no cooling flows so 41 = 4
    p_t45 = p_t4 * (1 - 1/eta_t*(1 - T_t45/T_t4))**(k_g/(k_g-1))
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
    #p_t64 = (m_5*p_t5 + m_13*p_t13) / m_64   
    p_t64 = min(p_t5, p_t13)  # conservative, always satisfies 2nd law thermodynamics, before entrooy change was negative
    print("p_t6/p_t16 =", p_t5/p_t13)     # theres a mismatch in pressures  
    return m_64, T_t64, p_t64

def AB_cond(mode, m_64, T_t64, p_t64): # 64 - 7
    p_t7 = PR_ab[mode] * p_t64    
    if mode == "dry":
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
cases = [(0.9, "dry"), (0.9, "wet"), (2.0, "wet")]
results = {}
for case in cases:
    M = case[0]
    mode = case[1]
    v0 = M * (k_a*R_a*T_a)**0.5
    T_t2, p_t2, m_inlet, m_21, m_13 = inlet_cond(M, p_a, T_a)
    p_t13, p_t21, T_t13, T_t21, W_fan = fan_cond(p_t2, T_t2, m_inlet)
    p_t3, T_t3, T_t25, p_t25, m_3, m_25, W_HCP =  HPC_cond(p_t2, T_t21, p_t21, m_21)
    p_t4, T_t4, m_4, m_f = CombC_cond(m_3, T_t3, p_t3)
    p_t45, T_t45, m_45, p_t41, T_t41 = HPT_cond(W_HCP, m_4, T_t4, p_t4)
    p_t5, T_t5, m_5 = LPT_cond(W_fan, T_t45, m_45, p_t45)
    m_64, T_t64, p_t64 = mixer(m_5, T_t5, p_t5, m_13, T_t13, p_t13)
    p_t7, T_t7, m_7, m_f_ab =AB_cond(mode, m_64, T_t64, p_t64)
    T_8, p_8, v_8, A_8 = nozzle_cond(mode, m_7, T_t7, p_t7, p_a)
    results[(M, mode)] = {
        '0':  {'m': m_inlet, 'p': p_a,   'T': T_a},
        '2':  {'m': m_inlet, 'p': p_t2,  'T': T_t2},
        '21': {'m': m_21,    'p': p_t21, 'T': T_t21},
        '13': {'m': m_13,    'p': p_t13, 'T': T_t13},
        '25': {'m': m_25,    'p': p_t25, 'T': T_t25},
        '3':  {'m': m_3,     'p': p_t3,  'T': T_t3},
        '4':  {'m': m_4,     'p': p_t4,  'T': T_t4},
        '45': {'m': m_45,    'p': p_t45, 'T': T_t45},
        '5':  {'m': m_5,     'p': p_t5,  'T': T_t5},
        '6':  {'m': m_5,     'p': p_t5,  'T': T_t5},
        '16': {'m': m_13,    'p': p_t13, 'T': T_t13},
        '64': {'m': m_64,    'p': p_t64, 'T': T_t64},
        '7':  {'m': m_7,     'p': p_t7,  'T': T_t7},
        '8':  {'m': m_7,     'p': p_8,   'T': T_8},    # static
        'perf': {'v0': v0, 'm_f': m_f, 'm_f_ab': m_f_ab, 'v_8': v_8, 'A_8': A_8,
                 'W_fan': W_fan, 'W_HPC': W_HCP},}

# print station tables
for (M, mode), st in results.items():
    print(f'\nM = {M}, {mode}')
    print(f'{"stn":>4} {"m [kg/s]":>9} {"p [kPa]":>9} {"T [K]":>8}')
    for stn, s in st.items():
        if stn != 'perf':
            print(f'{stn:>4} {s["m"]:9.2f} {s["p"]/1e3:9.2f} {s["T"]:8.1f}')



"""2. Calculate the thrust"""
#calculate thrust produced in dry/wet at 0.9Mach and wet at 2Mach

def thrust_calc(case):
    m_8, p_8 = results[case[0], case[1]]['8']['m'], results[case[0], case[1]]['8']['p'],
    v0, v_8, A_8 = results[case[0], case[1]]['perf']['v0'], results[case[0], case[1]]['perf']['v_8'], results[case[0], case[1]]['perf']['A_8']
    return m_8*(v_8 - v0) + A_8*(p_8 - p_a)

Thrust_dry = thrust_calc(cases[0])
Thrust_wet_cruise = thrust_calc(cases[1])
Thrust_wet_max = thrust_calc(cases[2])
   
"""3. T-S diagrams"""
# dS = (delQ/T)
# plan: calculate delta S for 2,3 vs 4,5 and 4,5 vs 7,8 to get the ratios right
# Qin = m*cp*(T4 - T3) = delQ for 2,3 vs 4,5
# QinAB = m*cp*(T7 - T5) = delQ for 4,5 vs 7,8
def dS(case):
    ##TODO: check if using m_3 and m_64 is the correct mass flow
    #combustion chamber: from station 3 to 4
    #ab combustion: from station 64 to 7
    T_t3, m_3, T_t4, T_t64, m_64, T_t7 = results[case[0], case[1]]['3']['T'], results[case[0], case[1]]['3']['m'], results[case[0], case[1]]['4']['T'], results[case[0], case[1]]['64']['T'], results[case[0], case[1]]['64']['m'], results[case[0], case[1]]['7']['T']
    dS_cc = m_3*cp_g*(T_t4 - T_t3)
    dS_AB = m_64*cp_g*(T_t7 - T_t64) #T64 is where BP and core seem to have mixed? 
    S_base = T_a / (0.5*(dS_cc + dS_AB)) #super random scaling
    return dS_cc, dS_AB, S_base

def TS_diag(case):
    T_t2, T_t3, T_t4, T_t5, T_t64, T_t7, T_t8 = results[case[0], case[1]]['2']['T'], results[case[0], case[1]]['3']['T'], results[case[0], case[1]]['4']['T'], results[case[0], case[1]]['5']['T'], results[case[0], case[1]]['64']['T'], results[case[0], case[1]]['7']['T'], results[case[0], case[1]]['8']['T']
    dS_cc, dS_AB, S_base = dS(case)
    S45 = S_base + dS_cc #constant entropy btwn station 4 and 5
    S78 = S45 + dS_AB #constant entropy btwn station 7 and 8
    # print("difference cc ",dS_cc, "difference ab ", dS_AB)
    # print("base S: ", S_base, "S45: ", S45, "S78: ", S78)

    T_diagram = [T_a, T_t2, T_t3, T_t4, T_t5, T_t64, T_t7, T_t8] #y axis
    S_diagram = [S_base, S_base, S_base, S45, S45, S45, S78, S78] #x axis
    markerlabel = [0, 2, 3, 4, 5, 64, 7, 8]

    ##TODO: calculate stuff for constant volume to get the nice lines instead of straight ones
    plt.title(f"T-S diagram at Mach {case[0]}, {case[1]} mode")
    plt.xlabel("S")
    plt.ylabel("T") #would be nice to flip
    plt.plot(S_diagram, T_diagram, "r", marker = "o", mec = 'b', mfc = 'b')

    for i in range(len(T_diagram)):
        plt.text((S_diagram[i] + 10**6), (T_diagram[i] - T_a*0.25), markerlabel[i]) #somewhat arbitrary offset, label 0 and 2 still overlap
    plt.show()

# UNCOMMENT TO SEE T-S DIAGRAM
#TS_diag(cases[0])
TS_diag(cases[1])
#TS_diag(cases[2])

"""4. Calculate efficiencies and Sankey diagram"""

#eta_comb = m*cp*deltaT/mf*LHVf

#eta_thdy = Pgg/m*cp*deltaT





""" old code (delete when done) """
#pressure is always calculated as total pressure
## COMMENTED OUT SINCE MOST CALCS WERE INCLUDED IN NOZZLE_COND FUNCTION
# def choked_thrust(T8, p8, m8, Mach, crit_PR): # eqs from handout slide 33 and 34
#     T8 = T8 * (2 / (k_g+1)) #from total to static temp
#     p8 = p8 / (crit_PR) #from total to static pressure
#     v8 = np.sqrt(k_g*R_g*T8)
#     rho8 = p8 / (R_g*T8)
#     A8 = m8 / (rho8*v8)
#     return m8*(v8 - Mach*np.sqrt(k_a*R_a*T_ref)) + A8*(p8 - p_ref)

# def unchoked_thrust(T8, p8, m8, Mach, eta_n): #eqs from handout slide 38 and 49
#     #unchoked flow => p8 = p_ref so idk why the formula is like this
#     #added one instead of ratio in case of numerical errors
#     v8 = np.sqrt(2*cp_g*eta_n*T8*(1 - 1**((k_g-1)/k_g)))
#     return m8*(v8 - Mach*np.sqrt(k_a*R_a*T_ref))

# #crit PR ratio: use k_g as bypass is nonexistent due to AB nozzle
# crit_PR_AB_dry = (1 - (1/eta_n['dry'])*((k_g-1)/(k_g+1)))**(-k_g/(k_g-1))
# crit_PR_AB_wet = (1 - (1/eta_n['wet'])*((k_g-1)/(k_g+1)))**(-k_g/(k_g-1))

# ### TODO: make sure T, p, m inputs correspond to the right conditions
# if (p8 / p_ref) > crit_PR_AB_dry: #choked
#     Thrust_dry = choked_thrust(T8, p8, m8, M_cruise, crit_PR_AB_dry)
#     Thrust_wet_cruise = choked_thrust(T8, p8, m8, M_cruise, crit_PR_AB_wet)
#     Thrust_wet_max = choked_thrust(T8, p8, m8, M_max, crit_PR_AB_wet)

# else: #unchoked flow (p8/p0 <= critical PR)
#     Thrust_dry = unchoked_thrust(T8, p8, m8, M_cruise, eta_n['dry'])
#     Thrust_wet_cruise = unchoked_thrust(T8, p8, m8, M_cruise, eta_n['wet'])
#     Thrust_wet_max = unchoked_thrust(T8, p8, m8, M_max, eta_n['wet'])

# def thrust_calc(case, m_8, T_8, p_8, v_8, A_8, pa, Ta):
#     # T_8, p_8, v_8, A_8 = nozzle_cond(case[1], m_7, T_t7, p_t7, pa)
#     return m_8*(v_8 - case[0]*np.sqrt(k_a*R_a*Ta)) + A_8*(p_8 - pa)