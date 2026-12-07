import numpy as np
import matplotlib.pyplot as plt
from matplotlib.sankey import Sankey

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
m_corr = 110        # kg/s
PR_fan = 3.0
OPR = 32
PR_hpc = OPR / PR_fan
TIT = 1700          # K
T_ab = 2200         # K, wet only

PR_inlet = {"subsonic": 0.98, "supersonic": 0} #in code later substitue in the function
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
T_a, p_a = 216, 22631   # ISA 11km (assumption)


"""1. Calculate engine parameters"""
#Functions definition for the stages of the engine
def inlet_cond(M, pa, Ta): # 0 - 2
    T_ta = Ta* (1 + (k_a-1)/2*M**2)
    p_ta = pa* (1 + (k_a-1)/2 *M**2)**(k_a/(k_a-1))
    if M < 1:
        pi_inlet = PR_inlet['subsonic']
    else: 
        pi_inlet = 1.0 - 0.075 * (float(M) - 1)**1.35

    T_t2 = float(T_ta)
    p_t2 = pi_inlet * p_ta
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
    p_t64 = (m_5*p_t5 + m_13*p_t13) / m_64   # mass-averaged total pressure(given)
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

print(f"Thrust\nDry = {Thrust_dry}\nWet, Cruise = {Thrust_wet_cruise}\nWet, Max = {Thrust_wet_max}")
   
"""3. T-S diagrams"""

def TS_diag(case, colour = "standard"):
    if colour == "standard":
        T_t2, T_t3, T_t4, T_t5, T_t64, T_t7, T_t8 = results[case[0], case[1]]['2']['T'], results[case[0], case[1]]['3']['T'], results[case[0], case[1]]['4']['T'], results[case[0], case[1]]['5']['T'], results[case[0], case[1]]['64']['T'], results[case[0], case[1]]['7']['T'], results[case[0], case[1]]['8']['T']

        # calculating delta(S) (based on NASA infographic)
        p_t3, p_t4, p_t64, p_t7 =  results[case[0], case[1]]['3']['p'], results[case[0], case[1]]['4']['p'], results[case[0], case[1]]['64']['p'], results[case[0], case[1]]['7']['p']
        S_base = T_a  #super random scaling
        S34 = cp_g*np.log(T_t4/T_t3) - R_g*np.log(p_t4/p_t3) + S_base #S4
        S647 = cp_g*np.log(T_t7/T_t64) - R_g*np.log(p_t7/p_t64) + S34

        T_diagram = [T_a, T_t2, T_t3, T_t4, T_t5, T_t64, T_t7, T_t8] #y axis
        S_diagram = [S_base, S_base, S_base, S34, S34, S34, S647, S647] #x axis
        markerlabel = [0, 2, 3, 4, 5, 64, 7, 8]


        def TS_isobar(T1, S1, T2, S2, iter=100):
            # Delta(S) = n * cp * ln(T2/T1)
            T = np.linspace(T1, T2, iter)
            n = (S2 - S1) / (cp_g * np.log(T2 / T1))
            S = S1 + n * cp_g * np.log(T / T1)
            return S, T
            
        S34isobar,  T34isobar  = TS_isobar(T_t3,  S_base, T_t4, S34)
        S647isobar, T647isobar = TS_isobar(T_t64, S34,    T_t7, S647)
        S80isobar,  T80isobar  = TS_isobar(T_t8,  S647,   T_a,  S_base)

        plt.title(f"T-S diagram at Mach {case[0]}, {case[1]} mode")
        plt.xlabel("S")
        plt.ylabel("T") #would be nice to flip

        plt.plot(S_diagram[:3], T_diagram[:3], "darkorange")         
        plt.plot(S34isobar, T34isobar, "darkorange")                
        plt.plot(S_diagram[3:6], T_diagram[3:6], "darkorange")      
        plt.plot(S647isobar, T647isobar, "darkorange")              
        plt.plot(S_diagram[6:], T_diagram[6:], "darkorange")         
        plt.plot(S80isobar, T80isobar, color="rosybrown", linestyle="--") 
        plt.plot(S_diagram, T_diagram, "o", mec="tab:blue", mfc="tab:blue")  #blue points for each station

        #add number for each station
        for i in range(len(T_diagram)):
            plt.text((S_diagram[i] + 20), (T_diagram[i] - T_a*0.25), markerlabel[i]) #somewhat arbitrary offset, label 0 and 2 still overlap
        
        plt.show()
    else: 
        for i in range(len(case)):
            case = cases[i]
            T_t2, T_t3, T_t4, T_t5, T_t64, T_t7, T_t8 = results[case[0], case[1]]['2']['T'], results[case[0], case[1]]['3']['T'], results[case[0], case[1]]['4']['T'], results[case[0], case[1]]['5']['T'], results[case[0], case[1]]['64']['T'], results[case[0], case[1]]['7']['T'], results[case[0], case[1]]['8']['T']
            
            # calculating delta(S) (based on NASA infographic)
            p_t3, p_t4, p_t64, p_t7 =  results[case[0], case[1]]['3']['p'], results[case[0], case[1]]['4']['p'], results[case[0], case[1]]['64']['p'], results[case[0], case[1]]['7']['p']
            S_base = T_a  #super random scaling
            S34 = cp_g*np.log(T_t4/T_t3) - R_g*np.log(p_t4/p_t3) + S_base #S4
            S647 = cp_g*np.log(T_t7/T_t64) - R_g*np.log(p_t7/p_t64) + S34
    
            T_diagram = [T_a, T_t2, T_t3, T_t4, T_t5, T_t64, T_t7, T_t8] #y axis
            S_diagram = [S_base, S_base, S_base, S34, S34, S34, S647, S647] #x axis
            markerlabel = [0, 2, 3, 4, 5, 64, 7, 8]
    
    
            def TS_isobar(T1, S1, T2, S2, iter=100):
                # Delta(S) = n * cp * ln(T2/T1)
                T = np.linspace(T1, T2, iter)
                n = (S2 - S1) / (cp_g * np.log(T2 / T1))
                S = S1 + n * cp_g * np.log(T / T1)
                return S, T
                
            S34isobar,  T34isobar  = TS_isobar(T_t3,  S_base, T_t4, S34)
            S647isobar, T647isobar = TS_isobar(T_t64, S34,    T_t7, S647)
            S80isobar,  T80isobar  = TS_isobar(T_t8,  S647,   T_a,  S_base)
    
    
            plt.plot(S_diagram[:3], T_diagram[:3], colour[i], label = f"Mach {case[0]}, {case[1]} mode")        
            plt.plot(S34isobar, T34isobar, colour[i])                
            plt.plot(S_diagram[3:6], T_diagram[3:6], colour[i])      
            plt.plot(S647isobar, T647isobar, colour[i])              
            plt.plot(S_diagram[6:], T_diagram[6:], colour[i])         
            plt.plot(S80isobar, T80isobar, color=colour[i], linestyle="--") 
            plt.plot(S_diagram, T_diagram, "o", mec="tab:blue", mfc="tab:blue")  #blue points for each station
            
    
            #add number for each station
            for i in range(len(T_diagram)):
                plt.text((S_diagram[i] + 20), (T_diagram[i] - T_a*0.25), markerlabel[i]) #somewhat arbitrary offset, label 0 and 2 still overlap
        plt.title(f"T-S diagram")
        plt.xlabel("S")
        plt.ylabel("T") #would be nice to flip
        plt.legend()

        plt.show()

# UNCOMMENT TO SEE T-S DIAGRAM
# TS_diag(cases[0])
# TS_diag(cases[1])
# TS_diag(cases[2])

TS_diag(cases, ["red", "blue", "green"] )


"""4. Calculate efficiencies and Sankey diagram"""
x_g = (k_g-1)/k_g

def gas_power(st, mode, v0):
    # g is where the turbine has delivered exactly the power needed to compress the core flow from 2 to 3
    m_3, m_4 = st["3"]["m"], st["4"]["m"]
    T_g = st["4"]["T"] - m_3*cp_a*(st["3"]["T"] - st["2"]["T"]) / (eta_m*m_4*cp_g)
    p_g = st["4"]["p"] * (1 - 1/eta_t*(1 - T_g/st["4"]["T"]))**(1/x_g)
    P_gg = m_4*cp_g*T_g*(1 - (p_a/p_g)**x_g) - 0.5*m_3*v0**2 # in reader   
    if mode == "wet":   # extra gas power from the AB heat
        P_gg += cp_g*(1 - (p_a/st["7"]["p"])**x_g) * (st["7"]["m"]*st["7"]["T"] - st["64"]["m"]*st["64"]["T"])
    return P_gg

def heat_fun(m_3, deltaT_comb, m_64, deltaT_ab):
    return m_3*cp_g*deltaT_comb + m_64*cp_g*deltaT_ab # deltaT_ab=0 in dry mode

def eta_comb_fun(m_f, m_f_ab, Q):
    return Q / ((m_f + m_f_ab)*LHV)

def eta_thdy_fun(Q, P_gg):
    return P_gg / Q

def eta_jet_gener_fun(m_in, m_7, v_j, v_0, P_gg):
    return 0.5*(m_7*v_j**2 - m_in*v_0**2) / P_gg

def eta_prop_fun(m_in, m_7, v_j, v_0):
    return (m_7*v_j - m_in*v_0)*v_0 / (0.5*(m_7*v_j**2 - m_in*v_0**2))

eff = {}

for case in cases:
    #get values from results before
    M, mode = case
    st = results[(M, mode)]
    pf = st["perf"]
    m_in, m_3, m_64, m_7 = st["2"]["m"], st["3"]["m"], st["64"]["m"], st["7"]["m"]
    v_0, m_f, m_f_ab = pf["v0"], pf["m_f"], pf["m_f_ab"]

    deltaT_comb = st["4"]["T"] - st["3"]["T"]
    deltaT_ab = st["7"]["T"] - st["64"]["T"]
    P_gg = gas_power(st, mode, v_0)
    Q = heat_fun(m_3, deltaT_comb, m_64, deltaT_ab)

    v_j = pf["v_8"] + pf["A_8"]*(st["8"]["p"] - p_a)/m_7 #With a choked nozzle, use effective jet velocity
    
    eta_comb = eta_comb_fun(m_f, m_f_ab, Q)
    eta_thdy =eta_thdy_fun(Q, P_gg)
    eta_jet_gener= eta_jet_gener_fun(m_in, m_7, v_j, v_0, P_gg)
    eta_prop = eta_prop_fun(m_in, m_7, v_j, v_0)

    eta_thermal = eta_comb * eta_thdy * eta_jet_gener
    eta_total = eta_thermal * eta_prop

    eff[(M, mode)] = {'eta_comb': eta_comb, 'eta_thdy': eta_thdy, 'eta_jet': eta_jet_gener,
                      'eta_prop': eta_prop, 'eta_th': eta_thermal, 'eta_total': eta_total}

    print(f'\nM = {M}, {mode}')
    for k, v in eff[(M, mode)].items():
        if k.startswith('eta'):
            print(f'  {k:9s} = {v:.3f}')



#Sankey diagrams
names  = ['Chemical power', 'Heat', 'Gas power', 'Kinetic power', 'Thrust power']
losses = ['Incomplete\ncombustion', 'Heat rejected', 'Jet generation\nlosses', 'Residual jet\nkinetic energy']

fig, axs = plt.subplots(3, 1, figsize=(11, 13))
for ax, (M, mode) in zip(axs, cases):
    e = eff[(M, mode)]
    # energy levels in % of chemical power
    lv = [100]
    for k in ["eta_comb", "eta_thdy", "eta_jet", "eta_prop"]:
        lv.append(lv[-1] * e[k])
    sk = Sankey(ax=ax, scale=0.01, unit='%', format='%.1f', gap=0.4, shoulder=0.05)
    for i in range(4):
        loss = lv[i] - lv[i+1]
        if i == 0:
            sk.add(flows=[lv[i], -loss, -lv[i+1]], orientations=[0, -1, 0],
                   labels=[names[0], losses[0], None],
                   pathlengths=[0.4, 0.5, 0.4], trunklength=1.6)
        else:
            sk.add(flows=[lv[i], -loss, -lv[i+1]], orientations=[0, -1, 0],
                   labels=[None, losses[i], names[4] if i == 3 else None],
                   pathlengths=[0.4, 0.5, 0.4], trunklength=1.6,
                   prior=i-1, connect=(2, 0))
    sk.finish()
    ax.set_title(f"M = {M}, {mode}")
    ax.axis("off")
plt.tight_layout()
plt.show()



