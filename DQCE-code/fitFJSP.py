# coding:utf-8
import numpy as np

def CalfitFJFP(p_chrom, m_chrom, FJ, f_index, N, H, TM, time):
    # Calculate running and idle energy consumption
    SH = len(p_chrom)  # Total number of operations
    Ep = 4  # Running power
    Es = 1  # Idle power
    opmax = int(max(H))
    # Initialize completion time matrix as fuzzy numbers [l, m, u]
    finish = np.zeros(shape=(N, opmax, 3))  # Each element is [l, m, u]
    # Machine completion time as fuzzy numbers
    mt = np.zeros((TM, 3))  # Each machine's fuzzy completion time [l, m, u]
    # Sign all operations
    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)  # Operation sequence
    p = np.zeros(N, dtype=int)  # Job counter
    for i in range(SH):  # Calculate operation count per job
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    # Assign machines from selection vector
    mm = np.zeros(SH, dtype=int)
    for i in range(SH):
        t1 = s1[i]
        t2 = s2[i]
        t4 = 0
        for k in range(t1):  # Sum from 0 to t1-1
            t4 = t4 + H[k]
        mm[i] = m_chrom[t4 + t2 - 1]
    # Initialize workload and idle time as fuzzy numbers
    TWL = np.zeros(3)  # Total workload [l, m, u]
    TIT = np.zeros(3)  # Total idle time [l, m, u]
    # Start decoding
    for i in range(SH):
        t1 = s1[i]  # Job index
        t2 = s2[i] - 1  # Operation index
        t3 = mm[i]  # Machine index
        # Get fuzzy processing time [l, m, u]
        fuzzy_time = time[f_index, t1, t2, t3, :]
        if s2[i] == 1:  # First operation
            mt[t3] = [mt[t3][0] + fuzzy_time[0], mt[t3][1] + fuzzy_time[1], mt[t3][2] + fuzzy_time[2]]  # Fuzzy addition
            if np.all(fuzzy_time == 0):
                print('processing time is zero')
            finish[t1][t2] = mt[t3]
            TWL = [TWL[0] + fuzzy_time[0], TWL[1] + fuzzy_time[1], TWL[2] + fuzzy_time[2]]
        else:
            # Compare mt[t3] and finish[t1][t2-1] using ranking criteria
            n1_mt = (mt[t3][0] + 2 * mt[t3][1] + mt[t3][2]) / 4
            n1_prev = (finish[t1][t2-1][0] + 2 * finish[t1][t2-1][1] + finish[t1][t2-1][2]) / 4
            n2_mt = mt[t3][1]
            n2_prev = finish[t1][t2-1][1]
            n3_mt = mt[t3][2] - mt[t3][0]
            n3_prev = finish[t1][t2-1][2] - finish[t1][t2-1][0]
            if n1_mt < n1_prev or n2_mt < n2_prev or n3_mt < n3_prev:
                TIT_diff = [finish[t1][t2-1][0] - mt[t3][2], finish[t1][t2-1][1] - mt[t3][1], finish[t1][t2-1][2] - mt[t3][0]]  # Fuzzy subtraction
                TIT = [TIT[0] + TIT_diff[0], TIT[1] + TIT_diff[1], TIT[2] + TIT_diff[2]]
                mt[t3] = [finish[t1][t2-1][0] + fuzzy_time[0], finish[t1][t2-1][1] + fuzzy_time[1], finish[t1][t2-1][2] + fuzzy_time[2]]
                finish[t1][t2] = mt[t3]
                TWL = [TWL[0] + fuzzy_time[0], TWL[1] + fuzzy_time[1], TWL[2] + fuzzy_time[2]]
            else:
                mt[t3] = [mt[t3][0] + fuzzy_time[0], mt[t3][1] + fuzzy_time[1], mt[t3][2] + fuzzy_time[2]]
                finish[t1][t2] = mt[t3]
                TWL = [TWL[0] + fuzzy_time[0], TWL[1] + fuzzy_time[1], TWL[2] + fuzzy_time[2]]
    # Find maximum completion time using max operator
    max_finish = mt[0]
    for i in range(1, TM):
        if (mt[i][0] > max_finish[0] and mt[i][1] > max_finish[1] and mt[i][2] > max_finish[2]):
            max_finish = mt[i]
    # Calculate total energy as fuzzy number
    total_energy = [TWL[0] * Ep + TIT[0] * Es, TWL[1] * Ep + TIT[1] * Es, TWL[2] * Ep + TIT[2] * Es]
    return max_finish, total_energy  # Fuzzy max completion time, fuzzy total energy

def CalfitDHFJFP(p_chrom, m_chrom, f_chrom, N, H, SH, F, TM, time):
    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    # Initialize fitness as fuzzy numbers [l, m, u] for two objectives
    fitness = np.zeros((2, 3))  # [max_completion_time, total_energy], each as [l, m, u]
    for i in range(SH):
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    P0 = []; P = []; FJ = []
    for f in range(F):
        P.append([])
        FJ.append([])

    for i in range(SH):
        t1 = s1[i]
        t2 = s2[i]
        t3 = f_chrom[t1]
        P[t3].append(p_chrom[i])
    for i in range(N):
        t3 = f_chrom[i]
        FJ[t3].append(i)
    sub_f_fit = np.zeros(shape=(F, 2, 3))  # Fuzzy fitness for each factory [max_time, energy]

    for f in range(F):
        sub_f_fit[f][0], sub_f_fit[f][1] = CalfitFJFP(P[f], m_chrom, FJ[f], f, N, H, TM, time)

    # Find maximum completion time across factories
    max_finish = sub_f_fit[0][0]  # Initialize with first factory's fuzzy completion time
    fit3 = 0  # Index of factory with max completion time
    for f in range(1, F):
        if (sub_f_fit[f][0][0] > max_finish[0] and sub_f_fit[f][0][1] > max_finish[1] and sub_f_fit[f][0][2] > max_finish[2]):
            max_finish = sub_f_fit[f][0]
            fit3 = f

    # Sum total energy consumption across factories
    total_energy = np.zeros(3)
    for f in range(F):
        total_energy = [total_energy[0] + sub_f_fit[f][1][0],
                       total_energy[1] + sub_f_fit[f][1][1],
                       total_energy[2] + sub_f_fit[f][1][2]]  # Fuzzy addition

    fitness[0] = max_finish  # Fuzzy maximum completion time
    fitness[1] = total_energy  # Fuzzy total energy consumption
    return fitness[0], fitness[1], fit3  # Fuzzy max completion time, fuzzy total energy, factory index