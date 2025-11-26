# coding:utf-8
# energy saving by full-active scheduling
import copy

import numpy as np
from Tool import *
from fuzzy_utils import fuzzy_add, fuzzy_rank, fuzzy_max, fuzzy_subtract

class Machine(object):
    def __init__(self):
        self.Op = []
        self.GapT = []  # 存储模糊间隙时间 [a, b, c]
        self.MFT = []  # 存储模糊完成时间 [a, b, c]


def SAS2AS(p_chrom, m_chrom, FJ, N, H, TM, time, f_index):  # 从前遍历
    SH = len(p_chrom)
    e = 0
    opmax = int(max(H))
    finish = np.zeros(shape=(N, opmax, 3))
    start = np.zeros(shape=(N, opmax, 3))
    mt = np.zeros((TM, 3))
    MA = []
    for i in range(TM):
        MA.append(Machine())

    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    mm = np.zeros(SH, dtype=int)
    for i in range(SH):
        t1 = s1[i]
        t2 = s2[i]
        t4 = 0
        for k in range(t1):
            t4 = t4 + H[k]
        mm[i] = m_chrom[t4 + t2 - 1]
    for i in range(SH):
        if s2[i] == 1:
            ON = len(MA[mm[i]].Op)
            t = time[f_index][s1[i]][s2[i] - 1][mm[i]]
            if ON > 0:
                Index1 = -1
                for j in range(ON):
                    gap_rank = fuzzy_rank(MA[mm[i]].GapT[j], t)
                    if gap_rank == 1:
                        Index1 = j
                        break
                if Index1 >= 0:
                    MA[mm[i]].Op.insert(Index1, i)
                    MA[mm[i]].GapT.insert(Index1, MA[mm[i]].GapT[Index1 - 1])
                    MA[mm[i]].MFT.insert(Index1, fuzzy_add(MA[mm[i]].MFT[Index1 - 1], t))
                    start[s1[i]][s2[i] - 1] = MA[mm[i]].GapT[Index1]
                    finish[s1[i]][s2[i] - 1] = MA[mm[i]].MFT[Index1]
                    for j in range(Index1 + 1, ON + 1):
                        MA[mm[i]].GapT[j] = MA[mm[i]].MFT[j - 1]
                        MA[mm[i]].MFT[j] = fuzzy_add(MA[mm[i]].GapT[j], time[f_index][s1[MA[mm[i]].Op[j]]][s2[MA[mm[i]].Op[j]] - 1][mm[MA[mm[i]].Op[j]]])
                else:
                    mt[mm[i]] = fuzzy_add(mt[mm[i]], t)
                    start[s1[i]][s2[i] - 1] = fuzzy_subtract(mt[mm[i]], t)
                    finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                    MA[mm[i]].Op.append(i)
                    MA[mm[i]].GapT.append(start[s1[i]][s2[i] - 1])
                    MA[mm[i]].MFT.append(mt[mm[i]])
            else:
                mt[mm[i]] = t
                start[s1[i]][s2[i] - 1] = [0, 0, 0]
                finish[s1[i]][s2[i] - 1] = t
                MA[mm[i]].Op.append(i)
                MA[mm[i]].GapT.append(start[s1[i]][s2[i] - 1])
                MA[mm[i]].MFT.append(mt[mm[i]])
        else:
            ON = len(MA[mm[i]].Op)
            t = time[f_index][s1[i]][s2[i] - 1][mm[i]]
            if ON > 0:
                Index1 = -1
                for j in range(ON):
                    gap = fuzzy_add(finish[s1[i]][s2[i] - 2], t)
                    gap_rank = fuzzy_rank(MA[mm[i]].GapT[j], gap)
                    if gap_rank == 1:
                        Index1 = j
                        break
                if Index1 >= 0:
                    MA[mm[i]].Op.insert(Index1, i)
                    MA[mm[i]].GapT.insert(Index1, MA[mm[i]].GapT[Index1 - 1])
                    MA[mm[i]].MFT.insert(Index1, fuzzy_add(MA[mm[i]].MFT[Index1 - 1], t))
                    start[s1[i]][s2[i] - 1] = MA[mm[i]].GapT[Index1]
                    finish[s1[i]][s2[i] - 1] = MA[mm[i]].MFT[Index1]
                    for j in range(Index1 + 1, ON + 1):
                        MA[mm[i]].GapT[j] = MA[mm[i]].MFT[j - 1]
                        MA[mm[i]].MFT[j] = fuzzy_add(MA[mm[i]].GapT[j], time[f_index][s1[MA[mm[i]].Op[j]]][s2[MA[mm[i]].Op[j]] - 1][mm[MA[mm[i]].Op[j]]])
                else:
                    mt[mm[i]] = fuzzy_add(fuzzy_max(mt[mm[i]], finish[s1[i]][s2[i] - 2]), t)
                    start[s1[i]][s2[i] - 1] = fuzzy_subtract(mt[mm[i]], t)
                    finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                    MA[mm[i]].Op.append(i)
                    MA[mm[i]].GapT.append(start[s1[i]][s2[i] - 1])
                    MA[mm[i]].MFT.append(mt[mm[i]])
            else:
                mt[mm[i]] = fuzzy_add(finish[s1[i]][s2[i] - 2], t)
                start[s1[i]][s2[i] - 1] = finish[s1[i]][s2[i] - 2]
                finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                MA[mm[i]].Op.append(i)
                MA[mm[i]].GapT.append(start[s1[i]][s2[i] - 1])
                MA[mm[i]].MFT.append(mt[mm[i]])
    newp = s1
    return newp

def AS2FAS(p_chrom, m_chrom, FJ, N, H, TM, time, f_index):  # 从后遍历
    SH = len(p_chrom)
    e = 0
    opmax = int(max(H))
    finish = np.zeros(shape=(N, opmax, 3))
    start = np.zeros(shape=(N, opmax, 3))
    mt = np.zeros((TM, 3))
    MA = []
    for i in range(TM):
        MA.append(Machine())

    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    mm = np.zeros(SH, dtype=int)
    for i in range(SH):
        t1 = s1[i]
        t2 = s2[i]
        t4 = 0
        for k in range(t1):
            t4 = t4 + H[k]
        mm[i] = m_chrom[t4 + t2 - 1]
    for i in range(SH - 1, -1, -1):
        t1 = s1[i]
        t2 = s2[i] - 1
        t3 = mm[i]
        fuzzy_time = time[f_index, t1, t2, t3, :]
        if s2[i] == H[t1]:  # 最后一个操作
            ON = len(MA[t3].Op)
            if ON > 0:
                Index1 = -1
                for j in range(ON):
                    gap = fuzzy_add(finish[t1, t2 - 1], fuzzy_time)
                    gap_rank = fuzzy_rank(MA[t3].GapT[j], gap)
                    if gap_rank == 1:
                        Index1 = j
                        break
                if Index1 >= 0:
                    MA[t3].Op.insert(Index1, i)
                    MA[t3].GapT.insert(Index1, MA[t3].GapT[Index1 - 1])
                    MA[t3].MFT.insert(Index1, fuzzy_add(MA[t3].MFT[Index1 - 1], fuzzy_time))
                    start[t1, t2] = MA[t3].GapT[Index1]
                    finish[t1, t2] = MA[t3].MFT[Index1]
                    for j in range(Index1 + 1, ON + 1):
                        MA[t3].GapT[j] = MA[t3].MFT[j - 1]
                        op_j = MA[t3].Op[j]
                        t_j = time[f_index, s1[op_j], s2[op_j] - 1, mm[op_j], :]
                        MA[t3].MFT[j] = fuzzy_add(MA[t3].GapT[j], t_j)
                else:
                    mt[t3] = fuzzy_add(fuzzy_max(mt[t3], finish[t1, t2 - 1]), fuzzy_time)
                    start[t1, t2] = fuzzy_subtract(mt[t3], fuzzy_time)
                    finish[t1, t2] = mt[t3]
                    MA[t3].Op.append(i)
                    MA[t3].GapT.append(start[t1, t2])
                    MA[t3].MFT.append(mt[t3])
            else:
                mt[t3] = fuzzy_add(finish[t1, t2 - 1], fuzzy_time)
                start[t1, t2] = finish[t1, t2 - 1]
                finish[t1, t2] = mt[t3]
                MA[t3].Op.append(i)
                MA[t3].GapT.append(start[t1, t2])
                MA[t3].MFT.append(mt[t3])
        else:  # 前序操作
            ON = len(MA[t3].Op)
            if ON > 0:
                Index1 = -1
                for j in range(ON):
                    gap = fuzzy_add(finish[t1, t2 + 1], fuzzy_time)
                    gap_rank = fuzzy_rank(MA[t3].GapT[j], gap)
                    if gap_rank == 1:
                        Index1 = j
                        break
                if Index1 >= 0:
                    MA[t3].Op.insert(Index1, i)
                    MA[t3].GapT.insert(Index1, MA[t3].GapT[Index1 - 1])
                    MA[t3].MFT.insert(Index1, fuzzy_add(MA[t3].MFT[Index1 - 1], fuzzy_time))
                    start[t1, t2] = MA[t3].GapT[Index1]
                    finish[t1, t2] = MA[t3].MFT[Index1]
                    for j in range(Index1 + 1, ON + 1):
                        MA[t3].GapT[j] = MA[t3].MFT[j - 1]
                        op_j = MA[t3].Op[j]
                        t_j = time[f_index, s1[op_j], s2[op_j] - 1, mm[op_j], :]
                        MA[t3].MFT[j] = fuzzy_add(MA[t3].GapT[j], t_j)
                else:
                    mt[t3] = fuzzy_add(fuzzy_max(mt[t3], finish[t1, t2 + 1]), fuzzy_time)
                    start[t1, t2] = fuzzy_subtract(mt[t3], fuzzy_time)
                    finish[t1, t2] = mt[t3]
                    MA[t3].Op.append(i)
                    MA[t3].GapT.append(start[t1, t2])
                    MA[t3].MFT.append(mt[t3])
            else:
                mt[t3] = fuzzy_add(finish[t1, t2 + 1], fuzzy_time)
                start[t1, t2] = finish[t1, t2 + 1]
                finish[t1, t2] = mt[t3]
                MA[t3].Op.append(i)
                MA[t3].GapT.append(start[t1, t2])
                MA[t3].MFT.append(mt[t3])
    newp = s1
    return newp

def EnergysavingDHFJSP(p_chrom, m_chrom, f_chrom, fitness, N, H, TM, time, SH, F):
    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    P0 = []
    P = []
    IP = []
    FJ = []
    for f in range(F):
        P.append([])
        IP.append([])
        FJ.append([])

    for i in range(SH):
        t1 = s1[i]
        t2 = s2[i]
        t3 = f_chrom[t1]
        P[t3].append(p_chrom[i])
        IP[t3].append(i)
    for i in range(N):
        t3 = f_chrom[i]
        FJ[t3].append(i)

    # 修改 cf 获取逻辑，使用 f_chrom 确定关键工厂
    factory_counts = np.bincount(f_chrom, minlength=F)
    cf = np.argmax(factory_counts)  # 选择使用次数最多的工厂作为关键工厂
    for f in range(F):
        P[f] = SAS2AS(P[f], m_chrom, FJ[f], N, H, TM, time, f)
        P[f] = AS2FAS(P[f], m_chrom, FJ[f], N, H, TM, time, f)
    newf = f_chrom
    newm = m_chrom
    newp = np.zeros(SH, dtype=int)
    for f in range(F):
        L = len(IP[f])
        for i in range(L):
            newp[IP[f][i]] = P[f][i]
    return newp, newm, newf