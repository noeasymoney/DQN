import copy
import random

import numpy as np
from CriticalPath import FindCriticalPathDHFJSP

# 随机交换操作序列中的两个位置
def SwapOF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time):
    Index1 = np.floor(random.random() * SH)
    Index2 = np.floor(random.random() * SH)
    while Index1 == Index2:
        Index2 = np.floor(random.random() * SH)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1); Index2 = int(Index2)
    tmp = copy.copy(newp[Index1])
    newp[Index1] = copy.copy(newp[Index2])  # 交换两点的染色体值
    newp[Index2] = copy.copy(tmp)
    return newp, newm, newf

# 在关键工厂中随机交换两个操作
def SwapIF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, F):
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
    L = len(IP[cf])
    Index1 = np.floor(random.random() * L)
    Index2 = np.floor(random.random() * L)
    while Index1 == Index2:
        Index2 = np.floor(random.random() * L)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1); Index2 = int(Index2)
    Index1 = IP[cf][Index1]; Index2 = IP[cf][Index2]
    tmp = copy.copy(newp[Index1])
    newp[Index1] = copy.copy(newp[Index2])  # 交换两点的染色体值
    newp[Index2] = copy.copy(tmp)
    return newp, newm, newf

# 随机工厂分配
def RandFA(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, F):
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom.copy()  # 避免 chained assignment
    Index = int(np.floor(random.random() * N))
    oldf = newf[Index]
    newf[Index] = int(np.floor(random.random() * F))
    while newf[Index] == oldf:
        newf[Index] = int(np.floor(random.random() * F))
    for j in range(H[Index]):
        k1 = 0
        for t2 in range(Index):
            k1 = k1 + H[t2]
        t1 = int(k1 + j)
        NM_o = NM[Index][j]
        t = int(np.floor(random.random() * NM_o))
        newm[t1] = M[Index][j][t] - 1
    return newp, newm, newf

# 随机机器选择
def RandMS(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, F):
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index = int(np.floor(random.random() * SH))
    job = p_chrom[Index]
    op = sum(p_chrom[:Index] == job)
    factory = newf[job]
    NM_o = NM[job][op]
    t = int(np.floor(random.random() * NM_o))
    newm[Index] = M[job][op][t] - 1
    return newp, newm, newf

# 随机插入操作序列中的一个位置
def InsertOF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time):
    Index1 = int(np.floor(random.random() * SH))
    Index2 = int(np.floor(random.random() * SH))
    while Index1 == Index2:
        Index2 = int(np.floor(random.random() * SH))
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    if Index1 > Index2:
        Index1, Index2 = Index2, Index1
    tmp = newp[Index1]
    for j in range(Index1, Index2):
        newp[j] = newp[j + 1]
    newp[Index2] = tmp
    return newp, newm, newf

# 在关键工厂中随机插入一个操作
def InsertIF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, F):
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
    L = len(IP[cf])
    Index1 = int(np.floor(random.random() * L))
    Index2 = int(np.floor(random.random() * L))
    while Index1 == Index2:
        Index2 = int(np.floor(random.random() * L))
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    if Index1 > Index2:
        Index1, Index2 = Index2, Index1
    Index1 = IP[cf][Index1]; Index2 = IP[cf][Index2]
    tmp = newp[Index1]
    for j in range(Index1, Index2):
        newp[j] = newp[j + 1]
    newp[Index2] = tmp
    return newp, newm, newf

# 基于时间排序的工厂分配
def RankFA(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, F, ProF):
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    ProF = np.zeros((N, F))
    for f in range(F):
        for i in range(N):
            toTime = np.zeros(3)
            for j in range(int(H[i])):
                averT = np.zeros(3)
                NM1 = NM[i][j]
                for k in range(NM1):
                    mc = M[i][j][k] - 1
                    fuzzy_time = time[f, i, j, mc, :]
                    averT[0] += fuzzy_time[0]
                    averT[1] += fuzzy_time[1]
                    averT[2] += fuzzy_time[2]
                averT = averT / NM1
                toTime = [toTime[0] + averT[0], toTime[1] + averT[1], toTime[2] + averT[2]]
            ProF[i, f] = (toTime[0] + 2 * toTime[1] + toTime[2]) / 4

    for i in range(N):
        tot = np.sum(ProF[i])
        if tot > 0:
            ProF[i] = ProF[i] / tot

    for i in range(N):
        newf[i] = np.argmax(ProF[i])

    return newp, newm, newf

# 基于时间排序的机器选择
def RankMS(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, F):
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    for i in range(N):
        factory = newf[i]
        for j in range(H[i]):
            k1 = 0
            for t2 in range(i):
                k1 = k1 + H[t2]
            t1 = int(k1 + j)
            NM_o = NM[i][j]
            ProM = np.zeros((NM_o))
            for k in range(NM_o):
                mc = M[i][j][k] - 1
                fuzzy_time = time[factory, i, j, mc, :]
                ProM[k] = (fuzzy_time[0] + 2 * fuzzy_time[1] + fuzzy_time[2]) / 4
            min_index = np.argmin(ProM)
            newm[t1] = M[i][j][min_index] - 1
    return newp, newm, newf

# 基于关键路径的插入和交换
def N6(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, F):
    # Step 1: 使用全局完整的操作序列计算关键路径和关键块（这是必须的！）
    CritcalPath, CritcalBlock, block = FindCriticalPathDHFJSP(
        p_chrom, m_chrom, f_chrom, N, H, time, TM
    )

    # Step 2: 确定当前负载最高的“关键工厂”（你原来的思路）
    factory_load = np.bincount(f_chrom, minlength=F)
    critical_factory = np.argmax(factory_load)

    # Step 3: 复制染色体用于修改
    newp = p_chrom.copy()
    newm = m_chrom.copy()
    newf = f_chrom.copy()

    # Step 4: 对每个关键块进行扰动（优先扰动属于关键工厂的操作）
    for b in range(block):
        block_indices = CritcalBlock[b]           # 这些是全局操作位置（索引）
        block_length = len(block_indices)
        if block_length <= 2:
            continue

        # 统计本块中有多少操作属于关键工厂
        ops_in_critical_factory = []
        ops_not_in_critical_factory = []
        for idx in block_indices:
            job = p_chrom[idx]
            if f_chrom[job] == critical_factory:
                ops_in_critical_factory.append(idx)
            else:
                ops_not_in_critical_factory.append(idx)

        # 优先选择关键工厂内的操作进行扰动
        target_list = ops_in_critical_factory or block_indices  # 如果没有就用全部

        # 根据块的位置决定扰动策略（经典 N6 策略）
        if b == 0:  # 第一个关键块：将最后一个操作插入到前面随机位置
            move_pos = target_list[-1]
            insert_pos = target_list[random.randint(0, len(target_list) - 2)]
            val = newp[move_pos]
            # 向后挪动
            for k in range(move_pos, insert_pos, -1):
                newp[k] = newp[k - 1]
            newp[insert_pos] = val

        elif b == block - 1:  # 最后一个关键块：将第一个操作插入到后面随机位置
            move_pos = target_list[0]
            insert_pos = target_list[random.randint(1, len(target_list) - 1)]
            val = newp[move_pos]
            # 向前挪动
            for k in range(move_pos, insert_pos):
                newp[k] = newp[k + 1]
            newp[insert_pos] = val

        else:  # 中间关键块：同时做一次插入 + 一次交换（更强扰动）
            if len(target_list) >= 3:
                # 插入
                move_pos = target_list[-1]
                insert_pos = target_list[random.randint(0, len(target_list) - 2)]
                val = newp[move_pos]
                for k in range(move_pos, insert_pos, -1):
                    newp[k] = newp[k - 1]
                newp[insert_pos] = val

                # 交换（重新获取一次 target_list 防止位置错乱）
                target_list = [idx for idx in block_indices if f_chrom[p_chrom[idx]] == critical_factory] or block_indices
                if len(target_list) >= 2:
                    i1, i2 = random.sample(range(len(target_list)), 2)
                    idx1 = target_list[i1]
                    idx2 = target_list[i2]
                    newp[idx1], newp[idx2] = newp[idx2], newp[idx1]

    return newp, newm, newf