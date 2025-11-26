# coding:utf-8
import copy
import os
import sys
import matplotlib.pyplot as plt
import re
from abc import ABC
from Tselection import *
from Tool import *
from LocalSearch import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import random


def DataReadDHFJSP(Filepath):
    try:
        with open(Filepath, "r", encoding='utf-8') as f1:
            lines = f1.readlines()
    except FileNotFoundError:
        print(f"文件 {Filepath} 未找到")
        sys.exit(1)
    N, num_factories, TM = map(int, lines[0].split())
    H = [0] * N
    op_list = []
    line_idx = 1
    f = 0
    opmax = 5  # 初始假设
    time = np.zeros((num_factories, N, opmax, TM, 3), dtype=int)
    NM = np.zeros((num_factories, N, opmax), dtype=int)
    M = np.zeros((num_factories, N, opmax, TM), dtype=int)
    ProF = np.zeros((N, num_factories))
    current_j = 0
    current_o = 0
    while line_idx < len(lines):
        line = lines[line_idx].strip()
        line_idx += 1
        if not line:
            continue
        tokens = re.findall(r'\d+', line)
        if len(tokens) == 3:
            f = int(tokens[0]) - 1
            j = int(tokens[1]) - 1
            H[j] = int(tokens[2])
            op_list.append(H[j])
            current_j = j
            current_o = 0
            continue
        machine_tokens = re.findall(r'(\d+)\s*\((\d+,\d+,\d+)\)', line)
        if machine_tokens:
            op_tokens = re.findall(r'\d+', line)
            if len(op_tokens) >= 2:
                o = current_o
                NM_o = len(machine_tokens)
                for m_idx, (machine_str, fuzzy_str) in enumerate(machine_tokens):
                    machine = int(machine_str) - 1
                    l, m_val, u = map(int, fuzzy_str.strip('()').split(','))
                    if 0 <= f < num_factories and 0 <= current_j < N and 0 <= o < opmax and 0 <= machine < TM:
                        time[f][current_j][o][machine] = [l, m_val, u]
                        M[f][current_j][o][machine] = machine + 1
                        NM[f][current_j][o] = NM_o
                current_o += 1
                if current_o >= H[current_j]:
                    current_o = 0
                continue
    opmax = max(op_list) if op_list else 5
    SH = sum(H)
    for ff in range(num_factories):
        for ii in range(N):
            toTime = 0
            for jj in range(H[ii]):
                averT = 0
                NM1 = NM[ff][ii][jj]
                for k in range(NM1):
                    mc = M[ff][ii][jj][k] - 1
                    averT += (time[ff][ii][jj][mc][0] + 2 * time[ff][ii][jj][mc][1] + time[ff][ii][jj][mc][2]) // 4
                if NM1 > 0:
                    averT /= NM1
                toTime += averT
            ProF[ii][ff] = toTime
    for ii in range(N):
        tot = np.sum(ProF[ii])
        if tot > 0:
            ProF[ii] = ProF[ii] / tot
    print(f"DataReadDHFJSP: num_factories={num_factories}, time.shape={time.shape}")  # 调试
    return N, num_factories, TM, H, SH, NM, M, time, ProF


def initial(N, H, SH, NM, M, ps, num_factories):
    p_chrom = np.zeros((ps, SH), dtype=int)
    m_chrom = np.zeros((ps, SH), dtype=int)
    f_chrom = np.zeros((ps, N), dtype=int)  # 作业级工厂分配
    FJ = np.zeros((ps, SH), dtype=int)  # 操作级工厂分配
    for k in range(ps):
        # 生成操作序列
        chrom = []
        for i in range(N):
            chrom.extend([i] * H[i])
        random.shuffle(chrom)
        p_chrom[k, :] = chrom
        # 生成作业级工厂分配
        for i in range(N):
            f_chrom[k, i] = i % num_factories
        # 扩展到操作级 FJ
        for i in range(N):
            start_idx = sum(H[:i])
            end_idx = start_idx + H[i]
            FJ[k, start_idx:end_idx] = f_chrom[k, i]
        # 生成机器选择
        for i in range(N):
            curf = f_chrom[k, i]
            for j in range(H[i]):
                pos = sum(H[0:i]) + j
                n = NM[curf][i][j]
                if n > 0:
                    m_idx = random.randint(0, n - 1)
                    m_chrom[k, pos] = M[curf][i][j][m_idx] - 1  # 0-based
    return p_chrom, m_chrom, f_chrom, FJ


def RFA(subps, N, num_factories):  # 随机分配工厂编号
    f_chrom = np.zeros(shape=(subps, N), dtype=int)  # subps:子种群大小
    FC = np.zeros(N, dtype=int)
    # generate operation sequence randomly
    for i in range(N):
        FC[i] = i % num_factories
    tmp2 = FC
    random.shuffle(tmp2)
    f_chrom[0, :] = tmp2
    for i in range(1, subps):
        tmp2 = f_chrom[i - 1, :]
        random.shuffle(tmp2)
        f_chrom[i, :] = tmp2
    return f_chrom


def RMS(subps, N, H, SH, NM, M):  # 随机选择机器
    m_chrom = np.zeros(shape=(subps, SH), dtype=int)
    # start generating machine selection vector
    for k in range(subps):
        for i in range(N):
            for j in range(int(H[i])):
                # 为每个操作随机选择一台机器，并填充到 m_chrom 中
                t = int(math.floor(random.random() * NM[i][j]))
                k1 = 0
                for t2 in range(i):
                    k1 = k1 + H[t2]
                t1 = int(k1 + j)
                m_chrom[k, t1] = M[i][j][t] - 1  # adjust the index from 0 to TM-1 to suit time
    return m_chrom


def MinPTF(subps, N, num_factories, ProF):  # 最小处理时间工厂分配
    f_chrom = np.zeros(shape=(subps, N), dtype=int)
    for k in range(subps):
        # 初始化工厂负载计数和工厂分配
        countf = np.zeros(num_factories, dtype=int)
        Fchrom = np.zeros(N, dtype=int)
        for i in range(N):
            pro = ProF[i, :]
            pro_index = np.argsort(pro)
            # 对每个任务的处理时间排序，选择最小处理时间的工厂。
            jpf = np.mean(countf)
            for f in range(num_factories):
                if countf[pro_index[f]] <= jpf:
                    of = f
                    break
            Fchrom[i] = of
            countf[of] = countf[of] + 1
            f_chrom[k, :] = copy.copy(Fchrom)  # 将工厂分配结果填充到染色体中
    return f_chrom


def MinPTM(f_chrom, subps, N, H, SH, NM, time, TM, M):
    m_chrom = np.zeros((subps, SH), dtype=int)
    for k in range(subps):
        for i in range(N):
            curf = f_chrom[k][i]
            for j in range(int(H[i])):
                t1 = i
                t2 = j
                t4 = int(sum(H[:t1]))
                mp = t4 + t2
                index = M[curf][i][j][0] - 1
                z = time[curf][i][j][index]
                eta_z = (z[0] + 2 * z[1] + z[2]) / 4
                NM1 = int(NM[curf][i][j])
                for t in range(NM1):
                    d = M[curf][i][j][t] - 1
                    z_t = time[curf][i][j][d]
                    eta_t = (z_t[0] + 2 * z_t[1] + z_t[2]) / 4
                    if eta_z > eta_t or (eta_z == eta_t and z[1] > z_t[1]):
                        eta_z = eta_t
                        index = d
                m_chrom[k][mp] = index
    return m_chrom


def MinFTM(p_chrom, f_chrom, subps, N, H, SH, NM, time, TM, M, num_factories):
    opmax = int(max(H))
    m_chrom = np.zeros((subps, SH), dtype=int)
    for k in range(subps):
        s1 = copy.copy(p_chrom[k, :])
        s2 = np.zeros(SH, dtype=int)
        p = np.zeros(N, dtype=int)
        for i in range(SH):
            p[s1[i]] += 1
            s2[i] = p[s1[i]]
        P = [[] for _ in range(num_factories)]
        for i in range(SH):
            t1 = s1[i]
            t3 = f_chrom[k][t1]
            P[t3].append(p_chrom[k][i])
        for f in range(num_factories):
            mt = np.zeros((TM, 3))  # 模糊负载 [l, m, u]
            SH1 = len(P[f])
            mm = np.zeros(SH1, dtype=int)
            s3 = copy.copy(P[f])
            s4 = np.zeros(SH1, dtype=int)
            p = np.zeros(N, dtype=int)
            finish = np.zeros((N, opmax, 3))
            for i in range(SH1):
                p[s3[i]] += 1
                s4[i] = p[s3[i]]
            for i in range(SH1):
                t1 = s3[i]
                t2 = s4[i] - 1
                MachineIndex = FindMinFinishTimeMachine(t1, t2, mt[:, 1], TM, N, M[f], NM[f])
                MinPT = FindMinProcessTimeMachine(t1, t2, MachineIndex, f, time, M[f])
                mm[i] = MinPT if isinstance(MinPT, int) else MinPT[0]
                z = time[f][t1][t2][mm[i]]
                prev_finish = finish[t1][t2 - 1] if s4[i] > 1 else [0, 0, 0]
                machine_available = mt[mm[i]]
                start = [max(prev_finish[0], machine_available[0]),
                         max(prev_finish[1], machine_available[1]),
                         max(prev_finish[2], machine_available[2])]
                finish[t1][t2] = [start[0] + z[0], start[1] + z[1], start[2] + z[2]]
                mt[mm[i]] = finish[t1][t2]
    return m_chrom


def MinWLM(p_chrom, f_chrom, subps, N, H, SH, NM, time, TM, M, num_factories):  # 最小工作负载机器选择
    m_chrom = np.zeros(shape=(subps, SH), dtype=int)
    for k in range(subps):
        s1 = copy.copy(p_chrom[k, :])
        s2 = np.zeros(SH, dtype=int)
        p = np.zeros(N, dtype=int)
        for i in range(SH):
            p[s1[i]] = p[s1[i]] + 1
            s2[i] = p[s1[i]]
        P = [[] for _ in range(num_factories)]
        # assign the machine to each operation from machine selection vector
        for i in range(SH):
            t1 = s1[i]
            t3 = f_chrom[k][t1]
            P[t3].append(p_chrom[k][i])
        for f in range(num_factories):
            mt = np.zeros((TM, 3))  # Store fuzzy load as (a, b, c)
            SH1 = len(P[f])
            mm = np.zeros(SH, dtype=int)
            s3 = copy.copy(P[f])
            s4 = np.zeros(SH1, dtype=int)
            p = np.zeros(N, dtype=int)
            finish = np.zeros((N, max(H), 3))  # Store fuzzy finish times
            for i in range(SH1):
                p[s3[i]] = p[s3[i]] + 1
                s4[i] = p[s3[i]]
            for i in range(SH1):
                t1 = s3[i]
                t2 = s4[i] - 1
                n = NM[f][t1][t2]
                if n == 1:
                    mm[i] = M[f][t1][t2][0] - 1
                    z = time[f][t1][t2][mm[i]]
                    mt[mm[i]] = [mt[mm[i]][0] + z[0], mt[mm[i]][1] + z[1], mt[mm[i]][2] + z[2]]
                    continue
                else:
                    avalible_m = np.zeros(n, dtype=int)
                    avalible_m_load = np.zeros(n)
                    for j in range(n):
                        avalible_m[j] = M[f][t1][t2][j] - 1
                        avalible_m_load[j] = (mt[avalible_m[j]][0] + 2 * mt[avalible_m[j]][1] + mt[avalible_m[j]][
                            2]) / 4
                    candidateM = selectMachine(avalible_m_load)
                    sizeM = len(candidateM)
                    if sizeM == 1:
                        mm[i] = avalible_m[candidateM[0]]
                        z = time[f][t1][t2][mm[i]]
                        mt[mm[i]] = [mt[mm[i]][0] + z[0], mt[mm[i]][1] + z[1], mt[mm[i]][2] + z[2]]
                    else:
                        eta_t = (time[f][t1][t2][avalible_m[candidateM[0]]][0] +
                                 2 * time[f][t1][t2][avalible_m[candidateM[0]]][1] +
                                 time[f][t1][t2][avalible_m[candidateM[0]]][2]) / 4
                        mm[i] = avalible_m[candidateM[0]]
                        for kk in range(1, sizeM):
                            eta_tmp = (time[f][t1][t2][avalible_m[candidateM[kk]]][0] +
                                       2 * time[f][t1][t2][avalible_m[candidateM[kk]]][1] +
                                       time[f][t1][t2][avalible_m[candidateM[kk]]][2]) / 4
                            if eta_t > eta_tmp or (eta_t == eta_tmp and
                                                   time[f][t1][t2][avalible_m[candidateM[kk]]][1] >
                                                   time[f][t1][t2][avalible_m[candidateM[0]]][1]):
                                mm[i] = avalible_m[candidateM[kk]]
                                eta_t = eta_tmp
                        z = time[f][t1][t2][mm[i]]
                        mt[mm[i]] = [mt[mm[i]][0] + z[0], mt[mm[i]][1] + z[1], mt[mm[i]][2] + z[2]]
            for i in range(SH1):
                t1 = s3[i]
                t2 = s4[i]
                t4 = 0
                for kk in range(t1):  # sum from 0 to t1-1
                    t4 = t4 + H[kk]
                mp = t4 + t2 - 1
                m_chrom[k][mp] = mm[i]
    return m_chrom


def selectMachine(mt):  # 输入机器负载向量 返回最小的机器负载 索引 可能大于等于1
    L = len(mt)
    candidateM = []
    f = mt[0]
    index = 0
    for i in range(1, L):
        if f > mt[i]:
            f = mt[i]
            index = i
    candidateM.append(index)
    f = mt[index]
    for i in range(L):
        if i == index:
            continue
        elif f == mt[i]:
            candidateM.append(i)
    return candidateM


def FindMinFinishTimeMachine(JobIndex, OperationIndex, mt, TM, N, M, NM):
    L = NM[JobIndex][OperationIndex]
    CandidateM = np.zeros(L, dtype=int)
    for i in range(L):
        CandidateM[i] = M[JobIndex][OperationIndex][i] - 1
    if L < 2:
        return CandidateM[0]  # 返回单一机器
    MinFinishMIndex = CandidateM[0]
    eta_min = (mt[MinFinishMIndex][0] + 2 * mt[MinFinishMIndex][1] + mt[MinFinishMIndex][2]) / 4
    for j in range(1, L):
        eta_j = (mt[CandidateM[j]][0] + 2 * mt[CandidateM[j]][1] + mt[CandidateM[j]][2]) / 4
        if eta_min > eta_j:
            MinFinishMIndex = CandidateM[j]
            eta_min = eta_j
    return MinFinishMIndex


def FindMinProcessTimeMachine(JobIndex, OperationIndex, MachineIndex, f_index, time, M):
    L = len(MachineIndex)
    if L < 2:
        return MachineIndex[0]
    MinProcessTimeMachine = MachineIndex[0]
    z = time[f_index][JobIndex][OperationIndex][MinProcessTimeMachine]
    eta_z = (z[0] + 2 * z[1] + z[2]) / 4
    for i in range(1, L):
        z_t = time[f_index][JobIndex][OperationIndex][MachineIndex[i]]
        eta_t = (z_t[0] + 2 * z_t[1] + z_t[2]) / 4
        if eta_z > eta_t or (eta_z == eta_t and z_t[1] > z[1]):
            MinProcessTimeMachine = MachineIndex[i]
            eta_z = eta_t
            z = z_t
    return MinProcessTimeMachine


def GHInitial(N, H, SH, NM, M, TM, time, num_factories, ProF, ps):  # 结合多种启发式方法初始化染色体
    p_chrom = np.zeros(shape=(ps, SH), dtype=int)
    m_chrom = np.zeros(shape=(ps, SH), dtype=int)
    f_chrom = np.zeros(shape=(ps, N), dtype=int)
    chrom = np.zeros(SH, dtype=int)
    # generate operation sequence randomly
    for i in range(N):
        for j in range(int(H[i])):
            k = 0
            for t in range(i - 1):
                k = k + H[t]
            k = int(k + j)
            chrom[k] = i
    tmp = chrom
    random.shuffle(tmp)
    p_chrom[0, :] = copy.copy(tmp)
    for i in range(1, ps):
        tmp = p_chrom[i - 1, :]
        random.shuffle(tmp)
        p_chrom[i, :] = copy.copy(tmp)
    subps = math.floor(ps / 5)  # 将种群分为 5 个子种群，每个子种群应用不同的初始化方法
    for i in range(5):
        low = (i) * subps
        up = low + subps
        subpchrom = p_chrom[low:up, :]
        print(i)
        if i == 0:  # 第一个子种群使用最小处理时间工厂分配和随机机器选择
            subfchrom = MinPTF(subps, N, num_factories, ProF)
            submchrom = RMS(subps, N, H, SH, NM, M)  # 注意: RMS未修正，需要根据实际情况修正
        elif i == 1:  # 第二个子种群使用随机工厂分配和最小处理时间机器选择
            subfchrom = RFA(subps, N, num_factories)
            submchrom = MinPTM(subfchrom, subps, N, H, SH, NM, time, TM, M)
        elif i == 2:  # 第三个子种群使用随机工厂分配和最小工作负载机器选择
            subfchrom = RFA(subps, N, num_factories)
            submchrom = MinWLM(subpchrom, subfchrom, subps, N, H, SH, NM, time, TM, M, num_factories)
        elif i == 3:  # 第四个子种群使用最小完成时间机器选择和随机工厂分配
            submchrom = MinFTM(subpchrom, subfchrom, subps, N, H, SH, NM, time, TM, M, num_factories)
            subfchrom = RFA(subps, N, num_factories)
        elif i == 4:  # 第五个子种群使用随机机器选择和随机工厂分配
            submchrom = RMS(subps, N, H, SH, NM, M)
            subfchrom = RFA(subps, N, num_factories)
        m_chrom[low: up, :] = copy.copy(submchrom)
        f_chrom[low: up, :] = copy.copy(subfchrom)
    return p_chrom, m_chrom, f_chrom


def CalfitDHFJFP(P, m_chrom, FJ, N, H, SH, num_factories, TM, time):
    sub_f_fit = np.zeros((num_factories, 2))  # [makespan, energy]
    for f in range(num_factories):
        P_f = []
        m_chrom_f = []
        FJ_f = []
        # 修复：确保只处理有效的索引
        for i in range(min(SH, len(P))):  # 添加边界检查
            if i < len(FJ) and FJ[i] == f:  # 使用操作级的 FJ[i]，添加边界检查
                P_f.append(P[i])
                m_chrom_f.append(m_chrom[i])
                FJ_f.append(f)
        P_f = np.array(P_f)
        m_chrom_f = np.array(m_chrom_f)
        FJ_f = np.array(FJ_f)
        if len(P_f) > 0:
            sub_f_fit[f][0], sub_f_fit[f][1] = CalfitFJFP(P_f, m_chrom_f, FJ_f, f, N, H, TM, time)
    makespan = np.max(sub_f_fit[:, 0]) if np.any(sub_f_fit[:, 0]) else 0
    energy = np.sum(sub_f_fit[:, 1]) if np.any(sub_f_fit[:, 1]) else 0
    return makespan, energy, 0  # fit3 暂设 0

def expand_f_chrom(f_chrom, H, SH):
    # f_chrom: 作业级工厂分配，长度为N
    # 返回操作级工厂分配，长度为SH
    FJ = np.zeros(SH, dtype=int)
    for i in range(len(f_chrom)):
        start_idx = sum(H[:i])
        end_idx = start_idx + H[i]
        FJ[start_idx:end_idx] = f_chrom[i]
    return FJ


def CalfitFJFP(P, m_chrom, FJ, f_index, N, H, TM, time):
    n = len(P)
    makespan = 0
    energy = 0
    S = np.zeros(n, dtype=int)  # 开始时间
    C = np.zeros(n, dtype=int)  # 完成时间
    machine_use_time = np.zeros(TM, dtype=float)  # 每台机器的使用时间

    # 初始化作业工序计数器
    job_op_count = np.zeros(N, dtype=int)

    for i in range(n):
        t1 = P[i]  # 作业号

        # 添加边界检查
        if t1 < 0 or t1 >= N:
            print(f"Warning: Invalid job index t1={t1}, skipping")
            continue

        # 获取当前工序号
        t2 = job_op_count[t1]
        job_op_count[t1] += 1

        # 添加边界检查
        if t2 < 0 or t2 >= H[t1]:
            print(f"Warning: Invalid operation index t2={t2} for job {t1}, skipping")
            continue

        t3 = m_chrom[i]  # 机器号 (0-based)

        # 添加边界检查
        if t3 < 0 or t3 >= TM:
            print(f"Warning: Invalid machine index t3={t3}, skipping")
            continue

        # 添加调试信息
        print(f"Debug: f_index={f_index}, t1={t1}, t2={t2}, t3={t3}, i={i}")

        # 检查时间数组的索引是否有效
        if (f_index < time.shape[0] and
                t1 < time.shape[1] and
                t2 < time.shape[2] and
                t3 < time.shape[3]):

            z = time[f_index][t1][t2][t3]
            mt = (z[0] + 2 * z[1] + z[2]) / 4  # 平均加工时间

            # 为第一个工序初始化
            if t2 == 0:  # 第一个工序
                S[i] = max(0, machine_use_time[t3])  # 从 0 或机器空闲时间开始
            else:
                # 查找同一作业的前一个工序
                prev_finish = 0
                for k in range(i):
                    if P[k] == t1 and job_op_count[t1] > 1:
                        prev_finish = max(prev_finish, C[k])
                S[i] = max(prev_finish, machine_use_time[t3])

            C[i] = S[i] + mt
            machine_use_time[t3] = C[i]
            makespan = max(makespan, C[i])
            energy += mt  # 简单能量模型

    # 考虑空闲时间能量
    idle_time = sum(max(0, machine_use_time[t] - makespan) for t in range(TM))
    energy += idle_time

    return makespan, energy


def SwapOF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time):
    Index1 = np.floor(random.random() * SH)
    Index2 = np.floor(random.random() * SH)
    while Index1 == Index2:
        Index2 = np.floor(random.random() * SH)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1);
    Index2 = int(Index2)
    tmp = copy.copy(newp[Index1])
    newp[Index1] = copy.copy(newp[Index2])  # 交换两点的染色体值
    newp[Index2] = copy.copy(tmp)
    return newp, newm, newf


# 在关键工厂（花费时间最长的工厂索引）中随机交换两个操作
def SwapIF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, num_factories):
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
    for f in range(num_factories):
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
    cf = int(fitness[2])  # 寻找关键工厂
    L = len(IP[cf])
    Index1 = np.floor(random.random() * L)
    Index2 = np.floor(random.random() * L)
    while Index1 == Index2:
        Index2 = np.floor(random.random() * L)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1);
    Index2 = int(Index2)
    Index1 = IP[cf][Index1];
    Index2 = IP[cf][Index2]
    tmp = copy.copy(newp[Index1])
    newp[Index1] = copy.copy(newp[Index2])  # 交换两点的染色体值
    newp[Index2] = copy.copy(tmp)
    return newp, newm, newf


# 插入操作
def InsertOF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time):
    Index1 = np.floor(random.random() * SH)
    Index2 = np.floor(random.random() * SH)
    while Index1 == Index2:
        Index2 = np.floor(random.random() * SH)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1);
    Index2 = int(Index2)
    low = min(Index1, Index2)
    up = max(Index1, Index2)
    tmp = newp[up]
    for i in range(up, low, -1):
        newp[i] = copy.copy(newp[i - 1])
    newp[low] = copy.copy(tmp)
    return newp, newm, newf


# 关键工厂插入
def InsertIF(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, num_factories):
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
    for f in range(num_factories):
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
    cf = int(fitness[2])  # 寻找关键工厂
    L = len(IP[cf])
    Index1 = np.floor(random.random() * L)
    Index2 = np.floor(random.random() * L)
    while Index1 == Index2:
        Index2 = np.floor(random.random() * L)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1);
    Index2 = int(Index2)
    Index1 = IP[cf][Index1];
    Index2 = IP[cf][Index2]
    low = min(Index1, Index2)
    up = max(Index1, Index2)
    tmp = newp[up]
    for i in range(up, low, -1):
        newp[i] = copy.copy(newp[i - 1])
    newp[low] = copy.copy(tmp)
    return newp, newm, newf


# 随机工厂分配
def RandFA(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, num_factories):
    Index1 = np.floor(random.random() * N)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1)
    newf[Index1] = int(np.floor(random.random() * num_factories))
    return newp, newm, newf


# 基于加工能力分配工厂
def RankFA(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, num_factories, ProF):
    Index1 = np.floor(random.random() * N)
    newp = p_chrom
    newm = m_chrom
    newf = f_chrom
    Index1 = int(Index1)
    pro = ProF[Index1, :]
    pro_index = np.argsort(pro)
    x = random.random()
    n = len(pro)
    for f in range(n):
        if x < pro[f]:
            newf[Index1] = pro_index[f]
            break
    return newp, newm, newf


# 随机机器选择
def RandMS(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, num_factories):
    newp = p_chrom.copy()
    newm = m_chrom.copy()
    newf = f_chrom.copy()

    # 随机选择一个操作位置
    Index1 = int(np.floor(random.random() * SH))

    # 获取作业编号
    t1 = p_chrom[Index1]

    # 计算该作业在操作序列中的位置
    t4 = 0
    for k in range(t1):
        t4 = t4 + H[k]

    # 计算工序号
    t2 = Index1 - t4 + 1

    # 添加边界检查，确保索引有效
    if t1 < 0 or t1 >= N or t2 < 1 or t2 > H[t1]:
        # 如果索引无效，直接返回原解
        return newp, newm, newf

    # 获取当前工厂
    curf = f_chrom[t1]

    # 添加边界检查
    if curf < 0 or curf >= num_factories:
        return newp, newm, newf

    # 获取可用机器数量
    NM1 = NM[curf][t1][t2 - 1]

    # 如果可用机器数为0，直接返回原解
    if NM1 <= 0:
        return newp, newm, newf

    # 随机选择一台机器
    t = int(np.floor(random.random() * NM1))

    # 添加边界检查
    if t < 0 or t >= NM1:
        return newp, newm, newf

    # 更新机器选择
    newm[Index1] = M[curf][t1][t2 - 1][t] - 1

    return newp, newm, newf

# 基于处理时间选择机器
def RankMS(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, num_factories):
    newp = p_chrom.copy()
    newm = m_chrom.copy()
    newf = f_chrom.copy()

    # 随机选择一个操作位置
    Index1 = int(np.floor(random.random() * SH))

    # 获取作业编号
    t1 = p_chrom[Index1]

    # 计算该作业在操作序列中的位置
    t4 = 0
    for k in range(t1):
        t4 = t4 + H[k]

    # 计算工序号
    t2 = Index1 - t4 + 1

    # 添加边界检查，确保索引有效
    if t1 < 0 or t1 >= N or t2 < 1 or t2 > H[t1]:
        # 如果索引无效，直接返回原解
        return newp, newm, newf

    # 获取当前工厂
    curf = f_chrom[t1]

    # 添加边界检查
    if curf < 0 or curf >= num_factories:
        return newp, newm, newf

    # 获取可用机器数量
    try:
        NM1 = NM[curf][t1][t2 - 1]
    except IndexError:
        # 如果索引越界，直接返回原解
        return newp, newm, newf

    # 如果可用机器数为0，直接返回原解
    if NM1 <= 0:
        return newp, newm, newf

    cm = np.zeros(NM1, dtype=int)
    ct = np.zeros(NM1)
    for t in range(NM1):
        d = M[curf][t1][t2 - 1][t] - 1
        z = time[curf][t1][t2 - 1][d]
        ct[t] = (z[0] + 2 * z[1] + z[2]) / 4  # 使用模糊数 eta 值进行排序
        cm[t] = d

    # 如果没有可用机器，直接返回原解
    if len(ct) == 0:
        return newp, newm, newf

    pro_index = np.argsort(ct)
    pro = np.zeros(NM1)
    for t in range(NM1):
        pro[t] = (NM1 - t) / (NM1 * (NM1 + 1) / 2)
    for t in range(1, NM1):
        pro[t] = pro[t] + pro[t - 1]

    x = random.random()
    tmp = newm[Index1]
    for t in range(NM1):
        if x < pro[t]:
            newm[Index1] = cm[pro_index[t]]
            break

    # 如果选择的机器与原机器相同，重新选择
    while tmp == newm[Index1] and NM1 > 1:
        x = random.random()
        for t in range(NM1):
            if x < pro[t]:
                newm[Index1] = cm[pro_index[t]]
                break

    return newp, newm, newf


def N6(p_chrom, m_chrom, f_chrom, fitness, N, H, SH, time, TM, NM, M, num_factories):
    s1 = p_chrom  # 当前操作序列
    s2 = np.zeros(SH, dtype=int)  # 每个任务的操作计数
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    P0 = []
    P = []
    IP = []
    FJ = []
    for f in range(num_factories):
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
    cf = int(fitness[2])  # 关键工厂的索引

    # 修正：提取关键工厂对应的机器选择
    cf_m_chrom = []
    for i in range(SH):
        if f_chrom[s1[i]] == cf:
            cf_m_chrom.append(m_chrom[i])
    cf_m_chrom = np.array(cf_m_chrom)

    # 修正：提取关键工厂对应的操作级工厂分配
    cf_FJ = np.full(len(P[cf]), cf)

    try:
        CP, CB, block = FindCriticalPathDHFJSP(P[cf], cf_m_chrom, cf_FJ, cf, N, H, time, TM)
    except Exception as e:
        print(f"Error in FindCriticalPathDHFJSP: {e}")
        # 如果关键路径查找失败，返回原始解
        return p_chrom, m_chrom, f_chrom

    # 关键路径、关键块列表、关键块数量
    for i in range(block):
        BL = len(CB[i])
        if BL > 1:
            if i == 0:  # 第一个关键块，随机选择两个操作交换
                Index1 = int(np.floor(random.random() * (BL - 1)))
                Index2 = BL - 1
                Index1 = CB[i][Index1];
                Index2 = CB[i][Index2]
                tmp = P[cf][Index1]
                for j in range(Index1, Index2):
                    P[cf][j] = P[cf][j + 1]
                P[cf][Index2] = tmp
            if i == block - 1:  # 最后一块，随机选择两个操作进行插入
                Index1 = 0
                Index2 = int(np.floor(random.random() * (BL - 1)) + 1)
                Index1 = CB[i][Index1];
                Index2 = CB[i][Index2]
                tmp = P[cf][Index2]
                for j in range(Index2, Index1, -1):
                    P[cf][j] = P[cf][j - 1]
                P[cf][Index1] = tmp
            if i > 0 and i < block - 1 and BL > 2:  # 中间的关键块随机选择两个操作进行交换和插入
                Index1 = int(np.floor(random.random() * (BL - 2)) + 1)
                Index2 = BL - 1
                Index1 = CB[i][Index1];
                Index2 = CB[i][Index2]
                tmp = P[cf][Index1]
                for j in range(Index1, Index2):
                    P[cf][j] = P[cf][j + 1]
                P[cf][Index2] = tmp
                Index1 = 0
                Index2 = int(np.floor(random.random() * (BL - 2)) + 1)
                Index1 = CB[i][Index1];
                Index2 = CB[i][Index2]
                tmp = P[cf][Index2]
                for j in range(Index2, Index1, -1):
                    P[cf][j] = P[cf][j - 1]
                P[cf][Index1] = tmp
    newm = m_chrom;
    newf = f_chrom
    newp = np.zeros(SH, dtype=int)
    for f in range(num_factories):
        L = len(IP[f])
        for i in range(L):
            newp[IP[f][i]] = P[f][i]
    return newp, newm, newf


class Net(nn.Module, ABC):
    def __init__(self, inDim, outDim):
        super(Net, self).__init__()
        self.inDim = inDim
        self.fc1 = nn.Linear(inDim, 128)
        self.fc2 = nn.Linear(128, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 64)
        self.fc5 = nn.Linear(64, 32)
        self.out = nn.Linear(32, outDim)

    def forward(self, x):
        # 确保输入是张量并且在正确的设备上
        if not isinstance(x, torch.Tensor):
            x = torch.FloatTensor(x)

        # 确保张量在正确的设备上
        if hasattr(self, 'device'):
            x = x.to(self.device)

        # 确保有批次维度
        if len(x.shape) == 1:
            x = x.unsqueeze(0)

        # 前向传播
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = F.relu(self.fc5(x))
        action_value = self.out(x)

        return action_value


class DQN(object):
    def __init__(self, inDim, outDim, BATCH_SIZE, LR, EPSILON, GAMMA, MEMORY_CAPACITY, TARGET_REPLACE_ITER):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.eval_net = Net(inDim, outDim)
        self.target_net = Net(inDim, outDim)

        # 设置设备属性
        self.eval_net.device = self.device
        self.target_net.device = self.device

        # 将模型移动到设备
        self.eval_net = self.eval_net.to(self.device)
        self.target_net = self.target_net.to(self.device)

        self.N_STATES = inDim
        self.N_ACTIONS = outDim
        self.learn_step_counter = 0
        self.memory_counter = 0
        self.BATCH_SIZE = BATCH_SIZE
        self.LR = LR
        self.EPSILON = EPSILON
        self.GAMMA = GAMMA
        self.MEMORY_CAPACITY = MEMORY_CAPACITY
        self.TARGET_REPLACE_ITER = TARGET_REPLACE_ITER

        self.optimizer = torch.optim.Adam(self.eval_net.parameters(), lr=LR)
        self.memory = np.zeros((MEMORY_CAPACITY, self.N_STATES * 2 + 2))
        self.loss_func = nn.MSELoss().to(self.device)

    def choose_action(self, x):
        # 确保输入是numpy数组
        if not isinstance(x, (list, tuple, np.ndarray)):
            x = [x]
        x = np.array(x, dtype=np.float32)

        # 检查输入维度
        if len(x) != self.N_STATES:
            raise ValueError(f"Input length ({len(x)}) must match N_STATES ({self.N_STATES})")

        # 转换为张量并移动到设备
        x = torch.FloatTensor(x).to(self.device)
        x = x.unsqueeze(0)  # 添加批次维度

        if np.random.uniform() < self.EPSILON:
            self.eval_net.eval()
            with torch.no_grad():
                actions_value = self.eval_net.forward(x)
                action = torch.argmax(actions_value, dim=1).item()
        else:
            action = np.random.randint(0, self.N_ACTIONS)

        return action

    def store_transition(self, s, a, r, s_):
        transition = np.hstack((s, [a, r], s_))
        index = self.memory_counter % self.MEMORY_CAPACITY
        self.memory[index, :] = transition
        self.memory_counter += 1

    def learn(self):
        # 更新目标网络
        if self.learn_step_counter % self.TARGET_REPLACE_ITER == 0:
            self.target_net.load_state_dict(self.eval_net.state_dict())
        self.learn_step_counter += 1

        # 采样
        sample_index = np.random.choice(self.MEMORY_CAPACITY, self.BATCH_SIZE)
        b_memory = self.memory[sample_index, :]

        # 提取批次数据并移动到设备
        b_s = torch.FloatTensor(b_memory[:, :self.N_STATES]).to(self.device)
        b_a = torch.LongTensor(b_memory[:, self.N_STATES:self.N_STATES + 1].astype(int)).to(self.device)
        b_r = torch.FloatTensor(b_memory[:, self.N_STATES + 1:self.N_STATES + 2]).to(self.device)
        b_s_ = torch.FloatTensor(b_memory[:, -self.N_STATES:]).to(self.device)

        # 训练
        self.eval_net.train()
        q_eval = self.eval_net(b_s).gather(1, b_a)

        with torch.no_grad():
            q_next = self.target_net(b_s_)
            q_target = b_r + self.GAMMA * q_next.max(1)[0].view(self.BATCH_SIZE, 1)

        loss = self.loss_func(q_eval, q_target)
        losses = loss.item()

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return losses

def tournamentSelection(p_chrom, m_chrom, f_chrom, fitness, ps, SH, N):
    P_pool = np.zeros((ps, SH), dtype=int)
    M_pool = np.zeros((ps, SH), dtype=int)
    F_pool = np.zeros((ps, N), dtype=int)
    FJ_pool = np.zeros((ps, SH), dtype=int)  # 操作级工厂分配
    for i in range(ps):
        index1 = math.floor(random.random() * ps)
        index2 = math.floor(random.random() * ps)
        while index1 == index2:
            index2 = math.floor(random.random() * ps)
        f1 = fitness[index1, 0:2]
        f2 = fitness[index2, 0:2]
        if NDS(f1, f2) == 1:
            P_pool[i, :] = p_chrom[index1, :]
            M_pool[i, :] = m_chrom[index1, :]
            F_pool[i, :] = f_chrom[index1, :]
            FJ_pool[i, :] = np.zeros(SH, dtype=int)  # 初始化
            for j in range(N):
                start_idx = sum(H[:j])
                end_idx = start_idx + H[j]
                FJ_pool[i, start_idx:end_idx] = f_chrom[index1, j]
        else:
            P_pool[i, :] = p_chrom[index2, :]
            M_pool[i, :] = m_chrom[index2, :]
            F_pool[i, :] = f_chrom[index2, :]
            FJ_pool[i, :] = np.zeros(SH, dtype=int)
            for j in range(N):
                start_idx = sum(H[:j])
                end_idx = start_idx + H[j]
                FJ_pool[i, start_idx:end_idx] = f_chrom[index2, j]
        print(f"i={i}, index1={index1}, index2={index2}")
        print(f"f1={f1}, f2={f2}, f1 shape={f1.shape}")
    return P_pool, M_pool, F_pool, FJ_pool


def crossover(P1, M1, F1, P2, M2, F2, N, SH, num_factories):
    NP1 = P1.copy()
    NM1 = M1.copy()
    NF1 = F1.copy()
    NP2 = P2.copy()
    NM2 = M2.copy()
    NF2 = F2.copy()
    ci1 = np.zeros(SH, dtype=int)
    ci2 = np.zeros(SH, dtype=int)
    temp = [random.random() for _ in range(N)]
    temp = mylistRound(temp)
    J1 = find_all_index(temp, 1)
    for j in range(SH):
        if Ismemeber(P1[j], J1) == 1:
            ci1[j] = P1[j]
        if Ismemeber(P2[j], J1) == 0:
            ci2[j] = P2[j]
    index_1_1 = find_all_index(ci1, 0)
    index_1_2 = find_all_index_not(ci2, 0)
    index_2_1 = find_all_index(ci2, 0)
    index_2_2 = find_all_index_not(ci1, 0)
    l1 = len(index_1_1)
    l2 = len(index_2_1)
    if l1 == len(index_1_2) and l2 == len(index_2_2):
        for j in range(l1):
            ci1[index_1_1[j]] = P2[index_1_2[j]]
        for j in range(l2):
            ci2[index_2_1[j]] = P1[index_2_2[j]]
    NP1 = ci1
    NP2 = ci2
    # 机器选择交叉 (修正为 M1/M2)
    s = [random.random() for _ in range(SH)]
    s = mylistRound(s)
    for i in range(SH):
        if s[i] == 1:
            NM1[i], NM2[i] = NM2[i], NM1[i]  # 交换机器选择
    # 工厂分配交叉
    s = [random.random() for _ in range(N)]
    s = mylistRound(s)
    for i in range(N):
        if s[i] == 1:
            t = NF1[i]
            NF1[i] = NF2[i]
            NF2[i] = t
        NF1[i] = NF1[i] % num_factories  # 边界检查
        NF2[i] = NF2[i] % num_factories
    return NP1, NM1, NF1, NP2, NM2, NF2


def mutation(p_chrom, m_chrom, SH, N, H, NM, M, f_chrom):
    # 调试参数
    print(f"mutation: SH={SH}, N={N}, len(p_chrom)={len(p_chrom)}, len(m_chrom)={len(m_chrom)}")
    # 随机交换操作序列中的两个位置
    p1 = math.floor(random.random() * SH)
    p2 = math.floor(random.random() * SH)
    while p1 == p2:
        p2 = math.floor(random.random() * SH)
    t = p_chrom[p1]
    p_chrom[p1] = p_chrom[p2]
    p_chrom[p2] = t
    # 随机改变机器选择中的两个位置
    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        if s1[i] < N:
            p[s1[i]] += 1
        s2[i] = p[s1[i]]
    s3 = m_chrom
    # 变异两个位置
    p1 = math.floor(random.random() * SH)
    p2 = math.floor(random.random() * SH)
    while p1 == p2:
        p2 = math.floor(random.random() * SH)
    # 第一个位置
    if p1 < SH and s1[p1] < N and s2[p1] - 1 < H[s1[p1]]:
        f_idx = f_chrom[s1[p1]]  # 使用作业的工厂分配
        n = NM[f_idx][s1[p1]][s2[p1] - 1]
        print(f"mutation: p1={p1}, f_idx={f_idx}, n={n}, s2[p1]={s2[p1]}")
        if n <= 0:
            print(f"Warning: Invalid n={n} at p1={p1}, skipping mutation.")
        else:
            max_attempts = 100  # 限制 while 循环次数
            attempt = 0
            m = math.floor(random.random() * n)
            x = M[f_idx][s1[p1]][s2[p1] - 1][m] - 1
            while n > 1 and s3[p1] == x and attempt < max_attempts:
                m = math.floor(random.random() * n)
                x = M[f_idx][s1[p1]][s2[p1] - 1][m] - 1
                attempt += 1
            if attempt >= max_attempts:
                print(f"Warning: Max attempts reached for p1={p1}, using current x={x}")
            m_chrom[p1] = x
    # 第二个位置
    if p2 < SH and s1[p2] < N and s2[p2] - 1 < H[s1[p2]]:
        f_idx = f_chrom[s1[p2]]  # 使用作业的工厂分配
        n = NM[f_idx][s1[p2]][s2[p2] - 1]
        print(f"mutation: p2={p2}, f_idx={f_idx}, n={n}, s2[p2]={s2[p2]}")
        if n <= 0:
            print(f"Warning: Invalid n={n} at p2={p2}, skipping mutation.")
        else:
            max_attempts = 100  # 限制 while 循环次数
            attempt = 0
            m = math.floor(random.random() * n)
            x = M[f_idx][s1[p2]][s2[p2] - 1][m] - 1
            while n > 1 and s3[p2] == x and attempt < max_attempts:
                m = math.floor(random.random() * n)
                x = M[f_idx][s1[p2]][s2[p2] - 1][m] - 1
                attempt += 1
            if attempt >= max_attempts:
                print(f"Warning: Max attempts reached for p2={p2}, using current x={x}")
            m_chrom[p2] = x
    return p_chrom, m_chrom


def evolution(p_chrom, m_chrom, f_chrom, FJ, index, Pc, Pm, ps, SH, N, H, NM, M, num_factories):
    print(
        f"evolution: index={index}, SH={SH}, N={N}, len(p_chrom)={p_chrom.shape[0]}, len(m_chrom)={m_chrom.shape[0]}, "
        f"len(f_chrom)={f_chrom.shape[0]}, len(FJ)={FJ.shape[0]}")
    R = math.floor(random.random() * ps)
    P1 = copy.copy(p_chrom[index, :])
    P2 = copy.copy(p_chrom[R, :])
    M1 = copy.copy(m_chrom[index, :])
    M2 = copy.copy(m_chrom[R, :])
    F1 = copy.copy(f_chrom[index, :])
    F2 = copy.copy(f_chrom[R, :])
    FJ1 = copy.copy(FJ[index, :])
    FJ2 = copy.copy(FJ[R, :])
    while R == index:
        R = math.floor(random.random() * ps)
    if random.random() < Pc:
        P1, M1, F1, P2, M2, F2 = crossover(P1, M1, F1, P2, M2, F2, N, SH, num_factories)
        # 更新 FJ1, FJ2 基于 F1, F2
        for i in range(N):
            start_idx = sum(H[:i])
            end_idx = start_idx + H[i]
            FJ1[start_idx:end_idx] = F1[i]
            FJ2[start_idx:end_idx] = F2[i]
    if random.random() < Pm:
        print(f"evolution: Calling mutation for P1, M1 with len(P1)={len(P1)}, len(M1)={len(M1)}")
        P1, M1 = mutation(P1, M1, SH, N, H, NM, M, FJ1)
        print(f"evolution: Calling mutation for P2, M2 with len(P2)={len(P2)}, len(M2)={len(M2)}")
        P2, M2 = mutation(P2, M2, SH, N, H, NM, M, FJ2)
    print(f"evolution: Returning len(P1)={len(P1)}, len(M1)={len(M1)}, len(F1)={len(F1)}, "
          f"len(P2)={len(P2)}, len(M2)={len(M2)}, len(F2)={len(F2)}")
    return P1, M1, F1, P2, M2, F2


def evolution2(p_chrom, m_chrom, f_chrom, index, T, neighbour, Pc, Pm, ps, SH, N, H, NM, M):  # 邻域选择两个个体交叉变异
    nei = neighbour[index, :]  # 一个矩阵，其中每一行表示一个个体的邻域个体索引
    R1 = math.floor(random.random() * T)
    R1 = nei[R1]
    R2 = math.floor(random.random() * T)
    R1 = nei[R2]
    # R2 = nei[R2]
    P1 = copy.copy(p_chrom[R1, :])
    P2 = copy.copy(p_chrom[R2, :])
    M1 = copy.copy(m_chrom[R1, :])
    M2 = copy.copy(m_chrom[R2, :])
    F1 = copy.copy(f_chrom[R1, :])
    F2 = copy.copy(f_chrom[R2, :])
    while R1 == R2:
        R2 = math.floor(random.random() * T)
        R2 = nei[R2]
    if random.random() < Pc:
        P1, M1, F1, P2, M2, F2 = crossover(p_chrom[R1, :], m_chrom[R1, :], f_chrom[R1, :], p_chrom[R2, :],
                                           m_chrom[R2, :], f_chrom[R2, :], N, SH)
    if random.random() < Pm:
        P1, M1 = mutation(P1, M1, SH, N, H, NM, M)
        P2, M2 = mutation(P2, M2, SH, N, H, NM, M)
    return P1, M1, F1, P2, M2, F2


def mylistRound(arr):
    """将随机数数组根据 0.5 阈值二值化，返回新数组。"""
    return [1 if x > 0.5 else 0 for x in arr]


def find_all_index(arr, item):
    return np.where(np.array(arr) == item)[0].tolist()


def find_all_index_not(arr, item):
    return np.where(np.array(arr) != item)[0].tolist()


def NDS(fit1, fit2):
    # fit1 和 fit2 是 [makespan eta, energy eta] 的数组，形状 (2,)
    dom_less = 0
    dom_equal = 0
    dom_more = 0
    for k in range(2):  # 比较 makespan eta 和 energy eta
        if fit1[k] > fit2[k]:
            dom_more += 1
        elif fit1[k] == fit2[k]:
            dom_equal += 1
        else:
            dom_less += 1
    if dom_less == 0 and dom_equal != 2:
        return 2  # fit1 支配 fit2
    if dom_more == 0 and dom_equal != 2:
        return 1  # fit2 支配 fit1
    return 0  # 非支配


def Ismemeber(item, list):
    """检查 item 是否在 list 中，返回 1 (在) 或 0 (不在)。"""
    if not list:  # 空列表检查
        return 0
    return 1 if item in list else 0


def DeleteReapt(QP, QM, QF, QFit, ps):
    row = np.size(QFit, 0)
    i = 0
    while i < row:
        if i >= row:
            break
        num_factories = QFit[i, :]
        j = i + 1
        while j < row:
            if QFit[j][0] == num_factories[0] and QFit[j][1] == num_factories[1]:
                QP = np.delete(QP, j, axis=0)
                QM = np.delete(QM, j, axis=0)
                QF = np.delete(QF, j, axis=0)
                QFit = np.delete(QFit, j, axis=0)
                j = j - 1
                row = row - 1
            if row < 2 * ps + 1:
                break
            j = j + 1
        i = i + 1
    return QP, QM, QF, QFit


def DeleteReaptE(QP, QM, QF, QFit):  # for elite strategy
    row = np.size(QFit, 0)
    i = 0
    while i < row:
        if i >= row:
            break
        num_factories = QFit[i, :]
        j = i + 1
        while j < row:
            if QFit[j][0] == num_factories[0] and QFit[j][1] == num_factories[1]:
                QP = np.delete(QP, j, axis=0)
                QM = np.delete(QM, j, axis=0)
                QF = np.delete(QF, j, axis=0)
                QFit = np.delete(QFit, j, axis=0)
                j = j - 1
                row = row - 1
            j = j + 1
        i = i + 1
    return QP, QM, QF, QFit


def pareto(fitness):
    PF = []
    L = np.size(fitness, axis=0)
    pn = np.zeros(L, dtype=int)
    for i in range(L):
        for j in range(L):
            dom_less = 0
            dom_equal = 0
            dom_more = 0
            for k in range(2):  # number of objectives
                if (fitness[i][k] > fitness[j][k]):
                    dom_more = dom_more + 1
                elif (fitness[i][k] == fitness[j][k]):
                    dom_equal = dom_equal + 1
                else:
                    dom_less = dom_less + 1
            if dom_less == 0 and dom_equal != 2:  # i is dominated by j
                pn[i] = pn[i] + 1
        if pn[i] == 0:  # add i into pareto front
            PF.append(i)
    return PF


class Machine(object):
    def __init__(self):
        self.Op = []
        self.GapT = []  # 存储模糊间隙时间 [a, b, c]
        self.MFT = []  # 存储模糊完成时间 [a, b, c]


def AS2FAS(p_chrom, m_chrom, FJ, N, H, TM, time, f_index):
    SH = len(p_chrom)
    if SH == 0:  # 如果操作序列为空，直接返回
        return p_chrom

    opmax = int(max(H))
    # 初始化，finish和start矩阵记录每个操作的模糊开始与完成时间
    finish = np.zeros(shape=(N, opmax, 3))
    start = np.zeros(shape=(N, opmax, 3))
    mt = np.zeros((TM, 3))  # 记录每个机器的当前模糊时间 [a, b, c]
    MA = []  # 是机器对象列表，用于跟踪每个机器上的操作、模糊空闲时间和模糊完成时间
    for i in range(TM):  # creat a object array
        MA.append(Machine())
    s1 = p_chrom  # 操作序列
    s2 = np.zeros(SH, dtype=int)  # 操作队列
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        if s1[i] < N:  # 添加边界检查
            p[s1[i]] = p[s1[i]] + 1
            s2[i] = p[s1[i]]
    mm = np.zeros(SH, dtype=int)  # 机器分配
    for i in range(SH):
        if s1[i] < N:  # 添加边界检查
            t1 = s1[i]
            t2 = s2[i]
            t4 = 0
            for k in range(t1):  # sum from 0 to t1-1
                t4 = t4 + H[k]
            if t4 + t2 - 1 < len(m_chrom):  # 添加边界检查
                mm[i] = m_chrom[t4 + t2 - 1]

    # start decoding from end
    for i in range(SH - 1, -1, -1):
        # 添加更严格的边界检查
        if (s1[i] < N and
                s2[i] > 0 and
                s2[i] <= H[s1[i]] and  # 确保工序编号不超过作业的工序数
                s2[i] - 1 < opmax):  # 确保工序索引在finish数组范围内

            ON = len(MA[mm[i]].Op)
            t = time[f_index][s1[i]][s2[i] - 1][mm[i]]  # 模糊加工时间 [a, b, c]
            if ON > 0:
                Index1 = -1
                for j in range(ON):
                    # 使用 fuzzy_rank 比较间隙时间和加工时间
                    gap_rank = fuzzy_rank(MA[mm[i]].GapT[j])
                    t_rank = fuzzy_rank(t)
                    if gap_rank > t_rank:  # 遍历机器 mm[i] 的模糊空闲时间列表 GapT，寻找可以插入当前操作的位置 Index1
                        Index1 = j
                        break
                if Index1 != -1:  # 插入操作
                    Index1 = MA[mm[i]].Op[Index1]
                    tmp = s1[i]
                    for j in range(i, Index1):
                        s1[j] = s1[j + 1]
                    s1[Index1] = tmp
                    tmp = s2[i]
                    for j in range(i, Index1):
                        s2[j] = s2[j + 1]
                    s2[Index1] = tmp
                    tmp = mm[i]
                    for j in range(i, Index1):
                        mm[j] = mm[j + 1]
                    mm[Index1] = tmp
                    # 将操作序列、操作计数和机器选择数组中的元素向前移动，为插入操作腾出位置
                    for j in range(ON):
                        if MA[mm[Index1]].Op[j] <= Index1:
                            MA[mm[Index1]].Op[j] = MA[mm[Index1]].Op[j] - 1
                    for k in range(TM):
                        if k != mm[Index1]:
                            ON2 = len(MA[k].Op)
                            for h in range(ON2):
                                if MA[k].Op[h] < Index1 and MA[k].Op[h] > i:
                                    MA[k].Op[h] = MA[k].Op[h] - 1
                    # 更新当前机器的操作列表，更新其他机器的操作列表
                    MA[mm[Index1]].Op.append(Index1)
                    MA[mm[Index1]].Op.sort(reverse=True)  # 降序
                    IIndex = find_all_index(MA[mm[Index1]].Op, Index1)
                    if IIndex[0] == 0:
                        # 修复：使用正确的索引访问 finish 数组
                        start[s1[Index1]][s2[Index1] - 1] = np.maximum([0, 0, 0], finish[s1[Index1]][s2[Index1] - 1])
                    else:
                        LastOp = MA[mm[Index1]].Op[IIndex[0] - 1]
                        start[s1[Index1]][s2[Index1] - 1] = np.maximum(finish[s1[Index1]][s2[Index1] - 1],
                                                                       finish[s1[LastOp]][s2[LastOp] - 1])
                    finish[s1[Index1]][s2[Index1] - 1] = start[s1[Index1]][s2[Index1] - 1] + t
                    ON = len(MA[mm[Index1]].Op)
                    for j in range(ON):
                        Index1 = MA[mm[Index1]].Op[j]
                        if j == 0:
                            MA[mm[Index1]].GapT[j] = start[s1[Index1]][s2[Index1] - 1]
                        else:
                            LastOp = MA[mm[Index1]].Op[j - 1]
                            MA[mm[Index1]].GapT[j] = start[s1[Index1]][s2[Index1] - 1] - finish[s1[LastOp]][
                                s2[LastOp] - 1]
                        MA[mm[Index1]].MFT[j] = finish[s1[Index1]][s2[Index1] - 1]
                    mt[mm[Index1]] = MA[mm[Index1]].MFT[0]
                else:  # Index1 == -1
                    # 修复：使用正确的索引访问 finish 数组
                    if s2[i] - 1 < opmax:  # 确保索引在 finish 数组范围内
                        start[s1[i]][s2[i] - 1] = np.maximum(MA[mm[i]].MFT[0], finish[s1[i]][s2[i] - 1])
                    else:
                        start[s1[i]][s2[i] - 1] = MA[mm[i]].MFT[0]
                    mt[mm[i]] = start[s1[i]][s2[i] - 1] + t
                    finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                    MA[mm[i]].Op.append(i)
                    gap = start[s1[i]][s2[i] - 1] - MA[mm[i]].MFT[0]
                    MA[mm[i]].GapT.append(gap)
                    MA[mm[i]].MFT.append(mt[mm[i]])
            else:  # ON == 0
                # 修复：使用正确的索引访问 finish 数组
                if s2[i] - 1 < opmax:  # 确保索引在 finish 数组范围内
                    mt[mm[i]] = finish[s1[i]][s2[i] - 1] + t
                    start[s1[i]][s2[i] - 1] = finish[s1[i]][s2[i] - 1]
                else:
                    mt[mm[i]] = t
                    start[s1[i]][s2[i] - 1] = [0, 0, 0]
                finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                MA[mm[i]].Op.append(i)
                MA[mm[i]].GapT.append(start[s1[i]][s2[i] - 1])
                MA[mm[i]].MFT.append(mt[mm[i]])
    newp = s1
    return newp

def SAS2AS(p_chrom, m_chrom, FJ, N, H, TM, time, f_index):
    SH = len(p_chrom)
    if SH == 0:  # 如果操作序列为空，直接返回
        return p_chrom

    e = 0
    opmax = int(max(H))
    # 初始化，finish和start矩阵记录每个操作的模糊开始与完成时间
    finish = np.zeros(shape=(N, opmax, 3))
    start = np.zeros(shape=(N, opmax, 3))
    mt = np.zeros((TM, 3))  # 记录每个机器的当前模糊时间 [a, b, c]
    MA = []  # 是机器对象列表，用于跟踪每个机器上的操作、模糊空闲时间和模糊完成时间
    for i in range(TM):  # creat a object array
        MA.append(Machine())
    s1 = p_chrom  # 操作序列
    s2 = np.zeros(SH, dtype=int)  # 操作队列
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        if s1[i] < N:  # 添加边界检查
            p[s1[i]] = p[s1[i]] + 1
            s2[i] = p[s1[i]]
    mm = np.zeros(SH, dtype=int)  # 机器分配
    for i in range(SH):
        if s1[i] < N:  # 添加边界检查
            t1 = s1[i]
            t2 = s2[i]
            t4 = 0
            for k in range(t1):  # sum from 0 to t1-1
                t4 = t4 + H[k]
            if t4 + t2 - 1 < len(m_chrom):  # 添加边界检查
                mm[i] = m_chrom[t4 + t2 - 1]
    # start decoding
    for i in range(SH):
        # 添加更严格的边界检查
        if (s1[i] < N and
                s2[i] > 0 and
                s2[i] <= H[s1[i]] and  # 确保工序编号不超过作业的工序数
                s2[i] - 1 < opmax):  # 确保工序索引在finish数组范围内

            ON = len(MA[mm[i]].Op)
            t = time[f_index][s1[i]][s2[i] - 1][mm[i]]  # 模糊加工时间 [a, b, c]
            if ON > 0:
                Index1 = -1
                for j in range(ON):
                    # 使用 fuzzy_rank 比较间隙时间和加工时间
                    gap_rank = fuzzy_rank(MA[mm[i]].GapT[j])
                    t_rank = fuzzy_rank(t)
                    if gap_rank > t_rank:  # 遍历机器 mm[i] 的模糊空闲时间列表 GapT，寻找可以插入当前操作的位置 Index1
                        Index1 = j
                        break
                if Index1 != -1:  # 插入操作
                    Index1 = MA[mm[i]].Op[Index1]
                    tmp = s1[i]
                    for j in range(i, Index1, -1):
                        s1[j] = s1[j - 1]
                    s1[Index1] = tmp
                    tmp = s2[i]
                    for j in range(i, Index1, -1):
                        s2[j] = s2[j - 1]
                    s2[Index1] = tmp
                    tmp = mm[i]
                    for j in range(i, Index1, -1):
                        mm[j] = mm[j - 1]
                    mm[Index1] = tmp
                    # 将操作序列、操作计数和机器选择数组中的元素向后移动，为插入操作腾出位置
                    for j in range(ON):
                        if MA[mm[Index1]].Op[j] >= Index1:
                            MA[mm[Index1]].Op[j] = MA[mm[Index1]].Op[j] + 1
                    for k in range(TM):
                        if k != mm[Index1]:
                            ON2 = len(MA[k].Op)
                            for h in range(ON2):
                                if MA[k].Op[h] > Index1 and MA[k].Op[h] < i:
                                    MA[k].Op[h] = MA[k].Op[h] + 1
                    # 更新当前机器的操作列表，更新其他机器的操作列表
                    MA[mm[Index1]].Op.append(Index1)
                    MA[mm[Index1]].Op.sort()  # 升序
                    IIndex = find_all_index(MA[mm[Index1]].Op, Index1)  # 找到插入位置的索引
                    # 如果插入位置是列表开头，开始时间为 [0,0,0]；否则，开始时间为前一个操作的模糊完成时间
                    if IIndex[0] == 0:
                        start[s1[Index1]][s2[Index1] - 1] = [0, 0, 0]
                    else:
                        LastOp = MA[mm[Index1]].Op[IIndex[0] - 1]
                        start[s1[Index1]][s2[Index1] - 1] = np.maximum([0, 0, 0], finish[s1[LastOp]][s2[LastOp] - 1])
                    finish[s1[Index1]][s2[Index1] - 1] = start[s1[Index1]][s2[Index1] - 1] + t
                    ON = len(MA[mm[Index1]].Op)
                    for j in range(ON):
                        if j == 0:
                            MA[mm[Index1]].GapT[j] = start[s1[Index1]][s2[Index1] - 1]
                        else:
                            LastOp = MA[mm[Index1]].Op[j - 1]
                            MA[mm[Index1]].GapT[j] = start[s1[Index1]][s2[Index1] - 1] - finish[s1[LastOp]][
                                s2[LastOp] - 1]
                        MA[mm[Index1]].MFT[j] = finish[s1[Index1]][s2[Index1] - 1]
                    mt[mm[Index1]] = MA[mm[Index1]].MFT[ON - 1]
                else:  # Index1 == -1
                    # 修复：使用正确的索引访问 finish 数组
                    if s2[i] < opmax:  # 确保 s2[i] 在 finish 数组范围内
                        start[s1[i]][s2[i] - 1] = np.maximum(MA[mm[i]].MFT[ON - 1], finish[s1[i]][s2[i] - 1])
                    else:
                        start[s1[i]][s2[i] - 1] = MA[mm[i]].MFT[ON - 1]
                    mt[mm[i]] = start[s1[i]][s2[i] - 1] + t
                    finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                    MA[mm[i]].Op.append(i)
                    gap = start[s1[i]][s2[i] - 1] - MA[mm[i]].MFT[ON - 1]
                    MA[mm[i]].GapT.append(gap)
                    MA[mm[i]].MFT.append(mt[mm[i]])
            else:  # ON == 0
                # 修复：使用正确的索引访问 finish 数组
                if s2[i] < opmax:  # 确保 s2[i] 在 finish 数组范围内
                    mt[mm[i]] = finish[s1[i]][s2[i] - 1] + t
                    start[s1[i]][s2[i] - 1] = finish[s1[i]][s2[i] - 1]
                else:
                    mt[mm[i]] = t
                    start[s1[i]][s2[i] - 1] = [0, 0, 0]
                finish[s1[i]][s2[i] - 1] = mt[mm[i]]
                MA[mm[i]].Op.append(i)
                MA[mm[i]].GapT.append(start[s1[i]][s2[i] - 1])
                MA[mm[i]].MFT.append(mt[mm[i]])
    newp = s1
    return newp


def EnergysavingDHFJSP(p_chrom, m_chrom, f_chrom, fitness, N, H, TM, time, SH, num_factories):
    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    for i in range(SH):
        if s1[i] < N:  # 添加边界检查
            p[s1[i]] = p[s1[i]] + 1
            s2[i] = p[s1[i]]

    P = []
    IP = []
    FJ = []
    for f in range(num_factories):
        P.append([])
        IP.append([])
        FJ.append([])

    for i in range(SH):
        if s1[i] < N:  # 添加边界检查
            t1 = s1[i]
            t2 = s2[i]
            t3 = f_chrom[t1]
            P[t3].append(p_chrom[i])
            IP[t3].append(i)

    for i in range(N):
        t3 = f_chrom[i]
        FJ[t3].append(i)

    cf = int(fitness[2])
    for f in range(num_factories):
        # 添加边界检查，确保 P[f] 不为空
        if len(P[f]) > 0:
            # 运用 SAS2AS 和 AS2FAS
            P[f] = SAS2AS(P[f], m_chrom, FJ[f], N, H, TM, time, f)
            P[f] = AS2FAS(P[f], m_chrom, FJ[f], N, H, TM, time, f)

    newf = f_chrom
    newm = m_chrom
    newp = np.zeros(SH, dtype=int)
    for f in range(num_factories):
        L = len(IP[f])
        for i in range(L):
            if IP[f][i] < SH:  # 添加边界检查
                newp[IP[f][i]] = P[f][i]
    return newp, newm, newf


def fuzzy_add(z, t):
    return (z[0] + t[0], z[1] + t[1], z[2] + t[2])


def fuzzy_rank(z):
    return (z[0] + 2 * z[1] + z[2]) / 4


def fuzzy_max(z, t):
    if fuzzy_rank(z) > fuzzy_rank(t):
        return z if z[0] > t[0] and z[1] > t[1] and z[2] > t[2] else t
    elif fuzzy_rank(z) == fuzzy_rank(t):
        return z if z[1] > t[1] else t
    return t


class individual:
    def __init__(self):
        self.n = 0  # the number of being dominated of individual i
        self.p = []  # the list of index which dominate individual i


# each pareto front
class front:
    def __init__(self):
        self.f = []  # the list of ith front


def FastNDS(fitness, ps):
    # store the indexs of top rank ps solutions
    TopRank = []
    L = np.size(fitness, 0)
    # create a object array
    S = []
    for i in range(L):
        S.append(individual())
    # create pareto front
    num_factories = []
    rank = 0
    num_factories.append(front())
    # find first front
    for i in range(L):
        for j in range(L):
            dom_less = 0
            dom_equal = 0
            dom_more = 0
            for k in range(2):
                if (fitness[i][k] > fitness[j][k]):
                    dom_more = dom_more + 1
                elif (fitness[i][k] == fitness[j][k]):
                    dom_equal = dom_equal + 1
                else:
                    dom_less = dom_less + 1

            if dom_less == 0 and dom_equal != 2:  # i is dominated by j
                S[i].n = S[i].n + 1
            elif dom_more == 0 and dom_equal != 2:  # i dominate j
                S[i].p.append(j)
        if S[i].n == 0:  # add i into pareto front
            num_factories[rank].f.append(i)
    # find the other front
    while len(num_factories[rank].f) > 0:
        Q = []
        fL = len(num_factories[rank].f)
        for i in range(fL):
            x = num_factories[rank].f[i]
            if len(S[x].p) > 0:
                pL = len(S[x].p)
                for j in range(pL):
                    k = S[x].p[j]
                    S[k].n = S[k].n - 1
                    if S[k].n == 0:
                        Q.append(k)
        rank = rank + 1
        num_factories.append(front())  # create a new front
        num_factories[rank].f = Q

    # crowding distance strategy
    fL = len(num_factories);
    fL = fL - 1  # the last front is empty
    obj = fitness
    currentindex = 0
    for Frt in range(fL):
        ffL = len(num_factories[Frt].f)
        y = np.zeros(shape=(ffL, 2))
        for i in range(ffL):
            t = num_factories[Frt].f[i]
            y[i, :] = obj[t, :]
        crowd = []
        crowd = np.zeros(shape=(ffL, 2))
        for i in range(2):
            y0 = y[:, i]
            sort_index = np.argsort(y0)  # ascending sort
            fmin = y[sort_index[0]][i]
            fmax = y[sort_index[ffL - 1]][i]
            if ffL == 1 or fmax == fmin:
                for j in range(ffL):
                    crowd[j][i] = 1
            else:
                sort_obj = []
                for j in range(ffL):
                    sort_obj.append(y[sort_index[j]][i])
                gap = fmax - fmin
                for j in range(ffL):
                    if j == 0:
                        crowd[sort_index[j]][i] = (sort_obj[1] - sort_obj[0]) / gap
                    elif j == ffL - 1:
                        crowd[sort_index[j]][i] = (sort_obj[j] - sort_obj[j - 1]) / gap
                    else:
                        crowd[sort_index[j]][i] = (sort_obj[j + 1] - sort_obj[j - 1]) / gap
        crowd[:, 0] = crowd[:, 0] + crowd[:, 1]
        tmp = [];
        sort_index = []
        sort_index = np.argsort(-crowd[:, 0])  # add '-' means sort in descending
        # tmp = num_factories[Frt].f  # light copy
        l = len(sort_index)
        for i in range(l):  # deep copy
            tmp.append(num_factories[Frt].f[i])
        for i in range(l):
            num_factories[Frt].f[i] = tmp[sort_index[i]]

    count = 0
    for Frt in range(fL):
        ffL = len(num_factories[Frt].f)
        for i in range(ffL):
            TopRank.append(num_factories[Frt].f[i])
            count = count + 1
            if count == ps:
                break
        if count == ps:
            break
    return TopRank


Combination = [[10, 2], [20, 2], [30, 2], [40, 2], \
               [20, 3], [30, 3], [40, 3], [50, 3], \
               [40, 4], [50, 4], [100, 4], \
               [50, 5], [100, 5], [150, 5], \
               [100, 6], [150, 6], [200, 6], \
               [100, 7], [150, 7], [200, 7], \
               [0, 0]]
datapath = 'E:/bishe/DHFJS/DQCE-code/DQCE-code/DQCE-code/fuzzy/'
FileName = [];
ResultPath = []
for i in range(20):
    J = Combination[i][0]
    F1 = Combination[i][1]
    O = 5
    temp = datapath + str(J) + 'J' + str(F1) + 'F_fuzzy' + '.txt'
    temp2 = str(J) + 'J' + str(F1) + 'num_factories'
    FileName.append(temp);
    ResultPath.append(temp2)
FileName.append(datapath + 'realworld.txt')
ResultPath.append('realworld')
TF = 21

FileName = np.array(FileName);
FileName.reshape(TF, 1)
ResultPath = np.array(ResultPath);
ResultPath.reshape(TF, 1)
# read the parameter of algorithm such as popsize, crossover rate, mutation rate
f = open("parameter.txt", "r", encoding='utf-8')
ps, Pc, Pm, lr, batch_size, EPSILON, GAMMA, MEMORY_CAPACITY = f.read().split(' ')
# 100 1.0 0.2 0.001 16 0.9 0.9 512
# 种群大小 交叉概率 变异概率 学习率（步长） 批处理大小 探索率 折扣因子 经验池大小
ps = int(ps);
Pc = float(Pc);
Pm = float(Pm);
lr = float(lr);
batch_size = int(batch_size)
EPSILON = float(EPSILON);
GAMMA = float(GAMMA);
MEMORY_CAPACITY = int(MEMORY_CAPACITY)
IndependentRun = 10
# 独立运行10次

lr = 0.001;
batch_size = 16;
EPSILON = 0.9  # greedy policy
GAMMA = 0.9  # reward discount
MEMORY_CAPACITY = 512

TARGET_REPLACE_ITER = 7  # 目标网络更新频率=7
N_ACTIONS = 9  # 9种可选算子
EPOCH = 1  # 训练轮次=1

print(torch.cuda.is_available())

# # 遍历FileName列表并打印每个文件路径
# for index, file_path in enumerate(FileName):
#     print(f"Index {index}: {file_path}")

# 更改CCF值，即可选择不同的文件读取
# Index 0: 10J2F.txt
# Index 1: 20J2F.txt
# Index 2: 30J2F.txt
# Index 3: 40J2F.txt
# Index 4: 20J3F.txt
# Index 5: 30J3F.txt
# Index 6: 40J3F.txt
# Index 7: 50J3F.txt
# Index 8: 40J4F.txt
# Index 9: 50J4F.txt
# Index 10: 100J4F.txt
# Index 11: 50J5F.txt
# Index 12: 100J5F.txt
# Index 13: 150J5F.txt
# Index 14: 100J6F.txt
# Index 15: 150J6F.txt
# Index 16: 200J6F.txt
# Index 17: 100J7F.txt
# Index 18: 150J7F.txt
# Index 19: 200J7F.txt
CCF = 0

# 10j2f
# 10作业数量 2工厂数量 5每个作业的工序数
# 1 1 5 第一个工厂第一个作业 5道工序
# 1工序号 5可用机器数 1 5机器1（时间5） 2 18机器2（时间18） 3 12机器3（时间12） 4 18机器4（时间18） 5 15机器5（时间15）
# 2 3 1 18 2 17 3 11
# 3 3 1 16 4 17 5 12
# 4 4 1 19 2 16 3 8 4 11
# 5 2 1 12 4 19

# 十个工件 每个工件需要五步 每个工件五步只能在一个工厂 每步在一个工厂中的不同的机器上时间不同


for file in range(CCF, CCF + 1):
    N, num_factories, TM, H, SH, NM, M, time, ProF = DataReadDHFJSP(FileName[file])

    print(f"N={N}, num_factories={num_factories}, TM={TM}, H={H}, SH={SH}, time shape={time.shape}")
    print(f"time[0][0][0]={time[0][0][0]}")  # 打印第一个工序的模糊时间

    MaxNFEs = 200 * SH  # 最大函数评估次数（停止条件）
    # create filepath to store the pareto solutions set for each independent run
    respath = 'DQNV9+ES\\'
    sprit = '\\'  # 路径分隔符（Windows系统）
    respath = respath + ResultPath[file]
    isExist = os.path.exists(respath)
    # if the result path has not been created
    if not isExist:
        currentpath = os.getcwd()
        os.makedirs(currentpath + sprit + respath)
    print(ResultPath[file], 'is being Optimizing\n')
    # start independent run for GMA
    for rround in range(1):
        p_chrom, m_chrom, f_chrom, FJ = initial(N, H, SH, NM, M, ps, num_factories)  # 初始化种群
        # p_chrom：作业工序顺序（形状(ps, SH)）。
        # m_chrom：机器分配方案（形状(ps, SH)）。
        # f_chrom：工厂分配方案（形状(ps, N)）。
        # FJ：操作级工厂分配（形状(ps, SH)）。
        fitness = np.zeros(shape=(ps, 3))

        NFEs = 0  # number of function evaluation
        # calucate fitness of each solution
        for i in range(ps):  # 计算初始化种群的适应度（完成时间与能量消耗）
            fitness[i, 0], fitness[i, 1], fitness[i, 2] = CalfitDHFJFP(p_chrom[i, :], m_chrom[i, :], FJ[i, :], N, H, SH,
                                                                       num_factories, TM, time)
            print(f"Initial Fitness[{i}]: {fitness[i]}")  # 调试
        # 存储最佳的选择
        AP = [];
        AM = [];
        AF = [];
        AFit = []  # Elite archive # 操作序列、机器选择、工厂分配、适应度
        i = 1
        # 创建模型
        N_STATES = 2 * SH + N + 3  # 状态空间=操作序列+机器选择+工厂分配
        CountOpers = np.zeros(N_ACTIONS)  # 用于记录每种操作被执行的次数
        PopCountOpers = []  # 用于存储种群中每个个体的操作计数
        dq_net = DQN(N_STATES, N_ACTIONS, BATCH_SIZE=batch_size, LR=lr, EPSILON=EPSILON, GAMMA=GAMMA, \
                     MEMORY_CAPACITY=MEMORY_CAPACITY, TARGET_REPLACE_ITER=TARGET_REPLACE_ITER)
        Loss = []
        while NFEs < MaxNFEs:
            print(FileName[file] + ' round ', rround + 1, 'iter ', i)
            i = i + 1
            ChildP = np.zeros(shape=(2 * ps, SH), dtype=int)
            ChildM = np.zeros(shape=(2 * ps, SH), dtype=int)
            ChildF = np.zeros(shape=(2 * ps, N), dtype=int)
            ChildFit = np.zeros(shape=(2 * ps, 3))
            # 使用锦标赛选择方法选择父代个体
            P_pool, M_pool, F_pool, FJ_pool = tournamentSelection(p_chrom, m_chrom, f_chrom, fitness, ps, SH, N)
            # 生成子代
            for j in range(ps):
                Fit1 = np.zeros(3)
                Fit2 = np.zeros(3)
                P1, M1, F1, P2, M2, F2 = evolution(P_pool, M_pool, F_pool, FJ_pool, j, Pc, Pm, ps, SH, N, H, NM, M,
                                                   num_factories)
                ChildP[2 * j, :] = P1
                ChildM[2 * j, :] = M1
                ChildF[2 * j, :] = F1
                ChildP[2 * j + 1, :] = P2
                ChildM[2 * j + 1, :] = M2
                ChildF[2 * j + 1, :] = F2
                Fit1[0], Fit1[1], Fit1[2] = CalfitDHFJFP(P1, M1, FJ_pool[j, :], N, H, SH, num_factories, TM,
                                                         time)  # 使用 FJ_pool
                Fit2[0], Fit2[1], Fit2[2] = CalfitDHFJFP(P2, M2, FJ_pool[j, :], N, H, SH, num_factories, TM,
                                                         time)  # 使用 FJ_pool
                ChildFit[2 * j, :] = Fit1
                ChildFit[2 * j + 1, :] = Fit2
                print(f"Child {j} Fitness: {Fit1}, {Fit2}")  # 调试
            QP = np.vstack((p_chrom, ChildP))
            QM = np.vstack((m_chrom, ChildM))
            QF = np.vstack((f_chrom, ChildF))
            QFit = np.vstack((fitness, ChildFit))
            # 合并子代与父代，vstake竖直堆叠数组
            QP, QM, QF, QFit = DeleteReapt(QP, QM, QF, QFit, ps)
            RQFit = QFit[:, 0:2]

            TopRank = FastNDS(RQFit, ps)
            p_chrom = QP[TopRank, :];
            m_chrom = QM[TopRank, :];
            f_chrom = QF[TopRank, :];
            fitness = QFit[TopRank, :]
            # 快速非支配解排序

            PF = pareto(fitness)
            if len(AFit) == 0:
                AP = copy.copy(p_chrom[PF, :])
                AM = copy.copy(m_chrom[PF, :])
                AF = copy.copy(f_chrom[PF, :])
                AFit = copy.copy(fitness[PF, :])
            # 非支配解存入精英存档

            # Elite strategy
            PF = pareto(fitness)
            if len(AFit) == 0:
                AP = p_chrom[PF, :]
                AM = m_chrom[PF, :]
                AF = f_chrom[PF, :]
                AFit = fitness[PF, :]
            else:
                AP = np.vstack((AP, p_chrom[PF, :]))
                AM = np.vstack((AM, m_chrom[PF, :]))
                AF = np.vstack((AF, f_chrom[PF, :]))
                AFit = np.vstack((AFit, fitness[PF, :]))
            PF = pareto(AFit)
            AP = AP[PF, :];
            AM = AM[PF, :];
            AF = AF[PF, :];
            AFit = AFit[PF, :];
            AP, AM, AF, AFit = DeleteReaptE(AP, AM, AF, AFit)

            # 在精英存档中使用局部搜索策略
            L = len(AFit)
            current_state = np.zeros(N_STATES, dtype=int)
            next_state = np.zeros(N_STATES, dtype=int)
            # 使用 DQN 选择局部搜索动作
            for l in range(L):
                # 预分配 current_state，确保长度为 N_STATES
                current_state = np.zeros(dq_net.N_STATES, dtype=np.float32)
                current_state[0:SH] = copy.copy(AP[l, :SH])  # 确保不超出范围
                current_state[SH:SH * 2] = copy.copy(AM[l, :SH])  # 确保不超出范围
                current_state[SH * 2:N_STATES - 3] = copy.copy(AF[l, :N])  # 假设 AF 是 (L, N)
                current_state[N_STATES - 3:] = copy.copy(AFit[l, :3])  # 假设 AFit 是 (L, 3)

                current_state = list(current_state)  # 确保可迭代
                if len(current_state) != dq_net.N_STATES:
                    raise ValueError(
                        f"current_state length ({len(current_state)}) must match N_STATES ({dq_net.N_STATES})")
                print(f"Iteration {j}: current_state={current_state}, type={type(current_state)}, "
                      f"shape={current_state.shape if hasattr(current_state, 'shape') else 'None'}")
                action = dq_net.choose_action(current_state)
                print(f"Main: current_state={current_state}, len={len(current_state)}, action={action}")  # 调试

                k = int(action)
                if k == 0:
                    P1, M1, F1 = N6(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M, num_factories)
                elif k == 1:
                    P1, M1, F1 = SwapOF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time)
                elif k == 2:
                    P1, M1, F1 = RandFA(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M,
                                        num_factories)
                elif k == 3:
                    P1, M1, F1 = RandMS(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M,
                                        num_factories)
                elif k == 4:
                    P1, M1, F1 = InsertOF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time)
                elif k == 5:
                    P1, M1, F1 = InsertIF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, num_factories)
                elif k == 6:
                    P1, M1, F1 = SwapIF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, num_factories)
                elif k == 7:
                    P1, M1, F1 = RankFA(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M,
                                        num_factories, ProF)
                elif k == 8:
                    P1, M1, F1 = RankMS(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M,
                                        num_factories)
                FJ1 = expand_f_chrom(F1, H, SH)
                Fit1 = np.zeros(3)  # 存储基于模糊数 eta 值
                Fit1[0], Fit1[1], Fit1[2] = CalfitDHFJFP(P1, M1, F1, N, H, SH, num_factories, TM, time)  # 计算基于模糊数 eta
                NFEs = NFEs + 1
                dom = NDS(Fit1, AFit[l, :])
                if dom == 1:  # 生成非支配解奖励为1
                    AP[l, :] = copy.copy(P1)
                    AM[l, :] = copy.copy(M1)
                    AF[l, :] = copy.copy(F1)
                    AFit[l, :] = copy.copy(Fit1)
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, Fit1))
                    reward = 5
                elif dom == 0 and AFit[l][0] != Fit1[0] and AFit[l][1] != Fit1[1]:  # 生成支配解奖励为10
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, Fit1))
                    reward = 10
                else:
                    reward = 0
                next_state = np.zeros(dq_net.N_STATES, dtype=np.float32)
                next_state[0:SH] = copy.copy(P1[:SH])
                next_state[SH:SH * 2] = copy.copy(M1[:SH])
                next_state[SH * 2:N_STATES - 3] = copy.copy(F1[:N])
                next_state[N_STATES - 3:] = copy.copy(Fit1[:3])
                dq_net.store_transition(current_state, action, reward, next_state)
                if dq_net.memory_counter > 50:  # 经验池中数据大于 50 才开始训练
                    for epoch in range(EPOCH):
                        loss = dq_net.learn()  # 调用 DQN 的 learn 方法训练一次
                        Loss.append(loss)

            # 节能策略
            L = len(AFit)
            for j in range(L):
                P1, M1, F1 = EnergysavingDHFJSP(AP[j, :], AM[j, :], AF[j, :], AFit[j, :], N, H, TM, time, SH,
                                                num_factories)
                FJ1 = expand_f_chrom(F1, H, SH)
                Fit1 = np.zeros(3)  # 存储基于模糊数 eta 值
                Fit1[0], Fit1[1], Fit1[2] = CalfitDHFJFP(P1, M1, F1, N, H, SH, num_factories, TM, time)  # 计算基于模糊数 eta
                NFEs = NFEs + 1
                if NDS(Fit1, AFit[j, :]) == 1:  # 假设 NDS 处理模糊数或 eta 标量
                    AP[j, :] = copy.copy(P1)
                    AM[j, :] = copy.copy(M1)
                    AF[j, :] = copy.copy(F1)
                    AFit[j, :] = copy.copy(Fit1)
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, Fit1))
                elif NDS(Fit1, AFit[j, :]) == 0:
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, Fit1))

        # 展示FA/Ms/OA
        PF = pareto(AFit)
        AP = AP[PF, :]
        AM = AM[PF, :]
        AF = AF[PF, :]
        AFit = AFit[PF, :]

        # 再次提取帕累托前沿以确保是最新的
        PF = pareto(AFit)
        l = len(PF)
        obj = AFit[:, 0:2]
        newobj = []
        unique_indices = []

        for i in range(l):
            newobj.append(obj[PF[i], :])
            unique_indices.append(PF[i])

        # 去重
        newobj = np.array(newobj)
        unique_indices = np.array(unique_indices)
        _, unique_idx = np.unique(newobj, axis=0, return_index=True)
        unique_indices = unique_indices[unique_idx]

        # 在终端中显示每个帕累托前沿解的操作序列、机器选择和工厂分配
        for i, idx in enumerate(unique_indices):
            print(f"解 {i + 1}:")
            print(f"操作序列: {AP[idx]}")
            print(f"机器选择: {AM[idx]}")
            print(f"工厂分配: {AF[idx]}")
            print(f"适应度: {AFit[idx]}")
            print()

        # 保存帕累托前沿的目标值到文件
        tmp = 'res'
        resPATH = respath + sprit + tmp + str(rround + 1) + '.txt'
        with open(resPATH, "w", encoding='utf-8') as f:
            for i in range(len(newobj)):
                item = f"{newobj[i][0]:5.2f} {newobj[i][1]:6.2f}\n"
                f.write(item)

        # 保存损失值到文件
        with open('loss.txt', "w", encoding='utf-8') as f:
            for loss in Loss:
                f.write(f"{loss}\n")

        print("帕累托前沿解的目标值已保存到文件。")

        for i, idx in enumerate(unique_indices):
            print(f"Solution {i + 1}:")
            print(f"Operation Sequence: {AP[idx]}")
            print(f"Machine Selection: {AM[idx]}")
            print(f"Factory Assignment: {AF[idx]}")
            print(f"Fitness: {AFit[idx]}")
            print()

            # 绘制甘特图
            plt.figure(figsize=(12, 8))
            machine_info = {}  # 用于存储机器信息
            machine_start_time = {}  # 用于存储每个机器的当前开始时间 [a, b, c]
            colors = plt.cm.tab20(np.linspace(0, 1, N))  # 按任务分配颜色

            for job in range(N):
                start_time = [0, 0, 0]  # 初始化模糊开始时间
                for op in range(H[job]):
                    # 获取操作信息
                    factory = AF[idx][job]
                    machine = AM[idx][job * H[job] + op]
                    t = time[int(factory)][job][op][int(machine)]  # 模糊时间 [a, b, c]

                    # 机器标签格式为 FfMm
                    machine_label = f"num_factories{factory + 1}M{machine + 1}"

                    # 如果机器标签不在字典中，则初始化
                    if machine_label not in machine_info:
                        machine_info[machine_label] = []
                        machine_start_time[machine_label] = [0, 0, 0]

                    # 计算模糊开始时间 (使用前一个任务的完成时间)
                    if op > 0:
                        prev_op_finish = machine_info[machine_label][-1]['finish']
                        start_time = [max(start_time[0], prev_op_finish[0]),
                                      max(start_time[1], prev_op_finish[1]),
                                      max(start_time[2], prev_op_finish[2])]
                    # 计算模糊完成时间
                    finish_time = [start_time[0] + t[0], start_time[1] + t[1], start_time[2] + t[2]]

                    # 记录任务信息
                    task_info = {
                        'job': job + 1,
                        'op': op + 1,
                        'start': start_time,  # 模糊开始时间 [a, b, c]
                        'duration': t,  # 模糊持续时间 [a, b, c]
                        'finish': finish_time  # 模糊完成时间 [a, b, c]
                    }
                    machine_info[machine_label].append(task_info)

                    # 更新机器的模糊开始时间为当前任务的完成时间
                    machine_start_time[machine_label] = finish_time

            # 按工厂和机器编号排序
            sorted_machine_labels = sorted(machine_info.keys(),
                                           key=lambda x: (
                                           int(x.split('num_factories')[1].split('M')[0]), int(x.split('M')[1])))

            # 绘制甘特图
            y_pos = np.arange(len(sorted_machine_labels))  # 每个机器的y坐标位置

            for machine_idx, machine_label in enumerate(sorted_machine_labels):
                tasks = machine_info[machine_label]
                for task in tasks:
                    start = task['start']
                    duration = task['duration']
                    # 计算三角形顶点位置
                    left = (start[0] + start[1] + start[2]) / 3  # 使用平均值作为左顶点位置
                    peak = start[1] + duration[1]  # 顶点在 b 位置
                    right = start[2] + duration[2]  # 右顶点在 c 位置
                    y_base = machine_idx - 0.5
                    y_peak = machine_idx + 0.5

                    # 绘制三角形
                    x = [left, peak, right]
                    y = [y_base, y_peak, y_base]
                    plt.fill(x, y, color=colors[task['job'] - 1], alpha=0.7, edgecolor='black')

                    # 在三角形内部标注操作标签
                    center_x = (left + right) / 2
                    center_y = machine_idx
                    plt.text(center_x, center_y, f'O{task["job"]}.{task["op"]}', ha='center', va='center',
                             color='white', fontsize=10)

                    # 标注三角模糊数 (a, b, c)
                    plt.text(peak, y_peak + 0.2, f'({duration[0]:.1f},{duration[1]:.1f},{duration[2]:.1f})',
                             ha='center', va='bottom', color='black', fontsize=8)

            # 设置图表属性
            plt.yticks(y_pos, sorted_machine_labels)
            plt.xlabel('Time')
            plt.ylabel('Factories-Machines')
            plt.title(f'Solution {i + 1} Gantt Chart')
            plt.grid(True, axis='x')
            plt.tight_layout()
            plt.show()

    print('finish ' + FileName[file])
print('finish running')