# coding:utf-8
import numpy as np
import sys
import re


def DataReadDHFJSP(Filepath):
    data = []
    with open(Filepath, "r", encoding='utf-8') as f1:
        for line in f1:
            # 使用正则表达式分割，处理括号和逗号
            tokens = re.findall(r'\d+|\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)', line.strip())
            data.extend(tokens)

    # 解析数据
    idx = 0
    N = int(data[idx])
    idx += 1
    F = int(data[idx])
    idx += 1
    TM = int(data[idx])
    idx += 1

    H = np.zeros(N, dtype=int)
    NM = [[] for _ in range(N)]  # NM[j] = list of NM_o for each op of job j

    # 第一遍：读取H和NM，跳过时间
    for f in range(F):
        for j in range(N):
            # f j H[j]
            # 跳过f和j，如果存在
            if data[idx].isdigit() and int(data[idx]) == f + 1:
                idx += 1
            if data[idx].isdigit() and int(data[idx]) == j + 1:
                idx += 1
            H[j] = int(data[idx])
            idx += 1

            for o in range(H[j]):
                # o NM_o
                if data[idx].isdigit() and int(data[idx]) == o + 1:
                    idx += 1
                NM_o = int(data[idx])
                idx += 1
                if f == 0:  # 只在第一个工厂记录NM，因为假设相同
                    NM[j].append(NM_o)

                # 跳过机器和时间
                for k in range(NM_o):
                    # m
                    idx += 1
                    # fuzzy time (l,m,u)
                    fuzzy = data[idx]
                    idx += 1
                    # 解析fuzzy，仅跳过

    # 计算SH和opmax
    SH = int(np.sum(H))
    opmax = int(max(H))

    # 初始化数组
    M = np.zeros(shape=(N, opmax, TM), dtype=int)  # 机器索引，从1开始
    time = np.zeros(shape=(F, N, opmax, TM, 3), dtype=int)  # [l, m, u]

    # 第二遍：重置idx，读取M和time
    idx = 3  # 跳过N F TM
    for f in range(F):
        for j in range(N):
            # f j H[j]
            if data[idx].isdigit() and int(data[idx]) == f + 1:
                idx += 1
            if data[idx].isdigit() and int(data[idx]) == j + 1:
                idx += 1
            H[j] = int(data[idx])  # 已知，但跳过
            idx += 1

            for o in range(int(H[j])):
                # o NM_o
                if data[idx].isdigit() and int(data[idx]) == o + 1:
                    idx += 1
                NM_o = int(data[idx])
                idx += 1

                for k in range(NM_o):
                    m = int(data[idx])
                    idx += 1
                    fuzzy = data[idx]
                    idx += 1

                    # 解析fuzzy (l,m,u)
                    if fuzzy.startswith('('):
                        nums = re.findall(r'\d+', fuzzy)
                        if len(nums) == 3:
                            l, m_val, u = map(int, nums)
                        else:
                            raise ValueError(f"Invalid fuzzy time: {fuzzy}")
                    else:
                        # 如果是crisp，假设l=m=u
                        val = int(fuzzy)
                        l, m_val, u = val, val, val

                    t = m - 1  # 机器索引从0开始
                    time[f][j][o][t][0] = l
                    time[f][j][o][t][1] = m_val
                    time[f][j][o][t][2] = u

                    if f == 0:  # 只在第一个工厂记录M，因为假设机器相同
                        M[j][o][k] = m

    # 计算ProF
    ProF = np.zeros((N, F))
    for f in range(F):
        for i in range(N):
            toTime = 0
            for j in range(int(H[i])):
                averT = 0
                NM1 = NM[i][j]
                for k in range(NM1):
                    mc = M[i][j][k] - 1
                    averT += (time[f][i][j][mc][0] + 2 * time[f][i][j][mc][1] + time[f][i][j][mc][2]) // 4
                averT = averT / NM1
                toTime += averT
            ProF[i][f] = toTime

    for i in range(N):
        tot = 0
        for f in range(F):
            tot += ProF[i][f]
        if tot > 0:  # 避免除零
            for f in range(F):
                ProF[i][f] = ProF[i][f] / tot

    return N, F, TM, H, SH, NM, M, time, ProF