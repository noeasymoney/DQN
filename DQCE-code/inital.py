# coding:utf-8
import copy

import numpy as np
import random
import math

def initial(N, H, SH, NM, M, ps, F):
    # create operation sequence and machine selection vectors
    p_chrom = np.zeros(shape=(ps, SH), dtype=int)  # 操作序列
    m_chrom = np.zeros(shape=(ps, SH), dtype=int)  # 机器选择
    f_chrom = np.zeros(shape=(ps, N), dtype=int)  # 工厂分配
    # 临时变量
    chrom = np.zeros(SH, dtype=int)  # 用于生成操作序列
    FC = np.zeros(N, dtype=int)  # 用于生成工厂分配
    # 生成随机操作序列
    for i in range(N):  # 为每个任务的操作生成编号，填充到 chrom 中
        for j in range(int(H[i])):
            k = 0
            for t in range(i):
                k = k + H[t]
            k = int(k + j)
            chrom[k] = i
        FC[i] = i % F  # 为每个任务分配工厂编号，使用模运算确保工厂编号在 [0, F-1] 范围内

    tmp = chrom
    tmp2 = FC
    random.shuffle(tmp)  # 随机打乱操作序列和工厂分配，生成初始种群
    random.shuffle(tmp2)
    p_chrom[0, :] = tmp
    f_chrom[0, :] = tmp2

    for i in range(1, ps):
        tmp = p_chrom[i - 1, :]  # 将上一行的操作序列（p_chrom[i-1, :]）复制到临时变量 tmp 中
        random.shuffle(tmp)
        p_chrom[i, :] = tmp
        tmp2 = f_chrom[i - 1, :]
        random.shuffle(tmp2)
        f_chrom[i, :] = tmp2
    # finish generate operation sequencing sizeing ps

    # 开始生成机器选择向量
    for k in range(ps):
        for i in range(N):
            curf = f_chrom[k, i]
            for j in range(int(H[i])):
                # 为每个操作随机选择一台机器，并填充到 m_chrom 中
                t = int(math.floor(random.random() * NM[i][j]))
                k1 = 0
                for t2 in range(i):
                    k1 = k1 + H[t2]
                t1 = int(k1 + j)
                m_chrom[k, t1] = M[i][j][t] - 1  # adjust the index from 0 to TM-1 to suit time
    return p_chrom, m_chrom, f_chrom

def RFA(subps,N,F): #随机分配工厂编号
    f_chrom = np.zeros(shape=(subps, N), dtype=int) #subps:子种群大小
    FC = np.zeros(N, dtype=int)
    # generate operation sequence randomly
    for i in range(N):
        FC[i] = i % F
    tmp2 = FC
    random.shuffle(tmp2)
    f_chrom[0, :] = tmp2
    for i in range(1,subps):
        tmp2 = f_chrom[i - 1, :]
        random.shuffle(tmp2)
        f_chrom[i, :] = tmp2
    return f_chrom

def RMS(subps,N,H,SH,NM,M): #随机选择机器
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

def MinPTF(subps,N,F,ProF): #最小处理时间工厂分配
    f_chrom = np.zeros(shape=(subps, N), dtype=int)
    for k in range(subps):
        #初始化工厂负载计数和工厂分配
        countf = np.zeros(F, dtype=int)
        Fchrom = np.zeros(N, dtype=int)
        for i in range(N):
            pro = ProF[i,:];
            pro_index= np.argsort(pro);
            #对每个任务的处理时间排序，选择最小处理时间的工厂。
            jpf = np.mean(countf);
            for f in range(F):
                if countf[pro_index[f]] <= jpf:
                    of = f;
                    break;
            Fchrom[i]= of;
            countf[of] = countf[of] + 1;
        f_chrom[k,:]=copy.copy(Fchrom); #将工厂分配结果填充到染色体中
    return f_chrom

def MinPTM(f_chrom,subps,N,H,SH,NM,time,TM,M): #最小处理时间机器选择
    m_chrom=np.zeros((subps,SH),dtype=int)
    for k in range(subps):
        for i in range(N):
            curf=f_chrom[k][i]
            for j in range(int(H[i])):
                t1 = i
                t2 = j
                t4 = 0
                for kk in range(t1):  # sum from 0 to t1-1
                    t4 = t4 + H[kk]
                mp = t4 + t2
                index=M[curf][i][j][0] - 1
                z = time[curf][i][j][index]
                eta_z = (z[0]+2*z[1]+z[2])/4
                NM1 = int(NM[curf][i][j])
                for t in range(NM1):
                    d = M[curf][i][j][t]-1 #为每个操作选择处理时间最小的机器
                    z_t = time[curf][i][j][d]
                    eta_t = (z_t[0]+2*z_t[1]+z_t[2])/4
                    if eta_z > eta_t or (eta_z == eta_t and z[1] > z_t[1]):
                        eta_z = eta_t
                        index = d
                m_chrom[k][mp]=index
    return m_chrom

def MinFTM(p_chrom,f_chrom,subps,N,H,SH,NM,time,TM,M,F): #最小完成时间机器选择
    opmax = int(max(H))
    m_chrom = np.zeros((subps, SH), dtype=int)
    for k in range(subps):
        s1 = copy.copy(p_chrom[k, :])
        s2 = np.zeros(SH, dtype=int)
        p = np.zeros(N, dtype=int)
        for i in range(SH):
            p[s1[i]] = p[s1[i]] + 1
            s2[i] = p[s1[i]]
        P = [[] for _ in range(F)]
        # assign the machine to each operation from machine selection vector
        for i in range(SH):
            t1 = s1[i]
            t3 = f_chrom[k][t1]
            P[t3].append(p_chrom[k][i])

        for f in range(F):
            mt = np.zeros((TM, 3))  # Store fuzzy load as (a, b, c)
            SH1 = len(P[f])
            mm = np.zeros(SH, dtype=int)
            s3 = copy.copy(P[f])
            s4 = np.zeros(SH1, dtype=int)
            p = np.zeros(N, dtype=int)
            finish = np.zeros((N, opmax, 3))  # Store fuzzy finish times

            for i in range(SH1):
                p[s3[i]] = p[s3[i]] + 1
                s4[i] = p[s3[i]]

            for i in range(SH1):
                t1 = s3[i]
                t2 = s4[i] - 1
                MachineIndex = FindMinFinishTimeMachine(t1, t2, mt[:, 1], TM, N, M[f], NM[f])  # Use middle value for comparison
                MinPT = FindMinProcessTimeMachine(t1, t2, MachineIndex, f, time, M[f])
                try:
                    mm[i] = MinPT
                except:
                    mm[i] = MinPT[0]
                z = time[f][t1][t2][mm[i]]
                # Fuzzy addition for mt
                mt[mm[i]] = [mt[mm[i]][0] + z[0], mt[mm[i]][1] + z[1], mt[mm[i]][2] + z[2]]
                # Fuzzy addition for finish
                finish[t1][t2] = [finish[t1][t2][0] + z[0], finish[t1][t2][1] + z[1], finish[t1][t2][2] + z[2]]
                if s4[i] > 1:
                    prev_finish = finish[t1][t2 - 1]
                    if (mt[mm[i]][0] < prev_finish[0] or mt[mm[i]][1] < prev_finish[1] or mt[mm[i]][2] < prev_finish[2]):
                        mt[mm[i]] = [prev_finish[0] + z[0], prev_finish[1] + z[1], prev_finish[2] + z[2]]

            for i in range(SH1):
                t1 = s3[i]
                t2 = s4[i]
                t4 = 0
                for kk in range(t1):  # sum from 0 to t1-1
                    t4 = t4 + H[kk]
                mp = t4 + t2 - 1
                m_chrom[k][mp] = mm[i]
    return m_chrom

def MinWLM(p_chrom,f_chrom,subps,N,H,SH,NM,time,TM,M,F): #最小工作负载机器选择
    m_chrom = np.zeros(shape=(subps, SH), dtype=int)
    for k in range(subps):
        s1 = copy.copy(p_chrom[k, :])
        s2 = np.zeros(SH, dtype=int)
        p = np.zeros(N, dtype=int)
        for i in range(SH):
            p[s1[i]] = p[s1[i]] + 1
            s2[i] = p[s1[i]]
        P = [[] for _ in range(F)]
        # assign the machine to each operation from machine selection vector
        for i in range(SH):
            t1 = s1[i]
            t3 = f_chrom[k][t1]
            P[t3].append(p_chrom[k][i])

        for f in range(F):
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
                        avalible_m_load[j] = (mt[avalible_m[j]][0] + 2 * mt[avalible_m[j]][1] + mt[avalible_m[j]][2]) / 4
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

def selectMachine(mt):#输入机器负载向量 返回最小的机器负载 索引 可能是大于等于1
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

def FindMinFinishTimeMachine(JobIndex, OperationIndex, mt,TM,N,M,NM):
    L=NM[JobIndex][OperationIndex]
    CandidateM = np.zeros(L,dtype=int);
    for i in range(L):
        CandidateM[i] = M[JobIndex][OperationIndex][i]-1;
    if L<2:
        ProtenialMachine = CandidateM
        return ProtenialMachine
    ProtenialMachine=[]
    MinFinishMIndex = CandidateM[0];
    ProtenialMachine.append(MinFinishMIndex)
    for j in range(1,L):
        if mt[MinFinishMIndex] == mt[CandidateM[j]]:
            ProtenialMachine.append(CandidateM[j])
        else:
            if mt[MinFinishMIndex] > mt[CandidateM[j]]:
                ProtenialMachine = [];
                MinFinishMIndex = CandidateM[j];
                ProtenialMachine.append(MinFinishMIndex)
    return ProtenialMachine

def FindMinProcessTimeMachine(JobIndex, OperationIndex, MachineIndex, f_index, time, M):
    L = len(MachineIndex)
    if L < 2:
        MinProcessTimeMachine = MachineIndex
        return MinProcessTimeMachine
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

def GHInitial(N,H,SH,NM,M,TM,time,F,ProF,ps): #结合多种启发式方法初始化染色体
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

    tmp = chrom;
    random.shuffle(tmp)
    p_chrom[0, :] = copy.copy(tmp)

    for i in range(1, ps):
        tmp = p_chrom[i - 1, :]
        random.shuffle(tmp)
        p_chrom[i, :] = copy.copy(tmp)

    subps=math.floor(ps/5) #将种群分为 5 个子种群，每个子种群应用不同的初始化方法
    for i in range(5):
        low = (i) * subps;
        up = low + subps;
        subpchrom = p_chrom[low:up,:];
        print(i)
        if i==0: #第一个子种群使用最小处理时间工厂分配和随机机器选择
            subfchrom = MinPTF(subps,N,F,ProF);
            submchrom = RMS(subps,N,H,SH,NM,M);  # 注意: RMS未修正，需要根据实际情况修正
        elif i==1: #第二个子种群使用随机工厂分配和最小处理时间机器选择
            subfchrom = RFA(subps,N,F);
            submchrom = MinPTM(subfchrom,subps,N,H,SH,NM,time,TM,M);
        elif i==2: #第三个子种群使用随机工厂分配和最小工作负载机器选择
            subfchrom = RFA(subps,N,F);
            submchrom = MinWLM(subpchrom,subfchrom,subps,N,H,SH,NM,time,TM,M,F);
        elif i==3: #第四个子种群使用最小完成时间机器选择和随机工厂分配
            submchrom = MinFTM(subpchrom,subfchrom,subps,N,H,SH,NM,time,TM,M,F);
            subfchrom = RFA(subps,N,F);
        elif i==4: #第五个子种群使用随机机器选择和随机工厂分配
            submchrom = RMS(subps,N,H,SH,NM,M);
            subfchrom = RFA(subps,N,F);
        m_chrom[low: up,:]=copy.copy(submchrom);
        f_chrom[low: up,:]=copy.copy(subfchrom);
    return p_chrom,m_chrom,f_chrom