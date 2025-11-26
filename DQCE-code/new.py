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

def CalfitDHFJFP(p_chrom,m_chrom,f_chrom,N,H,SH,F,TM,time): #计算多个工厂的适应度
    s1 = p_chrom
    s2 = np.zeros(SH, dtype=int)
    p = np.zeros(N, dtype=int)
    fitness = np.zeros(3)
    for i in range(SH):
        p[s1[i]] = p[s1[i]] + 1
        s2[i] = p[s1[i]]
    P = [[] for _ in range(F)]
    FJ = [[] for _ in range(F)]

    for i in range(SH):
        t1=s1[i]
        t2=s2[i]
        t3=f_chrom[t1]
        P[t3].append(p_chrom[i])
    for i in range(N):
        t3=f_chrom[i]
        FJ[t3].append(i)
    sub_f_fit=np.zeros(shape=(F,2))

    for f in range(F):
        sub_f_fit[f][0],sub_f_fit[f][1]=CalfitFJFP(P[f],m_chrom,FJ[f],f,N,H,TM,time)

    fit1=sub_f_fit[0][0]
    fit3=0;fit2=0
    for f in range(F):
        fit2=sub_f_fit[f][1]+fit2
        if fit1<sub_f_fit[f][0]:
            fit1=sub_f_fit[f][0]
            fit3=f
    return fit1,fit2,fit3 # 最大完成时间、总能量消耗、完成时间最长的工厂索引

def NDS(fit1, fit2):
    v = 0
    dom_less = 0
    dom_equal = 0
    dom_more = 0
    for k in range(2):
        if fit1[k] > fit2[k]:
            dom_more = dom_more + 1
        elif fit1[k] == fit2[k]:
            dom_equal = dom_equal + 1
        else:
            dom_less = dom_less + 1

    if dom_less == 0 and dom_equal != 2:
        v = 2
    if dom_more == 0 and dom_equal != 2:
        v = 1
    return v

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

def FastNDS(fitness, ps):
    # store the indexs of top rank ps solutions
    TopRank = []
    L = np.size(fitness, 0)
    # create a object array
    S = []  # solutions
    for i in range(L):
        S.append(individual())
    # create pareto front
    F = []
    rank = 0
    F.append(front())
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
            F[rank].f.append(i)
    # find the other front
    while len(F[rank].f) > 0:
        Q = []
        fL = len(F[rank].f)
        for i in range(fL):
            x = F[rank].f[i]
            if len(S[x].p) > 0:
                pL = len(S[x].p)
                for j in range(pL):
                    k = S[x].p[j]
                    S[k].n = S[k].n - 1
                    if S[k].n == 0:
                        Q.append(k)
        rank = rank + 1
        F.append(front())  # create a new front
        F[rank].f = Q

    # crowding distance strategy
    fL = len(F); fL = fL - 1  # the last front is empty
    obj = fitness
    currentindex = 0
    for Frt in range(fL):
        ffL = len(F[Frt].f)
        y = np.zeros(shape=(ffL, 2))
        for i in range(ffL):
            t = F[Frt].f[i]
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
        tmp = []; sort_index = []
        sort_index = np.argsort(-crowd[:, 0])  # add '-' means sort in descending
        # tmp = F[Frt].f  # light copy
        l = len(sort_index)
        for i in range(l):  # deep copy
            tmp.append(F[Frt].f[i])
        for i in range(l):
            F[Frt].f[i] = tmp[sort_index[i]]

    count = 0
    for Frt in range(fL):
        ffL = len(F[Frt].f)
        for i in range(ffL):
            TopRank.append(F[Frt].f[i])
            count = count + 1
            if count == ps:
                break
        if count == ps:
            break
    return TopRank