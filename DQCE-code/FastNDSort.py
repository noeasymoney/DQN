# coding:utf-8
import numpy as np

# individual in population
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
                # Extract fuzzy numbers [l, m, u]
                f1_l, f1_m, f1_u = fitness[i][k] if fitness[i][k].size == 3 else (fitness[i][k], fitness[i][k], fitness[i][k])
                f2_l, f2_m, f2_u = fitness[j][k] if fitness[j][k].size == 3 else (fitness[j][k], fitness[j][k], fitness[j][k])
                # Calculate ranking criteria
                n1_f1 = (f1_l + 2 * f1_m + f1_u) / 4
                n1_f2 = (f2_l + 2 * f2_m + f2_u) / 4
                n2_f1 = f1_m
                n2_f2 = f2_m
                n3_f1 = f1_u - f1_l
                n3_f2 = f2_u - f2_l
                # Compare using all three criteria
                if n1_f1 > n1_f2 or n2_f1 > n2_f2 or n3_f1 > n3_f2:
                    dom_more = dom_more + 1
                elif n1_f1 == n1_f2 and n2_f1 == n2_f2 and n3_f1 == n3_f2:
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
            y[i, :] = obj[t, :]  # Assume obj[t, k] is [l, m, u]
        crowd = []
        crowd = np.zeros(shape=(ffL, 2))
        for i in range(2):
            y0 = y[:, i]
            # Extract fuzzy values
            y0_l = y0 if y0.size == ffL else np.array([y0[j] if y0[j].size == 3 else y0[j] for j in range(ffL)])
            # Use n1 (expected value) for sorting
            y0_n1 = np.array([(y0_l[j, 0] + 2 * y0_l[j, 1] + y0_l[j, 2]) / 4 if y0_l[j].size == 3 else y0_l[j] for j in range(ffL)])
            sort_index = np.argsort(y0_n1)  # ascending sort based on n1
            fmin = y0_n1[sort_index[0]]
            fmax = y0_n1[sort_index[ffL - 1]]
            if ffL == 1 or fmax == fmin:
                for j in range(ffL):
                    crowd[j][i] = 1
            else:
                sort_obj = y0_n1[sort_index]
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