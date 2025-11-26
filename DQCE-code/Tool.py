# coding:utf-8
import numpy as np

def mylistRound(arr):
    l = len(arr)
    for i in range(l):
        arr[i] = round(arr[i])
    return arr

def find_all_index(arr, item):
    return [i for i, a in enumerate(arr) if a == item]

def find_all_index_not(arr, item):
    l = len(arr)
    flag = np.zeros(l)
    index = find_all_index(arr, item)
    flag[index] = 1
    not_index = find_all_index(flag, 0)
    return not_index

def NDS(fit1, fit2):
    # fit1 and fit2 are arrays of shape (2,) or (2, 3) for [objective, [l, m, u]]
    v = 0
    dom_less = 0
    dom_equal = 0
    dom_more = 0
    for k in range(2):  # Two objectives: completion time and energy
        # Extract fuzzy numbers [l, m, u]
        f1_l, f1_m, f1_u = fit1[k] if fit1[k].size == 3 else (fit1[k], fit1[k], fit1[k])
        f2_l, f2_m, f2_u = fit2[k] if fit2[k].size == 3 else (fit2[k], fit2[k], fit2[k])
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

    if dom_less == 0 and dom_equal != 2:
        v = 2
    if dom_more == 0 and dom_equal != 2:
        v = 1
    return v

def Ismemeber(item, list):
    l = len(list)
    flag = 0
    for i in range(l):
        if list[i] == item:
            flag = 1
            break
    return flag

def DeleteReapt(QP, QM, QF, QFit, ps):
    row = np.size(QFit, 0)
    i = 0
    while i < row:
        if i >= row:
            break

        F = QFit[i, :]
        j = i + 1
        while j < row:
            # Compare fuzzy fitness using all three criteria
            f1_l, f1_m, f1_u = F[0] if F[0].size == 3 else (F[0], F[0], F[0])
            f2_l, f2_m, f2_u = QFit[j, 0] if QFit[j, 0].size == 3 else (QFit[j, 0], QFit[j, 0], QFit[j, 0])
            n1_f1 = (f1_l + 2 * f1_m + f1_u) / 4; n1_f2 = (f2_l + 2 * f2_m + f2_u) / 4
            n2_f1 = f1_m; n2_f2 = f2_m
            n3_f1 = f1_u - f1_l; n3_f2 = f2_u - f2_l
            f1_l, f1_m, f1_u = F[1] if F[1].size == 3 else (F[1], F[1], F[1])
            f2_l, f2_m, f2_u = QFit[j, 1] if QFit[j, 1].size == 3 else (QFit[j, 1], QFit[j, 1], QFit[j, 1])
            n1_f2_e = (f2_l + 2 * f2_m + f2_u) / 4; n2_f2_e = f2_m; n3_f2_e = f2_u - f2_l
            if (n1_f1 == n1_f2 and n2_f1 == n2_f2 and n3_f1 == n3_f2) and \
               (n1_f2_e == n1_f2_e and n2_f2_e == n2_f2_e and n3_f2_e == n3_f2_e):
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
        if row < 2 * ps + 1:
            break
    return QP, QM, QF, QFit

def DeleteReaptE(QP, QM, QF, QFit):  # for elite strategy
    row = np.size(QFit, 0)
    i = 0
    while i < row:
        if i >= row:
            break

        F = QFit[i, :]
        j = i + 1
        while j < row:
            # Compare fuzzy fitness using all three criteria
            f1_l, f1_m, f1_u = F[0] if F[0].size == 3 else (F[0], F[0], F[0])
            f2_l, f2_m, f2_u = QFit[j, 0] if QFit[j, 0].size == 3 else (QFit[j, 0], QFit[j, 0], QFit[j, 0])
            n1_f1 = (f1_l + 2 * f1_m + f1_u) / 4; n1_f2 = (f2_l + 2 * f2_m + f2_u) / 4
            n2_f1 = f1_m; n2_f2 = f2_m
            n3_f1 = f1_u - f1_l; n3_f2 = f2_u - f2_l
            f1_l, f1_m, f1_u = F[1] if F[1].size == 3 else (F[1], F[1], F[1])
            f2_l, f2_m, f2_u = QFit[j, 1] if QFit[j, 1].size == 3 else (QFit[j, 1], QFit[j, 1], QFit[j, 1])
            n1_f2_e = (f2_l + 2 * f2_m + f2_u) / 4; n2_f2_e = f2_m; n3_f2_e = f2_u - f2_l
            if (n1_f1 == n1_f2 and n2_f1 == n2_f2 and n3_f1 == n3_f2) and \
               (n1_f2_e == n1_f2_e and n2_f2_e == n2_f2_e and n3_f2_e == n3_f2_e):
                QP = np.delete(QP, j, axis=0)
                QM = np.delete(QM, j, axis=0)
                QF = np.delete(QF, j, axis=0)
                QFit = np.delete(QFit, j, axis=0)
                j = j - 1
                row = row - 1
            j = j + 1
        i = i + 1
    return QP, QM, QF, QFit

# def pareto(fitness):
#     PF=[]
#     L=np.size(fitness,axis=0)
#     pn=np.zeros(L,dtype=int)
#     for i in range(L):
#         for j in range(L):
#             dom_less = 0
#             dom_equal = 0
#             dom_more = 0
#             for k in range(2):#number of objectives
#                 # Extract fuzzy numbers [l, m, u]
#                 f1_l, f1_m, f1_u = fitness[i][k] if fitness[i][k].size == 3 else (fitness[i][k], fitness[i][k], fitness[i][k])
#                 f2_l, f2_m, f2_u = fitness[j][k] if fitness[j][k].size == 3 else (fitness[j][k], fitness[j][k], fitness[j][k])
#                 # Calculate ranking criteria
#                 n1_f1 = (f1_l + 2 * f1_m + f1_u) / 4
#                 n1_f2 = (f2_l + 2 * f2_m + f2_u) / 4
#                 n2_f1 = f1_m
#                 n2_f2 = f2_m
#                 n3_f1 = f1_u - f1_l
#                 n3_f2 = f2_u - f2_l
#                 # Compare using all three criteria
#                 if n1_f1 > n1_f2 or n2_f1 > n2_f2 or n3_f1 > n3_f2:
#                     dom_more = dom_more + 1
#                 elif n1_f1 == n1_f2 and n2_f1 == n2_f2 and n3_f1 == n3_f2:
#                     dom_equal = dom_equal + 1
#                 else:
#                     dom_less = dom_less + 1
#
#             if dom_less == 0 and dom_equal != 2: # i is dominated by j
#                 pn[i] = pn[i] + 1
#         if pn[i] == 0: # add i into pareto front
#             PF.append(i)
#     return PF


# def pareto(fitness):
#     PF = []
#     L = np.size(fitness, axis=0)
#     pn = np.zeros(L, dtype=int)
#
#     for i in range(L):
#         for j in range(L):
#             dom_less = 0
#             dom_equal = 0
#             dom_more = 0
#             for k in range(2):  # number of objectives
#                 # Extract fuzzy numbers [l, m, u]
#                 f1_l, f1_m, f1_u = fitness[i][k] if fitness[i][k].size == 3 else (
#                 fitness[i][k], fitness[i][k], fitness[i][k])
#                 f2_l, f2_m, f2_u = fitness[j][k] if fitness[j][k].size == 3 else (
#                 fitness[j][k], fitness[j][k], fitness[j][k])
#
#                 # Calculate Possibility Degree P(\tilde{A} > \tilde{B})
#                 if f1_m <= f2_m:
#                     p_degree = 0.0  # If median of f1 is less than or equal to f2, possibility is 0
#                 else:
#                     denominator = max(f1_u - f1_l, f2_u - f2_l, f1_m - f2_m)
#                     if denominator == 0:
#                         p_degree = 1.0 if f1_m > f2_m else 0.0  # Avoid division by zero
#                     else:
#                         p_degree = max(1 - max((f2_m - f1_m) / denominator, 0), 0)
#
#                 # Determine domination based on possibility degree
#                 # For minimization problem, lower values are better, so invert the logic
#                 if p_degree < 0.5:  # f2 dominates f1 if P(f2 > f1) is low
#                     dom_more = dom_more + 1
#                 elif p_degree == 1.0 and abs(f1_m - f2_m) < 1e-10:  # Approximate equality
#                     dom_equal = dom_equal + 1
#                 else:
#                     dom_less = dom_less + 1
#
#             if dom_less == 0 and dom_equal != 2:  # i is dominated by j
#                 pn[i] = pn[i] + 1
#         if pn[i] == 0:  # add i into pareto front
#             PF.append(i)
#     return PF


def pareto(fitness, threshold_window=[0.45, 0.55]):
    PF = []
    L = np.size(fitness, axis=0)
    pn = np.zeros(L, dtype=int)

    threshold_min, threshold_max = threshold_window
    if not (0 <= threshold_min <= threshold_max <= 1):
        raise ValueError("Threshold window must be within [0, 1] and min <= max")

    for i in range(L):
        for j in range(L):
            dom_less = 0
            dom_equal = 0
            dom_more = 0
            for k in range(2):  # number of objectives
                f1_l, f1_m, f1_u = fitness[i][k] if fitness[i][k].size == 3 else (
                fitness[i][k], fitness[i][k], fitness[i][k])
                f2_l, f2_m, f2_u = fitness[j][k] if fitness[j][k].size == 3 else (
                fitness[j][k], fitness[j][k], fitness[j][k])

                if f1_m <= f2_m:
                    p_degree = 0.0
                else:
                    denominator = max(f1_u - f1_l, f2_u - f2_l, f1_m - f2_m)
                    if denominator == 0:
                        p_degree = 1.0 if f1_m > f2_m else 0.0
                    else:
                        p_degree = max(1 - max((f2_m - f1_m) / denominator, 0), 0)

                #print(f"i={i}, j={j}, k={k}, p_degree={p_degree}, threshold=[{threshold_min}, {threshold_max}]")
                # For minimization, B dominates A if P(B > A) is high (1 - P(A > B) low)
                if 1 - p_degree < threshold_min:  # B dominates A
                    dom_more = dom_more + 1
                elif abs(p_degree - 0.5) < 1e-10 or (p_degree >= threshold_min and p_degree <= threshold_max):
                    dom_equal = dom_equal + 1
                else:
                    dom_less = dom_less + 1

            #print(f"i={i}, j={j}, dom_less={dom_less}, dom_equal={dom_equal}, dom_more={dom_more}")
            if dom_less == 0 and dom_equal != 2:
                pn[i] = pn[i] + 1
        print(f"i={i}, pn[i]={pn[i]}")
        if pn[i] == 0:
            PF.append(i)
    print(f"Final PF: {PF}")
    return PF