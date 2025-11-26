# coding:utf-8
import copy

from DataRead import DataReadDHFJSP
import numpy as np
import os
from Initial import GHInitial
from inital import initial
from fitFJSP import CalfitDHFJFP
from Tselection import *
from EA import evolution
from Tool import *
from FastNDSort import FastNDS
from EnergySave import EnergysavingDHFJSP
from LocalSearch import *
from DQN_model import DQN
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np


def generate_gantt_for_solution(AP_best, AM_best, AF_best, N, H, SH, time, TM, NM, M, F, instance_name="Solution"):
    p_chrom = np.array(AP_best, dtype=int)
    m_chrom = np.array(AM_best, dtype=int)
    f_chrom = np.array(AF_best, dtype=int)

    job_next_op = np.zeros(N, dtype=int)
    machine_available = {}
    job_available = np.zeros((N, 3))

    start_time = np.zeros((SH, 3))
    end_time = np.zeros((SH, 3))
    machine_of_op = np.zeros(SH, dtype=int)

    pos = 0
    for job in range(N):
        for _ in range(H[job]):
            machine_of_op[pos] = m_chrom[pos]
            pos += 1

    for i in range(SH):
        job = p_chrom[i]
        op_idx = job_next_op[job]
        factory = f_chrom[job]
        machine = machine_of_op[i]

        p_ijk = time[factory, job, op_idx, machine, :]

        pred_job = job_available[job]
        key = (factory, machine)
        pred_machine = machine_available.get(key, [0.0, 0.0, 0.0])

        ES_l = max(pred_job[0], pred_machine[0])
        ES_m = max(pred_job[1], pred_machine[1])
        ES_u = max(pred_job[2], pred_machine[2])

        start_time[i] = [ES_l, ES_m, ES_u]
        end_time[i] = [ES_l + p_ijk[0], ES_m + p_ijk[1], ES_u + p_ijk[2]]

        job_available[job] = end_time[i]
        machine_available[key] = end_time[i]
        job_next_op[job] += 1

    fig = plt.figure(figsize=(28, 3 + len(set((f_chrom[p_chrom[i]], machine_of_op[i]) for i in range(SH))) * 1.8))
    ax = fig.add_subplot(111)

    colors = plt.cm.tab20(np.linspace(0, 1, N))
    job_color = {i: colors[i % 20] for i in range(N)}

    ops_per_machine = {}
    for i in range(SH):
        f = f_chrom[p_chrom[i]]
        m = machine_of_op[i]
        key = (f, m)
        ops_per_machine.setdefault(key, []).append(i)

    machine_keys = sorted(ops_per_machine.keys(), key=lambda x: (x[0], x[1]))
    y_pos = {k: len(machine_keys) - i - 1 for i, k in enumerate(machine_keys)}

    for key, ops in ops_per_machine.items():
        y = y_pos[key]
        ops.sort(key=lambda x: start_time[x][1])  # 按最可能开始时间排序

        for i in ops:
            job = p_chrom[i]
            op_idx = sum(1 for x in p_chrom[:i + 1] if x == job)

            ES_l, ES_m, ES_u = start_time[i]
            EF_l, EF_m, EF_u = end_time[i]

            color = job_color[job]

            # # === 新绘制方式：中值区间 + 模糊边界竖线 ===
            # # 主区间（最可能时间）
            # ax.hlines(y, ES_m, EF_m, color=color, linewidth=8, alpha=0.9)
            #
            # # 左侧模糊边界（最早开始/结束）
            # ax.vlines(ES_l, y - 0.3, y + 0.3, color=color, linestyle='--', linewidth=1.5)
            # ax.vlines(EF_l, y - 0.3, y + 0.3, color=color, linestyle='--', linewidth=1.5)
            #
            # # 右侧模糊边界（最晚开始/结束）
            # ax.vlines(ES_u, y - 0.3, y + 0.3, color=color, linestyle='--', linewidth=1.5)
            # ax.vlines(EF_u, y - 0.3, y + 0.3, color=color, linestyle='--', linewidth=1.5)
            #
            # # 标注文字（保持不变）
            # mid_x = (ES_m + EF_m) / 2
            # ax.text(mid_x, y + 0.15, f"J{job + 1}O{op_idx}",
            #         ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')
            # ax.text(mid_x, y - 0.15, f"({ES_m:.1f},{EF_m:.1f})",
            #         ha='center', va='top', fontsize=9.5, color='black')



            # 1. 从 ES_l 到 ES_m
            if ES_l < ES_m:
                ax.fill([ES_l, ES_m, (ES_l + ES_m) / 2], [y, y, y - 0.8],
                        facecolor=color, edgecolor='black', linewidth=1.3, alpha=0.94)

            # 2. 从 EF_m 到 EF_u
            if EF_m < EF_u:
                ax.fill([EF_m, EF_u, (EF_m + EF_u) / 2], [y, y, y + 0.8],
                        facecolor=color, edgecolor='black', linewidth=1.3, alpha=0.94)

            # 3. 中值粗黑线
            ax.plot([ES_m, EF_m], [y, y], color='black', linewidth=5, solid_capstyle='butt')

            mid_x = (ES_m + EF_m) / 2
            ax.text(mid_x, y + 0.15, f"J{job + 1}O{op_idx}",
                    ha='center', va='bottom', fontsize=11, fontweight='bold', color='black')
            ax.text(mid_x, y - 0.15, f"({ES_m:.1f},{EF_m:.1f})",
                    ha='center', va='top', fontsize=9.5, color='black')

    legend_patches = [patches.Patch(color=job_color[i], label=f"J{i + 1}") for i in range(N)]
    ax.legend(handles=legend_patches, loc='upper right', bbox_to_anchor=(0.99, 0.98), ncol=2, fontsize=11)

    ax.set_yticks(list(y_pos.values()))
    ax.set_yticklabels([f"F{f}-M{m}" for f, m in machine_keys])
    ax.set_xlabel("Time", fontsize=16)
    makespan = max(e[2] for e in end_time)
    ax.set_title(f"Solution {instance_name.split('_')[-1]} (Makespan ≈ {makespan:.1f})", fontsize=20, pad=30)
    ax.grid(True, axis='x', linestyle='--', alpha=0.7)
    ax.set_xlim(0, makespan * 1.12)
    ax.set_ylim(-1.2, len(machine_keys) + 0.5)
    ax.invert_yaxis()

    folder_name = f"{N}J{F}F"
    save_dir = os.path.join("DQCE-code", "DQNV9+ES", folder_name)
    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, f"Gantt_{instance_name}.png")
    plt.tight_layout()
    plt.subplots_adjust(right=0.86, top=0.90)
    plt.savefig(path, dpi=600, bbox_inches='tight', facecolor='white')
    plt.close()

    print(f"甘特图已保存：{path}")
    return save_dir


def _compute_tfn_metrics(triple, normalizer):
    l, m, u = float(triple[0]), float(triple[1]), float(triple[2])
    denom = max(u - l, 1e-6)
    norm = max(normalizer, 1e-6)
    centroid = (l + m + u) / 3.0 / norm
    spread = (u - l) / norm
    optimism = np.clip((u - m) / denom, 0.0, 1.0)
    return np.array([centroid, spread, optimism], dtype=np.float32)


def _aggregate_factory_fuzzy_stats(p_chrom, m_chrom, f_chrom, N, H, SH, F, time, normalizer):
    job_op_counter = np.zeros(N, dtype=int)
    factory_loads = np.zeros((F, 3), dtype=np.float32)
    factory_counts = np.zeros(F, dtype=np.float32)

    for idx in range(SH):
        job = int(p_chrom[idx])
        if job < 0 or job >= N:
            continue
        op_idx = job_op_counter[job]
        job_op_counter[job] += 1
        if op_idx >= H[job]:
            continue
        factory = int(f_chrom[job])
        if factory < 0 or factory >= F:
            continue
        machine = int(m_chrom[idx])
        if machine < 0 or machine >= time.shape[3]:
            continue
        fuzzy_time = time[factory, job, op_idx, machine]
        if np.all(fuzzy_time == 0):
            continue
        factory_loads[factory] += fuzzy_time
        factory_counts[factory] += 1

    total_ops = np.sum(factory_counts)
    if total_ops > 0:
        load_ratio = factory_counts / total_ops
    else:
        load_ratio = np.zeros(F, dtype=np.float32)

    avg_fuzzy = np.zeros_like(factory_loads)
    for f_idx in range(F):
        if factory_counts[f_idx] > 0:
            avg_fuzzy[f_idx] = factory_loads[f_idx] / factory_counts[f_idx]
    centroid = (avg_fuzzy[:, 0] + avg_fuzzy[:, 1] + avg_fuzzy[:, 2]) / 3.0
    centroid = centroid / max(normalizer, 1e-6)
    return load_ratio.astype(np.float32), centroid.astype(np.float32)


def build_state_vector(p_chrom, m_chrom, f_chrom, fit, N, H, SH, F, time, max_fuzzy_time, fuzzy_feature_dim):
    base_dim = 2 * SH + N
    state = np.zeros(base_dim + fuzzy_feature_dim, dtype=np.float32)
    state[0:SH] = np.array(p_chrom, dtype=np.float32)
    state[SH:SH * 2] = np.array(m_chrom, dtype=np.float32)
    state[SH * 2:SH * 2 + N] = np.array(f_chrom, dtype=np.float32)

    fit_array = np.array(fit, dtype=np.float32)
    fuzzy_features = []
    objectives = min(fit_array.shape[0], 2)
    for obj_idx in range(objectives):
        fuzzy_features.extend(_compute_tfn_metrics(fit_array[obj_idx], max_fuzzy_time))
    if len(fuzzy_features) < 6:
        fuzzy_features.extend([0.0] * (6 - len(fuzzy_features)))

    load_ratio, centroid = _aggregate_factory_fuzzy_stats(p_chrom, m_chrom, f_chrom, N, H, SH, F, time, max_fuzzy_time)
    fuzzy_features.extend(load_ratio.tolist())
    fuzzy_features.extend(centroid.tolist())

    fuzzy_features = np.array(fuzzy_features, dtype=np.float32)
    if len(fuzzy_features) != fuzzy_feature_dim:
        padded = np.zeros(fuzzy_feature_dim, dtype=np.float32)
        length = min(fuzzy_feature_dim, len(fuzzy_features))
        padded[:length] = fuzzy_features[:length]
        fuzzy_features = padded

    state[-fuzzy_feature_dim:] = fuzzy_features
    return state


Combination=[[10,2],[20,2],[30,2],[40,2],\
             [20,3],[30,3],[40,3],[50,3],\
             [40,4],[50,4],[100,4],\
             [50,5],[100,5],[150,5],\
             [100,6],[150,6],[200,6],\
             [100,7],[150,7],[200,7],\
             [0,0]]
datapath='E:/bishe/DHFJS/DQCE-code/DQCE-code-fuzzy/DQCE-code/fuzzy/'
FileName=[];ResultPath=[]
for i in range(20):
    J=Combination[i][0]
    F1=Combination[i][1]
    O=5
    temp = datapath +  str(J) +'J' + str(F1)+ 'F_fuzzy' + '.txt'
    temp2 = str(J) +'J' + str(F1)+ 'F_fuzzy'
    FileName.append(temp);
    ResultPath.append(temp2)
FileName.append(datapath + 'realworld.txt')
ResultPath.append('realworld')
TF=21


FileName=np.array(FileName);FileName.reshape(TF,1)
ResultPath=np.array(ResultPath);ResultPath.reshape(TF,1)
#read the parameter of algorithm such as popsize, crossover rate, mutation rate
f= open("parameter.txt", "r", encoding='utf-8')
ps,Pc,Pm,lr,batch_size,EPSILON,GAMMA,MEMORY_CAPACITY = f.read().split(' ')
#100 1.0 0.2 0.001 16 0.9 0.9 512
#种群大小 交叉概率 变异概率 学习率（步长） 批处理大小 探索率 折扣因子 经验池大小
ps=int(ps);Pc=float(Pc);Pm=float(Pm);lr=float(lr);batch_size=int(batch_size)
EPSILON=float(EPSILON);GAMMA=float(GAMMA);MEMORY_CAPACITY=int(MEMORY_CAPACITY)
IndependentRun=10
#独立运行10次

lr=0.001;batch_size=16;
EPSILON = 0.9               # greedy policy
GAMMA = 0.9                 # reward discount
MEMORY_CAPACITY = 512

TARGET_REPLACE_ITER = 7   # 目标网络更新频率=7
N_ACTIONS = 9  # 9种可选算子
EPOCH=1 #训练轮次=1


print(torch.cuda.is_available())


# # 遍历FileName列表并打印每个文件路径
# for index, file_path in enumerate(FileName):
#     print(f"Index {index}: {file_path}")

#更改CCF值，即可选择不同的文件读取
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
CCF=0


#10j2f
#10作业数量 2工厂数量 5每个作业的工序数
# 1 1 5 第一个工厂第一个作业 5道工序
# 1工序号 5可用机器数 1 5机器1（时间5） 2 18机器2（时间18） 3 12机器3（时间12） 4 18机器4（时间18） 5 15机器5（时间15）
# 2 3 1 18 2 17 3 11
# 3 3 1 16 4 17 5 12
# 4 4 1 19 2 16 3 8 4 11
# 5 2 1 12 4 19

#十个工件 每个工件需要五步 每个工件五步只能在一个工厂 每步在一个工厂中的不同的机器上时间不同


for file in range(CCF,CCF+1):
    N,F,TM,H,SH,NM,M,time,ProF=DataReadDHFJSP(FileName[file])
    # N作业数量 F工厂数量 TM机器时间矩阵 H总工序数 SH每个作业工序数 NM每个工厂机器数量 M总机器数 time工序时间表 proF工厂加工能力矩阵

    # print("N (作业数量):", N)
    # print("F (工厂数量):", F)
    # print("TM (总机器数):", TM)
    # print("H (每个作业的工序数):", H)
    # print("SH (总工序数):", SH)
    # print("NM (每个作业每个工序的可用机器数):", NM)
    #
    # # 打印机器矩阵 M 的样本（例如第一个作业的第一个工序）
    # print("M 示例 (作业0, 工序0):", M[0][0])
    #
    # # 打印时间矩阵 time 的样本（例如第一个工厂、第一个作业、第一个工序、第一个机器的模糊时间）
    # print("time 示例 (工厂0, 作业0, 工序0, 机器0):", time[0][0][0][0])
    #
    # # 打印 ProF 矩阵的样本
    # print("ProF 示例 (作业0):", ProF[0])
    #
    # # 可选：使用 assert 验证特定值（根据预期数据替换）
    # assert N == 10, "N 应为 10"
    # assert F == 2, "F 应为 2"
    # assert time[0][0][0][0][0] == 2, "预期模糊时间的下限为 2"  # 根据数据集调整
    #
    # # 如果一切正常，继续执行
    # print("数据读取测试通过")



    MaxNFEs=200*SH #最大函数评估次数（停止条件）
    #create filepath to store the pareto solutions set for each independent run
    respath='DQNV9+ES\\';sprit='\\' # 路径分隔符（Windows系统）
    respath=respath+ResultPath[file]
    isExist=os.path.exists(respath)
    #if the result path has not been created
    if not isExist:
        currentpath=os.getcwd()
        os.makedirs(currentpath+sprit+respath)
    print(ResultPath[file],'is being Optimizing\n')
    #start independent run for GMA
    for rround in range(1):
        p_chrom, m_chrom, f_chrom = initial(N, H, SH, NM, M, ps, F)  # 初始化种群
        # p_chrom：作业工序顺序（形状(ps, SH)）。
        # m_chrom：机器分配方案（形状(ps, SH)）。
        # f_chrom：工厂分配方案（形状(ps, N)）。
        fitness = np.zeros(shape=(ps, 2, 3))  # [max_time, energy], each [l, m, u]

        # print(f"TM: {TM}")
        # print(f"m_chrom: {m_chrom}")

        NFEs = 0  # number of function evaluation
        # Calculate fitness of each solution
        for i in range(ps):  # 计算初始化种群的适应度（完成时间与能量消耗）
            # Assign fuzzy fitness directly, ignore fit3 or store separately
            fitness[i, 0], fitness[i, 1], _ = CalfitDHFJFP(p_chrom[i, :], m_chrom[i, :], f_chrom[i, :], N, H, SH, F, TM,
                                                           time)
            # Print fuzzy values
            print(f"Job {i} times: {fitness[i, 0]}, Makespan: {fitness[i, 1]}, Energy: (ignored fit3)")
        # 存储最佳的选择
        AP = [];
        AM = [];
        AF = [];
        AFit = []  # Elite archive #操作序列、机器选择、工厂分配、适应度
        i = 1

        # 创建模型
        max_fuzzy_time = max(1.0, np.max(time[:, :, :, :, 2]))
        fuzzy_feature_dim = 6 + 2 * F  # 两个目标的TFN派生量 + 每个工厂的负载与均值
        N_STATES = 2 * SH + N + fuzzy_feature_dim  # 状态空间=操作序列+机器选择+工厂分配+模糊特征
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
            # Adjust ChildFit to store fuzzy numbers
            ChildFit = np.zeros(shape=(2 * ps, 2, 3))  # [max_time, energy], each [l, m, u]
            # 使用锦标赛选择方法选择父代个体
            P_pool, M_pool, F_pool = tournamentSelection(p_chrom, m_chrom, f_chrom, fitness, ps, SH, N)
            # 生成子代
            for j in range(ps):
                # Initialize Fit1 and Fit2 as fuzzy arrays
                Fit1 = np.zeros((2, 3))
                Fit2 = np.zeros((2, 3))
                P1, M1, F1, P2, M2, F2 = evolution(P_pool, M_pool, F_pool, j, Pc, Pm, ps, SH, N, H, NM, M)
                # 交叉和变异生成子代个体
                Fit1[0], Fit1[1], _ = CalfitDHFJFP(P1, M1, F1, N, H, SH, F, TM, time)  # Ignore fit3 or store separately
                Fit2[0], Fit2[1], _ = CalfitDHFJFP(P2, M2, F2, N, H, SH, F, TM, time)
                # 计算子代适应度
                NFEs = NFEs + 2
                t1 = j * 2
                t2 = j * 2 + 1
                ChildP[t1, :] = copy.copy(P1);
                ChildM[t1, :] = copy.copy(M1);
                ChildF[t1, :] = copy.copy(F1)
                ChildFit[t1] = Fit1  # Assign fuzzy fitness directly
                ChildP[t2, :] = copy.copy(P2);
                ChildM[t2, :] = copy.copy(M2);
                ChildF[t2, :] = copy.copy(F2)
                ChildFit[t2] = Fit2
            QP = np.vstack((p_chrom, ChildP))
            QM = np.vstack((m_chrom, ChildM))
            QF = np.vstack((f_chrom, ChildF))
            QFit = np.zeros((len(QP), 2, 3))  # Adjust QFit shape
            QFit[:ps] = fitness  # Copy parent fitness
            QFit[ps:] = ChildFit  # Copy child fitness
            # 合并子代与父代
            QP, QM, QF, QFit = DeleteReapt(QP, QM, QF, QFit, ps)
            RQFit = QFit[:, :, 0]  # Use l component for ranking (or adjust FastNDS to handle (2, 3))

            TopRank = FastNDS(RQFit, ps)
            p_chrom = QP[TopRank, :]
            m_chrom = QM[TopRank, :]
            f_chrom = QF[TopRank, :]
            fitness = QFit[TopRank]  # Update fitness with fuzzy values
            # 快速非支配解排序
            #print("Fuzzy fitness:", Fit1)

            PF = pareto(fitness,threshold_window=[0.45, 0.55])
            if len(AFit) == 0:
                AP = copy.copy(p_chrom[PF, :])
                AM = copy.copy(m_chrom[PF, :])
                AF = copy.copy(f_chrom[PF, :])
                AFit = copy.copy(fitness[PF, :, :])  # Adjust to (len(PF), 2, 3)
            # 非支配解存入精英存档

            # Elite strategy
            PF = pareto(fitness,threshold_window=[0.45, 0.55])
            if len(AFit) == 0:
                AP = p_chrom[PF, :]
                AM = m_chrom[PF, :]
                AF = f_chrom[PF, :]
                AFit = fitness[PF, :, :]  # Adjust to (len(PF), 2, 3)
            else:
                AP = np.vstack((AP, p_chrom[PF, :]))
                AM = np.vstack((AM, m_chrom[PF, :]))
                AF = np.vstack((AF, f_chrom[PF, :]))
                AFit = np.vstack((AFit, fitness[PF, :, :]))  # Stack fuzzy fitness arrays
            PF = pareto(AFit)
            AP = AP[PF, :];
            AM = AM[PF, :];
            AF = AF[PF, :];
            AFit = AFit[PF, :, :];  # Adjust to select all fuzzy components
            AP, AM, AF, AFit = DeleteReaptE(AP, AM, AF, AFit)

            print("AFit shape:", AFit.shape)

            #在精英存档中使用局部搜索策略
            L=len(AFit)
            # 使用DQN选择局部搜索动作
            for l in range(L):
                current_state = build_state_vector(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :],
                                                   N, H, SH, F, time, max_fuzzy_time, fuzzy_feature_dim)
                action = dq_net.choose_action(current_state)
                k = int(action)
                if k == 0:
                    P1, M1, F1 = N6(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, TM, NM, M, F)
                elif k == 1:
                    P1, M1, F1 = SwapOF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time)
                elif k == 2:
                    P1, M1, F1 = RandFA(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, TM, NM, M, F)
                elif k == 3:
                    P1, M1, F1 = RandMS(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, TM, NM, M, F)
                elif k == 4:
                    P1, M1, F1 = InsertOF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time)
                elif k == 5:
                    P1, M1, F1 = InsertIF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, F)
                elif k == 6:
                    P1, M1, F1 = SwapIF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, F)
                elif k == 7:
                    P1, M1, F1 = RankFA(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, TM, NM, M, F, ProF)
                elif k == 8:
                    P1, M1, F1 = RankMS(AP[l, :], AM[l, :], AF[l, :], AFit[l, :, :], N, H, SH, time, TM, NM, M, F)

                Fit1 = CalfitDHFJFP(P1, M1, F1, N, H, SH, F, TM, time)
                NFEs = NFEs + 1
                Fit1 = np.zeros((2, 3), dtype=float)
                fuzzy_fitness = CalfitDHFJFP(P1, M1, F1, N, H, SH, F, TM, time)
                if isinstance(fuzzy_fitness, tuple) and len(fuzzy_fitness) == 3:
                    Fit1[0, :] = np.array(fuzzy_fitness[0])
                    Fit1[1, :] = np.array(fuzzy_fitness[1])
                    extra_value = fuzzy_fitness[2]
                    print(f"Extra value from CalfitDHFJFP: {extra_value}")
                elif hasattr(fuzzy_fitness, 'shape') and fuzzy_fitness.shape == (2, 3):
                    Fit1 = fuzzy_fitness.copy()
                else:
                    raise ValueError(f"Unexpected return from CalfitDHFJFP: {fuzzy_fitness}")

                dom = NDS(Fit1, AFit[l, :, :])  # 使用新的 pareto 支配准则
                if dom == 1:
                    AP[l, :] = copy.copy(P1)
                    AM[l, :] = copy.copy(M1)
                    AF[l, :] = copy.copy(F1)
                    AFit[l, :, :] = copy.copy(Fit1)
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, np.array([Fit1])))
                    reward = 5
                elif dom == 0 and not np.array_equal(AFit[l, 0, :], Fit1[0, :]) and not np.array_equal(AFit[l, 1, :],
                                                                                                       Fit1[1, :]):
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, np.array([Fit1])))
                    reward = 10
                else:
                    reward = 0

                next_state = build_state_vector(P1, M1, F1, Fit1, N, H, SH, F, time, max_fuzzy_time, fuzzy_feature_dim)

                dq_net.store_transition(current_state, action, reward, next_state)
                if dq_net.memory_counter > 50:
                    for epoch in range(EPOCH):
                        loss = dq_net.learn()
                        Loss.append(loss)

            # 节能策略
            L = len(AFit)
            for j in range(L):
                P1, M1, F1 = EnergysavingDHFJSP(AP[j, :], AM[j, :], AF[j, :], AFit[j, :], N, H, TM, time, SH, F)
                Fit1 = np.zeros((2, 3), dtype=float)  # 存储基于模糊数 eta 值
                fuzzy_fitness = CalfitDHFJFP(P1, M1, F1, N, H, SH, F, TM, time)
                if isinstance(fuzzy_fitness, tuple) and len(fuzzy_fitness) == 3:
                    Fit1[0, :] = np.array(fuzzy_fitness[0])
                    Fit1[1, :] = np.array(fuzzy_fitness[1])
                    extra_value = fuzzy_fitness[2]
                    print(f"Extra value from CalfitDHFJFP: {extra_value}")
                elif hasattr(fuzzy_fitness, 'shape') and fuzzy_fitness.shape == (2, 3):
                    Fit1 = fuzzy_fitness.copy()
                else:
                    raise ValueError(f"Unexpected return from CalfitDHFJFP: {fuzzy_fitness}")

                NFEs = NFEs + 1
                if NDS(Fit1, AFit[j, :, :]) == 1:  # 假设 NDS 处理模糊数或 eta 标量
                    AP[j, :] = copy.copy(P1)
                    AM[j, :] = copy.copy(M1)
                    AF[j, :] = copy.copy(F1)
                    AFit[j, :, :] = copy.copy(Fit1)
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, np.array([Fit1])))
                elif NDS(Fit1, AFit[j, :, :]) == 0:
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, np.array([Fit1])))

        #展示FA/Ms/OA
        PF = pareto(AFit)
        l = len(PF)
        obj = AFit[:, 0:2]  # 保持原逻辑，提取前两个目标
        newobj = []
        unique_indices = []

        for i in range(l):
            newobj.append(obj[PF[i], :])  # 每个元素仍是 (2, 3) 模糊数组
            unique_indices.append(PF[i])

        # 去重，基于模糊数的中值 (m) 进行比较
        newobj = np.array(newobj)  # 形状为 (l, 2, 3)
        unique_mask = np.ones(l, dtype=bool)
        for i in range(l):
            if unique_mask[i]:
                for j in range(i + 1, l):
                    if unique_mask[j]:
                        # 比较两个模糊解的中值 (m)
                        if np.all(np.abs(newobj[i, :, 1] - newobj[j, :, 1]) < 1e-10):  # 近似相等
                            unique_mask[j] = False
        unique_indices = np.array(unique_indices)[unique_mask]

        folder_name = f"{N}J{F}F"
        save_dir = os.path.join("DQCE-code", "DQNV9+ES", folder_name)
        os.makedirs(save_dir, exist_ok=True)

        for i, idx in enumerate(unique_indices):
            print(f"解 {i + 1}:")
            print(f"操作序列: {AP[idx]}")
            print(f"机器选择: {AM[idx]}")
            print(f"工厂分配: {AF[idx]}")
            print(f"适应度: {AFit[idx]}")
            print()

            generate_gantt_for_solution(
                AP[idx], AM[idx], AF[idx],
                N, H, SH, time, TM, NM, M, F,
                instance_name=f"Solution_{i + 1}"
            )

        total_res_path = os.path.join(save_dir, "res_solution.txt")
        with open(total_res_path, "w", encoding='utf-8') as f:
            f.write(f"实例: {N}J{F}F  (共 {len(unique_indices)} 个 Pareto 解)\n")
            f.write("-" * 80 + "\n")
            f.write(f"{'序号':<4} {'Makespan':<30} {'Energy Consumption':<30}\n")
            f.write("-" * 80 + "\n")

            for i, idx in enumerate(unique_indices):
                mk = AFit[idx][0]
                en = AFit[idx][1]

                # 处理模糊数（防止是单个 float 的情况）
                if isinstance(mk, (list, np.ndarray, tuple)):
                    mk_str = f"[{mk[0]:.2f}, {mk[1]:.2f}, {mk[2]:.2f}]"
                else:
                    mk_str = f"[{mk:.2f}, {mk:.2f}, {mk:.2f}]"

                if isinstance(en, (list, np.ndarray, tuple)):
                    en_str = f"[{en[0]:.2f}, {en[1]:.2f}, {en[2]:.2f}]"
                else:
                    en_str = f"[{en:.2f}, {en:.2f}, {en:.2f}]"

                f.write(f"{i + 1:<4} {mk_str:<30} {en_str:<30}\n")

            f.write("-" * 80 + "\n")
            f.write(
                f"完工时间 (Makespan) 最优中值: {min([AFit[idx][0][1] if isinstance(AFit[idx][0], (list, np.ndarray)) else AFit[idx][0] for idx in unique_indices]):.2f}\n")
            f.write(
                f"能耗 (Energy) 最优中值:       {min([AFit[idx][1][1] if isinstance(AFit[idx][1], (list, np.ndarray)) else AFit[idx][1] for idx in unique_indices]):.2f}\n")

        print(f"\n所有 Pareto 解已汇总写入：{total_res_path}")


    print('finish '+FileName[file])
print('finish running')
