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

Combination=[[10,2],[20,2],[30,2],[40,2],\
             [20,3],[30,3],[40,3],[50,3],\
             [40,4],[50,4],[100,4],\
             [50,5],[100,5],[150,5],\
             [100,6],[150,6],[200,6],\
             [100,7],[150,7],[200,7],\
             [0,0]]
datapath='E:/bishe/DHFJS/DQCE-code/DQCE-code/DQCE-code/fuzzy/'
FileName=[];ResultPath=[]
for i in range(20):
    J=Combination[i][0]
    F1=Combination[i][1]
    O=5
    temp = datapath +  str(J) +'J' + str(F1)+ 'F_fuzzy' + '.txt'
    temp2 = str(J) +'J' + str(F1)+ 'F'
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


    # 作业数量 工厂数量 机器时间矩阵 总工序数 每个作业工序数 每个工厂机器数量 总机器数 工序时间表 工厂加工能力矩阵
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
        p_chrom,m_chrom,f_chrom=initial(N,H,SH,NM,M,ps,F) #初始化种群
        # p_chrom：作业工序顺序（形状(ps, SH)）。
        # m_chrom：机器分配方案（形状(ps, SH)）。
        # f_chrom：工厂分配方案（形状(ps, N)）。
        fitness=np.zeros(shape=(ps,3))

        #print(f"TM: {TM}")
        #print(f"m_chrom: {m_chrom}")

        NFEs=0 #number of function evaluation
        #calucate fitness of each solution
        for i in range(ps): #计算初始化种群的适应度（完成时间与能量消耗）
            fitness[i,0],fitness[i,1],fitness[i,2]=CalfitDHFJFP(p_chrom[i,:],m_chrom[i,:],f_chrom[i,:],N,H,SH,F,TM,time)
        #存储最佳的选择
        AP=[];AM=[];AF=[];AFit=[]# Elite archive #操作序列、机器选择、工厂分配、适应度
        i=1
        # 创建模型
        N_STATES=2*SH+N+3 #状态空间=操作序列+机器选择+工厂分配
        CountOpers = np.zeros(N_ACTIONS) #用于记录每种操作被执行的次数
        PopCountOpers = [] # 用于存储种群中每个个体的操作计数
        dq_net = DQN(N_STATES, N_ACTIONS, BATCH_SIZE=batch_size, LR=lr, EPSILON=EPSILON, GAMMA=GAMMA, \
                     MEMORY_CAPACITY=MEMORY_CAPACITY, TARGET_REPLACE_ITER=TARGET_REPLACE_ITER)
        Loss=[]
        while NFEs<MaxNFEs:
            print(FileName[file]+' round ',rround+1,'iter ',i)
            i = i + 1
            ChildP = np.zeros(shape=(2 * ps, SH), dtype=int)
            ChildM = np.zeros(shape=(2 * ps, SH), dtype=int)
            ChildF = np.zeros(shape=(2 * ps, N), dtype=int)
            ChildFit = np.zeros(shape=(2 * ps, 3))
            # 使用锦标赛选择方法选择父代个体
            P_pool, M_pool, F_pool = tournamentSelection(p_chrom, m_chrom,f_chrom, fitness, ps, SH, N)
            # 生成子代
            for j in range(ps):
                Fit1=np.zeros(3);Fit2=np.zeros(3);
                P1, M1,F1, P2, M2,F2 = evolution(P_pool, M_pool,F_pool, j, Pc, Pm, ps, SH, N, H, NM, M)
                #交叉和变异生成子代个体
                Fit1[0],Fit1[1],Fit1[2] = CalfitDHFJFP(P1, M1,F1, N,H,SH,F,TM,time)
                Fit2[0],Fit2[1],Fit2[2] = CalfitDHFJFP(P2, M2,F2, N,H,SH,F,TM,time)
                #计算子代适应度
                NFEs = NFEs + 2;
                t1 = j * 2;
                t2 = j * 2 + 1
                ChildP[t1, :] = copy.copy(P1);ChildM[t1, :] = copy.copy(M1);ChildF[t1, :] = copy.copy(F1);ChildFit[t1, :] = Fit1
                ChildP[t2, :] = copy.copy(P2);ChildM[t2, :] = copy.copy(M2);ChildF[t2, :] = copy.copy(F2);ChildFit[t2, :] = Fit2
            QP = np.vstack((p_chrom, ChildP))
            QM = np.vstack((m_chrom, ChildM))
            QF = np.vstack((f_chrom, ChildF))
            QFit = np.vstack((fitness, ChildFit))
            #合并子代与父代，vstake竖直堆叠数组
            QP, QM, QF,QFit = DeleteReapt(QP, QM, QF,QFit, ps)
            RQFit=QFit[:,0:2]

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
            #非支配解存入精英存档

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
            AP,AM,AF,AFit= DeleteReaptE(AP, AM, AF,AFit)

            #在精英存档中使用局部搜索策略
            L=len(AFit)
            current_state = np.zeros(N_STATES,dtype=int)
            next_state = np.zeros(N_STATES, dtype=int)
            # 使用DQN选择局部搜索动作
            for l in range(L):
                current_state[0:SH] = copy.copy(AP[l, :])
                current_state[SH:SH * 2] = copy.copy(AM[l, :])
                current_state[SH * 2:N_STATES - 3] = copy.copy(AF[l, :])  # 保留最后 3 位给 eta
                current_state[N_STATES - 3:] = copy.copy(AFit[l, :])  # 存储 eta 值

                action = dq_net.choose_action(current_state)
                k=int(action)
                if k == 0:
                    P1, M1, F1 = N6(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M, F)
                elif k == 1:
                    P1, M1, F1 = SwapOF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time)
                elif k == 2:
                    P1, M1, F1 = RandFA(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M, F)
                elif k == 3:
                    P1, M1, F1 = RandMS(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M, F)
                elif k == 4:
                    P1, M1, F1 = InsertOF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time)
                elif k == 5:
                    P1, M1, F1 = InsertIF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time,F)
                elif k == 6:
                    P1, M1, F1 = SwapIF(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time,F)
                elif k == 7:
                    P1, M1, F1 = RankFA(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M, F,ProF)
                elif k == 8:
                    P1, M1, F1 = RankMS(AP[l, :], AM[l, :], AF[l, :], AFit[l, :], N, H, SH, time, TM, NM, M, F)

                Fit1 = np.zeros(3)  # 存储基于模糊数 eta 值
                Fit1[0], Fit1[1], Fit1[2] = CalfitDHFJFP(P1, M1, F1, N, H, SH, F, TM, time) #计算每步的适应度
                NFEs = NFEs + 1
                dom=NDS(Fit1, AFit[l, :])
                if  dom== 1: #生成非支配解奖励为1
                    AP[l, :] = copy.copy(P1);
                    AM[l, :] = copy.copy(M1);
                    AF[l, :] = copy.copy(F1);
                    AFit[l, :] = copy.copy(Fit1)
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, Fit1))
                    reward=5
                elif dom == 0 and AFit[l][0]!=Fit1[0] and AFit[l][1]!=Fit1[1]: #生成支配解奖励为10
                    AP = np.vstack((AP, P1))
                    AM = np.vstack((AM, M1))
                    AF = np.vstack((AF, F1))
                    AFit = np.vstack((AFit, Fit1))
                    reward = 10
                else:
                    reward=0
                next_state[0:SH] = copy.copy(P1)
                next_state[SH:SH * 2] = copy.copy(M1)
                next_state[SH * 2:N_STATES - 3] = copy.copy(F1)
                next_state[N_STATES - 3:] = copy.copy(Fit1)  # 存储 eta 值
                dq_net.store_transition(current_state, action, reward, next_state)
                if dq_net.memory_counter > 50:  # 经验池中数据大于 50 才开始训练
                    for epoch in range(EPOCH):
                        loss = dq_net.learn()  # 调用 DQN 的 learn 方法训练一次
                        Loss.append(loss)

            # 节能策略
            L = len(AFit)
            for j in range(L):
                P1, M1, F1 = EnergysavingDHFJSP(AP[j, :], AM[j, :], AF[j, :], AFit[j, :], N, H, TM, time, SH, F)
                Fit1 = np.zeros(3)  # 存储基于模糊数 eta 值
                Fit1[0], Fit1[1], Fit1[2] = CalfitDHFJFP(P1, M1, F1, N, H, SH, F, TM, time)  # 计算基于模糊数 eta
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

        #展示FA/Ms/OA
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
            # 绘制甘特图
            plt.figure(figsize=(12, 8))
            machine_info = {}  # 用于存储机器信息

            machine_start_time = {}  # 用于存储每个机器的当前开始时间 [a, b, c]

            for job in range(N):
                start_time = [0, 0, 0]  # 初始化模糊开始时间
                for op in range(H[job]):
                    # 获取操作信息
                    factory = AF[idx][job]
                    machine = AM[idx][job * H[job] + op]
                    t = time[int(factory)][job][op][int(machine)]  # 模糊时间 [a, b, c]

                    # 机器标签格式为 FfMm
                    machine_label = f"F{factory + 1}M{machine + 1}"

                    # 如果机器标签不在字典中，则初始化
                    if machine_label not in machine_info:
                        machine_info[machine_label] = []
                        machine_start_time[machine_label] = [0, 0, 0]

                    # 计算模糊开始时间 (使用前一个任务的完成时间)
                    if op > 0:
                        prev_op_finish = machine_info[machine_label][-1]['finish']
                        start_time = [prev_op_finish[0] + t[0], prev_op_finish[1] + t[1],
                                      prev_op_finish[2] + t[2]]  # 模糊加法
                    else:
                        start_time = [0, 0, 0] if op == 0 else machine_start_time[machine_label]  # 初始为 [0, 0, 0]

                    # 计算模糊完成时间
                    finish_time = [start_time[0] + t[0], start_time[1] + t[1], start_time[2] + t[2]]  # 模糊加法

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
                                           key=lambda x: (-int(x.split('F')[1].split('M')[0]), -int(x.split('M')[1])))

            # 绘制甘特图
            y_pos = np.arange(len(sorted_machine_labels))  # 每个机器的y坐标位置

            for machine_idx, machine_label in enumerate(sorted_machine_labels):
                tasks = machine_info[machine_label]
                for task in tasks:
                    start = task['start']
                    duration = task['duration']
                    # 计算三角形顶点位置
                    left = sum(start) / 3  # 使用平均值作为左顶点位置
                    peak = left + duration[1]  # 顶点在 b 位置
                    right = left + duration[2]  # 右顶点在 c 位置 (假设 a=0 相对)
                    y_base = machine_idx - 0.5
                    y_peak = machine_idx + 0.5

                    # 绘制三角形
                    x = [left, peak, right]
                    y = [y_base, y_peak, y_base]
                    color = "#{:06x}".format(random.randint(0, 0xFFFFFF))
                    plt.fill(x, y, color=color, alpha=0.7, edgecolor='black')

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

    print('finish '+FileName[file])
print('finish running')
