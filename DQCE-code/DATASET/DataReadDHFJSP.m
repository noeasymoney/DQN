function [N,F,TM,H,SH,NM,M,time,ProF]=DataReadDHFJSP(filepath)
%distributed flexible job shop scheduling problem
%the same operation processed in different factory has the same candidate
%machine selection
%the whole operations of a job must be processed on the same factory
    fin=fopen(filepath,'r'); %打开txt文件
    A=fscanf(fin,'%d');  %读取所有整数到列向量A
    A=A';   % 转置为行向量
    fclose(fin);
    N=A(1); %读第一行
    F=A(2); %读第二行
    TM=A(3);  % 机器时间矩阵
    p=6;    % 数据起始索引（跳过前5个参数）
    H=zeros(1,N); % 每个作业的工序数
    M={};time={};NM={};
    for f=1:F
        for j=1:N
            H(j)=A(p);         
            p=p+2;
            for o=1:H(j)
                NM{j,o}=A(p);                
                p=p+1;
                for k=1:NM{j,o}
                    M{j,o,k}=A(p);                
                    p=p+1;
                    time{f,j,o,M{j,o,k}}=A(p);                    
                    p=p+1;
                end
                p=p+1;
            end
            p=p+1;
        end
    end
    SH=sum(H); % 所有作业的总工序数
    ProF=zeros(N,F);%每个工件在每个工厂上的平均加工时间总和
    for f=1:F  
        for i=1:N
            toTime=0;
            for j=1:H(i)  % 计算作业i在工厂f的平均总加工时间
                averTime=0;
                for k=1:NM{i,j}
                    mc=M{i,j,k};
                    averTime=averTime+time{f,i,j,mc};
                end
                averTime=averTime/NM{i,j}; % 工序j的平均时间
                toTime=toTime+averTime;  % 作业i的总平均时间
            end
            ProF(i,f)=toTime;
        end
    end
    for i=1:N
        tot=0;
        for f=1:F
            tot=tot+ProF(i,f);
        end
        for f=1:F
            ProF(i,f)=ProF(i,f)/tot; %表示作业 i 在工厂 f 的加工时间占比
        end
    end
    
end