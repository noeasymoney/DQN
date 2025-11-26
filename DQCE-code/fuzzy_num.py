import os
import random


def fuzzify_time(t):
    """
    将单个加工时间 t 转换为模糊三角数 (L, M, U)
    L = t - d1, U = t + d2, d1,d2 ∈ {1,2,3} 独立随机
    保证 L >= 1
    """
    d1 = random.randint(1, 3)
    d2 = random.randint(1, 3)

    L = max(1, t - d1)  # Ensure L is at least 1
    M = t
    U = t + d2

    return f"({L},{M},{U})"


def process_file(input_path, output_path):
    """
    处理整个文件：
    - 第一行（如 10 2 5）：不模糊
    - 每个工厂每个作业的段头行（如 1 1 5）：不模糊
    - 后续的工序行：只模糊“时间”，机器号不模糊
    """
    with open(input_path, 'r', encoding='utf-8') as f_in:
        lines = f_in.readlines()

    with open(output_path, 'w', encoding='utf-8') as f_out:
        in_header = True  # 第一行之后进入段
        current_factory_job_line = False  # 标记当前是否为段头行（如 1 1 5）

        for line in lines:
            stripped = line.strip()
            if not stripped or stripped.startswith('#'):
                f_out.write(line)  # 原样保留（含换行）
                continue

            parts = stripped.split()
            try:
                nums = [int(x) for x in parts]
            except ValueError:
                f_out.write(line + '\n')
                continue

            # 判断是否为段头行：格式为 [factory] [job] [num_ops]
            if len(nums) == 3 and all(x >= 1 for x in nums):
                # 检查前两个数是否在合理范围内（工厂和作业编号）
                # 通常 factory 和 job 至少为 1，num_ops >= 1
                # 我们假设这种三元组是段头行
                f_out.write(stripped + '\n')  # 原样写入，不模糊
                current_factory_job_line = True
                continue

            # 第一行：如 10 2 5（作业数 工厂数 工序数）
            if in_header and len(nums) == 3 and nums[2] >= 1 and all(x >= 1 for x in nums):
                f_out.write(stripped + '\n')
                in_header = False
                continue

            # 其他行：视为具体工序数据行（如 1 5 1 5 2 18 ...）
            # 格式：工序号 可用机器数 [机器号 时间] [机器号 时间] ...
            new_parts = []
            i = 0
            while i < len(parts):
                try:
                    val = int(parts[i])
                except ValueError:
                    new_parts.append(parts[i])
                    i += 1
                    continue

                # 前两个值：工序号 和 可用机器数 k
                if i == 0:
                    new_parts.append(str(val))  # 工序号
                elif i == 1:
                    new_parts.append(str(val))  # 机器数 k
                else:
                    # 从索引 2 开始是机器-时间对
                    pos_in_pair = i - 2
                    if pos_in_pair % 2 == 0:
                        # 是机器号
                        new_parts.append(str(val))
                    else:
                        # 是加工时间，模糊化
                        new_parts.append(fuzzify_time(val))
                i += 1

            f_out.write(' '.join(new_parts) + '\n')


def main():
    dataset_dir = 'DATASET'
    fuzzy_dir = 'fuzzy'

    if not os.path.exists(fuzzy_dir):
        os.makedirs(fuzzy_dir)

    for filename in os.listdir(dataset_dir):
        if filename.endswith('.txt') and filename != 'realworld.txt':
            input_path = os.path.join(dataset_dir, filename)
            output_filename = f"{os.path.splitext(filename)[0]}_fuzzy.txt"
            output_path = os.path.join(fuzzy_dir, output_filename)
            process_file(input_path, output_path)
            print(f"Processed {filename} -> {output_filename}")


if __name__ == "__main__":
    main()