#include <iostream>             // 引入标准输入输出流库，用于控制台输入输出
#include <fstream>              // 引入文件流库，用于文件读写
#include <cstdlib>              // 引入C标准库，一般用于通用工具函数（如rand、malloc等）
#include <cstdio>               // 引入C标准I/O库，用于printf、FILE等操作
#include <cmath>                // 引入数学函数库，如exp、pow、sqrt等
#include <ctime>                // 引入时间库，用于获取当前时间作为随机数种子
#include <vector>               // 引入STL向量容器
#include <numeric>              // 引入数值算法库，如accumulate

using namespace std;            // 使用标准命名空间，简化后续代码书写

#define L 100                   // 定义格子边长L，格子为L×L
#define N (L*L)                // 定义总节点数量N = L × L
#define neig_num 4             // 定义每个节点的邻居数量（上下左右共4个）
#define RANDOMIZE 3145215      // 定义随机数生成的初始种子（备用常量）
#define str_num 2              // 定义策略数量（合作或背叛，共2种）

int neighbors[N][neig_num], strategy[N];      // neighbors 存储每个节点的邻居索引，strategy 存储每个节点当前的策略
double payoff_matrix[str_num][str_num];       // payoff_matrix 存储囚徒困境的收益矩阵

double K_m = 0.1; // 模仿更新噪音参数，影响费米函数的陡峭程度
double K_c = 0.1; // 从众更新噪音参数，同样影响费米函数在从众更新中的使用

// ===== 可配置的全局参数 =====
int Round = 20000;         // 总轮数（仿真运行的总步数）
int loop  = 10;             // 实验重复次数
int MeasureLen = 2000;     // “统计期”长度，即最后 MeasureLen 步用于统计

double p0;      // 初始从众倾向 px(0)，所有个体初始时相同
int T = 1;            // 历史记忆长度 T，用于追踪最近 T 步的收益历史
double theta = 1.0;   // 阈值倍数参数，判断局部收益是否超过全局收益的阈值
double alpha = 0.1;   // 从众倾向更新速率
const double P0_FIXED = 0.5;   // ← 固定 p0 = 0.5

// ===== 个体状态 =====
double p_conformity[N];                    // 每个个体当前的从众概率 px(t)
vector<vector<double>> Pi_local_history;   // 存储每个个体在最近 T 步的局部平均收益历史
vector<double> Pi_global_history;          // 存储全局在最近 T 步的平均收益历史

// 标志：是否处于统计期间（最后 MeasureLen 步）
bool measuring = false;

// ===== RNG 模块 =====
// 以下宏定义用于实现 Mersenne Twister 随机数生成器
#define NN 624
#define MM 397
#define MATRIX_A 0x9908b0df            // 常量 a，用于 MT 算法
#define UPPER_MASK 0x80000000         // 上掩码，用于分离高位
#define LOWER_MASK 0x7fffffff         // 下掩码，用于分离低位
#define TEMPERING_MASK_B 0x9d2c5680   // 混合掩码 B
#define TEMPERING_MASK_C 0xefc60000   // 混合掩码 C
#define TEMPERING_SHIFT_U(y)  (y >> 11)       // 混合位运算 U
#define TEMPERING_SHIFT_S(y)  (y << 7)        // 混合位运算 S
#define TEMPERING_SHIFT_T(y)  (y << 15)       // 混合位运算 T
#define TEMPERING_SHIFT_L(y)  (y >> 18)       // 混合位运算 L

static unsigned long mt[NN];      // 存储状态向量
static int mti = NN + 1;          // 状态向量索引，初始时设为超出范围

// 用指定种子初始化状态向量
void sgenrand(unsigned long seed) {
    for (int i = 0; i < NN; i++) {
        mt[i] = seed & 0xffff0000;          // 高16位
        seed = 69069 * seed + 1;            // 线性同余更新种子
        mt[i] |= (seed & 0xffff0000) >> 16; // 低16位
        seed = 69069 * seed + 1;            // 再次更新种子
    }
    mti = NN;                               // 重置索引
}

// 生成一个伪随机无符号长整型并返回
double genrand() {
    unsigned long y;
    static unsigned long mag01[2] = { 0x0, MATRIX_A }; // 用于条件异或

    if (mti >= NN) {                         // 若索引越界，则重新生成一批
        int kk;
        if (mti == NN + 1)                   // 若初次调用，先用默认种子初始化
            sgenrand(4357);
        for (kk = 0; kk < NN - MM; kk++) {
            y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
            mt[kk] = mt[kk + MM] ^ (y >> 1) ^ mag01[y & 0x1];
        }
        for (; kk < NN - 1; kk++) {
            y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
            mt[kk] = mt[kk + (MM - NN)] ^ (y >> 1) ^ mag01[y & 0x1];
        }
        y = (mt[NN - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
        mt[NN - 1] = mt[MM - 1] ^ (y >> 1) ^ mag01[y & 0x1];
        mti = 0;
    }

    y = mt[mti++];                         // 取出状态向量元素
    y ^= TEMPERING_SHIFT_U(y);            // 混合处理
    y ^= TEMPERING_SHIFT_S(y) & TEMPERING_MASK_B;
    y ^= TEMPERING_SHIFT_T(y) & TEMPERING_MASK_C;
    y ^= TEMPERING_SHIFT_L(y);
    return (double)y;
}

// 生成 [0,1) 之间的浮点随机数
double randf() {
    return (genrand() * 2.3283064370807974e-10);
}

// 生成 [0,LIM) 之间的整数随机数
long randi(unsigned long LIM) {
    return ((unsigned long)genrand() % LIM);
}

// ===== 邻居计算 =====
// 根据周期性边界条件，预先计算每个节点的四个邻居索引
void find_neig(void) {
    for (int i = 0; i < N; i++) {
        neighbors[i][0] = i - L;      // 上方节点
        neighbors[i][1] = i + L;      // 下方节点
        neighbors[i][2] = i - 1;      // 左侧节点
        neighbors[i][3] = i + 1;      // 右侧节点
        int x = i % L;                // 当前节点的列坐标
        int y = i / L;                // 当前节点的行坐标
        if (x == 0)                 neighbors[i][2] = i + L - 1;       // 第一列左侧回环到当前行最后一列
        if (x == L - 1)             neighbors[i][3] = i - L + 1;       // 最后一列右侧回环到当前行第一列
        if (y == 0)                 neighbors[i][0] = i + N - L;       // 第一行上方回环到最后一行
        if (y == L - 1)             neighbors[i][1] = i - N + L;       // 最后一行下方回环到第一行
    }
}

// ===== 初始化游戏 =====
// 设置邻居，初始化收益矩阵、策略与从众倾向，分配历史记录容器
void init_game(double b) {
    find_neig();                         // 计算邻居
    // 配置囚徒困境收益矩阵：C-C=1, C-D=0, D-C=b, D-D=0
    payoff_matrix[0][0] = 1;
    payoff_matrix[0][1] = 0;
    payoff_matrix[1][0] = b;
    payoff_matrix[1][1] = 0;
    for (int i = 0; i < N; i++) {
        strategy[i] = randi(str_num);    // 随机初始化策略（0 或 1）
        p_conformity[i] = p0;            // 初始化每个个体的从众倾向
    }
    // 为每个个体分配局部收益历史，长度为 T（此处 T=1，仅存储最近一步）
    Pi_local_history.assign(N, vector<double>(T, 0));
    // 分配全局收益历史，长度为 T
    Pi_global_history.assign(T, 0);
}

// 计算节点 x 的即时收益：与四个邻居分别进行囚徒困境博弈并累加
double cal_payoff(int x) {
    double pay = 0;
    for (int i = 0; i < neig_num; i++) {
        int neig = neighbors[x][i];
        pay += payoff_matrix[strategy[x]][strategy[neig]];
    }
    return pay;
}

// 学习或更新策略（只在统计期内使用，用于更新状态；不再记录其他中间计数）
void learn_strategy(int x) {
    if (randf() < p_conformity[x]) {    // 若随机数小于从众倾向，则使用从众更新
        int same = 0;
        for (int i = 0; i < neig_num; i++) {
            if (strategy[neighbors[x][i]] == strategy[x])
                same++;                  // 统计邻居中与自己策略相同的个数
        }
        double kh = neig_num / 2.0;      // 阈值：一半邻居数量
        double prob = 1.0 / (1.0 + exp((same - kh) / K_c)); // 从众更新的费米函数
        if (randf() < prob) {
            strategy[x] = 1 - strategy[x]; // 按概率翻转策略
        }
    } else {                             // 否则使用模仿更新
        int neig = neighbors[x][randi(neig_num)]; // 随机选择一个邻居
        double x_r = cal_payoff(x);      // 自我收益
        double n_r = cal_payoff(neig);   // 邻居收益
        double prob = 1.0 / (1 + exp((x_r - n_r) / K_m)); // 模仿更新的费米函数
        if (randf() < prob) {
            strategy[x] = strategy[neig]; // 按概率模仿邻居策略
        }
    }
}

// 进行一轮策略更新：随机抽取 N 次个体进行学习
void round_game(void) {
    for (int i = 0; i < N; i++) {
        int center = randi(N);
        learn_strategy(center);
    }
}

// 更新历史收益：计算每个个体及全局的平均收益并存入循环队列
void update_history(int t_step) {
    double sum_global = 0.0;
    for (int i = 0; i < N; i++) {
        double local_sum = cal_payoff(i);
        for (int j = 0; j < neig_num; j++)
            local_sum += cal_payoff(neighbors[i][j]);
        double local_avg = local_sum / (neig_num + 1); // 包含自身，共5人
        Pi_local_history[i][t_step % T] = local_avg;   // 存入对应历史槽
        sum_global += local_avg;
    }
    Pi_global_history[t_step % T] = sum_global / N;    // 更新全局平均收益历史
}

// 根据局部与全局平均收益比较来更新从众倾向（不在最后 MeasureLen 步做额外统计）
void update_p_conformity() {
    double global_sum = accumulate(Pi_global_history.begin(), Pi_global_history.end(), 0.0);
    double global_avg = global_sum / T; // 计算全局平均收益
    for (int i = 0; i < N; i++) {
        double local_sum = accumulate(Pi_local_history[i].begin(), Pi_local_history[i].end(), 0.0);
        double local_avg = local_sum / T; // 计算个体局部平均收益
        if (local_avg > theta * global_avg)
            p_conformity[i] += alpha * (1.0 - p_conformity[i]); // 若优于阈值，则增加从众倾向
        else
            p_conformity[i] -= alpha * p_conformity[i];         // 否则降低从众倾向
        // 保证 p_conformity 在 [0,1] 范围内
        if (p_conformity[i] < 0) p_conformity[i] = 0;
        if (p_conformity[i] > 1) p_conformity[i] = 1;
    }
}

// ===== 简化后的统计结果结构体 =====
struct Stats {
    // 仅保留三项均值
    double mean_C;              // 平均合作率
    double mean_D;              // 平均背叛率（=1-mean_C）
    double mean_P_conformity;   // 平均从众倾向
    // 及对应标准差
    double std_C;
    double std_D;
    double std_P_conformity;
};

// ===== 统计模块：针对给定 (b, p0) 组合，进行 loop 次实验并返回统计结果 =====
// 现在额外加入 measure_len 参数用于控制“统计期”长度
Stats compute_stats(double b, double p0_iter, int Round, int loop, int measure_len) {
    int measure_start = Round - measure_len; // 从这一轮开始进入统计期

    // 只需要累加合作率和从众倾向，以及它们的平方和，用于后续计算标准差
    double sum_C = 0.0, sum_C_sq = 0.0;
    double sum_P = 0.0, sum_P_sq = 0.0;

    for (int lo = 0; lo < loop; lo++) {
        // 初始化游戏
        p0 = p0_iter;
        init_game(b);

        measuring = false;
        double C_temp = 0.0;
        double P_temp = 0.0;

        // 运行 Round 轮
        for (int i = 0; i < Round; i++) {
            if (i == measure_start) {
                measuring = true;  // 进入统计期
            }

            round_game();
            update_history(i);

            if (i >= T) {
                update_p_conformity();
            }

            // 在统计期内，记录该步的合作比例与平均从众倾向
            if (i >= measure_start) {
                int C_count = 0;
                double sum_p = 0.0;
                for (int idx = 0; idx < N; idx++) {
                    if (strategy[idx] == 0) C_count++;
                    sum_p += p_conformity[idx];
                }
                double coop_rate = (double)C_count / N;
                double avg_p = sum_p / N;
                C_temp += coop_rate;
                P_temp += avg_p;
            }
        }

        // 计算第 lo 次实验的统计期平均值
        double mean_C_loop = C_temp / (double)measure_len;
        double mean_D_loop = 1.0 - mean_C_loop;
        double mean_P_loop = P_temp / (double)measure_len;

        // 每个 loop 的结果立即打印到控制台
        printf("  [Loop %d] b=%.2f p0=%.2f => "
               "C=%.4f D=%.4f p=%.4f\n",
               lo + 1, b, p0_iter,
               mean_C_loop, mean_D_loop, mean_P_loop
        );

        // 累加到总和（同时累加平方和）
        sum_C += mean_C_loop;
        sum_C_sq += mean_C_loop * mean_C_loop;

        sum_P += mean_P_loop;
        sum_P_sq += mean_P_loop * mean_P_loop;
    }

    // 计算最终的均值与标准差
    Stats s;
    s.mean_C = sum_C / loop;
    s.mean_D = 1.0 - s.mean_C;
    s.mean_P_conformity = sum_P / loop;

    s.std_C = sqrt(sum_C_sq / loop - s.mean_C * s.mean_C);
    // 由于 D = 1 - C，因此 std_D = std_C
    s.std_D = s.std_C;
    s.std_P_conformity = sqrt(sum_P_sq / loop - s.mean_P_conformity * s.mean_P_conformity);

    return s;
}

// ========== 主函数 ==========
int main(void) {
    // 用当前时间初始化随机数种子
    sgenrand(time(0));
    printf("*****start*****\n");

    // 打开输出CSV，并写入表头
    FILE *Fc = fopen("T=1_p0=0.5_alpha=0.1_theta=1.csv", "w");
    fprintf(Fc,
            "b,p0,T,alpha,theta,"
            "mean_C,mean_D,mean_p_conformity,"
            "std_C,std_D,std_p_conformity\n");

    /* 只遍历 b；p0 恒为 0.5 */
    for (double b = 1.00; b <= 2.0001; b += 0.01) {

        Stats result = compute_stats(b, P0_FIXED, Round, loop, MeasureLen);

        // 写入 CSV
        fprintf(Fc,
                "%.2f,%.2f,%d,%.2f,%.2f,"
                "%.6f,%.6f,%.6f,"
                "%.6f,%.6f,%.6f\n",
                b, P0_FIXED, T, alpha, theta,
                result.mean_C, result.mean_D, result.mean_P_conformity,
                result.std_C, result.std_D, result.std_P_conformity);

        // 终端回显
        printf("[Avg] b=%.2f p0=%.2f T=%d alpha=%.2f theta=%.2f => "
               "C=%.4f±%.4f D=%.4f±%.4f p=%.4f±%.4f\n",
               b, P0_FIXED, T, alpha, theta,
               result.mean_C, result.std_C,
               result.mean_D, result.std_D,
               result.mean_P_conformity, result.std_P_conformity);
    }

    fclose(Fc);
    printf("*****done*****\n");
    return 0;
}
