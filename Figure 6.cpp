#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <vector>
#include <numeric>
#include <iomanip>
#include <map>
#include <string>

using namespace std;

#define L 100
#define N (L*L)
#define neig_num 4
#define str_num 2

int neighbors[N][neig_num], strategy[N], update_flag[N];
double payoff_matrix[str_num][str_num];

double b = 1.2;
double p0 = 0.5;
double K_m = 0.1;
double K_c = 0.1;
int T = 1;
double theta = 0.1;
double alpha = 0.1;

vector<vector<double>> Pi_local_history;
vector<double>          Pi_global_history;
double p_conformity[N];

// ===== Per-step counters (reset in main loop) =====
int step_conf_count, step_imp_count;
int step_conf_coop_count, step_conf_def_count;
int step_imp_coop_count, step_imp_def_count;

// ===== RNG module (Mersenne Twister) =====
#define NN 624
#define MM 397
#define MATRIX_A 0x9908b0df
#define UPPER_MASK 0x80000000
#define LOWER_MASK 0x7fffffff
#define TEMPERING_MASK_B 0x9d2c5680
#define TEMPERING_MASK_C 0xefc60000
#define TEMPERING_SHIFT_U(y)  (y >> 11)
#define TEMPERING_SHIFT_S(y)  (y << 7)
#define TEMPERING_SHIFT_T(y)  (y << 15)
#define TEMPERING_SHIFT_L(y)  (y >> 18)

static unsigned long mt[NN];
static int mti = NN + 1;

void sgenrand(unsigned long seed) {
    for (int i = 0; i < NN; i++) {
        mt[i] = seed & 0xffff0000;
        seed = 69069UL * seed + 1;
        mt[i] |= (seed & 0xffff0000) >> 16;
        seed = 69069UL * seed + 1;
    }
    mti = NN;
}

unsigned long genrand_int32(void) {
    unsigned long y;
    static unsigned long mag01[2] = { 0x0UL, MATRIX_A };
    if (mti >= NN) {
        int kk;
        if (mti == NN + 1) sgenrand(4357UL);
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
    y = mt[mti++];
    y ^= TEMPERING_SHIFT_U(y);
    y ^= TEMPERING_SHIFT_S(y) & TEMPERING_MASK_B;
    y ^= TEMPERING_SHIFT_T(y) & TEMPERING_MASK_C;
    y ^= TEMPERING_SHIFT_L(y);
    return y;
}

double randf() {
    return genrand_int32() * (1.0 / 4294967296.0);
}

long randi(unsigned long LIM) {
    return genrand_int32() % LIM;
}

// ===== Compute neighbor indices (periodic boundary) =====
void find_neig(void) {
    for (int i = 0; i < N; i++) {
        neighbors[i][0] = i - L;
        neighbors[i][1] = i + L;
        neighbors[i][2] = i - 1;
        neighbors[i][3] = i + 1;
        int x = i % L;
        int y = i / L;
        if (x == 0)         neighbors[i][2] = i + L - 1;
        if (x == L - 1)     neighbors[i][3] = i - L + 1;
        if (y == 0)         neighbors[i][0] = i + N - L;
        if (y == L - 1)     neighbors[i][1] = i - N + L;
    }
}

// ===== Initialize game =====
void init_game() {
    find_neig();
    payoff_matrix[0][0] = 1;
    payoff_matrix[0][1] = 0;
    payoff_matrix[1][0] = b;
    payoff_matrix[1][1] = 0;
    for (int i = 0; i < N; i++) {
        strategy[i] = randi(str_num);
        p_conformity[i] = p0;
        update_flag[i] = 0;
    }
    Pi_local_history.assign(N, vector<double>(T, 0.0));
    Pi_global_history.assign(T, 0.0);
}

// ===== Instant payoff of node x =====
double cal_payoff(int x) {
    double pay = 0.0;
    for (int i = 0; i < neig_num; i++) {
        int neig = neighbors[x][i];
        pay += payoff_matrix[strategy[x]][strategy[neig]];
    }
    return pay;
}

// ===== One learning/update step with counters =====
void learn_strategy(int x) {
    if (randf() < p_conformity[x]) {
        // Conformity update
        step_conf_count++;
        int same = 0;
        for (int i = 0; i < neig_num; i++)
            if (strategy[neighbors[x][i]] == strategy[x]) same++;

        double kh = neig_num / 2.0;
        double prob = 1.0 / (1.0 + exp((same - kh) / K_c));
        if (randf() < prob) strategy[x] = 1 - strategy[x];

        if (strategy[x] == 0) step_conf_coop_count++;
        else                  step_conf_def_count++;

        update_flag[x] = (strategy[x] == 0 ? 0 : 1);

    } else {
        // Imitation update
        step_imp_count++;
        int neig = neighbors[x][randi(neig_num)];
        double x_r = cal_payoff(x);
        double n_r = cal_payoff(neig);
        double prob = 1.0 / (1.0 + exp((x_r - n_r) / K_m));
        if (randf() < prob) strategy[x] = strategy[neig];

        if (strategy[x] == 0) step_imp_coop_count++;
        else                  step_imp_def_count++;

        update_flag[x] = (strategy[x] == 0 ? 3 : 4);
    }
}

// ===== One Monte Carlo step =====
void round_game(void) {
    for (int i = 0; i < N; i++) {
        learn_strategy(randi(N));
    }
}

// ===== Update payoff histories =====
void update_history(int t_step) {
    double sum_global = 0.0;
    for (int i = 0; i < N; i++) {
        double local_sum = cal_payoff(i);
        for (int j = 0; j < neig_num; j++)
            local_sum += cal_payoff(neighbors[i][j]);
        double local_avg = local_sum / (neig_num + 1);
        Pi_local_history[i][t_step % T] = local_avg;
        sum_global += local_avg;
    }
    Pi_global_history[t_step % T] = sum_global / N;
}

// ===== Update conformity probability =====
void update_p_conformity() {
    double global_avg = accumulate(Pi_global_history.begin(),
                                   Pi_global_history.end(), 0.0) / T;
    for (int i = 0; i < N; i++) {
        double local_avg = accumulate(Pi_local_history[i].begin(),
                                      Pi_local_history[i].end(), 0.0) / T;
        if (local_avg > theta * global_avg)
            p_conformity[i] += alpha * (1.0 - p_conformity[i]);
        else
            p_conformity[i] -= alpha * p_conformity[i];

        p_conformity[i] = max(0.0, min(1.0, p_conformity[i]));
    }
}

// ===== Cooperation / defection rate =====
void cal_data(double &C_rate, double &D_rate) {
    int C = 0;
    for (int i = 0; i < N; i++)
        if (strategy[i] == 0) C++;
    C_rate = (double)C / N;
    D_rate = 1.0 - C_rate;
}

int main(void) {
    int t_start = 1;
    int t_end   = 10000;
    int Round   = t_end + 1;

    map<int,int> code2idx = {
            {0, 0}, {1, 1}, {3, 2}, {4, 3}
    };

    long long trans_count[4][4] = {{0}};
    vector<int> prev_flag(N);

    sgenrand((unsigned long)time(0));
    init_game();

    for (int i = 0; i < N; i++) prev_flag[i] = update_flag[i];

    for (int step = 1; step < Round; step++) {
        step_conf_count = step_imp_count = 0;
        step_conf_coop_count = step_conf_def_count = 0;
        step_imp_coop_count  = step_imp_def_count  = 0;

        round_game();
        update_history(step);
        if (step >= T) update_p_conformity();

        if (step >= t_start && step <= t_end) {
            for (int i = 0; i < N; i++) {
                int a = code2idx[prev_flag[i]];
                int b = code2idx[update_flag[i]];
                trans_count[a][b]++;
            }
        }

        for (int i = 0; i < N; i++)
            prev_flag[i] = update_flag[i];
    }

    // ===== Output row-normalized transition probabilities =====
    ofstream fout("Figure 6_theta=0.1_avg_transition_t" +
                  to_string(t_start) + "_" +
                  to_string(t_end) + ".csv");
    fout << "from,to,probability\n";
    for (int i = 0; i < 4; i++) {
        long long row_sum = 0;
        for (int j = 0; j < 4; j++) row_sum += trans_count[i][j];
        for (int j = 0; j < 4; j++) {
            double p = row_sum > 0 ? (double)trans_count[i][j] / row_sum : 0.0;
            fout << i << "," << j << "," << p << "\n";
        }
    }
    fout.close();

    printf("Row-normalized transition probabilities saved for steps %d to %d.\n",
           t_start, t_end);

    return 0;
}
