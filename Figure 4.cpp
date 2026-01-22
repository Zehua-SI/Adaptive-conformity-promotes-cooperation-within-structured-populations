#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>
#include <vector>
#include <numeric>
#include <iomanip>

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

// ===== Per-step counters (reset in main) =====
int step_conf_count, step_imp_count;
int step_conf_coop_count, step_conf_def_count;
int step_imp_coop_count, step_imp_def_count;

// ===== RNG module =====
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
    return (double)(genrand_int32() * (1.0 / 4294967296.0));
}

long randi(unsigned long LIM) {
    return (long)(genrand_int32() % LIM);
}

// ===== Compute neighbor indices =====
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

// ===== Initialize the game =====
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

// ===== Compute instantaneous payoff of node x =====
double cal_payoff(int x) {
    double pay = 0.0;
    for (int i = 0; i < neig_num; i++) {
        int neig = neighbors[x][i];
        pay += payoff_matrix[strategy[x]][strategy[neig]];
    }
    return pay;
}

// ===== Perform one learning/update step and record counters =====
void learn_strategy(int x) {
    if (randf() < p_conformity[x]) {
        // Conformity-based update
        step_conf_count++;

        int same = 0;
        for (int i = 0; i < neig_num; i++) {
            if (strategy[neighbors[x][i]] == strategy[x])
                same++;
        }

        double kh = neig_num / 2.0;
        double prob = 1.0 / (1.0 + exp((same - kh) / K_c));

        if (randf() < prob) {
            strategy[x] = 1 - strategy[x];
        }

        if (strategy[x] == 0) step_conf_coop_count++;
        else                  step_conf_def_count++;

        update_flag[x] = (strategy[x] == 0 ? 0 : 1);
    } else {
        // Imitation-based update
        step_imp_count++;

        int neig = neighbors[x][randi(neig_num)];
        double x_r = cal_payoff(x);
        double n_r = cal_payoff(neig);

        double prob = 1.0 / (1.0 + exp((x_r - n_r) / K_m));

        if (randf() < prob) {
            strategy[x] = strategy[neig];
        }

        if (strategy[x] == 0) step_imp_coop_count++;
        else                  step_imp_def_count++;

        update_flag[x] = (strategy[x] == 0 ? 3 : 4);
    }
}

// ===== One Monte Carlo round =====
void round_game(void) {
    for (int i = 0; i < N; i++) {
        int center = randi(N);
        learn_strategy(center);
    }
}

// ===== Update payoff histories =====
void update_history(int t_step) {
    double sum_global = 0.0;

    for (int i = 0; i < N; i++) {
        double local_sum = cal_payoff(i);
        for (int j = 0; j < neig_num; j++) {
            local_sum += cal_payoff(neighbors[i][j]);
        }

        double local_avg = local_sum / (neig_num + 1);
        Pi_local_history[i][t_step % T] = local_avg;
        sum_global += local_avg;
    }

    Pi_global_history[t_step % T] = sum_global / N;
}

// ===== Update conformity tendency =====
void update_p_conformity() {
    double global_sum = accumulate(Pi_global_history.begin(), Pi_global_history.end(), 0.0);
    double global_avg = global_sum / T;

    for (int i = 0; i < N; i++) {
        double local_sum = accumulate(Pi_local_history[i].begin(), Pi_local_history[i].end(), 0.0);
        double local_avg = local_sum / T;

        if (local_avg > theta * global_avg) {
            p_conformity[i] += alpha * (1.0 - p_conformity[i]);
        } else {
            p_conformity[i] -= alpha * p_conformity[i];
        }

        if (p_conformity[i] < 0.0) p_conformity[i] = 0.0;
        if (p_conformity[i] > 1.0) p_conformity[i] = 1.0;
    }
}

// ===== Compute cooperation/defection fractions =====
void cal_data(double &C_rate, double &D_rate) {
    int C = 0;
    for (int i = 0; i < N; i++) {
        if (strategy[i] == 0) C++;
    }
    C_rate = (double)C / N;
    D_rate = 1.0 - C_rate;
}

int main(void) {
    int Round = 100000;
    int t_max = 1500;

    sgenrand((unsigned long)time(0));
    printf("***** Simulation start: b=%.2f, p0=%.2f *****\n", b, p0);

    // Open the global statistics file and write the header
    ofstream fout_global("2TS_b=1.2_theta=0.1_p0=0.5_T=1.csv");
    fout_global << "step,C_rate,D_rate,avg_p,"
                   "frac_choose_conf,frac_choose_imp,"
                   "frac_conf_coop,frac_conf_def,"
                   "frac_imp_coop,frac_imp_def\n";

    // Save the update-type matrix for the first t_max steps
    ofstream fout_strat_all("2SP_Strategy_b=1.2_theta=0.1_p0=0.5_T=1.csv");

    // Save the conformity-tendency matrix for the first t_max steps
    ofstream fout_p_all("2SP_Pconformity_b=1.2_theta=0.1_p0=0.5_T=1.csv");

    init_game();

    // Output for step 0 (initial state)
    double C0, D0;
    cal_data(C0, D0);

    // Average conformity probability
    double sum_p0 = 0.0;
    for (int i = 0; i < N; i++) sum_p0 += p_conformity[i];
    double avg_p0 = sum_p0 / N;

    // No update choices at step 0: still output zeros as required
    fout_global << 0 << "," << C0 << "," << D0 << "," << avg_p0
                << ",0.000000,0.000000,0.000000,0.000000,0.000000,0.000000\n";

    if (0 < t_max) {
        // Output update_flag matrix
        for (int idx = 0; idx < N; idx++) {
            int row = idx / L;
            int col = idx % L;
            fout_strat_all << update_flag[idx];
            if (col < L - 1) fout_strat_all << ",";
            if (col == L - 1 && row < L - 1) fout_strat_all << "\n";
        }
        fout_strat_all << "\n";

        // Output p_conformity matrix (keep 4 decimal places)
        for (int idx = 0; idx < N; idx++) {
            int row = idx / L;
            int col = idx % L;
            fout_p_all << fixed << setprecision(4) << p_conformity[idx];
            if (col < L - 1) fout_p_all << ",";
            if (col == L - 1 && row < L - 1) fout_p_all << "\n";
        }
        fout_p_all << "\n";
    }

    for (int step = 1; step < Round; step++) {
        // Reset per-step counters
        step_conf_count = step_imp_count = 0;
        step_conf_coop_count = step_conf_def_count = 0;
        step_imp_coop_count  = step_imp_def_count  = 0;

        round_game();
        update_history(step);
        if (step >= T) update_p_conformity();

        double C_rate, D_rate;
        cal_data(C_rate, D_rate);

        // Compute avg_p
        double sum_p = 0.0;
        for (int i = 0; i < N; i++) sum_p += p_conformity[i];
        double avg_p = sum_p / N;

        // ---- Compute fractions ----
        double frac_choose_conf = static_cast<double>(step_conf_count) / N;
        double frac_choose_imp  = static_cast<double>(step_imp_count)  / N;

        double frac_conf_coop = static_cast<double>(step_conf_coop_count) / N;
        double frac_conf_def  = static_cast<double>(step_conf_def_count)  / N;
        double frac_imp_coop  = static_cast<double>(step_imp_coop_count)  / N;
        double frac_imp_def   = static_cast<double>(step_imp_def_count)   / N;

        fout_global << step << ","
                    << C_rate << "," << D_rate << "," << avg_p << ","
                    << frac_choose_conf << "," << frac_choose_imp << ","
                    << frac_conf_coop << "," << frac_conf_def << ","
                    << frac_imp_coop << "," << frac_imp_def << "\n";

        if (step % 100 == 0) {
            printf("Progress: %d steps completed out of %d\n", step, Round);
        }

        if (step < t_max) {
            // Output update_flag matrix
            for (int idx = 0; idx < N; idx++) {
                int row = idx / L;
                int col = idx % L;
                fout_strat_all << update_flag[idx];
                if (col < L - 1) fout_strat_all << ",";
                if (col == L - 1 && row < L - 1) fout_strat_all << "\n";
            }
            fout_strat_all << "\n";

            // Output p_conformity matrix (keep 4 decimal places)
            for (int idx = 0; idx < N; idx++) {
                int row = idx / L;
                int col = idx % L;
                fout_p_all << fixed << setprecision(4) << p_conformity[idx];
                if (col < L - 1) fout_p_all << ",";
                if (col == L - 1 && row < L - 1) fout_p_all << "\n";
            }
            fout_p_all << "\n";
        }
    }

    fout_global.close();
    fout_strat_all.close();
    fout_p_all.close();

    printf("***** Simulation done. Output saved. *****\n");
    return 0;
}
