#include <iostream>             // Include standard I/O stream library for console input/output
#include <fstream>              // Include file stream library for file read/write
#include <cstdlib>              // Include C standard library (e.g., rand, malloc)
#include <cstdio>               // Include C standard I/O library (e.g., printf, FILE)
#include <cmath>                // Include math library (e.g., exp, pow, sqrt)
#include <ctime>                // Include time library for seeding random numbers
#include <vector>               // Include STL vector container
#include <numeric>              // Include numeric algorithms (e.g., accumulate)

using namespace std;            // Use standard namespace

#define L 100                   // Linear size of the lattice (L × L)
#define N (L*L)                 // Total number of nodes
#define neig_num 4              // Number of neighbors (up, down, left, right)
#define RANDOMIZE 3145215       // Backup random seed constant
#define str_num 2               // Number of strategies (cooperate or defect)

int neighbors[N][neig_num], strategy[N];   // Neighbor indices and current strategy of each node
double payoff_matrix[str_num][str_num];    // Payoff matrix of the Prisoner's Dilemma

double K_m = 0.1; // Noise parameter for imitation update (controls Fermi function steepness)
double K_c = 0.1; // Noise parameter for conformity update

// ===== Parameters =====
double p0;        // Initial conformity tendency p_x(0)
int T = 1;        // Memory length for payoff history
double theta = 1.0; // Threshold multiplier comparing local and global payoff

// ===== Individual states =====
double p_conformity[N];                    // Conformity probability p_x(t) for each individual
vector<vector<double>> Pi_local_history;   // Local average payoff history for each individual
vector<double> Pi_global_history;           // Global average payoff history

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

static unsigned long mt[NN];     // State vector
static int mti = NN + 1;         // State vector index

// Initialize the RNG with a given seed
void sgenrand(unsigned long seed) {
    for (int i = 0; i < NN; i++) {
        mt[i] = seed & 0xffff0000;
        seed = 69069 * seed + 1;
        mt[i] |= (seed & 0xffff0000) >> 16;
        seed = 69069 * seed + 1;
    }
    mti = NN;
}

// Generate a pseudo-random unsigned long number
double genrand() {
    unsigned long y;
    static unsigned long mag01[2] = { 0x0, MATRIX_A };

    if (mti >= NN) {
        int kk;
        if (mti == NN + 1)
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

    y = mt[mti++];
    y ^= TEMPERING_SHIFT_U(y);
    y ^= TEMPERING_SHIFT_S(y) & TEMPERING_MASK_B;
    y ^= TEMPERING_SHIFT_T(y) & TEMPERING_MASK_C;
    y ^= TEMPERING_SHIFT_L(y);
    return y;
}

// Generate a floating-point random number in [0,1)
double randf() {
    return ((double)genrand() * 2.3283064370807974e-10);
}

// Generate a random integer in [0, LIM)
long randi(unsigned long LIM) {
    return ((unsigned long)genrand() % LIM);
}

// ===== Neighbor calculation =====
// Precompute the four neighbors of each node under periodic boundary conditions
void find_neig(void) {
    for (int i = 0; i < N; i++) {
        neighbors[i][0] = i - L;      // Up
        neighbors[i][1] = i + L;      // Down
        neighbors[i][2] = i - 1;      // Left
        neighbors[i][3] = i + 1;      // Right
        int x = i % L;
        int y = i / L;
        if (x == 0) neighbors[i][2] = i + L - 1;
        if (x == L - 1) neighbors[i][3] = i - L + 1;
        if (y == 0) neighbors[i][0] = i + N - L;
        if (y == L - 1) neighbors[i][1] = i - N + L;
    }
}

// ===== Game initialization =====
void init_game(double b) {
    find_neig();
    // Prisoner's Dilemma payoff matrix: C-C=1, C-D=0, D-C=b, D-D=0
    payoff_matrix[0][0] = 1;
    payoff_matrix[0][1] = 0;
    payoff_matrix[1][0] = b;
    payoff_matrix[1][1] = 0;
    for (int i = 0; i < N; i++) {
        strategy[i] = randi(str_num);
        p_conformity[i] = p0;
    }
    Pi_local_history.assign(N, vector<double>(T, 0));
    Pi_global_history.assign(T, 0);
}

// Calculate instantaneous payoff of node x
double cal_payoff(int x) {
    double pay = 0;
    for (int i = 0; i < neig_num; i++) {
        int neig = neighbors[x][i];
        pay += payoff_matrix[strategy[x]][strategy[neig]];
    }
    return pay;
}

// Strategy learning/update
void learn_strategy(int x) {
    if (randf() < p_conformity[x]) {  // Conformity-based update
        int same = 0;
        for (int i = 0; i < neig_num; i++) {
            if (strategy[neighbors[x][i]] == strategy[x])
                same++;
        }
        double kh = neig_num / 2.0;
        double prob = 1.0 / (1.0 + exp((same - kh) / K_c));
        if (randf() < prob)
            strategy[x] = 1 - strategy[x];
    } else {                          // Imitation-based update
        int neig = neighbors[x][randi(neig_num)];
        double x_r = cal_payoff(x);
        double n_r = cal_payoff(neig);
        double prob = 1.0 / (1 + exp((x_r - n_r) / K_m));
        if (randf() < prob)
            strategy[x] = strategy[neig];
    }
}

// One Monte Carlo round (N random updates)
void round_game(void) {
    for (int i = 0; i < N; i++) {
        int center = randi(N);
        learn_strategy(center);
    }
}

// Update payoff histories (local and global averages)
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

double alpha = 0.1; // Update rate of conformity tendency

// Update conformity tendency based on local vs global payoff comparison
void update_p_conformity() {
    double global_sum = accumulate(Pi_global_history.begin(), Pi_global_history.end(), 0.0);
    double global_avg = global_sum / T;
    for (int i = 0; i < N; i++) {
        double local_sum = accumulate(Pi_local_history[i].begin(), Pi_local_history[i].end(), 0.0);
        double local_avg = local_sum / T;
        if (local_avg >= theta * global_avg)
            p_conformity[i] += alpha * (1.0 - p_conformity[i]);
        else
            p_conformity[i] -= alpha * p_conformity[i];
        if (p_conformity[i] < 0) p_conformity[i] = 0;
        if (p_conformity[i] > 1) p_conformity[i] = 1;
    }
}

double data_out[3];  // Store statistics (cooperation, defection, etc.)

// Calculate cooperation and defection ratios
void cal_data() {
    int C = 0;
    for (int i = 0; i < N; i++)
        if (strategy[i] == 0) C++;
    data_out[0] = (double)C / N;
    data_out[1] = 1.0 - data_out[0];
}

#define loop 100
double record_loop[loop][4];
double mean_temp_C, mean_temp_D, dev_temp_C, dev_temp_D;

// Compute mean and standard deviation
void cal_dev(void) {
    mean_temp_C = mean_temp_D = 0;
    for (int i = 0; i < loop; i++) {
        mean_temp_C += record_loop[i][0];
        mean_temp_D += record_loop[i][1];
    }
    mean_temp_C /= loop;
    mean_temp_D /= loop;
    dev_temp_C = dev_temp_D = 0;
    for (int i = 0; i < loop; i++) {
        dev_temp_C += pow(record_loop[i][0] - mean_temp_C, 2);
        dev_temp_D += pow(record_loop[i][1] - mean_temp_D, 2);
    }
    dev_temp_C = sqrt(dev_temp_C / loop);
    dev_temp_D = sqrt(dev_temp_D / loop);
}

int main(void) {
    int Round = 10000;
    sgenrand(time(0));
    printf("*****start*****\n");

    FILE *Fc = fopen("Figure 2(b).csv", "w");
    fprintf(Fc, "b,p0,mean_C,mean_D,dev_C,dev_D\n");

    for (double b = 1.0; b <= 2.001; b += 0.01) {
        for (double p0_val = 0.0; p0_val <= 1.001; p0_val += 0.01) {
            p0 = p0_val;
            for (int lo = 0; lo < loop; lo++) {
                init_game(b);
                double C_temp = 0;
                for (int i = 0; i < Round; i++) {
                    round_game();
                    update_history(i);
                    if (i >= T)
                        update_p_conformity();
                    cal_data();
                    if (i >= Round - 2000)
                        C_temp += data_out[0];
                }
                record_loop[lo][0] = C_temp / 2000;
                record_loop[lo][1] = 1.0 - record_loop[lo][0];
                printf("b=%.2f p0=%.2f C=%.4f D=%.4f\n",
                       b, p0_val, record_loop[lo][0], record_loop[lo][1]);
            }
            cal_dev();
            fprintf(Fc, "%.2f,%.2f,%.6f,%.6f,%.6f,%.6f\n",
                    b, p0_val,
                    mean_temp_C, mean_temp_D,
                    dev_temp_C, dev_temp_D);
        }
    }

    fclose(Fc);
    printf("*****done*****\n");
    return 0;
}
