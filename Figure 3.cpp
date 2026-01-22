#include <iostream>             // Include standard I/O stream library for console input/output
#include <fstream>              // Include file stream library for file reading/writing
#include <cstdlib>              // Include C standard library for common utilities (e.g., rand, malloc)
#include <cstdio>               // Include C standard I/O library for printf, FILE, etc.
#include <cmath>                // Include math library for exp, pow, sqrt, etc.
#include <ctime>                // Include time library to obtain current time as RNG seed
#include <vector>               // Include STL vector container
#include <numeric>              // Include numeric algorithms, e.g., accumulate

using namespace std;            // Use the standard namespace to simplify code writing

#define L 100                   // Lattice side length L, forming an L×L grid
#define N (L*L)                 // Total number of nodes N = L × L
#define neig_num 4              // Number of neighbors per node (up/down/left/right = 4)
#define RANDOMIZE 3145215       // Initial seed constant for RNG (备用常量 / optional constant)
#define str_num 2               // Number of strategies (C or D, total 2)

int neighbors[N][neig_num], strategy[N];      // neighbors stores neighbor indices; strategy stores each node's current strategy
double payoff_matrix[str_num][str_num];       // payoff_matrix stores the Prisoner's Dilemma payoff matrix

double K_m = 0.1; // Noise parameter for imitation update; controls the steepness of the Fermi function
double K_c = 0.1; // Noise parameter for conformity update; also affects the Fermi function used in conformity updates

// ===== Configurable global parameters =====
int Round = 10000;         // Total number of rounds (total simulation steps)
int loop  = 100;            // Number of independent runs
int MeasureLen = 2000;     // Measurement window length: the last MeasureLen steps are used for statistics

double p0 = 0.5;      // Initial conformity propensity p_x(0), identical for all individuals at initialization
int T = 1;            // Memory length T for tracking payoff history over the most recent T steps
double theta;         // Threshold multiplier: compares local payoff vs. global payoff
double alpha = 0.1;   // Update rate of conformity propensity

// ===== Individual states =====
double p_conformity[N];                    // Current conformity probability p_x(t) for each individual
vector<vector<double>> Pi_local_history;   // Local average payoff history for each individual over the last T steps
vector<double> Pi_global_history;          // Global average payoff history over the last T steps

// Flag indicating whether the simulation is in the measurement window (last MeasureLen steps)
bool measuring = false;

// ===== RNG module =====
// The following macros implement the Mersenne Twister random number generator
#define NN 624
#define MM 397
#define MATRIX_A 0x9908b0df            // Constant a for the MT algorithm
#define UPPER_MASK 0x80000000          // Upper mask used to extract the high bits
#define LOWER_MASK 0x7fffffff          // Lower mask used to extract the low bits
#define TEMPERING_MASK_B 0x9d2c5680    // Tempering mask B
#define TEMPERING_MASK_C 0xefc60000    // Tempering mask C
#define TEMPERING_SHIFT_U(y)  (y >> 11)       // Tempering operation U
#define TEMPERING_SHIFT_S(y)  (y << 7)        // Tempering operation S
#define TEMPERING_SHIFT_T(y)  (y << 15)       // Tempering operation T
#define TEMPERING_SHIFT_L(y)  (y >> 18)       // Tempering operation L

static unsigned long mt[NN];      // State vector
static int mti = NN + 1;          // State vector index; initialized out of range

// Initialize the state vector with a given seed
void sgenrand(unsigned long seed) {
    for (int i = 0; i < NN; i++) {
        mt[i] = seed & 0xffff0000;          // Upper 16 bits
        seed = 69069 * seed + 1;            // Linear congruential update
        mt[i] |= (seed & 0xffff0000) >> 16; // Lower 16 bits
        seed = 69069 * seed + 1;            // Update again
    }
    mti = NN;                               // Reset index
}

// Generate and return a pseudo-random unsigned long integer
double genrand() {
    unsigned long y;
    static unsigned long mag01[2] = { 0x0, MATRIX_A }; // Conditional XOR table

    if (mti >= NN) {                         // If index is out of range, regenerate a batch
        int kk;
        if (mti == NN + 1)                   // If called for the first time, initialize with default seed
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

    y = mt[mti++];                          // Extract one element from the state vector
    y ^= TEMPERING_SHIFT_U(y);              // Tempering
    y ^= TEMPERING_SHIFT_S(y) & TEMPERING_MASK_B;
    y ^= TEMPERING_SHIFT_T(y) & TEMPERING_MASK_C;
    y ^= TEMPERING_SHIFT_L(y);
    return (double)y;
}

// Generate a floating-point random number in [0, 1)
double randf() {
    return (genrand() * 2.3283064370807974e-10);
}

// Generate an integer random number in [0, LIM)
long randi(unsigned long LIM) {
    return ((unsigned long)genrand() % LIM);
}

// ===== Neighbor computation =====
// Precompute the four neighbors for each node under periodic boundary conditions
void find_neig(void) {
    for (int i = 0; i < N; i++) {
        neighbors[i][0] = i - L;      // Up neighbor
        neighbors[i][1] = i + L;      // Down neighbor
        neighbors[i][2] = i - 1;      // Left neighbor
        neighbors[i][3] = i + 1;      // Right neighbor
        int x = i % L;                // Column index
        int y = i / L;                // Row index
        if (x == 0)       neighbors[i][2] = i + L - 1;   // Wrap left boundary to the last column of the same row
        if (x == L - 1)   neighbors[i][3] = i - L + 1;   // Wrap right boundary to the first column of the same row
        if (y == 0)       neighbors[i][0] = i + N - L;   // Wrap top boundary to the last row
        if (y == L - 1)   neighbors[i][1] = i - N + L;   // Wrap bottom boundary to the first row
    }
}

// ===== Game initialization =====
// Set neighbors, initialize payoff matrix, strategies, and conformity propensities; allocate history containers
void init_game(double b) {
    find_neig();                         // Compute neighbors
    // Configure Prisoner's Dilemma payoff matrix: C-C=1, C-D=0, D-C=b, D-D=0
    payoff_matrix[0][0] = 1;
    payoff_matrix[0][1] = 0;
    payoff_matrix[1][0] = b;
    payoff_matrix[1][1] = 0;
    for (int i = 0; i < N; i++) {
        strategy[i] = randi(str_num);    // Randomly initialize strategy (0 or 1)
        p_conformity[i] = p0;            // Initialize conformity propensity for each individual
    }
    // Allocate local payoff history of length T for each individual (here T=1 stores only the latest step)
    Pi_local_history.assign(N, vector<double>(T, 0));
    // Allocate global payoff history of length T
    Pi_global_history.assign(T, 0);
}

// Compute instantaneous payoff of node x by playing PD with its four neighbors and summing payoffs
double cal_payoff(int x) {
    double pay = 0;
    for (int i = 0; i < neig_num; i++) {
        int neig = neighbors[x][i];
        pay += payoff_matrix[strategy[x]][strategy[neig]];
    }
    return pay;
}

// Learn/update strategy (used to update the state; no additional intermediate counters are recorded)
void learn_strategy(int x) {
    if (randf() < p_conformity[x]) {    // If rand < conformity propensity, use conformity update
        int same = 0;
        for (int i = 0; i < neig_num; i++) {
            if (strategy[neighbors[x][i]] == strategy[x])
                same++;                 // Count neighbors with the same strategy as the focal individual
        }
        double kh = neig_num / 2.0;     // Threshold: half of the neighbors
        double prob = 1.0 / (1.0 + exp((same - kh) / K_c)); // Fermi function for conformity update
        if (randf() < prob) {
            strategy[x] = 1 - strategy[x]; // Flip strategy with the given probability
        }
    } else {                             // Otherwise use imitation update
        int neig = neighbors[x][randi(neig_num)]; // Randomly pick one neighbor
        double x_r = cal_payoff(x);      // Own payoff
        double n_r = cal_payoff(neig);   // Neighbor's payoff
        double prob = 1.0 / (1 + exp((x_r - n_r) / K_m)); // Fermi function for imitation update
        if (randf() < prob) {
            strategy[x] = strategy[neig]; // Adopt neighbor's strategy with the given probability
        }
    }
}

// Perform one Monte Carlo step: randomly select N individuals and update their strategies
void round_game(void) {
    for (int i = 0; i < N; i++) {
        int center = randi(N);
        learn_strategy(center);
    }
}

// Update payoff histories: compute local and global average payoffs and store them in circular buffers
void update_history(int t_step) {
    double sum_global = 0.0;
    for (int i = 0; i < N; i++) {
        double local_sum = cal_payoff(i);
        for (int j = 0; j < neig_num; j++)
            local_sum += cal_payoff(neighbors[i][j]);
        double local_avg = local_sum / (neig_num + 1); // Includes self; total group size = 5
        Pi_local_history[i][t_step % T] = local_avg;   // Store into the corresponding history slot
        sum_global += local_avg;
    }
    Pi_global_history[t_step % T] = sum_global / N;    // Update global average payoff history
}

// Update conformity propensities by comparing local vs. global average payoffs (no extra statistics during last MeasureLen steps)
void update_p_conformity() {
    double global_sum = accumulate(Pi_global_history.begin(), Pi_global_history.end(), 0.0);
    double global_avg = global_sum / T; // Compute global average payoff
    for (int i = 0; i < N; i++) {
        double local_sum = accumulate(Pi_local_history[i].begin(), Pi_local_history[i].end(), 0.0);
        double local_avg = local_sum / T; // Compute individual's local average payoff
        if (local_avg > theta * global_avg)
            p_conformity[i] += alpha * (1.0 - p_conformity[i]); // If above threshold, increase conformity propensity
        else
            p_conformity[i] -= alpha * p_conformity[i];         // Otherwise, decrease conformity propensity
        // Clamp p_conformity to [0, 1]
        if (p_conformity[i] < 0) p_conformity[i] = 0;
        if (p_conformity[i] > 1) p_conformity[i] = 1;
    }
}

// ===== Simplified statistics structure =====
struct Stats {
    // Keep only three means
    double mean_C;              // Mean cooperation fraction
    double mean_D;              // Mean defection fraction (= 1 - mean_C)
    double mean_P_conformity;   // Mean conformity propensity
    // And the corresponding standard deviations
    double std_C;
    double std_D;
    double std_P_conformity;
};

// ===== Statistics module: for a given (b, p0) combination, run 'loop' independent trials and return summary stats =====
// An additional parameter 'measure_len' controls the measurement window length
Stats compute_stats(double b, double theta_iter, int Round, int loop, int measure_len) {
    int measure_start = Round - measure_len; // Measurement window starts from this step

    // Accumulate cooperation fraction and conformity propensity, plus their squared sums, for standard deviations
    double sum_C = 0.0, sum_C_sq = 0.0;
    double sum_P = 0.0, sum_P_sq = 0.0;

    for (int lo = 0; lo < loop; lo++) {
        // Initialize the game
        theta = theta_iter;
        init_game(b);

        measuring = false;
        double C_temp = 0.0;
        double P_temp = 0.0;

        // Run for 'Round' steps
        for (int i = 0; i < Round; i++) {
            if (i == measure_start) {
                measuring = true;  // Enter measurement window
            }

            round_game();
            update_history(i);

            if (i >= T) {
                update_p_conformity();
            }

            // During the measurement window, record cooperation fraction and average conformity propensity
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

        // Compute measurement-window averages for trial 'lo'
        double mean_C_loop = C_temp / (double)measure_len;
        double mean_D_loop = 1.0 - mean_C_loop;
        double mean_P_loop = P_temp / (double)measure_len;

        // Print each trial result to console
        printf("  [Loop %d] b=%.2f theta=%.2f => "
               "C=%.4f D=%.4f p=%.4f\n",
               lo + 1, b, theta_iter,
               mean_C_loop, mean_D_loop, mean_P_loop
        );

        // Accumulate sums (and squared sums)
        sum_C += mean_C_loop;
        sum_C_sq += mean_C_loop * mean_C_loop;

        sum_P += mean_P_loop;
        sum_P_sq += mean_P_loop * mean_P_loop;
    }

    // Compute final means and standard deviations across all trials
    Stats s;
    s.mean_C = sum_C / loop;
    s.mean_D = 1.0 - s.mean_C;
    s.mean_P_conformity = sum_P / loop;

    s.std_C = sqrt(sum_C_sq / loop - s.mean_C * s.mean_C);
    // Since D = 1 - C, std_D = std_C
    s.std_D = s.std_C;
    s.std_P_conformity = sqrt(sum_P_sq / loop - s.mean_P_conformity * s.mean_P_conformity);

    return s;
}

// ========== Main function ==========
int main(void) {
    // Initialize RNG seed using current time
    sgenrand(time(0));
    printf("*****start*****\n");

    // Open output CSV and write header (only three means and three standard deviations)
    FILE *Fc = fopen("Figure 3.csv", "w");
    fprintf(Fc,
            "b,theta,T,alpha,p0,"
            "mean_C,mean_D,mean_p_conformity,"
            "std_C,std_D,std_p_conformity\n"
    );

    // Outer loop: scan b from 1.00 to 2.00 with step 0.01
    for (double b = 1.00; b <= 2.001; b += 0.01) {
        // Inner loop: scan theta from 0.00 to 2.00 with step 0.01
        for (double theta_iter = 0.00; theta_iter <= 2.0001; theta_iter += 0.01) {
            // Compute statistics for this parameter combination
            Stats result = compute_stats(b, theta_iter, Round, loop, MeasureLen);

            // Write the averaged (over all trials) results into CSV
            fprintf(Fc,
                    "%.2f,%.2f,%d,%.2f,%.2f,"
                    "%.6f,%.6f,%.6f,"
                    "%.6f,%.6f,%.6f\n",
                    b, theta_iter, T, alpha, p0,
                    result.mean_C, result.mean_D, result.mean_P_conformity,
                    result.std_C, result.std_D, result.std_P_conformity
            );

            // Print mean ± std for this (b, theta) combination (optional)
            printf("[Avg] b=%.2f theta=%.2f T=%d alpha=%.2f p0=%.2f => "
                   "C=%.4f±%.4f D=%.4f±%.4f p=%.4f±%.4f\n",
                   b, theta_iter, T, alpha, p0,
                   result.mean_C, result.std_C,
                   result.mean_D, result.std_D,
                   result.mean_P_conformity, result.std_P_conformity
            );
        }
    }

    fclose(Fc);
    printf("*****done*****\n");
    return 0;
}
