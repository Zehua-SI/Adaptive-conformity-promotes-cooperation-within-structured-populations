#include <iostream>
#include <fstream>
#include <vector>
#include <cmath>
#include <ctime>
#include <numeric>
#include <algorithm>          // <-- for std::find

using namespace std;

/* ===== Basic parameters ===== */
const int L = 100;
const int N = L * L;          // Number of nodes
const int str_num = 2;        // 0 = C, 1 = D
const double K_m = 0.1;       // Noise in imitation
const double K_c = 0.1;       // Noise in conformity
int    Round      = 10000;    // Total time steps
int    loop       = 500;      // Number of independent runs
int    MeasureLen = 2000;     // Measurement window length

double p0;                    // Initial conformity propensity
int    T        = 1;          // Payoff memory length
double theta    = 1.0;        // Threshold multiplier
double alpha    = 0.1;        // Update rate of conformity propensity

/* ===== BA network parameters ===== */
const int m0 = 3;             // Initial fully connected core size
const int m  = 2;             // Number of edges added for each new node

/* ===== Global variables ===== */
vector<vector<int>> neighbors;        // Adjacency list
int    strategy[N];                   // Strategies
double p_conformity[N];               // Conformity propensities
vector<vector<double>> Pi_local_history;
vector<double>         Pi_global_history;
bool   measuring = false;

/* ===== Prisoner's Dilemma payoff matrix ===== */
double payoff_matrix[str_num][str_num];

/* ===== Mersenne Twister (RNG) ===== */
#define NN_MT 624
#define MM_MT 397
#define MATRIX_A 0x9908b0dfU
#define UPPER_MASK 0x80000000U
#define LOWER_MASK 0x7fffffffU
static unsigned long mt[NN_MT];
static int mti = NN_MT + 1;

void sgenrand(unsigned long seed) {
    for (int i = 0; i < NN_MT; ++i) {
        mt[i] = seed & 0xffff0000U;
        seed  = 69069U * seed + 1;
        mt[i] |= (seed & 0xffff0000U) >> 16;
        seed  = 69069U * seed + 1;
    }
    mti = NN_MT;
}
unsigned long genrand_int() {
    unsigned long y;
    static unsigned long mag01[2] = {0x0U, MATRIX_A};
    if (mti >= NN_MT) {
        int kk;
        if (mti == NN_MT + 1) sgenrand(4357U);
        for (kk = 0; kk < NN_MT - MM_MT; ++kk) {
            y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
            mt[kk] = mt[kk + MM_MT] ^ (y >> 1) ^ mag01[y & 0x1U];
        }
        for (; kk < NN_MT - 1; ++kk) {
            y = (mt[kk] & UPPER_MASK) | (mt[kk + 1] & LOWER_MASK);
            mt[kk] = mt[kk + (MM_MT - NN_MT)] ^ (y >> 1) ^ mag01[y & 0x1U];
        }
        y = (mt[NN_MT - 1] & UPPER_MASK) | (mt[0] & LOWER_MASK);
        mt[NN_MT - 1] = mt[MM_MT - 1] ^ (y >> 1) ^ mag01[y & 0x1U];
        mti = 0;
    }
    y = mt[mti++];
    y ^= (y >> 11);
    y ^= (y << 7)  & 0x9d2c5680U;
    y ^= (y << 15) & 0xefc60000U;
    y ^= (y >> 18);
    return y;
}
inline double randf()                 { return genrand_int() * 2.3283064370807974e-10; }
inline long   randi(unsigned long M)  { return genrand_int() % M; }

/* ===== Build BA scale-free network ===== */
void build_scale_free() {
    neighbors.assign(N, {});
    vector<int> pref_list;

    /* 1) Initial fully connected core of size m0 */
    for (int i = 0; i < m0; ++i)
        for (int j = i + 1; j < m0; ++j) {
            neighbors[i].push_back(j);
            neighbors[j].push_back(i);
        }
    for (int i = 0; i < m0; ++i)
        for (int k : neighbors[i])
            pref_list.push_back(i);   // Each edge contributes its endpoints to the preference list

    /* 2) Incrementally add new nodes */
    for (int node = m0; node < N; ++node) {
        vector<int> targets;
        while ((int)targets.size() < m) {
            int cand = pref_list[randi(pref_list.size())];
            if (find(targets.begin(), targets.end(), cand) != targets.end()) continue;
            neighbors[node].push_back(cand);
            neighbors[cand].push_back(node);
            targets.push_back(cand);
        }
        for (int t : targets) {           // Update preference list
            pref_list.push_back(t);
            pref_list.push_back(node);
        }
    }
}

/* ===== Initialization ===== */
void init_game(double b) {
    build_scale_free();
    payoff_matrix[0][0] = 1.0;
    payoff_matrix[0][1] = 0.0;
    payoff_matrix[1][0] = b;
    payoff_matrix[1][1] = 0.0;

    for (int i = 0; i < N; ++i) {
        strategy[i] = randi(str_num);
        p_conformity[i] = p0;
    }
    Pi_local_history.assign(N, vector<double>(T, 0.0));
    Pi_global_history.assign(T, 0.0);
    measuring = false;
}

/* ===== Compute instantaneous payoff ===== */
double cal_payoff(int x) {
    double pay = 0;
    for (int nb : neighbors[x])
        pay += payoff_matrix[strategy[x]][strategy[nb]];
    return pay;
}

/* ===== Strategy update ===== */
void learn_strategy(int x) {
    // Node degree
    double k = neighbors[x].size();

    if (randf() < p_conformity[x]) {
        // —— Conformity branch: use fraction of same-strategy neighbors ——
        int same = 0;
        for (int nb : neighbors[x])
            if (strategy[nb] == strategy[x])
                ++same;
        // Fraction of neighbors sharing the same strategy
        double frac = double(same) / k;
        // 0.5 corresponds to half of neighbors sharing the same strategy
        double prob = 1.0 / (1.0 + exp((frac - 0.5) / K_c));
        if (randf() < prob)
            strategy[x] = 1 - strategy[x];

    } else {
        // —— Imitation branch: use average payoff ——
        int nb = neighbors[x][ randi((unsigned long)k) ];
        // Own average payoff
        double xr = cal_payoff(x)  / k;
        // Neighbor's average payoff
        double nr = cal_payoff(nb) / neighbors[nb].size();
        double prob = 1.0 / (1.0 + exp((xr - nr) / K_m));
        if (randf() < prob)
            strategy[x] = strategy[nb];
    }
}

/* ===== One evolution round ===== */
void round_game() {
    for (int i = 0; i < N; ++i)
        learn_strategy(randi(N));
}

/* ===== Update payoff history (degree-normalized version) ===== */
void update_history(int t) {
    // First compute degree-normalized payoffs: payoff[i] = cal_payoff(i) / k_i
    vector<double> payoff_norm(N, 0.0);
    for (int i = 0; i < N; ++i) {
        int k = neighbors[i].size();
        if (k > 0) {
            payoff_norm[i] = cal_payoff(i) / double(k);   // ★ Degree normalization
        } else {
            payoff_norm[i] = 0.0; // BA network theoretically has no isolated nodes; defensive coding
        }
    }

    double sum_global = 0.0;

    // Compute local and global averages based on degree-normalized payoffs
    for (int i = 0; i < N; ++i) {
        double loc = payoff_norm[i];
        for (int nb : neighbors[i]) {
            loc += payoff_norm[nb];
        }
        double local_avg = loc / double(neighbors[i].size() + 1);  // Self + neighbors

        Pi_local_history[i][t % T] = local_avg;
        sum_global += local_avg;
    }

    // Global average = average of all local averages
    Pi_global_history[t % T] = sum_global / double(N);
}

/* ===== Update conformity propensity ===== */
void update_p() {
    double gavg = accumulate(Pi_global_history.begin(), Pi_global_history.end(), 0.0) / T;
    for (int i = 0; i < N; ++i) {
        double lavg = accumulate(Pi_local_history[i].begin(), Pi_local_history[i].end(), 0.0) / T;
        if (lavg > theta * gavg) p_conformity[i] += alpha * (1 - p_conformity[i]);
        else                     p_conformity[i] -= alpha * p_conformity[i];
        p_conformity[i] = max(0.0, min(1.0, p_conformity[i]));
    }
}

/* ===== Statistics ===== */
struct Stats { double mean_C, mean_D, mean_P, std_C, std_D, std_P; };

Stats compute_stats(double b_val) {
    int start = Round - MeasureLen;
    double sumC = 0, sumC2 = 0, sumP = 0, sumP2 = 0;

    for (int lo = 0; lo < loop; ++lo) {
        init_game(b_val);
        double tmpC = 0, tmpP = 0;

        for (int t = 0; t < Round; ++t) {
            if (t == start) measuring = true;
            round_game();
            update_history(t);
            if (t >= T) update_p();

            if (measuring) {
                int Ccnt = 0; double Psum = 0;
                for (int i = 0; i < N; ++i) {
                    Ccnt += (strategy[i] == 0);
                    Psum += p_conformity[i];
                }
                tmpC += (double)Ccnt / N;
                tmpP += Psum / N;
            }
        }

        double mC = tmpC / MeasureLen;
        double mP = tmpP / MeasureLen;
        printf("  [Loop %d] b=%.2f p0=%.2f C=%.4f D=%.4f p=%.4f\n",
               lo + 1, b_val, p0, mC, 1.0 - mC, mP);

        sumC += mC;  sumC2 += mC * mC;
        sumP += mP;  sumP2 += mP * mP;
    }

    Stats s;
    s.mean_C = sumC / loop;
    s.mean_D = 1 - s.mean_C;
    s.mean_P = sumP / loop;
    s.std_C  = sqrt(sumC2 / loop - s.mean_C * s.mean_C);
    s.std_D  = s.std_C;                    // Variance of D equals that of C
    s.std_P  = sqrt(sumP2 / loop - s.mean_P * s.mean_P);
    return s;
}

/* ===== Main function ===== */
int main() {
    sgenrand(time(nullptr));

    cout << "***** start *****\n";
    FILE *Fc = fopen("Figure 9.csv", "w");
    fprintf(Fc, "b,p0,meanC,meanD,meanP,devC,devD,devP\n");

    for (double b = 1.00; b <= 1.201; b += 0.01) {
        for (double p0_val = 0.00; p0_val <= 1.001; p0_val += 0.01) {
            p0 = p0_val;                       // Set global initial conformity propensity
            Stats s = compute_stats(b);

            printf("b=%.2f p0=%.2f => meanC=%.4f meanD=%.4f meanP=%.4f\n",
                   b, p0_val, s.mean_C, s.mean_D, s.mean_P);

            fprintf(Fc, "%.2f,%.2f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                    b, p0_val, s.mean_C, s.mean_D, s.mean_P,
                    s.std_C, s.std_D, s.std_P);
        }
    }
    fclose(Fc);
    cout << "***** done *****\n";
    return 0;
}
