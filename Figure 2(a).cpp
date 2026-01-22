#include <iostream>
#include <fstream>
#include <cstdlib>
#include <cstdio>
#include <cmath>
#include <ctime>

using namespace std;
#define L 100
#define N L*L
#define RANDOMIZE   3145215
#define str_num  2
#define neig_num  4

int neighbors[N][neig_num], strategy[N], is_conformist[N];
double payoff_matrix[str_num][str_num];

double b;
double K = 0.1; // Fermi update noise
double rho = 0.5; // Fraction of conformists (modifiable)

/*********************** RNG module ***************************/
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
        seed = 69069 * seed + 1;
        mt[i] |= (seed & 0xffff0000) >> 16;
        seed = 69069 * seed + 1;
    }
    mti = NN;
}
double genrand() {
    unsigned long y;
    static unsigned long mag01[2] = { 0x0, MATRIX_A };
    if (mti >= NN) {
        int kk;
        if (mti == NN + 1) sgenrand(4357);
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
double randf() { return ((double)genrand() * 2.3283064370807974e-10); }
long randi(unsigned long LIM) { return ((unsigned long)genrand() % LIM); }
/**********************************************************/

void find_neig(void) {
    for (int i = 0; i < N; i++) {
        neighbors[i][0] = i - L;
        neighbors[i][1] = i + L;
        neighbors[i][2] = i - 1;
        neighbors[i][3] = i + 1;
        int x = i % L;
        int y = i / L;
        if (x == 0) neighbors[i][2] = i + L - 1;
        if (x == L - 1) neighbors[i][3] = i - L + 1;
        if (y == 0) neighbors[i][0] = i + N - L;
        if (y == L - 1) neighbors[i][1] = i - N + L;
    }
}

void init_game(double b) {
    find_neig();
    payoff_matrix[0][0] = 1;
    payoff_matrix[0][1] = 0;
    payoff_matrix[1][0] = b;
    payoff_matrix[1][1] = 0;

    for (int i = 0; i < N; i++) {
        strategy[i] = randi(str_num);
        is_conformist[i] = (randf() < rho) ? 1 : 0; // Conformist or imitator
    }
}

double cal_payoff(int x) {
    double pay = 0;
    for (int i = 0; i < neig_num; i++) {
        int neig = neighbors[x][i];
        pay += payoff_matrix[strategy[x]][strategy[neig]];
    }
    return pay;
}

void learn_strategy(int x) {
    if (is_conformist[x]) {
        // Conformists use the Fermi-conformity rule from the paper
        int same = 0;
        for (int i = 0; i < neig_num; i++) {
            if (strategy[neighbors[x][i]] == strategy[x])
                same++;                  // Count neighbors with the same strategy
        }
        double kh = neig_num / 2.0;      // Threshold: half of the neighbors
        double prob = 1.0 / (1.0 + exp((same - kh) / K)); // Fermi function for flipping probability
        if (randf() < prob) {
            strategy[x] = 1 - strategy[x]; // Flip current strategy with given probability
        }
    } else {
        // Imitators use the standard Fermi imitation update
        int neig = neighbors[x][randi(neig_num)]; // Randomly pick a neighbor
        double x_r = cal_payoff(x);               // Own payoff
        double n_r = cal_payoff(neig);            // Neighbor's payoff
        double prob = 1.0 / (1.0 + exp((x_r - n_r) / K)); // Fermi function for imitation probability
        if (randf() < prob) {
            strategy[x] = strategy[neig];         // Adopt neighbor's strategy with given probability
        }
    }
}

void round_game(void) {
    for (int i = 0; i < N; i++) {
        int center = randi(N);
        learn_strategy(center);
    }
}

double data_out[3];
void cal_data() {
    int C = 0, D = 0;
    int nn = N;
    for (int i = 0; i < N; i++) {
        if (strategy[i] == 0) C++;
        else if (strategy[i] == 1) D++;
    }
    data_out[0] = (double)C / nn;
    data_out[1] = (double)D / nn;
}

#define loop 100
double record_loop[loop][4];
double mean_temp_C, mean_temp_D, dev_temp_C, dev_temp_D;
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

    FILE *Fc = fopen("Figure 2(a).csv", "w");

    for (b = 1.00; b <= 2.01; b += 0.01) {
        for (int lo = 0; lo < loop; lo++) {
            init_game(b);
            double C_temp = 0, D_temp = 0;
            for (int i = 0; i < Round; i++) {
                round_game();
                cal_data();
                if (i >= Round - 2000) {
                    C_temp += data_out[0];
                    D_temp += data_out[1];
                }
            }
            record_loop[lo][0] = C_temp / 2000;
            record_loop[lo][1] = D_temp / 2000;
            printf("b = %.2f\tC = %.4f\tD = %.4f\n", b, C_temp/2000, D_temp/2000);
        }
        cal_dev();
        fprintf(Fc, "%f,%f,%f,%f,%f\n", b, mean_temp_C, mean_temp_D, dev_temp_C, dev_temp_D);
    }

    fclose(Fc);
    printf("*****done*****\n");
    return 0;
}
