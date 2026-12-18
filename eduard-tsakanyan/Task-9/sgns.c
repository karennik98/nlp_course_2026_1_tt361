/* Eduard Tsakanyan, TT361
   Skip-gram with negative sampling (300 dimensions, window 5, 15 negatives).
   Small native training loop used when Gensim is unavailable. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

#define D 300
#define WINDOW 5
#define NEG 15
#define EPOCHS 20
#define TABLE 1000000

static uint64_t rng = 42;
static uint32_t rnd(void) {
    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
    return (uint32_t)(rng >> 16);
}
static float uniform(void) { return (rnd() + 0.5) / 4294967296.0; }

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "Usage: sgns corpus.bin vectors.bin\n"); return 1; }
    FILE *input = fopen(argv[1], "rb");
    if (!input) return 2;
    uint32_t vocab, length;
    if (fread(&vocab, 4, 1, input) != 1 || fread(&length, 4, 1, input) != 1) return 2;
    uint32_t *counts = malloc((size_t)vocab * 4);
    int32_t *words = malloc((size_t)length * 4);
    if (fread(counts, 4, vocab, input) != vocab || fread(words, 4, length, input) != length) return 2;
    fclose(input);
    float *W = malloc((size_t)vocab * D * sizeof(float));
    float *C = calloc((size_t)vocab * D, sizeof(float));
    float *keep = malloc((size_t)vocab * sizeof(float));
    int *table = malloc(TABLE * sizeof(int));
    int *sentence = malloc((size_t)length * sizeof(int));
    if (!W || !C || !keep || !table || !sentence) return 3;
    for (size_t i = 0; i < (size_t)vocab*D; i++) W[i] = (uniform() - 0.5f) / D;
    double sum = 0, tokens = 0;
    for (unsigned i = 0; i < vocab; i++) { sum += pow(counts[i], .75); tokens += counts[i]; }
    /* Frequent-word subsampling; keeps rare and informative words. */
    for (unsigned i = 0; i < vocab; i++) {
        double f = counts[i] / tokens;
        double p = (sqrt(f / .0001) + 1) * .0001 / f;
        keep[i] = (float)(p < 1 ? p : 1);
    }
    unsigned word = 0;
    double cumulative = pow(counts[0], .75) / sum;
    for (int i = 0; i < TABLE; i++) {
        while ((double)i/TABLE > cumulative && word+1 < vocab)
            cumulative += pow(counts[++word], .75) / sum;
        table[i] = (int)word;
    }
    for (int epoch = 0; epoch < EPOCHS; epoch++) {
        uint64_t pairs = 0;
        float lr = .025f * (1.0f - (float)epoch / EPOCHS);
        if (lr < .0001f) lr = .0001f;
        unsigned begin = 0;
        while (begin < length) {
            int n = 0;
            while (begin < length && words[begin] >= 0) {
                int w = words[begin++];
                if (uniform() < keep[w]) sentence[n++] = w;
            }
            begin++;
            for (int i = 0; i < n; i++) {
                float *a = W + (size_t)sentence[i] * D;
                int radius = 1 + rnd() % WINDOW;
                int left = i - radius > 0 ? i - radius : 0;
                int right = i + radius + 1 < n ? i + radius + 1 : n;
                for (int j = left; j < right; j++) {
                    if (i == j) continue;
                    int positive = sentence[j];
                    float grad[D] = {0};
                    for (int sample = 0; sample <= NEG; sample++) {
                        int target = sample == 0 ? positive : table[rnd() % TABLE];
                        while (sample && target == positive) target = table[rnd() % TABLE];
                        float *b = C + (size_t)target * D;
                        float dot = 0;
                        for (int k = 0; k < D; k++) dot += a[k] * b[k];
                        float sigmoid = dot > 8 ? 0.99966465f : dot < -8 ? 0.00033535f : 1.0f/(1.0f + expf(-dot));
                        float g = lr * ((sample == 0 ? 1.0f : 0.0f) - sigmoid);
                        for (int k = 0; k < D; k++) {
                            grad[k] += g * b[k];
                            b[k] += g * a[k];
                        }
                    }
                    for (int k = 0; k < D; k++) a[k] += grad[k];
                    pairs++;
                }
            }
        }
        printf("Epoch %d/%d: %llu positive pairs\n", epoch+1, EPOCHS, (unsigned long long)pairs);
        fflush(stdout);
    }
    FILE *out = fopen(argv[2], "wb");
    if (!out) return 4;
    fwrite(W, sizeof(float), (size_t)vocab * D, out);
    fclose(out);
    free(words); free(counts); free(keep); free(table); free(sentence); free(W); free(C);
    return 0;
}
