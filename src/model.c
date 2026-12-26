/* Frozen book model and its mixture with PPMd. */
#include "aezip.h"

typedef struct {
  u8 parent[3], letter, support, code[LATENT / 2];
} row;

typedef struct {
  u32 first, back;
  u8 degree, depth, ready;
} link;

static row * rows;
static link * links;
static u8 (*cache)[LETTERS];
static unsigned state;
static int table;
static float base[LETTERS], expand[(LATENT + 1) * HIDDEN];
static float readout[(HIDDEN + 1) * LETTERS], skip[LATENT * LETTERS];
static double prob[256], inv[LETTERS];
static u64 choose[LETTERS + 1][11];

/* Children occupy a contiguous range in letter order. A missing edge
   drops the oldest part of the context and retries the same byte. */
static unsigned follow(unsigned s, unsigned x) {
  for (;;) {
    unsigned l = links[s].first, end = l + links[s].degree, h = end;
    while (l < h) {
      unsigned m = (l + h) / 2;
      if (rows[m].letter < x) l = m + 1;
      else h = m;
    }
    if (l < end && rows[l].letter == x) return l;
    if (!s) return 0;
    s = links[s].back;
  }
}

static unsigned parent(unsigned i) {
  const u8 * p = rows[i].parent;
  return p[0] | p[1] << 8 | p[2] << 16;
}

/* Model layout: unigram frequencies, decoder matrices, then 16-byte
   rows in breadth-first order. The table control omits the matrices. */
int book_load(const char * path, int kind) {
  FILE * f;
  unsigned i, j, n;
  long end, bytes;
  if (kind != BOOK && kind != TABLE) return 0;
  if (rows) return table == (kind == TABLE);
  table = kind == TABLE;
  f = fopen(path, "rb");
  if (!f) { perror(path); return 0; }
  fseek(f, 0, SEEK_END);
  end = ftell(f);
  rewind(f);
  if (!fread(base, sizeof base, 1, f)) goto bad;
  if (!table && !(fread(expand, sizeof expand, 1, f) &&
                  fread(readout, sizeof readout, 1, f) &&
                  fread(skip, sizeof skip, 1, f))) goto bad;
  bytes = end - ftell(f);
  if (bytes <= 0 || bytes % sizeof(row) || bytes > (1L << 28)) goto bad;
  n = bytes / sizeof(row);
  rows = malloc(bytes);
  links = calloc(n, sizeof *links);
  cache = malloc(n * sizeof *cache);
  if (!rows || !links || !cache || fread(rows, sizeof *rows, n, f) != n) goto bad;
  fclose(f);

  /* Index the child ranges before following any suffix links. */
  for (i = 1; i < n; i++) {
    unsigned p = parent(i);
    if (p >= i || p < parent(i - 1) || rows[i].letter >= LETTERS) return 0;
    if (!links[p].degree++) links[p].first = i;
    else if (rows[i - 1].letter >= rows[i].letter) return 0;
    links[i].depth = links[p].depth + 1;
  }
  /* To find the longest proper suffix, extend the parent's suffix by
     the last character. The parent's link is already known. */
  for (i = 1; i < n; i++) {
    unsigned p = parent(i);
    links[i].back = p ? follow(links[p].back, rows[i].letter) : 0;
    if (links[i].back >= i) return 0;
  }
  for (i = 0; i < LETTERS; i++) inv[i] = 1. / sqrt(sqrt((double) base[i]));
  for (i = 0; i < 256; i++) prob[i] = exp(-(double) i / 16.);
  if (table) {
    for (i = 0; i <= LETTERS; i++) {
      choose[i][0] = 1;
      if (i) for (j = 1; j <= 10; j++)
        choose[i][j] = choose[i - 1][j - 1] + choose[i - 1][j];
    }
  }
  return 1;
bad:
  fclose(f);
  return 0;
}

void book_free(void) {
  free(rows);  free(links);  free(cache);
}

static int nibble(const u8 * code, int i) {
  return code[i / 2] >> (4 * (i & 1)) & 15;
}

/* The first 44 bits rank a set of ten character IDs. The other 44
   encode their log masses and the mass left for all other characters. */
static void top_ten(const u8 * code, float * y) {
  double mass[LETTERS], sum = 0, scale;
  int i, j = LETTERS, id[10];
  u64 rank = 0;
  for (i = 0; i < LETTERS; i++) mass[i] = base[i];
  for (i = 10; i >= 0; i--) rank = 16 * rank + nibble(code, i);
  for (i = 10; i > 0; i--) {
    do j--; while (choose[j][i] > rank);
    rank -= choose[j][i];
    id[i - 1] = j;
    mass[j] = 0;
  }
  for (i = 0; i < LETTERS; i++) sum += mass[i];
  scale = exp2(-.75 * nibble(code, 21)) / sum;
  for (i = 0; i < LETTERS; i++) mass[i] *= scale;
  for (i = 0; i < 10; i++) mass[id[i]] = exp2(-.75 * nibble(code, i + 11));
  for (i = 0; i < LETTERS; i++) y[i] = (float) log(mass[i] + 1e-12);
}

static void linear(float * y, const float * x, const float * w, int n, int d) {
  int i, j;
  memcpy(y, w + n * d, d * sizeof *y);
  for (i = 0; i < n; i++)
    for (j = 0; j < d; j++) y[j] += x[i] * w[i * d + j];
}

/* Map the code back to [-1, 1]. The linear shortcut adds to the
   hidden layer's prediction before converting logits to probabilities. */
static void reconstruct(const u8 * code, float * y) {
  float z[LATENT], h[HIDDEN];
  int i, j;
  for (i = 0; i < LATENT; i++) z[i] = nibble(code, i) / 7.5f - 1;
  linear(h, z, expand, LATENT, HIDDEN);
  for (i = 0; i < HIDDEN; i++) if (h[i] < 0) h[i] = 0;
  linear(y, h, readout, HIDDEN, LETTERS);
  for (i = 0; i < LATENT; i++)
    for (j = 0; j < LETTERS; j++) y[j] += z[i] * skip[i * LETTERS + j];
}

/* Cache relative costs in sixteenths of a nat. Only the first visit to
   a context runs the neural decoder. */
static const u8 * distribution(unsigned s) {
  if (!links[s].ready) {
    float y[LETTERS], peak;
    int i;
    if (table) top_ten(rows[s].code, y);
    else reconstruct(rows[s].code, y);
    peak = y[0];
    for (i = 1; i < LETTERS; i++) if (y[i] > peak) peak = y[i];
    for (i = 0; i < LETTERS; i++) {
      double cost = (peak - y[i]) * 16. + .5;
      cache[s][i] = cost < 255 ? (u8) cost : 255;
    }
    links[s].ready = 1;
  }
  return cache[s];
}

enum { EXPERTS = 8, AREAS = 30, GROUPS = 3 };
typedef struct { double score[EXPERTS]; } belief;
typedef struct {
  belief all, coarse[AREAS], fine[AREAS][6];
  double score[GROUPS];
} selector;

static selector sel;
static belief * cell[GROUPS];
static double weight[GROUPS][EXPERTS], sum[EXPERTS], mass[LETTERS][EXPERTS];

void book_reset(void) {
  state = 0;
  memset(&sel, 0, sizeof sel);
}

static unsigned symbol(unsigned i) { return i ? i + 31 : 10; }

/* Sum a tree of byte masses for the online mixer's bit prediction.
   Reserve 0.1% for a uniform background so neither branch is empty. */
static void book_hint(double * tree, const u8 * cost) {
  double total = 0;
  int i;
  for (i = 0; i < LETTERS; i++) total += prob[cost[i]];
  for (i = 0; i < 256; i++) tree[256 + i] = .001 / 256;
  for (i = 0; i < LETTERS; i++) tree[256 + symbol(i)] += .999 * prob[cost[i]] / total;
  for (i = 255; i; i--) tree[i] = tree[2 * i] + tree[2 * i + 1];
}

/* Compare PPMd, the book distribution, geometric mixtures and corrections
   relative to unigram frequencies. Keep PPMd's mass outside the alphabet. */
void book_predict(double * q, double * hint) {
  const u8 * cost = distribution(state);
  double total = 0, peak = 0, group[GROUPS], w[EXPERTS] = {0};
  int j, k, g, likely = 0, depth = links[state].depth, area, fine;
  if (hint) book_hint(hint, cost);
  memset(sum, 0, sizeof sum);
  for (j = 0; j < LETTERS; j++) {
    double a = q[symbol(j)], p = prob[cost[j]], * r = mass[j];
    double x = sqrt(a), y = sqrt(p), u = sqrt(x), v = sqrt(y), rel = v * inv[j];
    total += a;
    if (a > peak) { peak = a;  likely = j; }
    r[0] = a;  r[1] = p;
    r[2] = x * u * v;  r[3] = x * y;  r[4] = u * v * y;
    r[5] = a * v;  r[6] = a * rel;  r[7] = a * rel * rel;
    for (k = 0; k < EXPERTS; k++) sum[k] += r[k];
  }

  /* Track performance globally, by history length and PPM confidence,
     and by agreement between PPM and the book model. */
  area = 6 * ((depth >= 3) + (depth >= 5) + (depth >= 7) + (depth >= 10))
       + (peak > .25) + (peak > .5) + (peak > .75) + (peak > .94) + (peak > .99);
  fine = 2 * ((cost[likely] > 0) + (cost[likely] > 48)) + (rows[state].support >= 64);
  cell[0] = &sel.all;
  cell[1] = &sel.coarse[area];
  cell[2] = &sel.fine[area][fine];
  softmax(sel.score, group, GROUPS);
  for (g = 0; g < GROUPS; g++) {
    softmax(cell[g]->score, weight[g], EXPERTS);
    for (k = 0; k < EXPERTS; k++) w[k] += group[g] * weight[g][k];
  }
  for (k = 0; k < EXPERTS; k++) w[k] *= total / sum[k];
  for (j = 0; j < LETTERS; j++) {
    double p = 0;
    for (k = 0; k < EXPERTS; k++) p += w[k] * mass[j][k];
    q[symbol(j)] = p;
  }
}

void book_update(unsigned x) {
  double p[EXPERTS], gain[EXPERTS];
  int g, k;
  state = follow(state, key_byte(x));
  if (x != 10 && !bucket(x)) return;
  for (k = 0; k < EXPERTS; k++) {
    p[k] = mass[bucket(x)][k] / sum[k];
    gain[k] = log(p[k]);
  }
  for (g = 0; g < GROUPS; g++) {
    double likelihood = 0;
    for (k = 0; k < EXPERTS; k++) {
      likelihood += weight[g][k] * p[k];
      cell[g]->score[k] += gain[k];
    }
    sel.score[g] += log(likelihood);
  }
}
