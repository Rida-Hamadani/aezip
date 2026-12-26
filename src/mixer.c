/* Online bit prediction. Each counter, weight and calibration cell used
   for a prediction is updated only after the bit has been decoded. */
#include "aezip.h"

enum {
  CONTEXTS = 9, INPUTS = 14, MIXERS = 4,
  SLOTS = 1 << 22, BUFFER = 1 << 24, MATCHES = 1 << 20,
  RECIPES = 6, GROUPS = 3
};

typedef struct { double score[RECIPES]; } stats;
typedef struct {
  u32 hash[CONTEXTS], base[CONTEXTS], pos, word, prev;
  u64 recent;
  u32 matches[MATCHES], match[256], start, length;
  float weights[MIXERS][2048][INPUTS], top[256][MIXERS + 1];
  u16 maps[256 + 2 * 65536][24];
  stats all, bin[32], bits[32][8];
  double score[GROUPS];
} mixer;

static mixer m;
static u32 table[CONTEXTS][SLOTS], generation;
static u8 buffer[BUFFER];
static int stretch[4096], reciprocal[1024];

static u32 * counter[CONTEXTS], * match;
static float x[INPUTS], middle[MIXERS + 1], prob[MIXERS + 1];
static float * weights[MIXERS], * top;
static u16 * cell[3];
static stats * group[GROUPS];
static double vote[RECIPES], pooled[GROUPS];

static u32 pair(u32 a, u32 b) {
  u32 h = a * 0x9e3779b1u ^ (b + 0x7f4a7c15u) * 0x85ebca77u;
  h ^= h >> 15;
  h *= 0xc2b2ae3du;
  h ^= h >> 13;
  h *= 0x27d4eb2fu;
  return h ^ (h >> 16);
}

static u32 hash_bytes(u64 a, u32 salt) {
  return pair((u32) a ^ (salt * 0x2545f491u), pair((u32) (a >> 32), salt));
}

static int squash(int d) {
  int p = (int) (4096. / (1. + exp(-d / 256.)));
  return p < 1 ? 1 : p > 4095 ? 4095 : p;
}

void mix_reset(void) {
  int d, i, j, k, n = 0;
  word_reset();
  if (!++generation) {
    memset(table, 0, sizeof table);
    generation++;
  }
  memset(&m, 0, sizeof m);
  for (d = -2047; d <= 2047; d++) {
    int p = squash(d);
    while (n <= p) stretch[n++] = d;
  }
  while (n < 4096) stretch[n++] = 2047;
  for (i = 0; i < 1024; i++) reciprocal[i] = (int) (65536. / (i + 1.5));
  for (j = 0; j < 24; j++)
    m.maps[0][j] = (u16) (16 * squash((2 * j + 1) * 4096 / 48 - 2048));
  for (i = 1; i < 256 + 2 * 65536; i++)
    memcpy(m.maps[i], m.maps[0], sizeof m.maps[i]);
  for (i = 0; i < MIXERS; i++)
    for (j = 0; j < 2048; j++) {
      for (k = 0; k < INPUTS - 2; k++) m.weights[i][j][k] = .2f;
      m.weights[i][j][13] = .45f;
    }
  for (i = 0; i < 256; i++)
    for (j = 0; j <= MIXERS; j++) m.top[i][j] = .25f;
}

/* A slot holds a 22-bit probability and a 10-bit observation count.
   Zero is the initial state, with equal probability for either bit. */
static float estimate(u32 slot) {
  return stretch[slot ? slot >> 20 : 2048] * (1.f / 256.f);
}

static void count_bit(u32 * slot, unsigned y, unsigned limit) {
  u32 n = *slot & 1023, p = *slot ? *slot >> 10 : 1u << 21;
  u32 r = reciprocal[n];
  u64 sum = (u64) p * (65536 - r) + (u64) y * ((1u << 22) - 1) * r;
  *slot = ((u32) (sum >> 16) << 10) | (n + (n < limit));
}

static float logistic(const float * w, const float * v, int n, float * p) {
  float d = 0;
  int i;
  for (i = 0; i < n; i++) d += w[i] * v[i];
  d = d < -20.f ? -20.f : d > 20.f ? 20.f : d;
  *p = 1.f / (1.f + expf(-d));
  return d;
}

/* Interpolate adjacent calibration points and train the nearer one. */
static int calibrate(u16 * map, int s, u16 ** update) {
  int frac = s & 4095;
  map += s >> 12;
  *update = map + (frac >> 11);
  return (map[0] * (4096 - frac) + map[1] * frac) >> 16;
}

static void contexts(unsigned path, int bit) {
  unsigned marker = 1u << (bit & 3), suffix = marker | (path & (marker - 1));
  int i;
  if (!bit) {
    m.hash[0] = 0x1234567u;
    for (i = 1; i <= 6; i++)
      m.hash[i] = hash_bytes(m.recent & (((u64) 1 << (8 * i)) - 1), i);
    m.hash[7] = pair(m.word + 0x77u, m.word ? 0 : (u8) m.recent + 1);
    m.hash[8] = pair(pair(m.word, m.prev), 0x88u);
  }

  /* A block covers a four-bit subtree. Slot zero carries the file number
     so a new file need not clear the entire context table. */
  for (i = 0; i < CONTEXTS; i++) {
    if (!(bit & 3)) {
      u32 * p;
      m.base[i] = pair(m.hash[i], path) & (SLOTS - 16u);
      p = table[i] + m.base[i];
      if (p[0] != generation) {
        p[0] = generation;
        memset(p + 1, 0, 15 * sizeof *p);
      }
    }
    counter[i] = &table[i][m.base[i] + suffix];
    x[i] = estimate(*counter[i]);
  }
}

/* A previous byte match votes until the decoded prefix contradicts it. */
static int match_vote(unsigned path, int bit) {
  unsigned which = bit;
  match = NULL;
  x[9] = x[10] = 0;
  if (m.length) {
    unsigned c = 256 | buffer[m.start % BUFFER];
    if ((c >> (8 - bit)) != path) m.length = 0;
    else {
      unsigned next = (c >> (7 - bit)) & 1;
      unsigned n = m.length < 15 ? m.length : 15;
      which = (2 * n + next) * 8 + bit + 8;
      match = &m.match[which - 8];
      x[9] = estimate(*match);
      x[10] = (next ? .125f : -.125f) * (m.length < 32 ? m.length : 32);
    }
  }
  return which;
}

static u32 neural(unsigned path, int bit, const double * hint) {
  int i, seen = 0, sel[MIXERS], q, s, total;
  u32 p, h, last = (u8) m.recent;
  double z = log(hint[2 * path + 1] / hint[2 * path]);
  contexts(path, bit);
  for (i = 1; i <= 6; i++) seen += *counter[i] != 0;
  sel[0] = path;
  sel[1] = match_vote(path, bit);
  sel[2] = seen * 8 + bit;
  sel[3] = last * 8 + bit;
  x[11] = 1;
  x[12] = .75f * word_predict(path);
  x[13] = .8f * (z < -9 ? -9.f : z > 9 ? 9.f : (float) z);
  for (i = 0; i < MIXERS; i++) {
    weights[i] = m.weights[i][sel[i]];
    middle[i] = logistic(weights[i], x, INPUTS, &prob[i]);
  }
  middle[MIXERS] = 1;
  top = m.top[path];
  logistic(top, middle, MIXERS + 1, &prob[MIXERS]);
  q = (int) (prob[MIXERS] * 4096.f);
  s = (stretch[q < 1 ? 1 : q > 4095 ? 4095 : q] + 2048) * 23;
  h = pair((u16) m.recent, path) & 65535;
  total = calibrate(m.maps[path], s, &cell[0])
        + calibrate(m.maps[256 + last * 256 + path], s, &cell[1])
        + calibrate(m.maps[256 + 65536 + h], s, &cell[2]);
  p = (u32) ((2.f * prob[MIXERS] + total * (1.f / 4096.f)) * .2f * 65536.f);
  return p < 16 ? 16 : p > 65520 ? 65520 : p;
}

static int level(double p) {
  double d = fabs(2 * p - 1);
  return (d > .5) + (d > .9) + (d > .99);
}

/* Score the two predictors, their mean and three interpolations in
   log odds. Track scores globally and by confidence and bit position. */
u32 mix_predict(unsigned path, int bit, u32 prior, const double * hint) {
  double a = prior / 65536., b = neural(path, bit, hint) / 65536.;
  double u = a / (1 - a), v = b / (1 - b), mid = sqrt(u * v), p = 0;
  double w[RECIPES], g[GROUPS];
  int i, j, bin = 8 * level(a) + 2 * level(b) + ((a > .5) != (b > .5));
  u32 q;

  group[0] = &m.all;
  group[1] = &m.bin[bin];
  group[2] = &m.bits[bin][bit];
  vote[0] = a;  vote[1] = b;  vote[2] = (a + b) * .5;
  vote[3] = mid / (1 + mid);
  vote[4] = 1. / (1 + 1 / sqrt(u * mid));
  vote[5] = 1. / (1 + 1 / sqrt(v * mid));
  softmax(m.score, g, GROUPS);
  for (i = 0; i < GROUPS; i++) {
    double sum = 0;
    softmax(group[i]->score, w, RECIPES);
    for (j = 0; j < RECIPES; j++) sum += vote[j] * w[j];
    pooled[i] = sum;
    p += sum * g[i];
  }
  q = (u32) (65536 * p + .5);
  return q < 1 ? 1 : q > 65535 ? 65535 : q;
}

void mix_update(unsigned y) {
  int i, j;
  float e;
  for (i = 0; i < GROUPS; i++) m.score[i] += log(y ? pooled[i] : 1 - pooled[i]);
  for (j = 0; j < RECIPES; j++) {
    double l = log(y ? vote[j] : 1 - vote[j]);
    for (i = 0; i < GROUPS; i++) group[i]->score[j] += l;
  }
  for (i = 0; i < CONTEXTS; i++) count_bit(counter[i], y, i ? 255 : 1023);
  if (match) count_bit(match, y, 1023);
  for (i = 0; i < MIXERS; i++) {
    e = ((float) y - prob[i]) * .02f;
    for (j = 0; j < INPUTS; j++) weights[i][j] += e * x[j];
  }
  e = ((float) y - prob[MIXERS]) * .003f;
  for (i = 0; i <= MIXERS; i++) top[i] += e * middle[i];
  for (i = 0; i < 3; i++) *cell[i] = (u16) ((127u * *cell[i] + 65662u * y) >> 7);
}

void mix_byte(u8 c) {
  unsigned lower = c >= 'A' && c <= 'Z' ? c + 32 : c;
  word_update(c);
  buffer[m.pos++ % BUFFER] = c;
  m.recent = (m.recent << 8) | c;
  if ((lower >= 'a' && lower <= 'z') || (c == '\'' && m.word))
    m.word = pair(m.word + 1, lower);
  else if (m.word) {
    m.prev = m.word;
    m.word = 0;
  }

  if (m.length) {
    if (buffer[m.start % BUFFER] != c) m.length = 0;
    else {
      m.start++;
      if (m.length < 65535) m.length++;
    }
  }
  if (m.pos >= 6) {
    unsigned h = hash_bytes(m.recent & UINT64_C(0xffffffffffff), 99);
    u32 * entry = &m.matches[h % MATCHES], p = *entry;
    if (!m.length && p) {
      unsigned n = 0;
      while (n < 64 && n < p &&
             buffer[(p - 1 - n) % BUFFER] == buffer[(m.pos - 1 - n) % BUFFER]) n++;
      if (n >= 6) { m.length = n;  m.start = p; }
    }
    *entry = m.pos;
  }
}
