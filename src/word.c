/* Learn a word from earlier words which followed the same predecessor.
   The encoder sums their embeddings. The decoder spells one omitted
   word, one bit at a time, given the sum and the prefix so far. */
#include "aezip.h"

enum {
  DIM = 64, MAX_WORD = 32, WINDOW = 96, ROWS = 1 << 17,
  NODES = 1 << 18, HISTORY = 1 << 19, BUCKETS = 1 << 20
};

typedef struct {
  u8 text[MAX_WORD];
  u32 len, key, id;
  u64 prev;
} token;

static float emb[ROWS][DIM], dec[NODES][DIM], z[DIM];
static float in_sq[ROWS], out_sq[NODES];
static u32 count[NODES][2], start[ROWS], prefix, word, seed;
static u8 in_use[ROWS], out_use[NODES];
static token ring[HISTORY], cur;
static u64 head[BUCKETS], clock_id;
static int bag[WINDOW + 1], size, in_word;

static u32 hash(u32 x) {
  x ^= x >> 16;
  x *= 0x7feb352du;
  x ^= x >> 15;
  x *= 0x846ca68bu;
  return x ^ (x >> 16);
}

static u32 draw(u32 * s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}

void word_reset(void) {
  int i, j;
  /* Save a seed per row so each file can initialize only the rows it uses. */
  if (!start[0]) {
    u32 s = hash(1u ^ 0x9e3779b9u) | 1;
    for (i = 0; i < ROWS; i++) {
      start[i] = s;
      for (j = 0; j < DIM; j++) draw(&s);
    }
  }
  memset(in_use, 0, sizeof in_use);
  memset(out_use, 0, sizeof out_use);
  memset(head, 0, sizeof head);
  memset(z, 0, sizeof z);
  memset(&cur, 0, sizeof cur);
  seed = hash(1) | 1;
  clock_id = prefix = word = size = in_word = 0;
}

static void add(float * dst, const float * src, float scale) {
  int i;
  for (i = 0; i < DIM; i++) dst[i] += scale * src[i];
}

/* Both sides must sum in the same order. */
static float dot(const float * u, const float * v) {
  float lane[16] = {0}, d = 0;
  int i, j;
  for (i = 0; i < DIM; i += 16)
    for (j = 0; j < 16; j++) lane[j] += u[i + j] * v[i + j];
  for (i = 0; i < 16; i++) d += lane[i];
  return d;
}

/* A negative mask includes every word, including repetitions. */
static float encode(int mask) {
  int i, n = size - (mask >= 0);
  float scale = 1.f / sqrtf((float) (n ? n : 1));
  memset(z, 0, sizeof z);
  for (i = 0; i < size; i++)
    if (i != mask) add(z, emb[ring[bag[i]].id], scale);
  for (i = 0; i < DIM; i++) {
    float x = z[i];
    x /= sqrtf(1.f + x * x);
    z[i] = roundf(8.f * x) / 8.f;
  }
  return scale;
}

static unsigned branch(u32 h, unsigned path) {
  return hash(h + 0x9e3779b9u * path) % NODES;
}

float word_predict(unsigned path) {
  unsigned j = branch(prefix, path);
  float d = out_use[j] ? dot(dec[j], z) : 0;
  return d < -9.f ? -9.f : d > 9.f ? 9.f : d;
}

static void reconstruct(int mask) {
  const token * t = &ring[bag[mask]];
  float scale = encode(mask), grad[DIM] = {0}, sq, clip, step;
  u32 h = 0, i;
  int k, b;

  /* Counts give the spelling prior. Only the neural correction goes
     into the bit mixer, which already has its own character counts. */
  for (i = 0; i < t->len; i++) {
    unsigned c = 256 | t->text[i];
    for (b = 7; b >= 0; b--) {
      unsigned j = branch(h, c >> (b + 1));
      float odds, p, err, q;
      if (!out_use[j]) {
        out_use[j] = 1;
        count[j][0] = count[j][1] = 0;
        out_sq[j] = 0;
        memset(dec[j], 0, sizeof dec[j]);
      }
      odds = (count[j][0] + .5f) / (count[j][1] + .5f);
      p = 1.f / (1.f + odds * expf(-dot(dec[j], z)));
      err = (float) ((c >> b) & 1) - p;
      add(grad, dec[j], err);
      q = out_sq[j] + err * err;
      out_sq[j] = q > 50000.f ? 50000.f : q;
      add(dec[j], z, .3f * err / sqrtf(1.f + 5.f * out_sq[j]));
    }
    h = h * 263 + t->text[i];
  }

  /* Pass the gradient through rounding. For y = x / sqrt(1 + x * x),
     the derivative is (1 - y * y)^(3/2). Clip before updating embeddings. */
  for (k = 0; k < DIM; k++) {
    float r = 1.f - z[k] * z[k];
    grad[k] *= r * sqrtf(r);
  }
  sq = dot(grad, grad);
  clip = 2.f / sqrtf(sq + 1e-9f);
  step = scale * .3f * (clip < 1.f ? clip : 1.f);
  for (k = 0; k < size; k++) if (k != mask) {
    unsigned j = ring[bag[k]].id;
    float q = in_sq[j] + sq * scale * scale;
    in_sq[j] = q > 50000.f ? 50000.f : q;
    add(emb[j], grad, step / sqrtf(1.f + .2f * in_sq[j]));
  }
}

static void learn_word(void) {
  unsigned id = cur.id = hash(prefix) % ROWS, i;
  u64 * prev = &head[cur.key % BUCKETS], at;
  u32 h = 0;
  int slot, b;
  if (!in_use[id]) {
    u32 s = start[id];
    for (i = 0; i < DIM; i++)
      emb[id][i] = ((int) (draw(&s) >> 8) - 8388608) * (.17f / 8388608);
    in_sq[id] = 0;
    in_use[id] = 1;
  }

  /* The ring can only overwrite the oldest word in the current bag.
     Train once on the new word and once on a randomly chosen member. */
  cur.prev = *prev;
  *prev = ++clock_id;
  slot = clock_id % HISTORY;
  ring[slot] = cur;
  if (size && bag[size - 1] == slot) size--;
  bag[size++] = slot;
  reconstruct(size - 1);
  reconstruct(draw(&seed) % size);

  for (i = 0; i < cur.len; i++) {
    unsigned c = 256 | cur.text[i];
    for (b = 7; b >= 0; b--) {
      u32 * n = count[branch(h, c >> (b + 1))];
      if (++n[(c >> b) & 1] == 65536) {
        n[0] = (n[0] + 1) / 2;
        n[1] = (n[1] + 1) / 2;
      }
    }
    h = h * 263 + cur.text[i];
  }

  /* Follow the previous occurrences of this word, newest first. */
  cur.key = hash(word);
  cur.len = prefix = word = size = in_word = 0;
  at = head[cur.key % BUCKETS];
  while (at && clock_id - at < HISTORY && size < WINDOW) {
    const token * t = &ring[at % HISTORY];
    if (t->key == cur.key) bag[size++] = at % HISTORY;
    at = t->prev;
  }
  encode(-1);
}

void word_update(u8 c) {
  int letter = (unsigned) ((c | 32) - 'a') < 26 || c >= 128;
  /* Keep the spelling and its trailing separator. Fold case only
     when looking up earlier followers of the preceding word. */
  cur.text[cur.len++] = c;
  prefix = prefix * 263 + c;
  if (letter) {
    in_word = 1;
    word = word * 263 + (c >= 'A' && c <= 'Z' ? c + 32 : c);
  }
  if ((!letter && in_word) || cur.len == MAX_WORD) learn_word();
}
