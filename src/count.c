/* Select frequent contexts on a sample, then count their continuations
   over the whole corpus. Python supplies the book boundaries and arrays. */
#include "aezip.h"

typedef struct { u8 bytes[SPAN]; } key;
typedef struct { u32 end, depth, count; } prefix;
typedef u32 transitions[LETTERS];
typedef u64 histogram[LETTERS];

static int lexical(const void * a, const void * b) {
  return memcmp(a, b, sizeof(key));
}

/* At a fixed depth, sorting by end position gives lexical order. */
static int breadth(const void * a, const void * b) {
  const prefix * x = a, * y = b;
  if (x->depth != y->depth) return (int) x->depth - (int) y->depth;
  return (x->end > y->end) - (x->end < y->end);
}

static int worse(prefix x, prefix y) {
  if (x.count != y.count) return x.count < y.count;
  return breadth(&x, &y) > 0;
}

/* The weakest retained prefix sits at the root of the heap. Shorter
   prefixes win ties so every retained context has a retained parent. */
static void keep(prefix * p, unsigned * n, unsigned cap, prefix x) {
  unsigned i = 0;
  if (*n < cap) {
    i = (*n)++;
    while (i && worse(x, p[(i - 1) / 2])) {
      p[i] = p[(i - 1) / 2];
      i = (i - 1) / 2;
    }
  } else {
    if (!worse(p[0], x)) return;
    while (2 * i + 1 < cap) {
      unsigned j = 2 * i + 1;
      if (j + 1 < cap && worse(p[j + 1], p[j])) j++;
      if (!worse(p[j], x)) break;
      p[i] = p[j];
      i = j;
    }
  }
  p[i] = x;
}

static unsigned vocabulary(key * keys, unsigned len, unsigned cutoff,
                           unsigned cap, u32 * edges) {
  prefix * p = malloc(cap * sizeof *p);
  unsigned start[SPAN + 1] = {0}, n = 0, parent = 0, i, d;
  qsort(keys, len, sizeof *keys, lexical);
  for (i = 1; i <= len; i++) {
    unsigned common = 0;
    if (i < len)
      while (common < SPAN &&
             keys[i - 1].bytes[common] == keys[i].bytes[common]) common++;

    /* Close the run for each prefix that ends at this boundary. */
    for (d = common + 1; d <= SPAN; d++) {
      if (i - start[d] >= cutoff)
        keep(p, &n, cap, (prefix) { i - 1, d, i - start[d] });
      start[d] = i;
    }
  }

  /* Breadth-first numbering puts siblings together. Store the parent
     in the low 24 bits and the last character in the high byte. */
  qsort(p, n, sizeof *p, breadth);
  for (i = 0; i < n; i++) {
    const u8 * s = keys[p[i].end].bytes;
    d = p[i].depth;
    if (d > 1)
      while (p[parent].depth != d - 1 ||
             memcmp(keys[p[parent].end].bytes, s, d - 1)) parent++;
    edges[i + 1] = (d == 1 ? 0 : parent + 1) | ((u32) s[d - 1] << 24);
  }
  free(p);
  return n + 1;
}

/* Interleave independent slices to hide memory latency. The preceding
   SPAN bytes reconstruct the exact initial state of each slice. */
static void count_book(const u8 * text, sz size, transitions * next, histogram * freq) {
  enum { LANES = 16 };
  sz width = size / LANES, i;
  unsigned k, state[LANES] = {0}, s;
  for (k = 1; k < LANES; k++) {
    sz pos = k * width;
    for (i = pos > SPAN ? pos - SPAN : 0; i < pos; i++)
      state[k] = next[state[k]][key_byte(text[i])];
  }
  for (i = 0; i < width; i++)
    for (k = 0; k < LANES; k++) {
      unsigned x = text[k * width + i];
      freq[state[k]][bucket(x)]++;
      state[k] = next[state[k]][key_byte(x)];
    }
  s = state[LANES - 1];
  for (i = width * LANES; i < size; i++) {
    freq[s][bucket(text[i])]++;
    s = next[s][key_byte(text[i])];
  }
}

unsigned count(const u8 * text, const u64 * pos, unsigned books, unsigned limit,
               unsigned stride, unsigned cutoff, u32 * edges, histogram * freq) {
  key * keys = malloc((pos[books] / stride + 1) * sizeof *keys);
  u64 seed = 929;
  u32 * back;
  transitions * next;
  unsigned n, i, j, used = 0;

  /* Sample one 16-byte history per stride without crossing a boundary. */
  for (i = 0; i < books; i++) {
    sz at;
    for (at = pos[i]; at + stride + SPAN <= pos[i + 1]; at += stride) {
      const u8 * s;
      seed ^= seed << 13;
      seed ^= seed >> 7;
      seed ^= seed << 17;
      s = text + at + seed % stride;
      for (j = 0; j < SPAN; j++) keys[used].bytes[j] = key_byte(s[j]);
      used++;
    }
  }
  n = vocabulary(keys, used, cutoff, limit - 1, edges);
  free(keys);

  /* Fill missing transitions from the longest proper suffix. */
  next = calloc(n, sizeof *next);
  back = calloc(n, sizeof *back);
  for (i = 1; i < n; i++) next[edges[i] & 0xffffff][edges[i] >> 24] = i;
  for (i = 1; i < n; i++) {
    unsigned p = edges[i] & 0xffffff;
    back[i] = p ? next[back[p]][edges[i] >> 24] : 0;
    for (j = 0; j < LETTERS; j++)
      if (!next[i][j]) next[i][j] = next[back[i]][j];
  }

  /* Count only the longest match. Propagate its counts to all shorter
     suffixes in one reverse pass. */
  for (i = 0; i < books; i++)
    count_book(text + pos[i], pos[i + 1] - pos[i], next, freq);
  for (i = n - 1; i; i--)
    for (j = 0; j < LETTERS; j++) freq[back[i]][j] += freq[i][j];
  free(next);
  free(back);
  return n;
}
