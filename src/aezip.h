#ifndef AEZIP_H
#define AEZIP_H

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef size_t sz;

enum { LETTERS = 96, SPAN = 16, LATENT = 22, HIDDEN = 64 };
enum { LOCAL, BOOK, TABLE };

/* Bin zero represents line feed. Nonprintable and non-ASCII bytes also
   count here during training. PPMd handles them separately when coding. */
static inline unsigned bucket(unsigned x) {
  return x >= 32 && x <= 126 ? x - 31 : 0;
}

/* Only the lookup key folds case, digits and whitespace. */
static inline unsigned key_byte(unsigned x) {
  if (x >= 'A' && x <= 'Z') x += 'a' - 'A';
  if (x >= '0' && x <= '9') x = '0';
  return x >= 32 && x <= 126 ? x - 31 : 1;
}

static inline void softmax(const double * s, double * p, int n) {
  int i;
  double peak = s[0], sum = 0;
  for (i = 1; i < n; i++) if (s[i] > peak) peak = s[i];
  for (i = 0; i < n; i++) sum += p[i] = exp(s[i] - peak);
  for (i = 0; i < n; i++) p[i] /= sum;
}

int book_load(const char * path, int kind);
void book_reset(void);
void book_predict(double * q, double * hint);
void book_update(unsigned x);
void book_free(void);

void word_reset(void);
float word_predict(unsigned path);
void word_update(u8 x);

void mix_reset(void);
u32 mix_predict(unsigned path, int bit, u32 prior, const double * hint);
void mix_update(unsigned bit);
void mix_byte(u8 x);

#endif
