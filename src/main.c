/* Compress and expand one or more independent files. */
#include "aezip.h"
#include "ppmd7/ppmd.h"

enum { PLAIN = 4 };

typedef struct {
  FILE * in, * out;
  u32 lo, hi, code;
  int dec;
} coder;

/* p is the probability of a one, in units of 1/65536. The lower
   subinterval codes a one. Shift out each common leading byte. */
static int code_bit(coder * c, u32 p, int bit) {
  u32 mid = c->lo + (u32) (((u64) (c->hi - c->lo) * p) >> 16);
  if (c->dec) bit = c->code <= mid;
  if (bit) c->hi = mid;
  else c->lo = mid + 1;
  while ((c->lo ^ c->hi) < (1u << 24)) {
    if (c->dec) {
      int x = getc(c->in);
      if (x == EOF) return -1;
      c->code = (c->code << 8) | (u8) x;
    } else putc(c->hi >> 24, c->out);
    c->lo <<= 8;
    c->hi = (c->hi << 8) | 255;
  }
  return bit;
}

static int code_file(FILE * in, FILE * out, int dec, int mode, const char * model) {
  coder c = { in, out, 0, UINT32_MAX, 0, dec };
  u64 n;
  int i, kind, mix;
  double tree[512], hint[512];

  /* The low three bits select the predictor. The rest is the byte count. */
  if (dec) {
    if (!fread(&n, sizeof n, 1, in)) return 0;
    mode = n & 7;
    for (i = 0; i < 4; i++) {
      int x = getc(in);
      if (x == EOF) return 0;
      c.code = (c.code << 8) | (u8) x;
    }
  } else {
    long len;
    if (fseek(in, 0, SEEK_END) || (len = ftell(in)) < 0) return 0;
    rewind(in);
    n = ((u64) len << 3) | mode;
    fwrite(&n, sizeof n, 1, out);
  }
  n >>= 3;
  kind = mode & 3;
  mix = !(mode & PLAIN);
  if (kind) {
    if (!model || !book_load(model, kind)) return 0;
    book_reset();
  }
  if (n && !ppm_reset()) return 0;
  if (n && mix) mix_reset();

  while (n--) {
    int x = dec ? 0 : getc(in);
    unsigned path = 1;
    u8 byte;
    if (x == EOF) return 0;
    ppm_predict(tree + 256);
    if (kind) book_predict(tree + 256, mix ? hint : NULL);

    /* Leaves 256..511 contain byte masses. Each bit chooses one child
       of the current prefix, starting with the most significant bit. */
    for (i = 255; i; i--) tree[i] = tree[2 * i] + tree[2 * i + 1];
    for (i = 0; i < 8; i++) {
      double q = 1. / (1. + tree[2 * path] / tree[2 * path + 1]);
      u32 p = (u32) (65536 * q + .5);
      int y;
      if (!p) p = 1;
      if (p > 65535) p = 65535;
      if (mix) p = mix_predict(path, i, p, kind ? hint : tree);
      y = code_bit(&c, p, (x >> (7 - i)) & 1);
      if (y < 0) return 0;
      if (mix) mix_update(y);
      path = 2 * path + y;
    }

    /* Both ends update from the byte just recovered, in the same order. */
    byte = (u8) path;
    if (kind) book_update(byte);
    Ppmd7z_EncodeSymbols(&ppm, &byte, &byte + 1);
    if (mix) mix_byte(byte);
    if (dec) putc(byte, out);
  }
  if (dec) {
    if (c.code != c.lo) return 0;
  } else {
    for (i = 3; i >= 0; i--) putc((u8) (c.lo >> (8 * i)), out);
  }
  return getc(in) == EOF && !ferror(in) && !ferror(out);
}

static int convert(const char * src, const char * dst, int dec, int mode,
                   const char * model) {
  FILE * in = fopen(src, "rb"), * out;
  int ok;
  if (!in) { perror(src); return 0; }
  out = fopen(dst, "wbx");
  if (!out) { perror(dst); fclose(in); return 0; }
  ok = code_file(in, out, dec, mode, model);
  fclose(in);
  if (fclose(out)) ok = 0;
  if (!ok) {
    fprintf(stderr, "%s: coding failed\n", src);
    remove(dst);
  }
  return ok;
}

int main(int argc, char ** argv) {
  const char * model = "aezip.bin";
  int i = 2, dec, plain = 0, kind = BOOK, ok = 1;
  if (argc < 4) goto usage;
  dec = !strcmp(argv[1], "d");
  if (!dec && strcmp(argv[1], "c")) goto usage;
  while (i < argc && argv[i][0] == '-') {
    const char * arg = argv[i++];
    if (!strcmp(arg, "--")) break;
    if (!dec && !strcmp(arg, "-p")) plain = PLAIN;
    else if (i < argc && (!strcmp(arg, "-m") || !strcmp(arg, "--model") ||
                          !strcmp(arg, "-t"))) {
      model = argv[i++];
      if (!strcmp(model, "-")) model = NULL;
      kind = !model ? LOCAL : !strcmp(arg, "-t") ? TABLE : BOOK;
    } else goto usage;
  }
  if (i == argc || (argc - i) % 2) goto usage;
  for (; i < argc && ok; i += 2)
    ok = convert(argv[i], argv[i + 1], dec, plain | kind, model);
  if (ppm.Base) Ppmd7_Free(&ppm, &alloc);
  book_free();
  return !ok;

usage:
  fprintf(stderr,
    "usage: aezip c [-p] [-m MODEL|-] [-t TABLE] IN OUT [IN OUT ...]\n"
    "       aezip d [-m MODEL] IN OUT [IN OUT ...]\n"
    "  -p  omit the online word and bit mixer\n"
    "  -m  set the model (default aezip.bin), - disables it\n"
    "  -t  use a top-ten table instead of the neural model\n");
  return 2;
}
