#include "vendored/Ppmd7.h"

static void discard(IByteOutPtr out, Byte x) { (void) out; (void) x; }
static void * allocate(ISzAllocPtr a, sz n) { (void) a; return malloc(n); }
static void release(ISzAllocPtr a, void * p) { (void) a; free(p); }

static IByteOut sink = { discard };
static ISzAlloc alloc = { allocate, release };
static CPpmd7 ppm;

static int ppm_reset(void) {
  if (!ppm.Base) {
    Ppmd7_Construct(&ppm);
    if (!Ppmd7_Alloc(&ppm, 1u << 28, &alloc)) return 0;
    ppm.rc.enc.Stream = &sink;
  }
  Ppmd7_Init(&ppm, 10);
  Ppmd7z_Init_RangeEnc(&ppm);
  return 1;
}

/* Follow every possible escape. Symbols from longer contexts are masked
   out at each shorter one. Undo temporary changes to escape estimates
   before handing the observed byte to the real encoder. */
static void ppm_predict(double * q) {
  CPpmd7 * p = &ppm;
  CPpmd7_Context * c = ppm.MinContext;
  const CPpmd_State * s;
  CPpmd_See * changed[PPMD7_MAX_ORDER];
  u16 saved[PPMD7_MAX_ORDER];
  unsigned i, depth = 0, flag = ppm.HiBitsFlag, n = c->NumStats;
  double rem = 1;

  memset(q, 0, 256 * sizeof *q);
  ppm.HiBitsFlag = PPMD7_HiBitsFlag_3(ppm.FoundState->Symbol);
  if (n == 1) {
    unsigned sym = Ppmd7Context_OneState(c)->Symbol;
    q[sym] = *Ppmd7_GetBinSumm(p) * (1. / PPMD_BIN_SCALE);
    rem -= q[sym];
  } else {
    unsigned esc = c->Union2.SummFreq;
    double unit = 1. / esc;
    s = Ppmd7_GetStats(p, c);
    for (i = 0; i < n; i++) {
      q[s[i].Symbol] = unit * s[i].Freq;
      esc -= s[i].Freq;
    }
    rem = esc * unit;
  }

  while (n < 256) {
    unsigned masked = n, sum = 0, esc = 1;
    do {
      c = Ppmd7_GetContext(p, c->Suffix);
      n = c->NumStats;
    } while (n == masked);
    s = Ppmd7_GetStats(p, c);
    for (i = 0; i < n; i++) if (!q[s[i].Symbol]) sum += s[i].Freq;
    if (n < 256) {
      CPpmd7_Context * suffix = Ppmd7_GetContext(p, c->Suffix);
      unsigned k = n - masked;
      CPpmd_See * see = ppm.See[ppm.NS2Indx[k - 1]] + ppm.HiBitsFlag
                      + (k < suffix->NumStats - n) + 2 * (c->Union2.SummFreq < 11 * n)
                      + 4 * (masked > k);
      unsigned r = see->Summ >> see->Shift;
      esc = r ? r : 1;
      changed[depth] = see;
      saved[depth++] = see->Summ;
      see->Summ = (u16) (see->Summ - r + sum + esc);
    }
    rem /= sum + esc;
    for (i = 0; i < n; i++) {
      unsigned x = s[i].Symbol;
      if (!q[x]) q[x] = s[i].Freq * rem;
    }
    rem *= esc;
  }
  while (depth) {
    depth--;
    changed[depth]->Summ = saved[depth];
  }
  ppm.HiBitsFlag = flag;
}
