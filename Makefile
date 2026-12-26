CC ?= cc
CFLAGS ?= -O3 -Wall -Wextra
FLAGS = -std=c11 -I. -Isrc -fno-strict-aliasing -fno-fast-math -ffp-contract=off -fno-math-errno
PPMD = ppmd7/vendored
SRC = src/main.c src/model.c src/mixer.c src/word.c $(PPMD)/Ppmd7.c $(PPMD)/Ppmd7Enc.c

PYTHON ?= python3
MODEL ?= aezip.bin
FULL ?= work/full/aezip.bin
TABLE ?= work/fit/ten.bin
N ?= 16
GROUP ?= rfc
NODES ?= 995000
OUT ?= work/custom
WEAK ?= 0
WEAK_FLAG = $(if $(filter 1,$(WEAK)),--weak,)

aezip: $(SRC) src/aezip.h ppmd7/ppmd.h $(wildcard $(PPMD)/*.h)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLAGS) $(SRC) $(LDFLAGS) -lm -o $@

count.so: src/count.c src/aezip.h
	$(CC) $(CPPFLAGS) $(CFLAGS) $(FLAGS) -fPIC -shared $< $(LDFLAGS) -o $@

.PHONY: clean download corpus train full large custom quickcheck verify
.PHONY: check test results heldout benchmark cases byte control ppm compare

download:
	$(PYTHON) corpus.py download

corpus:
	$(PYTHON) corpus.py english

train: aezip count.so corpus
	$(PYTHON) train.py work/corpus/english.txt work/fit --sizes work/corpus/english.sizes $(WEAK_FLAG)
	$(PYTHON) bench.py check --model work/fit/aezip.bin --table work/fit/ten.bin

large: NODES = 6240000
full large: aezip count.so
	$(PYTHON) corpus.py full
	$(PYTHON) train.py work/corpus/full.txt work/$@ --sizes work/corpus/full.sizes $(if $(filter 1,$(WEAK)),,--nodes $(NODES)) $(WEAK_FLAG)
	$(PYTHON) bench.py check --model work/$@/aezip.bin --table work/$@/ten.bin

custom: aezip count.so
	$(PYTHON) train.py "$(INPUT)" "$(OUT)" $(WEAK_FLAG)
	$(PYTHON) bench.py check --model "$(OUT)/aezip.bin" --table "$(OUT)/ten.bin"

quickcheck: aezip count.so
	$(PYTHON) train.py src/main.c work/demo --nodes 2048 --steps 64 --batch 128
	$(PYTHON) bench.py check --model work/demo/aezip.bin --table work/demo/ten.bin

verify:
	cmp aezip.bin work/fit/aezip.bin

check: aezip
	$(PYTHON) bench.py check --model "$(MODEL)"

test: check results

heldout results:
	$(PYTHON) bench.py $@

benchmark: aezip
	$(PYTHON) bench.py benchmark --model "$(MODEL)" --group $(GROUP)

cases byte control ppm: aezip
	$(PYTHON) bench.py $@ --model "$(MODEL)" --table "$(TABLE)" -n $(N)

compare: aezip
	$(PYTHON) bench.py benchmark --model "$(MODEL)" --compare "$(FULL)" --group all
	$(PYTHON) bench.py cases --model "$(MODEL)" --compare "$(FULL)" -n 1024

clean:
	$(RM) aezip count.so
