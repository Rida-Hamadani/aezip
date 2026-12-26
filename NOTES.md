## synopsis

this is a research project on autoencoders. it's not particularly optimised,
just a demonstration that they are viable for compression. a lot of the stuff
is unoptimised deliberately.

- data/: Project Gutenberg books, held out data, shards from Huggingface with
  hash values.
- ppmd7/: Entirely copy-pasted from the 7-Zip program written by Igor Pavlov and
  PPMd var. H by Dima Shkarin, the code itself is in the public domain.  ppmd.h
  is a small snippet of glue code that extracts a probability distribution for
  the next byte from the encoder given context by following every possible
  escape.  PPMd is a popular, high quality compression algorithm that we
  use as a baseline.  It's better than bzip2, gzip, LZMA, and so on, on text
  data.  It's also quite fast.
  cf. "PPM -- One Step To Practicality", and "PPM with Information Inheritance",
  papers published by Dima Shkarin.
- src/ is the main source code, discussed below.
- bench.py runs the main headline benchmarks.
- corpus.py downloads all the stuff from data/ locally for training, cleans up
  various unicode (emdash characters, endash characters, quotations, and so on)
- Makefile is the compilation rules for the project
- train.py trains the autoencoder model.

run on 64-bit little-endian Linux with Make, a C compiler and libm.
allow 720 MiB RAM for the default model or 1.5 GiB for the large one.
you have to train it yourself from scratch.

```sh
make
./aezip c README.md a.aez Makefile b.aez
./aezip d b.aez b.out a.aez a.out
cmp README.md a.out
cmp Makefile b.out
```

stability of decoding is not so good (research prototype). keep the same model,
same executable, same math library and the same cpu architecture.

- `-m PATH` selects a model on both commands.
- `-m -` disables the shared model. `-p` disables the online word and bit mixer. Together they select plain PPMd.
- `-t PATH` selects the top-ten table. Decoding reads the mode from the archive and takes the table path with `-m`.

## Method

[count.c](src/count.c) counts next bytes in 96 bins for 995,000 contexts up to 16 bytes long. [train.py](train.py) trains a denoising autoencoder on these distributions. The encoder has 128 and 96 hidden units. It stores 22 four-bit values per context, plus five bytes for the trie and count.

[model.c](src/model.c) reconstructs the distribution for the longest matching context. [mixer.c](src/mixer.c) combines it with order-10 PPMd, an online [word autoencoder](src/word.c) and bit predictors. Each archive holds an eight-byte length and mode field followed by the arithmetic-coded text.

## Train

Use Python 3.12 and curl. Allow 16 GB RAM and 55 GB disk for both corpora. Training runs on CPU.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r requirements.txt
make quickcheck                   # small offline training run and round trips
make train                   # English model in work/fit/
make verify                  # compare it with aezip.bin
make full                    # all languages in work/full/
make large                   # same corpus, 6,240,000 contexts in work/large/
make custom INPUT=book.txt   # one local file in work/custom/
```

Outputs are `net.pt`, `aezip.bin` and the top-ten table `ten.bin`. The corpus runs use AdamW, seed 11, three CPU threads, 16,384 steps and batches of 2,048. Thread count and math libraries can affect rounding.

[corpus.py](corpus.py) fetches [Common Pile Gutenberg](https://huggingface.co/datasets/common-pile/project_gutenberg/tree/01dc90a5002f8977c7fb03a372c14bca29c65cf1) as needed. `make download` caches the [30 shards](data/shards.json) in `work/corpus/` (10.00 GB gzipped, 27.87 GB JSON Lines).

- **English** uses 14,221,409,099 normalized bytes from 37,038 books after filtering short works, duplicates and overlaps. [books.json.gz](data/books.json.gz) lists IDs, lengths and hashes in training order.
- **Full** uses 26,180,538,870 UTF-8 bytes from 71,615 records. [cuts.json.gz](data/cuts.json.gz) excludes 127 development and test IDs and removes matching 48-letter spans starting with `th`. History resets at each cut and book boundary. Short texts and duplicates remain.

## Test

```sh
make test                    # offline round trips and saved opinion totals
make heldout                 # extract the 49 files into work/heldout/
make benchmark GROUP=all     # fresh, calgary, rfc and languages
make cases N=16              # local vs pretrained
make ppm N=16                # PPMd vs pretrained
make control N=16            # top ten vs autoencoder, after make train
make byte N=16               # same control without the online mixer
make compare                 # English vs Full on 49 files and 1,024 opinions
make compare FULL=work/large/aezip.bin
```

[heldout.zip](data/heldout.zip) contains 34 Gutenberg texts, 10 Calgary files and [RFCs 9110–9114](https://www.rfc-editor.org/rfc/rfc9110). Opinion tests download one 900 MB [Caselaw Access Project shard](https://huggingface.co/datasets/common-pile/caselaw_access_project_filtered/tree/50e1961a5ed8fdddcee64c9e66e1338de8953b63). [cases.csv.gz](data/cases.csv.gz) gives the source lines and archive sizes. Use `N=59864` for all opinions. Each benchmark checks the decoded bytes.

## Results

Archive bytes with the model installed. Local disables pretraining. English is the default. Full and Large use the same multilingual corpus.

| Test set | Input | Local | English (16 MB) | Full (16 MB) | Large (100 MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8 English Gutenberg texts | 2,293,619 | 528,046 | 447,901 | 452,756 | 430,232 |
| 10 Calgary files | 2,257,688 | 522,236 | 476,419 | 478,055 | 466,125 |
| 5 HTTP standards | 1,044,348 | 177,587 | 165,810 | 166,088 | 164,431 |
| 26 non-English Gutenberg texts | 4,376,163 | 1,136,379 | 1,119,265 | 1,095,795 | 1,072,647 |
| 1,024 evenly spaced opinions | 16,964,495 | 4,541,763 | 3,427,202 | 3,455,669 | 3,341,763 |
| All 59,864 opinions | 1,000,017,981 | 267,144,515 | 201,801,216 | — | — |

At 16 MB, Full saved 23,470 bytes on non-English texts and lost 6,769 bytes on the first three sets combined. Language mix, normalization and data volume changed together. Large beat English on 46 of 49 texts and all 1,024 sampled opinions. It costs 83,920,000 more bytes to install.

On all opinions, plain PPMd used 284,393,335 bytes. Replacing the autoencoder with a top-ten table using the same counts and 11 bytes per context gave 204,816,216 bytes. Charging each model once, the autoencoder saved **2,975,704 bytes** with the online mixer and **6,154,417 bytes** without it.

These results are exploratory. Each small set saves less than the model costs. In earlier tests, a second PPMd primed with book passages beat English by 473,089 bytes on the opinions. On enwik9 as one stream, pretraining cost 855,031 extra bytes.
