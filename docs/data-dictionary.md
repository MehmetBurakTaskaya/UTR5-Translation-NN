# Data dictionary — GSE114002

Every number here was produced by opening the files and counting. The scripts that do it:
`scripts/01_download_data.py` (download), `scripts/02_inspect_data.py` (column census →
`results/column_summary.json`), `scripts/03_verify_structure.py` (structure checks →
`results/structure_checks.json`).

Download: 431,175,680 bytes,
sha256 `616688bf949acb1e26ab4a5e98be61d96b1c1da301c1048eba2a2faf40b69db1`.

Source: Sample PJ et al., *Nat Biotechnol* 2019;37(7):803-809, PMID 31267113,
doi:10.1038/s41587-019-0164-5. GEO accession GSE114002, public 3 May 2018, last updated
1 July 2024. Cell line HEK293T, platform GPL21697.

No `utr` column has a missing value anywhere, and the alphabet is **A, C, G, T** only — no N.

---

## 1. What each file holds

| File | Rows | Columns | Role |
|---|---|---|---|
| GSM3130435_egfp_unmod_1 | **326,033** | 33 | **Random 50-mer library, unmodified RNA, replicate 1 — the primary data** |
| GSM3130436_egfp_unmod_2 | 351,575 | 28 | same library, replicate 2 — not used |
| GSM3130437_egfp_pseudo_1 | 333,977 | 43 | pseudouridine, replicate 1 — not used |
| GSM3130438_egfp_pseudo_2 | 361,371 | 37 | pseudouridine, replicate 2 — not used |
| GSM3130439_egfp_m1pseudo_1 | 333,977 | 42 | 1-methyl-pseudouridine, replicate 1 — not used |
| GSM3130440_egfp_m1pseudo_2 | 358,569 | 45 | 1-methyl-pseudouridine, replicate 2 — not used |
| GSM3130441_mcherry_1 | 269,114 | 24 | mCherry CDS, replicate 1 — not used |
| GSM3130442_mcherry_2 | 212,722 | 22 | mCherry CDS, replicate 2 — not used |
| GSM3130443_designed_library | **100,017** | 42 | **Designed library: natural human UTRs, ClinVar variants, evolved sequences — the natural-transfer set** |
| GSM4084997_varying_length_25to100 | 106,530 | 33 | variable-length library, 25–100 nt — secondary, for the length question only |

---

## 2. GSM3130435_egfp_unmod_1 — the primary data

326,033 rows, 33 columns, **no missing values in any column**, all 326,033 sequences
distinct, every one exactly 50 nt.

| Column | Type | Meaning | Unit / range |
|---|---|---|---|
| `Unnamed: 0` | integer | original row index (0–326032); carries no information | — |
| `utr` | text | the 5' UTR sequence, a random 50-mer | 50 nt, alphabet ACGT |
| `0` … `13` | float | **share of reads in each of 14 polysome fractions, normalised within the fraction** — each column sums to 1 across all sequences (measured: 0.99999999999995 – 1.00000000000004) | 0 – 1.4·10⁻⁴ |
| `total_reads` | integer | that UTR's **raw read count** | min 5, median 890, max 12,126, mean 1,068 |
| `total` | float | row sum of columns `0`…`13` | 1.5·10⁻⁷ – 4.6·10⁻⁴ |
| `r0` … `r13` | float | that UTR's **distribution across fractions**: `rᵢ = columnᵢ / total`. Verified, max deviation 5.9·10⁻¹². Each row sums to 1 | 0 – 1 |
| `rl` | float | **MRL (mean ribosome load) — the model's target** | 0 – 13, mean 6.449 |

### MRL, solved from the data

`rl` is the fraction distribution weighted by ribosome number: `rl = Σ wᵢ·rᵢ`. The weights
were solved by least squares over all 326,033 rows and are **exact to 6·10⁻¹¹**:

```
fraction:  0    1    2    3    4    5    6    7    8    9    10    11   12   13
ribosomes: 0.0  1.0  2.0  3.0  4.0  5.0  5.8  6.5  7.5  8.5  10.5  10.5 12.0 13.0
```

Two things follow:

- The weights are **not integers**. Assuming "fraction *i* carries *i* ribosomes" is wrong by
  0.127 ribosomes on average and 0.50 at worst; the heavier fractions carry fractional mean
  ribosome numbers.
- **Columns `10` and `11` are identical** (verified). One gradient fraction is split across
  two columns with its reads halved, which is why both weigh 10.5 and `r10 = r11 ≤ 0.5`.

So MRL is not a black box: its unit is **ribosomes per mRNA**, it can be recomputed from the
table, and there is no log transform.

### The paper's filtering criteria, and this file

From the paper's sequence-processing section:

1. Raw reads are split by fraction barcode; Cutadapt extracts the 50 nt UTR plus 9–15 nt of
   the CDS N-terminus.
2. UTRs are clustered and UMIs counted with Bartender. At this stage the eGFP library holds
   roughly 750,000 distinct sequences (mCherry ~500,000).
3. **UTRs whose CDS sequence does not match the intended one are discarded.**
4. Because most of the rest have very few reads, the **top 280,000 by read count** are kept
   (200,000 for mCherry).

**The deposited file is the state before step 4.** It holds 326,033 rows, not 280,000, so the
top-280,000 rule is applied in this project. Measured boundaries:

- read count at rank 280,000: **267**. Rows dropped: 46,033.
- read count at the paper's test boundary (top 20,000): **2,497**.
- MRL in the kept 280,000: mean 6.474, SD 1.612; in the dropped tail: 6.297, SD 2.415 — the
  tail is noisier, consistent with the paper's reasoning.

There is **no fixed minimum read threshold** in the paper; the filter is a top-N rule. The
lowest read count in the file is 5.

Descriptive: **173,990 of 326,033 (53.4%)** random 50-mers carry at least one ATG. For random
sequence the expectation is ~53%.

---

## 3. GSM3130443_designed_library — natural UTRs and variants

100,017 rows, 42 columns. Fraction columns here are **raw counts**, `total` is a raw sum with
a minimum of 100 — a read filter has already been applied to this file.

| Column | Meaning |
|---|---|
| `utr` | the measured 50 nt sequence (all distinct) |
| `0` … `13` | raw read counts in the 14 fractions |
| `total` | raw read total; **min 100**, median 629, max 22,646 |
| `r0` … `r13` | within-row distribution (sums to 1) |
| `r_total` | sum of the relative reads (the equivalent of `total` in the other files) |
| `rl` | MRL; 0.326 – 9.876, mean 5.744 |
| `library` | sub-library label (13 values, below) |
| `designed` | whether the sequence matches the designed one exactly (True 46,988 / False 53,029) |
| `mother` | the **designed parent sequence** (50 nt) — links synthesis-error rows to the intended one |
| `match_score` | 0 for exact matches; 72–98 alignment score otherwise |
| `id` | identifier on designed rows: a numeric index for human UTRs, HGVS notation for variants |
| `info1` | rs number for variants, Ensembl or numeric information for human UTRs |
| `info2` | coordinate or transcript identifier |
| `info3` | variant type: `snv` 2,903, `del` 107, `indel` 12, `-` 43,966 |
| `info4` | `normal` 867, `variant` 2,155, `-` 43,966 |

`id` and `info1`–`info4` are populated **only where `designed == True`**; they are empty in
exactly the 53,029 rows where it is False.

| `library` | Rows | What it is |
|---|---|---|
| `human_utrs` | 41,862 | natural human 5' UTRs (last 50 nt before the TIS) |
| `snv` | 8,738 | sequences carrying a ClinVar variant |
| `egfp_controls` | 5,971 | control sequences from the random library |
| `mcherry` | 5,963 | controls from the mCherry library |
| `target_no_uaug_no_stop` | 5,300 | sequences evolved to a target MRL by a genetic algorithm |
| `target_allow_uaug_allow_stop` | 5,020 | same family, uAUGs permitted |
| `sergii_utrs` | 4,882 | a separate UTR set (unnamed in the paper) |
| `target_no_uaug_allow_stop` | 4,848 | same family |
| `step_worst_to_best_allow_uatg` | 4,847 | stepwise-evolved sequences |
| `step_worst_to_best_no_uatg` | 4,403 | same family |
| `egfp_poor_performers` | 3,257 | low-MRL controls |
| `step_random_to_best_no_uatgs` | 2,499 | same family |
| `step_random_to_best_allow_uatg` | 2,427 | same family |

### Why the natural side is not 38,789 rows

`human_utrs` + `snv` = **50,600 rows**. Of these, **23,552** match the designed sequence
exactly and **27,048** differ by 1–3 nucleotides (synthesis error). The 50,600 rows map onto
**23,177** distinct `mother` sequences.

The paper's design target was 35,212 human UTRs plus 3,577 variants = 38,789 sequences. Only
part of the designed set was recovered, while several erroneous copies of each were also
measured. The paper's r² of 0.811 is computed on the top **25,000** of this set by read
count; the read count at that boundary is **638**.

Among designed human/variant rows: `normal` 867, `variant` 2,155, `-` 20,530. Variant–wild
type pairs are therefore built on the small labelled subset. Joining each variant to the
`normal` row that shares its `mother` gives **2,014 pairs** (2,014 distinct variants, 798
distinct wild types; 141 variants find no partner). The rs number in `info1` agrees in only
910 of those 2,014, because one wild type serves several variants — which is why `mother`,
not `info1`, is the join key. 1,941 of the 2,014 pairs differ from their wild type by exactly
one nucleotide; the rest are the `del` and `indel` rows.

---

## 4. GSM4084997_varying_length_25to100 — variable length

106,530 rows, 33 columns, 13 fractions (raw counts), `total_reads` min **1** (no read filter
in this file), `len` 25–100 and equal to the length of `utr` in every row (verified). MRL
0 – 11, mean 5.278.

| `set` | Rows |
|---|---|
| `random` | 87,000 |
| `human` | 16,739 |
| `controls` | 1,017 |
| `with_uaugs` | 900 |
| `no_uaugs` | 874 |

The paper trained on 76,319 random sequences from this file and tested on the 100
deepest-covered sequences at each length (7,600 random + 7,600 human). Here the file is used
only for the length measurement: the `human` rows, cut to the 50 nt closest to the CDS,
with the 5,531 rows shorter than 50 nt excluded.

---

## 5. The files not used, and why

The replicate-2 files, both pseudouridine files, both m¹Ψ files and both mCherry files are
not used. Two reasons.

**Scope.** The project targets the paper's headline number — r² ≈ 0.93 on the unmodified eGFP
library. Modified-RNA comparison and CDS swapping are separate questions.

**These files are written inconsistently, and some are internally contradictory.** Measured:

- Column naming differs per file: `0`…`13` and `r0`…`r13` in the primary file; `00`…`011` and
  `r_00`…`r_011` in replicate 2; both schemes in others.
- The meaning of the fraction columns differs: normalised within the fraction in the primary
  file, raw counts in `egfp_unmod_2` and the mCherry files.
- `egfp_pseudo_1` and `egfp_m1pseudo_1` each carry **two** sets of relative columns (`r_00…`
  and `r00…`), and their `r_*` blocks are **byte-identical** across the two files (333,977
  rows, same sequence order, max difference 0.0) — so that block cannot belong to both.
- `egfp_m1pseudo_1` has a raw-count first column with normalised columns after it, **1,391
  missing `rl` values**, and no `r00` column at all.
- `egfp_pseudo_2` and `egfp_m1pseudo_2` carry the same two-set structure.

The primary file has none of these problems: zero missing values, normalisation holds in both
directions, and MRL can be reconstructed exactly.
