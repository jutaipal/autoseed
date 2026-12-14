# Changes

## v2.3 (2026-12-14)

Three changes, each switchable at the top of `autoseed_v2.3.py` (`SEED_SORT`, `USE_COLUMN_RULE`); v2.2
behaviour is `SEED_SORT = "signal"`, `USE_COLUMN_RULE = False` and an explicit count threshold.

### Changed
- Seeds are ranked by excess (`signal - lambda x background`) instead of raw signal count, by piping the
  localmax output through `awk` before `sort`. Ranking by count lets abundant low-enrichment k-mers fill the
  list: on ATAC peaks GATA's best k-mer is rank 31 by excess but far down by count, so it never became a seed.
  Across four datasets this took matched database motifs from 45 to 60.
- The count threshold is scaled to the size of the signal set when it is given as `auto` or left out: one count
  per 40 kb, clamped to 5..100. A fixed threshold discards real motifs in small sets - in 1,000 sequences of
  200 bp a motif in a third of them has about 35 exact k-mer matches, below the old default of 100, so it never
  reaches seed finding. On 1,000 cell-type-specific ATAC peaks this took matched motifs from 2 to 5, and on a
  2,000-peak set from 3 to 14.
- The duplicate test uses the column statistic instead of a correlation cutoff: the two motifs are aligned and
  each aligned column tested for a base-frequency difference larger than its own sampling error (z >= 4) and
  large enough to matter (shift >= 0.25); they are the same motif only when no column passes both. This keeps
  motifs that differ at a few bases - ETS class I and class II no longer collapse into one - while still
  merging replicates of the same motif whatever the sequencing depth. Verified to agree with the motifscan
  implementation on identical matrices, resampled copies and single-column changes.

### New
- Written `.svg` files carry a provenance comment after the DOCTYPE: pipeline version, UTC timestamp, source
  .pfm, seed ordering, resolved count threshold and the similarity rule in force. The comment is placed after
  the XML declaration and escapes `--`, so the files still parse as XML.
