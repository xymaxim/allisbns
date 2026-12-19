# Changelog

Versions follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html) with
the `MAJOR.MINOR.PATCH` scheme.

## v0.2.1 - 2026-12-19

- Optimize `CodeDataset.reframe()` by copying only the overlapping slice of
  codes instead of the whole array
- Fix `CodeDataset.reframe()` bounds handling at inclusive bounds and within
  initial gaps

## v0.2.0 - 2026-10-11

- Use [`prettyisbns`](https://github.com/xymaxim/prettyisbns) to work with ISBNs
- Remove the `allisbns.isbn` and `allisbns.ranges` modules
- Reduce the `allisbns.errors` module to the `AllISBNsError` base exception

## v0.1.5 - 2026-10-05

- Update ISBN registration group ranges
- Rerun notebooks with the new dataset (20260205T182232Z)

## v0.1.4 - 2025-12-22

- Fix incorrect framing due to wrong same segment check

## v0.1.3 - 2025-12-20

- Add the `total_isbns` field to `CodeDataset`
- Make the `CodeDataset.codes` array read-only

## v0.1.2 - 2025-12-19

- Rework dataset cropping into reframing, which involves both cropping and
  expanding

## v0.1.1 - 2025-12-16

- Fix check for the `fill_to_isbn` argument being inside the dataset bounds
- Allow to check ISBNs outside the dataset bounds in `check_isbns()`
