# Decisions

Each entry: options considered, choice, why, and what would change it.

## 1. Main dataset: Amazon Reviews 2023, Video_Games
- **Options:** Video_Games; other mid-size Amazon categories; MovieLens-32M; MIND.
- **Choice:** Video_Games.
- **Why:** item text for semantic IDs, second-level timestamps for time splits, new releases give real cold-start
  items, and the catalogue is small enough to demo in a browser.
- **Would change it:** too few cold-start events in the test window to give a usable confidence interval.

## 2. Filtering without future information
- **Options:** the usual 5-core over the whole timeline; k-core on the training window only.
- **Choice:** training window only.
- **Why:** full-timeline filtering keeps only users and items that later became active, which leaks the future and
  removes the hardest cold-start items.
- **Would change it:** nothing; published numbers that use full-timeline filtering are not comparable and are not
  quoted as baselines.

## 3. Full-catalogue ranking
- **Options:** rank the target against sampled negatives; rank against the whole catalogue.
- **Choice:** whole catalogue.
- **Why:** sampled metrics can reorder models (Krichene and Rendle, KDD 2020).
- **Would change it:** a catalogue too large to score exactly; then the approximation is stated next to the number.
