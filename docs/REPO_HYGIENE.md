# Repository Hygiene & Binary Asset Policy

This document explains how `Ultimate-SAR-Simulation` handles committed images, future large binary fixtures, and optional history migration.

## Why Existing `docs/assets/` PNGs Stay Plain Git Blobs

- The showcase screenshots currently committed under `docs/assets/` total **61 PNG files / 7.51 MiB** (`52` files / `5.95 MiB` from `pr-01`–`pr-06`, plus `9` files / `1.56 MiB` under `docs/assets/v2/`).
- Plain git blobs render inline in `README.md` with zero extra client setup, avoid Git LFS bandwidth quotas on fresh clones and CI, and preserve commit SHAs across the stacked branch chain (`pr-01`–`pr-07`, `v2-01`–`v2-06`).
- `.gitattributes` intentionally does **not** track `*.png` in Git LFS and does **not** rewrite existing `docs/assets/` history.

## Opt-In Git LFS for Future Heavy Binary Fixtures

`.gitattributes` configures Git LFS filters exclusively for future large 3D meshes, NGA radar binaries, and dataset shards:

- 3D geometry: `*.glb`, `*.gltf`, `*.ply`
- NGA SAR products: `*.cphd`, `*.crsd`, `*.sicd`, `*.sidd`
- Dataset archives: `*.tar`, `*.zarr`

`.gitignore` still excludes generated simulation outputs (`runs/`, `*.cphd`, `*.crsd`, `*.sicd`, `*.sidd`, etc.) outside `!fixtures/**`, so stray local runs will not be committed accidentally.

To work with future LFS-tracked fixtures under `fixtures/`:

```bash
# One-time setup per machine
git lfs install

# Download LFS objects after cloning or switching branches
git lfs pull

# Confirm how a candidate path is classified before staging
git check-attr filter fixtures/example.glb
git check-attr filter docs/assets/pr06/ui_run_complete.png
```

Expected output:

```text
fixtures/example.glb: filter: lfs
docs/assets/pr06/ui_run_complete.png: filter: unspecified
```

## Optional Future Migration Options

Only perform these if `docs/assets/` grows large enough to slow down normal clones or exceed repo hosting budgets.

### Option A: Migrate `docs/assets/` PNGs to Git LFS

> **Warning:** `git lfs migrate import --everything` rewrites commit SHAs across all branches and requires coordinated force-pushing plus fresh clones for collaborators.

```bash
git lfs install
git lfs track "docs/assets/**/*.png"
git lfs migrate import --include="docs/assets/**/*.png" --everything
git push --force-with-lease --all
git push --force-with-lease --tags
```

### Option B: Move Showcase Media to GitHub Release Assets

This keeps git history lean without consuming Git LFS bandwidth:

```bash
# Package docs/assets/ as a versioned tarball
tar -czf sarsim-docs-assets-v2.tar.gz -C docs assets

# Upload to a release (create the release tag first if needed)
gh release create docs-assets-v2 sarsim-docs-assets-v2.tar.gz \
  --title "SARSIM Documentation Assets v2" \
  --notes "Showcase PNG archive moved out of the default branch tree."
```

After verifying the release URLs load cleanly, update `README.md` image links and remove the tracked files from `HEAD` (or rewrite history separately if reclaiming past pack size).
