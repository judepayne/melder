# Releasing Melder

A stable Melder release is a GitHub Release with three downloadable `meld` binaries. The [release workflow](.github/workflows/release.yml) builds and publishes them when a maintainer **pushes a version tag**. A push to `main` alone runs CI and updates the documentation site; it does not publish binaries. This procedure does not publish a crate on crates.io.

## 1. Prepare the release commit

- Start from an up-to-date `main`. Check the previous GitHub Release and fetch the remote tags. Confirm that the proposed `vX.Y.Z` does not already exist. Keep unrelated files out of the commit.
- Set the package version in `Cargo.toml`. Update the `melder` package entry in `Cargo.lock` and `examples/batch-integrations/native/Cargo.lock`; avoid unrelated dependency upgrades. The standalone examples have their own versions.
- Finalize the version section in [CHANGELOG.md](CHANGELOG.md) with a date, user-visible highlights and links. Review [DECISIONS.md](DECISIONS.md) for durable decisions and remove the unreleased marker for this version. Compare the notes with the changes since the previous tag.
- Run `cargo fmt -- --check`, `cargo clippy --locked --all-features -- -D warnings` and `cargo test --locked --all-features`. Run `cargo run --locked -- --version`: the result must be `meld X.Y.Z`. Check the native example also resolves with its committed lockfile (`cargo metadata --locked --manifest-path examples/batch-integrations/native/Cargo.toml --format-version 1`).

## 2. Verify the exact commit and tag it

Land the release commit on `main` through the repository's normal review process. Record its SHA. Use `gh run list --commit "$sha"` to find the **CI** run, not the separate Pages deployment. Wait for it (`gh run watch RUN_ID --exit-status`); this includes archive checks on Linux, Windows and macOS. If any check fails, **do not tag**. Fix the issue and repeat for the new SHA.

Once the release is authorized, check that the tested SHA still matches the intended `origin/main` commit and that its package version matches the tag. Then:

```sh
git tag -a "$tag" "$sha" -m "Melder $tag"    # e.g. tag=v0.1.6
git push origin "refs/tags/$tag"             # push only this tag
```

## 3. Verify publication

1. Follow the **Release** run for the tag. Each target builds with `--locked`, packages the binary and tests the *extracted archive* with the integration examples. All three must pass before the publish job runs.
2. Open `gh release view "$tag" --web`. Confirm it is published (not draft or prerelease) and marked latest for a new stable version. Use the changelog highlights for the public release body; generated PR notes alone can omit features. Use absolute links to the documentation site or tagged source in that body. `gh release edit "$tag" --notes-file NOTES.md` updates the text without replacing assets.
3. Download the assets to a fresh temporary directory (`gh release download "$tag" --dir "$dir"`). Expect `meld-$tag-aarch64-apple-darwin.tar.gz`, `meld-$tag-x86_64-unknown-linux-gnu.tar.gz` and `meld-$tag-x86_64-pc-windows-msvc.zip`. Verify all three downloads against GitHub's asset digests when available; run the local-platform binary with `--version`. Check the documentation link on the published page.

If a tag workflow fails, inspect its failed job. A transient runner failure can be rerun on the **same commit**. If an obsolete runner label prevents a tagged workflow from starting and no release exists, a maintainer can dispatch a corrected workflow with `gh workflow run release.yml --ref WORKFLOW_REF -f tag=vX.Y.Z`. It resolves the existing tag, checks the package version, and uses that exact source SHA for all builds; it does not retag or rebuild from the workflow branch's sources. If source or packaging needs to change, do not move or overwrite a published tag: fix forward and release a new patch version. Report any failed/incomplete publication explicitly.
