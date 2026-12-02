# Preparing the GitHub fork

Original project and author: **Toby — The Oracle By Yosha**, Yosha Iglesias, https://github.com/Yosha87/Toby.
Retain the original AGPL-3.0 LICENSE, attribution, NOTICE.md and links to upstream. The local macOS code is also supplied under AGPL-3.0.

The prepared checkout is based on upstream `c86cc50b1b9da18cfe76aa6c46f2d4c292607b0d`, branch `macos/accurate-metal`. Its original remote is named `upstream`; no personal fork, remote push or upstream pull request is created by the packaging work.

When ready to publish:

1. Create a GitHub **fork** of Yosha87/Toby in the intended account using GitHub's Fork control.
2. Review `git status` and `git diff` in the prepared checkout. The root `LICENSE` is retained; root README/NOTICE identify this as a macOS port and link back to upstream.
3. Add the personal fork as `origin`, then commit the reviewed source/doc/test changes and push the macOS branch. Use the actual fork URL and your own Git identity; no identity or credentials are embedded here.
4. Open a PR into the fork's default branch or choose the desired branch as the fork's release base. An upstream PR is a separate maintainer decision.
5. Attach the PKG, portable ZIP and SHA256SUMS.txt as **release assets**. Do not commit generated bundles, installer payloads, build environments, B or BT3 to ordinary Git.
6. Publish the exact corresponding source with the release, retain all dependency notices, and distinguish the local arm64/macOS port from upstream Windows/Linux releases. State the actual signing/notarization status and test scope.

Example commands, after the GitHub fork exists:

```bash
git remote add origin https://github.com/YOUR-ACCOUNT/Toby.git
git status
git diff --stat
git add .
git commit -m "Add macOS Apple Silicon Metal and Accurate packaging"
git push -u origin macos/accurate-metal
```

The `.gitignore` excludes `.build`, `.validation`, `dist`, Python caches and the two large model files. Small upstream network files are preserved as supplied in the corrected repository. Build-time downloads are hash checked. Signing certificates, Apple credentials and personal configuration files must stay outside the repository.
