# Publishing the Python SDK

Package: `smartsearch-ai`; source: `smartsearch-ai/smartsearch-ai-python`, branch `main`.
Version comes from `src/smartsearch_ai/_version.py`. Preparing this workflow does not
publish 4.7.0 or establish availability on PyPI.

## One-time owner setup

1. Create a PyPI account, verify its email, enable two-factor authentication, and keep
   recovery codes privately. No PyPI organization or paid plan is needed to publish.
2. Create the GitHub repository environment `pypi`. Require an owner review before
   deployment and restrict deployment branches to `main`. Decide whether to prevent
   self-review: enabling it requires a second authorized reviewer for releases.
   Configure this before running the workflow; merely naming an environment in YAML
   does not configure approval protection.
3. On [PyPI account publishing](https://pypi.org/manage/account/publishing/), add a
   **pending publisher** with these exact values:

   | Field | Value |
   |---|---|
   | PyPI project name | `smartsearch-ai` |
   | GitHub owner | `smartsearch-ai` |
   | Repository | `smartsearch-ai-python` |
   | Workflow filename | `publish-pypi.yml` |
   | Environment | `pypi` |

   A pending publisher creates the project on first successful upload; it does not
   reserve the name. If the project already exists, its owner must add this publisher
   in project settings instead. Do not upload under someone else's project name.
4. Merge the workflow PR into `main`. No PyPI API token or GitHub secret is needed.

## Release

Review the source and version before dispatch. Updates use a feature branch and PR;
never replace an already-published version. Confirm the configured environment
requires approval, and that the PyPI publisher matches this repository and workflow.

```bash
git fetch origin main
source_sha=$(git rev-parse origin/main)
gh workflow run publish-pypi.yml \
  --repo smartsearch-ai/smartsearch-ai-python --ref main \
  -f version=4.7.0 -f source_sha="$source_sha"
```

The workflow rejects a non-main ref, a SHA that differs from the dispatched commit,
or a version that differs from source. Review its build result and `SHA256SUMS` before
approving the `pypi` environment. It builds wheel and sdist, validates metadata, and
runs the offline suite against the installed wheel on Python 3.10 with Pydantic 2.6.4.
The publish job receives those same artifacts, verifies their hashes, and has the only
`id-token: write` permission. It neither checks out nor builds source. PyPA's publisher
uploads with attestations. Official actions are pinned to commit SHAs; review updates
before changing those pins.

The final job downloads both public distributions anonymously, compares their bytes
and registry digests with the build hashes, installs the package from PyPI in a clean
runner, and checks the version, SDK imports and dependency consistency. Save the run
URL, `release.json`, and `SHA256SUMS` with the release evidence. This verifies package
distribution, not live SmartSearch platform behavior.

If upload succeeds but verification fails, investigate the existing release and rerun
verification separately; do not rebuild or republish that version. A partial upload
also requires inspecting which files exist before any recovery. The workflow does
not silently skip existing files. PyPI filenames cannot be overwritten, even after
deletion. Upload artifacts expire under the repository's Actions retention policy;
retain release receipts elsewhere when needed.

## References

- [PyPI pending publishers](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/)
- [PyPI publishing with OIDC](https://docs.pypi.org/trusted-publishers/using-a-publisher/)
- [PyPA release workflow guide](https://packaging.python.org/en/latest/guides/publishing-package-distribution-releases-using-github-actions-ci-cd-workflows/)
- [PyPA publishing action](https://github.com/pypa/gh-action-pypi-publish)
