# Security

## Reporting a vulnerability

Please report security issues privately to rahulvenkatababa@gmail.com rather than opening a public issue.

## Automated checks

Every pull request runs:

- **Ruff `S` rules** (Bandit): insecure code patterns; each suppression has an inline justification.
- **pip-audit**: known vulnerabilities in all Python dependencies. torch/torchvision (`+cpu` builds
  from the PyTorch index) are audited separately by their upstream version.
- **gitleaks**: secrets in the full Git history (output redacted).
- **Dependabot**: weekly update PRs for Python packages, GitHub Actions and Docker base images.

Actions and base images are pinned by commit SHA / image digest.

## Accepted risks

| Advisory | Package | Why accepted | Re-check |
|---|---|---|---|
| PYSEC-2026-2447 (CVE-2025-69872) | diskcache 5.6.3 | No fixed release on PyPI. Pulled in only via `dvc` (training toolchain, `train` group); never installed in the serving images, enforced by `tests/unit/test_import_boundaries.py`. Exploitation requires write access to a local cache directory. | When a fixed diskcache is released (Dependabot will propose it); remove the `--ignore-vuln` in `ci.yml` then. |