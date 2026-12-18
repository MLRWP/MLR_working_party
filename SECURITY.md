# Security policy

## Reporting a concern

If the repository's [Security page](https://github.com/carpenn/MLR_working_party/security)
offers **Report a vulnerability**, use that private form. Otherwise, contact
the repository owner privately. If you have no private contact, open a
[GitHub issue](https://github.com/carpenn/MLR_working_party/issues/new)
asking only for a confidential reporting channel.

Keep sensitive details out of public issues, pull requests and review
comments. In private, include the affected commit, workflow, expected and
observed behaviour, potential impact and a minimal example using synthetic
data. Remove credentials, identifying information and local file paths.

## Versions

Please indicate whether the issue affects the current `main` branch.
For older snapshots, include the commit SHA. This project does not specify
a support window for historical commits or a response deadline.

## Security review scope

These research workflows use simulated SPLICE claims. Protect the reviewer's
machine, any local claims data, credentials and the integrity of model results.

- **Code execution.** Treat changes to notebook cells, Python modules,
  dependencies and setup commands as executable code. Inspect them before
  running in an isolated environment without production credentials. Avoid
  loading untrusted serialised models or Python objects.
- **Inputs and file access.** Treat CSV values and YAML configuration from
  outside the project as untrusted. Preserve safe YAML loading. Check that
  configured paths cannot cause unexpected reads or overwrite unrelated
  files. Check spreadsheet exports for untrusted text interpreted as formulas.
- **Outputs and disclosure.** Keep real claims and secrets out of commits,
  notebook output, Excel logs, TensorBoard events and SHAP examples.
  Inspect generated files before sharing. Ignoring `01_data/` does not cover
  outputs under `02_code/logs/` or `02_code/runs/`. Keep TensorBoard local
  unless access is controlled.

Use synthetic examples for verification. Report ordinary modelling errors
through the usual issue process when they contain no sensitive information.
