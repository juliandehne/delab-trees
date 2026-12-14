# Contributing to delab-trees

Thank you for your interest in delab-trees. Contributions of all sizes are welcome: bug reports,
questions, documentation fixes, new metrics and tests.

## Reporting issues and asking for help

Use the issue tracker at https://github.com/juliandehne/delab-trees/issues for bug reports,
feature requests and usage questions. A helpful bug report contains

- the delab_trees version (`pip show delab_trees`) and the Python version,
- a small input table (a few rows of `tree_id`, `post_id`, `parent_id`, `author_id`, `text`,
  `created_at`) that reproduces the problem,
- the code you ran, and the full error message or the output you did not expect.

## Contributing code

1. Fork the repository and create a branch from `main`.
2. Install the package in editable mode with Python 3.9: `pip install -e .`
   (add `[vision]`, i.e. `pip install -e .[vision]`, to work on the TensorFlow-based RB/PB models).
3. Make your change. Add a test in `tests/` (files are named `*_tests.py`) that fails without
   your change and passes with it.
4. Run the test suite:
   `python -m unittest discover -s tests -p '*_tests.py' -v`
5. Open a pull request against `main` and describe what the change does and why.
   GitHub Actions runs the test suite on every pull request.

## Code of conduct

Please be respectful and constructive in issues, pull requests and discussions.
