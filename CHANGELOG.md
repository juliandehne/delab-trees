# Changelog

## 0.5.0 (2026-12-14)

The version reviewed at JOSS (openjournals/joss-reviews#11652). It replaces 0.4.2 on PyPI.

### Fixed

- `as_flow_duo()` checked for the `sentiment_value`/`toxic_value` column on the running total
  instead of on the posts and always raised once a flow pair qualified (#5).
- `get_average_author_metrics()` averaged author ids instead of the betweenness and
  baseline-vision values (#6).
- `as_biggest_connected_tree()` called `connected_components` on the directed reply graph and
  returned a node set instead of a graph (#10).
- `TreeManager.remove()` left the tree in `trees`; `TreeManager.remove_invalid()` cleared the
  whole table (#11).
- `get_social_media_trees()` overwrote its `n` argument with a random integer (#12).
- The README imported `get_test_tree` from the wrong module (#13).

### Changed

- TensorFlow and Keras are an optional extra: `pip install delab_trees[vision]`. They are only
  needed for `get_rb_vision()` and `get_pb_vision()`, which raise an `ImportError` naming the extra
  if they are missing. `import delab_trees` no longer loads TensorFlow.
- The `sentiment_value`/`toxic_value` columns are documented as optional; a missing column raises
  a `ValueError` in `as_flow_duo()`.

### Added

- `CONTRIBUTING.md` and README sections on running the tests, contributing, reporting issues and
  getting help (#13).
- Regression tests for all fixes above.
