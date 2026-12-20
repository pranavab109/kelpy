# Release checklist

1. On the M5: `pip install -e . && python -m pytest tests -q` (expect 0 failures; `sme_available()` True).
2. Time the model once with `kelpy.set_sme(False)` and once with `True`; record in CHANGELOG.
3. Bump `version` in pyproject.toml, move "Unreleased" in CHANGELOG.md under that version.
4. Push, wait for the `ci` workflow (Linux gcc, Linux stub, macOS arm64) to go green.
5. `git tag vX.Y.Z && git push --tags` -> build wheels, check one wheel on each platform:
   `pip install kelpy-*.whl && python -c "import kelpy; print(kelpy.sme_available())"`.
6. Upload to TestPyPI first, install from there on the M5, run the tests, then upload to PyPI.
