# Rules for coding agents

1. Read docs/impl/IMPLEMENTATION_PLAN.md before you change code. Do one milestone of its section 7 at a time.
2. All math is in core/sgp4vis.h. Do not copy math into another file.
3. Backends only compute. Parsing, sgp4init, time conversion, and tables are in py/sv/prep.py.
4. Do not change the binary contract (plan sections 3.4 and 3.5) without a plan update.
5. Keep the code short. Do not add a feature that the plan does not list (YAGNI).
6. Run all `python -m sv` and `pytest` commands in py/. All paths in these commands start with ../
7. Before a pull request, run: cd py && SV_CAT=../data/catalog.json uv run pytest -q
8. A backend is correct only if `python -m sv cmp OUTPUT GOLDEN` prints 'ok': True for a golden ref.npy.
9. Do not make a test easier to pass. Do not skip a test. If a test fails, find the cause.
10. Do not use fast-math compiler flags.
11. Do not commit data/, runs/, .cache/, credentials, bitstreams, or build folders.
12. Do not ask for, print, or store a password. The user types credentials (plan section 10.2).
13. Keep all caches in the repository folder: set UV_CACHE_DIR, CARGO_HOME, RUSTUP_HOME (plan section 5.1).
14. Write the measured numbers (time, passes, agreement) into the pull request.
15. If a command can run for more than 10 min, start it in the background with a log file. Then check for its output file.
