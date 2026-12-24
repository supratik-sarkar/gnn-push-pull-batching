# Contributing

Bug reports, questions and small fixes are welcome.

```bash
make demo
make test
make lint
```

- Every way to update must keep `test_an_update_equals_starting_again` passing. Do not loosen its tolerance.
- If you change something that is measured, run `make bench` and update the README from `docs/results/benchmark.json`. Say which machine you used.
- Do not add a number that nobody measured.
