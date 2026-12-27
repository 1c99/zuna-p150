# Contributing to zuna-p150

Thank you for helping. Issues and pull requests are welcome.

## Before you start

- **Research use only.** This project is not a medical device. Do not add features that present output as a
  diagnosis or a treatment recommendation.
- **No patient data.** Never attach recordings, reports or identifiers of a patient to an issue, a pull request or a
  test. Use public, de-identified data.
- **No weights and no recordings.** Both are downloaded by the user from their upstream source. Never commit them.

## Set up

```bash
git clone https://github.com/1c99/zuna-p150
cd zuna-p150
python -m venv .venv && . .venv/bin/activate
pip install -e ".[test]"
pip install ruff==0.17.7
```

## Check your change

```bash
ruff check .
python -m pytest -q -m "not device"     # host tests: no Tenstorrent card needed
```

CI runs the same two commands on every pull request. Running on the card needs a Tenstorrent p150a and tt-metal at the
pinned commit; if you change device code, run `code/scripts/m3_device.py` and `m3_gate.py` and say in the pull request
what ran.

## Rules for accuracy and speed

- **Never loosen or edit the accuracy gate** ([docs/GATES.md](docs/GATES.md), `code/tt_zuna/gate.py`,
  `code/tt_zuna/samples.py`). A gate that fails on your change is a result to report, not a bound to move.
- **Do not choose a setting on the gate windows.** Tune on the development subjects only. A new claim needs windows that
  were not used before.
- **Every number needs its evidence.** A speed or accuracy number in the README or a doc must come from a committed
  log or JSON file. Say which host and date it was measured on.
- **Keep the fp32 reference honest.** `code/tt_zuna/reference.py` is what every gate compares against. Change it only
  to fix a bug, with a test that shows the bug.

## Pull requests

- One change per pull request, with a short description of what changes for a user.
- Add a line under `## [Unreleased]` in `CHANGELOG.md`.
- Keep the README short; detail goes in `docs/`.
