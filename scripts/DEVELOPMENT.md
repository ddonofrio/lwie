# Changing the checks

Follow the [project workflow](../DEVELOPMENT.md). Write a failing synthetic tree in [test_docs.py](test_docs.py) for each navigation rule. Run `python3 -B -m unittest discover -s scripts` and `./scripts/check`. Keep the staged check fast. Use the same command in the [workflow](../.github/workflows/check.yml) and [hooks](../lefthook.yml).
