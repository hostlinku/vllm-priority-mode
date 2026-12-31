# Contributing

Use a focused branch and pull request for each change.

Before submitting:

```sh
python -m unittest discover -s tests -v
python -m compileall -q vllm_priority tests
```

Do not commit API keys, production configuration, or unverified benchmark claims. Performance claims must link to a reproducible result artifact and its hardware/software metadata.
