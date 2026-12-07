# Training entry points

Use the [Student training entry-point guide](student/README.md#training-entry-points) for formal runs. `student.fixed_run` is standalone SFT for MathOnly, Principle, and Mistake. `controller.py` is the Controller entry point. Its `--policy fixed:*` modes still evaluate online Reward. The formal commands use `student/controller-final.json` with `--rounds 180 --n 25`. The generic `student.notebook train` command uses separate manual SFT defaults.
