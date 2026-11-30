# Generating seed projects

From the repository root, copy a task into a new directory under `seeds/`, enter the copy, and initialize Git. Then start `pi` in that directory with the shared [seed prompt](../seed_prompt.md). The commands below use NinaPro as the example.

```bash
cp -R NinaPro seeds/NinaPro
cd seeds/NinaPro
git init
pi "$(cat ../../seed_prompt.md)"
```

Use the same prompt for every task. It tells `pi` to read the copied project's `README.md`, replace the reference model, remove its unused files, run a train/validation smoke test, and commit the result in the seed project's Git repository.
