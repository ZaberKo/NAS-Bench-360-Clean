# Generating seed projects

Use the [shared prompt](../seed_prompt.md) for all ten tasks. After downloading the data, run these commands from the repository root for a new seed. This example uses NinaPro.

```bash
mkdir seeds/NinaPro
git archive HEAD:NinaPro | tar -x -C seeds/NinaPro
cd seeds/NinaPro
git init
echo '/data' >> .git/info/exclude
ln -s ../../NinaPro/data data
git add .
git commit -m "Copy NAS-Bench-360 reference task"
pi "$(cat ../../seed_prompt.md)"
```

The first commit records the task files from the current repository commit. Pi then implements the new model and training recipe, runs a smoke test and review, and commits the result.

For the additional ViT seed, use `Spherical` as the source task, `seeds/Spherical_ViT` as the destination, and [seed_prompt_spherical_vit.md](../seed_prompt_spherical_vit.md) as the prompt.
