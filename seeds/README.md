# Generating seed projects

The `seeds-v2` projects were generated with GPT-6.2 Sol and high reasoning effort. Choose the prompt for the project you want to generate.

| Project | Prompt |
| --- | --- |
| ECG and NinaPro | [1D prompt](../seed_prompt_1d.md) |
| Spherical_ViT | [ViT prompt](../seed_prompt_spherical_vit.md) |
| All other projects, including Spherical | [Shared prompt](../seed_prompt.md) |

The 1D prompt requires a single-stage backbone whose blocks preserve the sequence length and feature width of the stem output.

After downloading the data, run the following commands from the repository root. This example generates NinaPro.

```bash
mkdir seeds/NinaPro
git archive HEAD:NinaPro | tar -x -C seeds/NinaPro
cd seeds/NinaPro
git init
echo '/data' >> .git/info/exclude
ln -s ../../NinaPro/data data
git add .
git commit -m "Copy NAS-Bench-360 reference task"
pi --provider openai --model gpt-6.2-sol --thinking high "$(cat ../../seed_prompt_1d.md)"
```

The first commit records the task files from the current repository commit. Pi then implements the new model and training recipe, runs a smoke test and review, and commits the result.

For `Spherical_ViT`, copy the task from `Spherical`, use `seeds/Spherical_ViT` as the destination, link `data` to `../../Spherical/data`, and pass the ViT prompt to Pi.
