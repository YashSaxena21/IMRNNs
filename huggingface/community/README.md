# Community IMRNNs models

Share a compatible trained checkpoint with one command:

```bash
python -m pip install --upgrade imrnns
imrnns upload ./checkpoints/imrnns-minilm-scifact.pt
```

The command handles authentication when needed, prepares the model card, credits
your Hugging Face account, and opens a pull request. It prints your submission
link and a loading example. Maintainers review submissions before adding them to
this directory. You can load a pending submission using its printed revision.

Accepted models appear under `<contributor>/<model-name>/<checkpoint-hash>/`.
Each includes weights, a model card, and `submission.json`. Read the individual
model card for its base encoder, intended use, license, and attribution.

For first-time login, training and upload in one command, Python usage, and review
details, see the
[contribution guide](https://github.com/YashSaxena21/IMRNNs/blob/main/CONTRIBUTING.md).
