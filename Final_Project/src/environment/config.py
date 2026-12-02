"""Shared constants: split seed and the workshop checkpoints the game starts from."""

SPLIT_SEED = 42
CHECKPOINTS = {
    "vanilla": "Workshop_5/checkpoints/gan_vanilla_best.pt",
    "wgan_critic": "Workshop_5/checkpoints/gan_wgan_best.pt",
    "autoencoder": "Workshop_4/checkpoints/ae_z64_best.pt",
}
SPLITS_PATH = "Workshop_2/data/splits.json"
