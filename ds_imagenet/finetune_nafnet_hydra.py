"""ImageNet Hydra entry point for training a NAFNet purifier."""

from omegaconf import DictConfig

from hydra import main as hydra_main
from shared.finetune_nafnet_hydra import main as shared_main


@hydra_main(version_base=None, config_path="../hydra/conf", config_name="experiment_configs/ImageNet/SiT/finetune_nafnet_imagenet")
def hydra_entry(cfg: DictConfig) -> None:
    shared_main(cfg)


if __name__ == "__main__":
    hydra_entry()

