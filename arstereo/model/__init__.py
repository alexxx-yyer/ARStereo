from hydra.utils import instantiate

from .arstereo import ARStereo


def fetch_model(cfg, logger):
    model = instantiate(cfg.model.instance)
    logger.info(f'Loading model from {cfg.model.name}.')

    return model
