# Copyright (c) OpenMMLab. All rights reserved.
"""Optional parser for the official deepseek-recipe package (``pip install
deepseek-recipe``)."""
from lmdeploy.deepseek_recipe_adapter import recipe_enabled


def get_recipe_parser():
    """Return DeepSeekRecipeResponseParser when deepseek-recipe integration is
    active."""
    if not recipe_enabled():
        return None
    from ._deepseek_recipe import DeepSeekRecipeResponseParser
    return DeepSeekRecipeResponseParser


DeepSeekRecipeResponseParser = get_recipe_parser()
