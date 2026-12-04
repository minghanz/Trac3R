# Modified by the Trac3R authors (2026) from the Tencent Hunyuan3D-2.1 file utils/misc.py. See LICENSE and Notice.txt.
# -*- coding: utf-8 -*-

import importlib


def get_obj_from_str(string):
    """'package.module.Name' -> the object."""
    module, cls = string.rsplit(".", 1)
    return getattr(importlib.import_module(module, package=None), cls)


def instantiate_from_config(config, **kwargs):
    """Build config["target"] with config["params"]; params override kwargs."""
    if "target" not in config:
        raise KeyError("Expected key `target` to instantiate.")

    cls = get_obj_from_str(config["target"])
    params = config.get("params", dict())
    kwargs.update(params)
    return cls(**kwargs)
