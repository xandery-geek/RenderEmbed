from importlib import import_module


_MODEL_EXPORTS = {
    "gemma3": ["BiGemma3", "BiGemmaProcessor3", "ColGemma3", "ColGemmaProcessor3"],
    "idefics3": ["BiIdefics3", "BiIdefics3Processor", "ColIdefics3", "ColIdefics3Processor"],
    "modernvbert": ["BiModernVBert", "BiModernVBertProcessor", "ColModernVBert", "ColModernVBertProcessor"],
    "paligemma": ["BiPali", "BiPaliProcessor", "BiPaliProj", "ColPali", "ColPaliProcessor"],
    "qwen2": ["BiQwen2", "BiQwen2Processor", "ColQwen2", "ColQwen2Processor"],
    "qwen2_5": [
        "BiQwen2_5", "BiQwen2_5_Processor", "ColQwen2_5", "ColQwen2_5_Processor",
        "MMQwen2_5_Processor", "RenderQwen2_5",
    ],
    "qwen3": [
        "BiQwen3", "BiQwen3Processor", "ColQwen3", "ColQwen3Processor",
    ],
    "qwen3_5": ["BiQwen3_5", "BiQwen3_5Processor", "ColQwen3_5", "ColQwen3_5Processor"],
    "qwen_omni": ["ColQwen2_5Omni", "ColQwen2_5OmniProcessor"],
}
_LAZY_EXPORTS = {name: module for module, names in _MODEL_EXPORTS.items() for name in names}
__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    try:
        module_name = _LAZY_EXPORTS[name]
    except KeyError as error:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from error
    value = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = value
    return value
