from .fonts import SystemFontResolver
from .renderer import VisualSubstrateRenderer
from .types import DynamicRenderingPolicy, RendererPolicy, RenderingPolicy


def validate_rendering_config(rendering_config: object) -> RendererPolicy | None:
    if not isinstance(rendering_config, dict):
        raise ValueError("rendering must be a mapping")
    if "enabled" not in rendering_config:
        raise ValueError("Missing required config key: rendering.enabled")
    enabled = rendering_config["enabled"]
    if not isinstance(enabled, bool):
        raise ValueError("rendering.enabled must be a boolean")

    if "mode" in rendering_config:
        if not enabled:
            return None
        return DynamicRenderingPolicy.from_dict(rendering_config)

    allowed = {"enabled", "policy"}
    unknown = set(rendering_config) - allowed
    if unknown:
        raise ValueError(f"rendering contains unknown fields: {', '.join(sorted(unknown))}")

    policy = None
    if "policy" in rendering_config:
        policy_mapping = rendering_config["policy"]
        if not isinstance(policy_mapping, dict):
            raise ValueError("rendering.policy must be a mapping")
        policy = RenderingPolicy.from_dict(policy_mapping)
    if enabled and policy is None:
        raise ValueError("Missing required config key: rendering.policy")
    return policy if enabled else None


def build_renderer(rendering_config: dict) -> VisualSubstrateRenderer | None:
    policy = validate_rendering_config(rendering_config)
    if policy is None:
        return None
    return VisualSubstrateRenderer(
        policy=policy,
        fonts=SystemFontResolver.load(policy.font_family),
    )
