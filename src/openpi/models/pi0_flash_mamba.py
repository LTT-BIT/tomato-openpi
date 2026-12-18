"""Orthogonal expert architecture and prediction-space choices on the native loader."""

from dataclasses import dataclass
from dataclasses import field

from flax import nnx
from flax.nnx import bridge
import jax
import jax.numpy as jnp

from openpi.models import gemma
from openpi.models import model as model_lib
from openpi.models import siglip
from openpi.models.mamba3.action_expert import MambaActionExpert
from openpi.models.mamba3.config import Mamba3Config
from openpi.models.mamba3.context_compressor import ContextCompressor
from openpi.models.pi0 import Pi0
from openpi.models.pi0 import make_attn_mask
from openpi.models.pi0_flash import Pi0Flash
from openpi.models.pi0_flash_delta_t3 import FlashDeltaT3WeightLoader
from openpi.models.pi0_flash_delta_t3 import Pi0FlashDeltaT3
from openpi.models.pi0_flash_delta_t3 import Pi0FlashDeltaT3Config


@dataclass(frozen=True)
class HybridConfig(Pi0FlashDeltaT3Config):
    freeze_vlm: bool = False
    network_architecture: str = "mamba"
    output_format: str = "flash"
    delta: bool = False
    timestamp: bool = False
    correlation_beta: float = 0.0
    mamba: Mamba3Config = field(default_factory=Mamba3Config)
    mamba_depth: int = 4
    mamba_mlp_dim: int = 2048
    film_mlp_dim: int = 2048
    context_heads: int = 8
    context_vision_tokens: int = 44
    context_language_tokens: int = 16
    context_global_tokens: int = 4

    def __post_init__(self):
        super().__post_init__()
        if self.network_architecture not in ("transformer", "mamba") or self.output_format not in ("flash", "pi05"):
            raise ValueError("Choose transformer/mamba and flash/pi05 independently")
        if self.network_architecture == "mamba":
            for name in (
                "mamba_depth",
                "mamba_mlp_dim",
                "film_mlp_dim",
                "context_heads",
                "context_vision_tokens",
                "context_language_tokens",
                "context_global_tokens",
            ):
                if type(getattr(self, name)) is not int or getattr(self, name) <= 0:
                    raise ValueError(f"{name} must be a positive integer")
            if self.dtype != self.mamba.dtype or self.mamba.hidden_size % self.context_heads:
                raise ValueError("Mamba/VLM dtype must match and context heads must divide width")

    def load_pytorch(self, train_config, weight_path):
        raise ValueError("Hybrid Transformer/Mamba and FLASH/pi05 models use the JAX training entry only")

    def create(self, rng):
        if self.output_format == "flash":
            cls = MambaFlash if self.network_architecture == "mamba" else Pi0FlashDeltaT3
        else:
            cls = MambaActions if self.network_architecture == "mamba" else TransformerActions
        return cls(self, rngs=nnx.Rngs(rng))


@dataclass(frozen=True)
class HybridWeightLoader:
    params_path: str
    network_architecture: str
    skip_on_mismatch_regex: str = ".*(action_in_proj|action_out_proj|state_proj).*"

    def load(self, params):
        if self.network_architecture == "transformer":
            return FlashDeltaT3WeightLoader(self.params_path, self.skip_on_mismatch_regex).load(params)
        from openpi.training.mamba_weight_loader import MambaVlmInitLoader

        weights = {k: v for k, v in params.items() if not k.startswith("t3_")}
        result = MambaVlmInitLoader(self.params_path).load(weights)
        result.update({k: v for k, v in params.items() if k.startswith("t3_")})
        return result


def init_codec(model, config):
    from openpi.training.flash_delta_t3_data import load

    model.delta = config.delta
    model.timestamp = config.timestamp
    model.beta = config.correlation_beta
    for name, value in load(config).items():
        # Like main's PaperNoise, beta=0 needs no device correlation state.
        # Orbax also disallows zero-sized leaves in full training checkpoints.
        if value.size:
            setattr(model, "t3_" + name, nnx.Variable(jnp.asarray(value)))


class MambaCondition:
    embed_prefix = Pi0.embed_prefix

    def init_mamba(self, config, rngs):
        model_lib.BaseModel.__init__(self, config.action_dim, config.action_horizon, config.max_token_len)
        self.image_keys = config.image_keys
        self.rtc_max_delay = 0
        vlm = gemma.get_config(config.paligemma_variant)
        llm = bridge.ToNNX(gemma.Module(configs=[vlm], embed_dtype=config.dtype, adarms=True))
        llm.lazy_init(rngs=rngs, method="init", use_adarms=[False])
        img = bridge.ToNNX(
            siglip.Module(
                num_classes=vlm.width, variant="So400m/14", pool_type="none", scan=True, dtype_mm=config.dtype
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.context_compressor = ContextCompressor(
            vlm.width,
            config.mamba.hidden_size,
            config.mamba_mlp_dim,
            config.context_heads,
            vision_tokens=config.context_vision_tokens,
            language_tokens=config.context_language_tokens,
            global_tokens=config.context_global_tokens,
            dtype=config.dtype,
            rngs=rngs,
        )
        self.action_expert = MambaActionExpert(
            config.mamba, config.action_dim, config.mamba_depth, config.mamba_mlp_dim, config.film_mlp_dim, rngs=rngs
        )

    def encode_condition(self, observation):
        if set(observation.images) != set(self.image_keys):
            raise ValueError("Mamba requires the explicitly configured camera slots")
        tokens, mask, ar = self.embed_prefix(observation)
        (hidden,), _ = self.PaliGemma.llm(
            [tokens], mask=make_attn_mask(mask, ar), positions=jnp.cumsum(mask, axis=1) - 1
        )
        language_length = 0 if observation.tokenized_prompt is None else observation.tokenized_prompt.shape[1]
        condition = self.context_compressor(hidden, mask, hidden.shape[1] - language_length)
        return None, self.action_expert.prepare_condition(condition)


class MambaFlash(MambaCondition, Pi0FlashDeltaT3):
    def coefficient_velocity(self, coeff, time, prefix_mask, condition):
        del prefix_mask
        return self.polynomial.mask(self.action_expert(self.polynomial.mask(coeff), time, condition))

    def __init__(self, config, rngs):
        self.init_mamba(config, rngs)
        Pi0Flash.setup_flash(self, config)
        init_codec(self, config)


class ActionOutput:
    def codec(self, values, anchor, indices, *, inverse=False):
        from openpi.shared.flash_delta_t3 import decode
        from openpi.shared.flash_delta_t3 import encode

        del indices  # The action bundle has exactly the 50 predicted positions.
        return (decode if inverse else encode)(
            values,
            anchor,
            self.t3_mean.value,
            self.t3_std.value,
            self.t3_low.value,
            self.t3_high.value,
            timestamp=self.timestamp,
            delta=self.delta,
        )

    def noise(self, rng, shape):
        # main's PaperNoise prior: time-major flattened action correlation.
        value = jax.random.normal(rng, shape)
        if not self.beta:
            return value
        return (value.reshape(*shape[:-2], 2900) @ self.t3_cholesky.value.T).reshape(shape)

    def loss_components(self, rng, observation, *, history, target_ext, train=False, augmentation_rng=None):
        actions = self.codec(target_ext[:, 2:52], history[:, -1], slice(2, 52))
        loss = self.action_loss(rng, observation, actions, train=train, augmentation_rng=augmentation_rng).mean(-1)
        return {"loss": loss, "flow_matching_loss": loss, "polynomial_consistency_loss": jnp.zeros_like(loss)}

    def sample_actions(self, rng, observation, *, history, num_steps=10):
        normalized = self.normalized_sample(rng, observation, num_steps=num_steps)
        return self.codec(normalized, history[:, -1], slice(2, 52), inverse=True)


class TransformerActions(ActionOutput, Pi0):
    action_loss = Pi0.compute_loss
    normalized_sample = Pi0.sample_actions

    def __init__(self, config, rngs):
        super().__init__(config, rngs)
        init_codec(self, config)


class MambaActions(ActionOutput, MambaCondition, model_lib.BaseModel):
    def __init__(self, config, rngs):
        self.init_mamba(config, rngs)
        init_codec(self, config)

    def action_loss(self, rng, observation, actions, *, train=False, augmentation_rng=None):
        pre_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = model_lib.preprocess_observation(
            pre_rng if augmentation_rng is None else augmentation_rng,
            observation,
            train=train,
            image_keys=self.image_keys,
        )
        epsilon = self.noise(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, actions.shape[:-2]) * 0.999 + 0.001
        noisy = time[:, None, None] * epsilon + (1 - time[:, None, None]) * actions
        _, condition = self.encode_condition(observation)
        velocity = self.action_expert(noisy, time, condition)
        return jnp.mean((velocity - (epsilon - actions)) ** 2, axis=-1)

    def compute_loss(self, rng, observation, actions, *, train=False, augmentation_rng=None):
        return self.action_loss(rng, observation, actions, train=train, augmentation_rng=augmentation_rng)

    def normalized_sample(self, rng, observation, *, num_steps):
        if type(num_steps) is not int or num_steps <= 0:
            raise ValueError("num_steps must be a positive static integer")
        observation = model_lib.preprocess_observation(None, observation, train=False, image_keys=self.image_keys)
        _, condition = self.encode_condition(observation)
        x = self.noise(rng, (observation.state.shape[0], self.action_horizon, self.action_dim))

        def advance(i, actions):
            time = jnp.full((actions.shape[0],), 1.0 - i / num_steps)
            return actions - self.action_expert(actions, time, condition) / num_steps

        return jax.lax.fori_loop(0, num_steps, advance, x)
