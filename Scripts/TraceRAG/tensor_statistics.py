"""Aggregate transcoder feature activations and error-vector norms.

    python Scripts/TraceRAG/tensor_statistics.py
    python Scripts/TraceRAG/tensor_statistics.py --config configs/palma.yaml
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from tqdm import tqdm

from Scripts.common.config import Config, config_from_cli
from Scripts.common.io import iter_jsonl
from Scripts.common.paths import RunLayout
from Scripts.common.utils import line_len


@dataclass
class RunningStatistics:
    feature_fire_count: torch.Tensor
    feature_activation_sum: torch.Tensor
    feature_activation_sum_of_squares: torch.Tensor
    feature_activation_min: torch.Tensor
    feature_activation_max: torch.Tensor
    error_fire_count: torch.Tensor
    error_norm_sum: torch.Tensor
    error_norm_sum_of_squares: torch.Tensor
    error_norm_min: torch.Tensor
    error_norm_max: torch.Tensor
    token_count: int = 0
    example_count: int = 0

    @classmethod
    def empty(cls, n_layers: int, n_features: int) -> RunningStatistics:
        return cls(
            feature_fire_count=torch.zeros(
                n_layers, n_features, dtype=torch.int32
            ),
            feature_activation_sum=torch.zeros(
                n_layers, n_features, dtype=torch.float64
            ),
            feature_activation_sum_of_squares=torch.zeros(
                n_layers, n_features, dtype=torch.float64
            ),
            feature_activation_min=torch.full(
                (n_layers, n_features), torch.inf, dtype=torch.float32
            ),
            feature_activation_max=torch.full(
                (n_layers, n_features), -torch.inf, dtype=torch.float32
            ),
            error_fire_count=torch.zeros(n_layers, dtype=torch.int32),
            error_norm_sum=torch.zeros(n_layers, dtype=torch.float64),
            error_norm_sum_of_squares=torch.zeros(n_layers, dtype=torch.float64),
            error_norm_min=torch.full((n_layers,), torch.inf, dtype=torch.float32),
            error_norm_max=torch.full((n_layers,), -torch.inf, dtype=torch.float32),
        )

    def update(
        self,
        layer_ids: torch.Tensor,
        token_positions: torch.Tensor,
        feature_ids: torch.Tensor,
        activations: torch.Tensor,
        error_norms: torch.Tensor,
        position_mask: torch.Tensor,
    ) -> None:
        """Accumulate one example over the selected token positions."""
        n_positions = int(position_mask.sum())
        self.example_count += 1
        self.token_count += n_positions

        event_mask = position_mask[token_positions] & activations.ne(0)
        event_layers = layer_ids[event_mask]
        event_features = feature_ids[event_mask]
        event_values = activations[event_mask].float()
        flat_indices = event_layers * self.feature_fire_count.shape[1] + event_features

        self.feature_fire_count.view(-1).scatter_add_(
            0,
            flat_indices,
            torch.ones_like(flat_indices, dtype=torch.int32),
        )
        self.feature_activation_sum.view(-1).scatter_add_(
            0, flat_indices, event_values.double()
        )
        self.feature_activation_sum_of_squares.view(-1).scatter_add_(
            0, flat_indices, event_values.double().square()
        )
        self.feature_activation_min.view(-1).scatter_reduce_(
            0, flat_indices, event_values, reduce="amin", include_self=True
        )
        self.feature_activation_max.view(-1).scatter_reduce_(
            0, flat_indices, event_values, reduce="amax", include_self=True
        )

        selected_errors = error_norms[:, position_mask].float()
        error_fired = selected_errors > 0
        self.error_fire_count += error_fired.sum(dim=1).to(torch.int32)
        self.error_norm_sum += selected_errors.double().sum(dim=1)
        self.error_norm_sum_of_squares += selected_errors.double().square().sum(dim=1)

        error_layers = error_fired.nonzero(as_tuple=True)[0]
        error_values = selected_errors[error_fired]
        self.error_norm_min.scatter_reduce_(
            0, error_layers, error_values, reduce="amin", include_self=True
        )
        self.error_norm_max.scatter_reduce_(
            0, error_layers, error_values, reduce="amax", include_self=True
        )

    def result(self) -> dict[str, int | torch.Tensor]:
        """Calculate raw and derived population statistics."""
        token_count = max(self.token_count, 1)
        fire_count = self.feature_fire_count.float()
        error_fire_count = self.error_fire_count.float()

        feature_mean_fired, feature_std_fired = mean_and_std(
            self.feature_activation_sum,
            self.feature_activation_sum_of_squares,
            self.feature_fire_count,
        )
        feature_mean_token, feature_std_token = mean_and_std(
            self.feature_activation_sum,
            self.feature_activation_sum_of_squares,
            self.token_count,
        )
        feature_min_fired, feature_max_fired, feature_min_token, feature_max_token = (
            extrema(
                self.feature_activation_min,
                self.feature_activation_max,
                self.feature_fire_count,
                self.token_count,
            )
        )

        error_mean_fired, error_std_fired = mean_and_std(
            self.error_norm_sum,
            self.error_norm_sum_of_squares,
            self.error_fire_count,
        )
        error_mean_token, error_std_token = mean_and_std(
            self.error_norm_sum,
            self.error_norm_sum_of_squares,
            self.token_count,
        )
        error_min_fired, error_max_fired, error_min_token, error_max_token = extrema(
            self.error_norm_min,
            self.error_norm_max,
            self.error_fire_count,
            self.token_count,
        )

        return {
            "example_count": self.example_count,
            "token_count": self.token_count,
            "feature_fire_count": self.feature_fire_count,
            "feature_activation_sum": self.feature_activation_sum,
            "feature_activation_sum_of_squares": (
                self.feature_activation_sum_of_squares
            ),
            "feature_fire_rate": fire_count / token_count,
            "feature_mean_activation_when_fired": feature_mean_fired,
            "feature_std_activation_when_fired": feature_std_fired,
            "feature_min_activation_when_fired": feature_min_fired,
            "feature_max_activation_when_fired": feature_max_fired,
            "feature_mean_activation_per_token": feature_mean_token,
            "feature_std_activation_per_token": feature_std_token,
            "feature_min_activation_per_token": feature_min_token,
            "feature_max_activation_per_token": feature_max_token,
            "error_fire_count": self.error_fire_count,
            "error_norm_sum": self.error_norm_sum,
            "error_norm_sum_of_squares": self.error_norm_sum_of_squares,
            "error_fire_rate": error_fire_count / token_count,
            "error_mean_norm_when_fired": error_mean_fired,
            "error_std_norm_when_fired": error_std_fired,
            "error_min_norm_when_fired": error_min_fired,
            "error_max_norm_when_fired": error_max_fired,
            "error_mean_norm_per_token": error_mean_token,
            "error_std_norm_per_token": error_std_token,
            "error_min_norm_per_token": error_min_token,
            "error_max_norm_per_token": error_max_token,
        }


def mean_and_std(
    value_sum: torch.Tensor,
    sum_of_squares: torch.Tensor,
    count: int | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return population mean and standard deviation, or zero when empty."""
    denominator = torch.as_tensor(count, dtype=torch.float64).clamp_min(1)
    mean = value_sum / denominator
    variance = (sum_of_squares / denominator - mean.square()).clamp_min(0)
    return mean, variance.sqrt()


def extrema(
    minimum: torch.Tensor,
    maximum: torch.Tensor,
    count: torch.Tensor,
    token_count: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return fired-only and all-token extrema, including implicit zeros."""
    fired = count > 0
    zeros = torch.zeros_like(minimum)
    minimum_fired = torch.where(fired, minimum, zeros)
    maximum_fired = torch.where(fired, maximum, zeros)
    includes_zero = count < token_count
    minimum_per_token = torch.where(
        includes_zero, torch.minimum(minimum_fired, zeros), minimum_fired
    )
    maximum_per_token = torch.where(
        includes_zero, torch.maximum(maximum_fired, zeros), maximum_fired
    )
    return minimum_fired, maximum_fired, minimum_per_token, maximum_per_token


def load_tensor(file_path: Path) -> torch.Tensor:
    """Statistics are accumulated on CPU one example at a time."""
    return torch.load(file_path, map_location="cpu", weights_only=True)


def coo_entries(
    tensor: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return layer IDs, token positions, feature IDs, and activation values."""
    tensor = tensor.coalesce()
    layer_ids, token_positions, feature_ids = tensor.indices()
    return layer_ids, token_positions, feature_ids, tensor.values()


def position_masks(
    n_positions: int,
    token_labels: list[int],
    verdict: str,
) -> dict[str, torch.Tensor]:
    """Build full, before, and after masks in activation-token coordinates."""
    positions = torch.arange(n_positions)
    valid = positions > 0  # circuit-tracer deliberately zeros the leading token

    if verdict == "grounded":
        return {"grounded": valid}
    if len(token_labels) > n_positions:
        raise ValueError("token_labels is longer than the activation sequence")

    last_label = len(token_labels) - 1 - token_labels[::-1].index(1)
    generated_text_start = n_positions - len(token_labels)
    last_hallucinated_position = generated_text_start + last_label

    return {
        "hallucinated": valid,
        "hallucinated_before": valid & (positions < last_hallucinated_position),
        "hallucinated_after": valid & (positions >= last_hallucinated_position),
    }


def statistics(
    input_path: Path,
    model_key: str,
) -> dict[str, dict[str, int | torch.Tensor]]:
    """Aggregate feature and error-node statistics for every available index.

    Feature results have shape ``[layer, feature_id]``. Error-node results have
    shape ``[layer]`` and summarize error-vector L2 norms over token positions.
    """
    running: dict[str, RunningStatistics] | None = None

    with torch.inference_mode():
        records = tqdm(
            iter_jsonl(input_path),
            total=line_len(input_path),
            desc="Tensor statistics",
            unit="record",
        )
        for example in records:
            response = example["responses"][model_key]
            annotation = response["annotate_tokens"]
            verdict = annotation["verdict"]
            if verdict not in {"grounded", "hallucinated"}:
                continue

            features = load_tensor(
                input_path.parent / response["transcoder_features"]
            )
            errors = load_tensor(
                input_path.parent / response["transcoder_error_vectors"]
            )
            layer_ids, token_positions, feature_ids, activations = coo_entries(
                features
            )

            n_layers, n_positions, n_features = features.shape
            if running is None:
                running = {
                    name: RunningStatistics.empty(n_layers, n_features)
                    for name in (
                        "grounded",
                        "hallucinated",
                        "hallucinated_before",
                        "hallucinated_after",
                    )
                }

            masks = position_masks(n_positions, annotation["token_labels"], verdict)
            error_norms = torch.linalg.vector_norm(errors.float(), dim=-1)

            for name, mask in masks.items():
                running[name].update(
                    layer_ids,
                    token_positions,
                    feature_ids,
                    activations,
                    error_norms,
                    mask,
                )
            del features, errors, error_norms

    return {name: values.result() for name, values in (running or {}).items()}


def run(cfg: Config) -> None:
    layout = RunLayout(cfg)
    settings = cfg.tensor_statistics
    input_path = layout.pick(settings.pipeline_path, layout.transcoder_features)
    output_path = layout.pick(settings.output_path, layout.tensor_statistics)
    model_key = cfg.model_key or cfg.model.name.rsplit("/", 1)[-1]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    layout.snapshot_config()
    result = statistics(input_path, model_key)
    torch.save(result, output_path)
    print(f"Saved statistics: {output_path}")


def main() -> None:
    run(config_from_cli(__doc__))


if __name__ == "__main__":
    main()
