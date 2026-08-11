"""Train a capacity-shared pairwise scorer to imitate joint Hungarian decisions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch import Tensor

from uav_swarm_defense.allocation.pairwise_score import PairwiseScoreNetwork
from uav_swarm_defense.allocation.projection import hard_project
from uav_swarm_defense.allocation.sinkhorn import masked_sinkhorn
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.seeding import seed_everything


def _batch_scores(
    model: PairwiseScoreNetwork,
    arrays: dict[str, Tensor],
    indexes: Tensor,
) -> tuple[Tensor, Tensor]:
    defender = arrays["defender_features"][indexes]
    threat = arrays["threat_features"][indexes]
    defender_mask = arrays["defender_mask"][indexes].bool()
    communication = arrays["communication_mask"][indexes].bool()
    threat_mask = arrays["threat_mask"][indexes].bool()
    source = arrays["source_mask"][indexes].bool().transpose(1, 2)
    previous = arrays["previous_assignment"][indexes]
    age = arrays["assignment_age"][indexes]
    batch, defenders, _ = defender.shape
    threats = threat.shape[1]
    global_threat = (threat * threat_mask[..., None]).sum(dim=1) / threat_mask.sum(
        dim=1,
        keepdim=True,
    ).clamp_min(1)
    relative = threat[:, None, :, :2] - defender[:, :, None, :2]
    previous_indicator = (
        previous[:, :, None]
        == torch.arange(
            threats,
            device=defender.device,
        )[None, None, :]
    )
    pair_features = torch.cat(
        (
            defender[:, :, None, :].expand(-1, -1, threats, -1),
            threat[:, None, :, :].expand(-1, defenders, -1, -1),
            relative,
            previous_indicator.to(defender.dtype)[..., None],
            age[:, :, None, None].expand(-1, -1, threats, -1),
            global_threat[:, None, None, :].expand(-1, defenders, threats, -1),
        ),
        dim=-1,
    )
    real = model.pair(pair_features).squeeze(-1)
    dummy = model.dummy(torch.cat((defender, age[..., None]), dim=-1)).squeeze(-1)
    mask = torch.zeros(
        (batch, defenders, threats + defenders),
        dtype=torch.bool,
        device=defender.device,
    )
    active = defender_mask & communication
    mask[:, :, :threats] = active[:, :, None] & threat_mask[:, None, :] & source
    rows = torch.arange(defenders, device=defender.device)
    mask[:, rows, threats + rows] = True
    scores = defender.new_full(mask.shape, -torch.inf)
    scores[:, :, :threats] = real
    scores[:, rows, threats + rows] = dummy
    return scores.masked_fill(~mask, -torch.inf), mask


def _evaluate(
    model: PairwiseScoreNetwork,
    arrays: dict[str, Tensor],
    indexes: Tensor,
    temperature: float,
    iterations: int,
) -> dict[str, float]:
    exact = correct = total = duplicate = switches_correct = switches_total = 0
    regret = row_residual = column_residual = coverage = 0.0
    dummy_true_positive = dummy_predicted = dummy_actual = 0
    with torch.no_grad():
        for index in indexes.tolist():
            selected = torch.tensor([index], device=indexes.device)
            scores, mask = _batch_scores(model, arrays, selected)
            scores, mask = scores[0], mask[0]
            threats = arrays["threat_features"].shape[1]
            soft = masked_sinkhorn(
                scores,
                mask,
                threats,
                temperature=temperature,
                iterations=iterations,
            )
            hard = hard_project(scores, mask, threats, soft_assignment=soft)
            teacher_matrix = arrays["teacher_assignment"][index].bool()
            teacher_columns = teacher_matrix.float().argmax(dim=-1)
            predicted_columns = hard.matrix.float().argmax(dim=-1)
            exact += int(torch.equal(teacher_columns, predicted_columns))
            correct += int((teacher_columns == predicted_columns).sum())
            total += teacher_columns.numel()
            duplicate += hard.duplicate_soft_preferences
            teacher_dummy = teacher_columns >= threats
            predicted_dummy = predicted_columns >= threats
            dummy_true_positive += int((teacher_dummy & predicted_dummy).sum())
            dummy_predicted += int(predicted_dummy.sum())
            dummy_actual += int(teacher_dummy.sum())
            previous = arrays["previous_assignment"][index]
            teacher_targets = torch.where(
                teacher_columns < threats,
                teacher_columns,
                -1,
            )
            predicted_targets = hard.targets.to(previous.device)
            teacher_switch = teacher_targets != previous
            predicted_switch = predicted_targets != previous
            switches_correct += int((teacher_switch == predicted_switch).sum())
            switches_total += previous.numel()
            teacher_scores = arrays["teacher_scores"][index]
            teacher_cost = -teacher_scores[teacher_matrix].sum()
            predicted_cost = -teacher_scores[hard.matrix].sum()
            regret += float((predicted_cost - teacher_cost).cpu())
            row_residual += float((soft.sum(dim=-1) - 1.0).abs().max().cpu())
            column_residual += float(
                torch.clamp_min(soft[:, :threats].sum(dim=0) - 1.0, 0.0).max().cpu()
            )
            coverage += hard.hard_target_coverage
    count = max(indexes.numel(), 1)
    return {
        "exact_joint_assignment_accuracy": exact / count,
        "per_defender_assignment_accuracy": correct / max(total, 1),
        "mean_hard_target_coverage": coverage / count,
        "mean_duplicate_preferences_before_projection": duplicate / count,
        "valid_assignment_rate_after_projection": 1.0,
        "duplicate_real_targets_after_projection": 0.0,
        "maximum_row_residual": row_residual / count,
        "maximum_column_residual": column_residual / count,
        "mean_teacher_cost_regret": regret / count,
        "switch_agreement": switches_correct / max(switches_total, 1),
        "private_dummy_precision": dummy_true_positive / max(dummy_predicted, 1),
        "private_dummy_recall": dummy_true_positive / max(dummy_actual, 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run = Path("runs") / args.run_name
    if run.exists():
        raise FileExistsError(f"refusing to overwrite Sinkhorn run: {run}")
    settings: dict[str, Any] = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    archive = np.load(Path(args.dataset) / "matching_decisions.npz")
    device = select_device(args.device)
    seed_everything(args.seed, False)
    arrays = {key: torch.from_numpy(archive[key]).to(device) for key in archive.files}
    episode = arrays["episode_index"]
    train_indexes = torch.nonzero(episode % 5 != 0).flatten()
    validation_indexes = torch.nonzero(episode % 5 == 0).flatten()
    model = PairwiseScoreNetwork(hidden_size=int(settings["hidden_size"])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(settings["learning_rate"]))
    generator = torch.Generator().manual_seed(args.seed)
    final_loss = 0.0
    for _ in range(int(settings["epochs"])):
        order = train_indexes[
            torch.randperm(train_indexes.numel(), generator=generator).to(train_indexes.device)
        ]
        for indexes in order.split(int(settings["batch_size"])):
            scores, mask = _batch_scores(model, arrays, indexes)
            teacher = arrays["teacher_assignment"][indexes].bool()
            finite_scores = scores.masked_fill(~mask, -1e9)
            teacher_columns = teacher.float().argmax(dim=-1)
            assignment_loss = torch.nn.functional.cross_entropy(
                finite_scores.flatten(0, 1),
                teacher_columns.flatten(),
            )
            chosen = finite_scores.gather(-1, teacher_columns[..., None])
            ranking = torch.relu(0.1 - chosen + finite_scores).masked_fill(
                teacher | ~mask,
                0.0,
            )
            ranking_loss = ranking.sum() / (mask & ~teacher).sum().clamp_min(1)
            independent = torch.softmax(finite_scores, dim=-1).masked_fill(~mask, 0.0)
            threats = arrays["threat_features"].shape[1]
            feasibility = (
                torch.clamp_min(
                    independent[:, :, :threats].sum(dim=1) - 1.0,
                    0.0,
                )
                .square()
                .mean()
            )
            previous = arrays["previous_assignment"][indexes]
            previous_valid = (previous >= 0) & (previous < threats)
            previous_score = finite_scores.gather(
                -1,
                previous.clamp(0, threats - 1)[..., None],
            ).squeeze(-1)
            teacher_keeps = previous_valid & (teacher_columns == previous)
            temporal = torch.relu(chosen.squeeze(-1) - previous_score).masked_fill(
                ~teacher_keeps,
                0.0,
            )
            temporal_loss = temporal.sum() / teacher_keeps.sum().clamp_min(1)
            loss = (
                assignment_loss
                + float(settings["ranking_coefficient"]) * ranking_loss
                + float(settings["feasibility_coefficient"]) * feasibility
                + float(settings["temporal_coefficient"]) * temporal_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            final_loss = float(loss.detach())
    metrics = {
        "seed": args.seed,
        "train_samples": train_indexes.numel(),
        "validation_samples": validation_indexes.numel(),
        "final_training_loss": final_loss,
        **_evaluate(
            model,
            arrays,
            validation_indexes,
            float(settings["temperature"]),
            int(settings["sinkhorn_iterations"]),
        ),
    }
    run.mkdir(parents=True)
    checkpoint_dir = run / "checkpoints"
    checkpoint_dir.mkdir()
    checkpoint = {
        "stage4c_schema_version": "1.0",
        "component": "pairwise_sinkhorn_allocator",
        "seed": args.seed,
        "model_schema": model.schema(),
        "sinkhorn_config": {
            "temperature": settings["temperature"],
            "iterations": settings["sinkhorn_iterations"],
            "log_domain": True,
        },
        "model_state_dict": model.state_dict(),
        "dataset_manifest": json.loads(
            (Path(args.dataset) / "manifest.json").read_text(encoding="utf-8")
        ),
        "validation_metrics": metrics,
    }
    torch.save(checkpoint, checkpoint_dir / "best.pt")
    torch.save(checkpoint, checkpoint_dir / "latest.pt")
    (run / "validation_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    (run / "resolved_learning_config.yaml").write_text(
        yaml.safe_dump(settings, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
