import os
import random
import warnings

import numpy as np
import torch
from sklearn.metrics import precision_recall_curve
from torch_geometric.loader import LinkNeighborLoader

import wandb
from models.graphids import GraphIDS
from utils.dataloaders import NetFlowDataset
from utils.parser import Parser
from utils.plots import plot_attack_score_distributions, plot_precision_recall_auc_curve
from utils.trainers import test, train_encoder

# Suppress this warning: even if in prototype stage, it works correctly for our use case
warnings.filterwarnings(
    "ignore", message="The PyTorch API of nested tensors is in prototype stage"
)

device = "cuda" if torch.cuda.is_available() else "cpu"
# device = "cpu"


def set_seed(seed):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_link_loader(graph, fanout_list, batch_size, shuffle, num_workers, drop_last):
    return LinkNeighborLoader(
        data=graph,
        num_neighbors=fanout_list,
        edge_label_index=graph.edge_index,
        edge_label=graph.edge_labels,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=False,
        drop_last=drop_last,
    )


def main(run):
    config = run.config

    set_seed(config.seed)

    dataset = NetFlowDataset(
        name=config.dataset,
        data_dir=config.data_dir,
        force_reload=config.reload_dataset,
        fraction=config.fraction,
        data_type=config.data_type,
        seed=config.seed,
    )

    ndim_in = dataset.num_node_features
    edim_in = dataset.num_edge_features
    print("Number of features:", edim_in)

    model = GraphIDS(
        ndim_in=ndim_in,
        edim_in=edim_in,
        edim_out=config.edim_out,
        embed_dim=config.ae_embedding_dim,
        num_heads=4,
        num_layers=config.num_layers,
        window_size=config.window_size,
        dropout=config.dropout,
        ae_dropout=config.ae_dropout,
        positional_encoding=config.positional_encoding,
        agg_type=config.agg_type,
        mask_ratio=config.mask_ratio,
        ae_type=config.ae_type,
        kl_weight=config.kl_weight,
        sparsity_weight=config.sparsity_weight,
        target_sparsity=config.target_sparsity,
        noise_factor=config.noise_factor,
    ).to(device)

    optimizer = torch.optim.AdamW(
        [
            {  # Higher weight decay for embedding layer
                "params": model.encoder.parameters(),
                "weight_decay": config.weight_decay,
            },
            {  # Lower weight decay for the transformer
                "params": model.transformer.parameters(),
                "weight_decay": config.ae_weight_decay,
            },
        ],
        lr=config.learning_rate,
    )
    checkpoint = config.checkpoint
    if checkpoint is not None and os.path.exists(checkpoint):
        print("Loading model from checkpoint")
        start_epoch, threshold = model.load_checkpoint(checkpoint, optimizer)
        run.config.epoch = start_epoch
    else:
        checkpoint_id = run.name if config.wandb else config.seed
        checkpoint = f"checkpoints/GraphIDS_{config.dataset}_{checkpoint_id}.ckpt"
        os.makedirs(os.path.dirname(checkpoint), exist_ok=True)
        start_epoch = 0
        threshold = None

    shuffle = config.positional_encoding == "None"
    fanout_list = [config.fanout] if config.fanout != -1 else [-1]

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    cpu_count = os.cpu_count()
    # recommended_workers = min(cpu_count, 6) if cpu_count is not None else 0
    recommended_workers = 0
    if start_epoch >= config.num_epochs or config.test:
        print("Model already trained")
    else:
        train_loader = build_link_loader(
            dataset.train_graph,
            fanout_list,
            config.batch_size,
            shuffle,
            recommended_workers,
            True,
        )
        val_loader = build_link_loader(
            dataset.val_graph,
            fanout_list,
            config.batch_size,
            shuffle,
            recommended_workers,
            True,
        )
        test_loader = build_link_loader(
            dataset.test_graph,
            fanout_list,
            config.batch_size,
            shuffle,
            recommended_workers,
            False,
        )
        print("Starting training...")
        model, threshold = train_encoder(
            model,
            config.window_size,
            config.step_percent,
            config.ae_batch_size,
            train_loader,
            val_loader,
            test_loader,
            start_epoch,
            config.num_epochs,
            optimizer,
            run,
            config.patience,
            checkpoint,
        )

    evaluation_test_graph = dataset.get_test_graph(
        include_attack_types=config.attack_plots
    )
    evaluation_test_loader = build_link_loader(
        evaluation_test_graph,
        fanout_list,
        config.batch_size,
        False if config.attack_plots else shuffle,
        recommended_workers,
        False,
    )

    print("Evaluating on test set...")
    test_f1, test_pr_auc, errors, test_labels, prediction_time = test(
        model,
        evaluation_test_loader,
        config.ae_batch_size,
        config.window_size,
        device,
        threshold=threshold,
    )
    num_test_samples = max(int(test_labels.numel()), 1)
    prediction_time_per_sample = prediction_time / num_test_samples
    effective_threshold = (
        float(threshold) if threshold is not None else float(errors.mean().item())
    )
    precision, recall, _ = precision_recall_curve(test_labels.cpu(), errors.cpu())
    if config.save_curve:
        os.makedirs("curves", exist_ok=True)
        np.savez(
            f"curves/precision_recall_{run.name}.npz",
            precision=precision,
            recall=recall,
        )
        saved_curve_path = plot_precision_recall_auc_curve(
            precision,
            recall,
            test_pr_auc,
            output_dir=os.path.join("figures", "curves"),
            dataset_name=config.dataset,
            run_name=run.name,
            ae_type=config.ae_type,
            seed=config.seed,
        )
        print(f"Saved PR-AUC plot to {saved_curve_path}")
        try:
            run.log(
                {
                    "Precision-Recall Curve": wandb.plot.pr_curve(
                        y_true=test_labels.cpu().numpy(),
                        y_probas=errors.cpu().numpy(),
                        title="Precision-Recall Curve",
                    ),
                }
            )
        except Exception as exc:
            print(f"Skipping W&B PR curve logging: {exc}")
    test_pred = (errors > effective_threshold).int()
    if config.attack_plots:
        saved_plots = plot_attack_score_distributions(
            errors,
            test_labels,
            evaluation_test_graph.edge_attack_ids.cpu(),
            dataset.test_attack_type_names,
            effective_threshold,
            output_dir=os.path.join("figures", "attack_scores"),
            dataset_name=config.dataset,
            run_name=run.name,
            ae_type=config.ae_type,
            seed=config.seed,
        )
        print(f"Saved {len(saved_plots)} attack score plots to figures\\attack_scores")
    print(f"Test macro F1-score: {test_f1:.4f}")
    print(f"Test PR-AUC: {test_pr_auc:.4f}")
    print(f"Test prediction time: {prediction_time:.4f} seconds")
    print(
        "Test average prediction time per sample: "
        f"{prediction_time_per_sample:.8f} seconds"
    )
    if torch.cuda.is_available():
        peak_memory_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
        print(f"Peak GPU memory usage: {peak_memory_mb:.2f} MB")
    else:
        peak_memory_mb = 0
    run.log(
        {
            "final_test_f1": test_f1,
            "final_test_pr_auc": test_pr_auc,
            "test_threshold": effective_threshold,
            "test_prediction_time": prediction_time,
            "test_prediction_time_per_sample": prediction_time_per_sample,
            "peak_gpu_memory_mb": peak_memory_mb,
            "Validation Confusion Matrix": wandb.plot.confusion_matrix(
                y_true=test_labels.ravel().tolist(),
                preds=test_pred.ravel().tolist(),
                class_names=["Benign", "Malicious"],
                title="Validation Confusion Matrix",
            ),
        }
    )
    run.finish()


if __name__ == "__main__":
    args = Parser().parse_args()
    if args.config is not None:
        config = args.config
    else:
        config = {
            "data_type": args.data_type,
            "dataset": args.dataset,
            "num_epochs": args.num_epochs,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "ae_weight_decay": args.ae_weight_decay,
            "edim_out": args.edim_out,
            "batch_size": args.batch_size,
            "fanout": args.fanout,
            "agg_type": args.agg_type,
            "num_layers": args.num_layers,
            "mask_ratio": args.mask_ratio,
            "patience": args.patience,
            "ae_batch_size": args.ae_batch_size,
            "window_size": args.window_size,
            "step_percent": args.step_percent,
            "ae_embedding_dim": args.ae_embedding_dim,
            "ae_dropout": args.ae_dropout,
            "dropout": args.dropout,
            "positional_encoding": args.positional_encoding,
            "fraction": args.fraction,
            "ae_type": args.ae_type,
            "kl_weight": args.kl_weight,
            "sparsity_weight": args.sparsity_weight,
            "target_sparsity": args.target_sparsity,
            "noise_factor": args.noise_factor,
        }
    if not args.wandb:
        os.environ["WANDB_MODE"] = "offline"

    run = wandb.init(project="GraphIDS", config=config)

    # Set of parameters that must be passed via command line
    run.config["data_dir"] = args.data_dir
    run.config["checkpoint"] = args.checkpoint
    run.config["reload_dataset"] = args.reload_dataset
    run.config["test"] = args.test
    run.config["save_curve"] = args.save_curve
    run.config["attack_plots"] = args.attack_plots
    run.config["seed"] = args.seed
    run.config["wandb"] = args.wandb

    main(run)
