import argparse
import torch
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader

from trainer  import run_experiment
from evaluate import plot_gate_distribution, plot_training_curves, print_summary_table

_CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
_CIFAR10_STD  = (0.2470, 0.2435, 0.2616)


def build_loaders(batch_size: int, data_root: str = "./data") -> tuple:
    train_tfm = T.Compose([
        T.RandomHorizontalFlip(),
        T.RandomCrop(32, padding=4),
        T.ToTensor(),
        T.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
    ])
    test_tfm = T.Compose([
        T.ToTensor(),
        T.Normalize(_CIFAR10_MEAN, _CIFAR10_STD),
    ])
    train_set = torchvision.datasets.CIFAR10(data_root, train=True,  download=True, transform=train_tfm)
    test_set  = torchvision.datasets.CIFAR10(data_root, train=False, download=True, transform=test_tfm)

    kw = dict(num_workers=2, pin_memory=True, persistent_workers=True)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  **kw)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, **kw)
    return train_loader, test_loader


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Self-Pruning Neural Network on CIFAR-10",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--lambdas",    type=float, nargs="+", default=[1e-4, 1e-3, 1e-2], metavar="λ")
    p.add_argument("--epochs",     type=int,   default=20)
    p.add_argument("--batch-size", type=int,   default=256)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--data-root",  type=str,   default="./data")
    return p.parse_args()


def main() -> None:
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("╔══════════════════════════════════════════════╗")
    print("║       Self-Pruning Neural Network            ║")
    print("║       CIFAR-10 · Gated Weight Pruning        ║")
    print("╚══════════════════════════════════════════════╝")
    print(f"\n  Device     : {device}")
    print(f"  λ values   : {args.lambdas}")
    print(f"  Epochs     : {args.epochs}")
    print(f"  Batch size : {args.batch_size}")
    print(f"  LR         : {args.lr}\n")

    train_loader, test_loader = build_loaders(args.batch_size, args.data_root)

    results = [
        run_experiment(
            lam=lam, train_loader=train_loader, test_loader=test_loader,
            device=device, epochs=args.epochs, lr=args.lr,
        )
        for lam in args.lambdas
    ]

    print_summary_table(results)
    plot_gate_distribution(results)
    plot_training_curves(results)
    print("\n[✓] Done. Check gate_distribution.png and training_curves.png.\n")


if __name__ == "__main__":
    main()
