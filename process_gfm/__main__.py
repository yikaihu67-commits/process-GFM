"""
Entry point for `python -m process_gfm`.

Usage:
    python -m process_gfm pretrain  --logs data/*.csv
    python -m process_gfm finetune  --log data/bpi2017.csv --pretrained checkpoints/pretrained.pt
    python -m process_gfm evaluate  --log data/bpi2017.csv --checkpoint checkpoints/finetuned.pt
"""

import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(
            "ProcessGFM: Graph Foundation Model for Predictive Process Monitoring\n"
            "\n"
            "Usage:\n"
            "  python -m process_gfm pretrain  [args]   Self-supervised pretraining\n"
            "  python -m process_gfm finetune  [args]   Multi-task fine-tuning\n"
            "  python -m process_gfm evaluate  [args]   Evaluation\n"
            "\n"
            "Add --help after a command for detailed options."
        )
        sys.exit(0)

    command = sys.argv[1]
    sys.argv = [sys.argv[0]] + sys.argv[2:]  # Strip the command from argv

    if command == "pretrain":
        from .pretrain import main as run
    elif command == "finetune":
        from .finetune import main as run
    elif command == "evaluate":
        from .evaluate import main as run
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)

    run()


if __name__ == "__main__":
    main()
