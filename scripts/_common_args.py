"""Arguments shared by run_sft.py and evaluate.py."""


def add_data_args(p):
    p.add_argument("--data", required=True,
                   help="Local folder with train/val/test jsonl, or hf:<path in synth-senate/data>")
    p.add_argument("--prompt-field", default="messages")
    p.add_argument("--answer-field", default="label")
    p.add_argument("--chat-template", action="store_true",
                   help="Use the chat template for plain-text prompts (chat-turn prompts always use it)")
    p.add_argument("--system", default=None, help="Optional system message (chat mode only)")
    p.add_argument("--max-prompt-tokens", type=int, default=16384,
                   help="Cut longer prompts from the left (keeps the vote question at the end). "
                        "16384 keeps every G1 prompt whole (max ~13.5k tokens).")
    p.add_argument("--choices", default="Yea,Nay", help="Comma-separated answer options")
