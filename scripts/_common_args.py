"""Arguments shared by run_sft.py and evaluate.py."""


def add_data_args(p):
    p.add_argument("--data", required=True,
                   help="Local folder with train/val/test jsonl, or hf:<path in synth-senate/data>")
    p.add_argument("--prompt-field", default="question")
    p.add_argument("--answer-field", default="answer")
    p.add_argument("--chat-template", action="store_true",
                   help="Wrap prompts in the model's chat template (use for Instruct models)")
    p.add_argument("--system", default=None, help="Optional system message (chat mode only)")
    p.add_argument("--max-prompt-tokens", type=int, default=3072,
                   help="Cut longer prompts from the left (keeps the vote question at the end)")
    p.add_argument("--choices", default="Yea,Nay", help="Comma-separated answer options")
