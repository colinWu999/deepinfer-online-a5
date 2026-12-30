# V4.1 prompt assets

Source: [deepseek-ai/DeepSeek-V4.1-Flash-1017, revision 08c8657](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518).
The included [MIT license](LICENSE) covers these assets.

* `v41.py` is the upstream `encoding/encoding.py` reference implementation, unchanged.
* `v41-tokenizer/` contains only config.json, tokenizer.json and tokenizer_config.json.
  They support tokenizer tests and running a CPU-only proxy without downloading weights.
  DeepInfer workers additionally need the complete trusted local checkpoint.

Keep the reference tokenizer SHA in `serving/prefix.py` in sync only after checking the pre-tokenization rules.
