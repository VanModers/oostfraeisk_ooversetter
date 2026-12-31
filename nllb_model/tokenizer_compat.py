"""Load NLLB exports across Transformers tokenizer configuration formats."""


def load_tokenizer(auto_tokenizer, path, **kwargs):
    try:
        return auto_tokenizer.from_pretrained(path, **kwargs)
    except AttributeError as exc:
        if str(exc) != "'list' object has no attribute 'keys'":
            raise

        from transformers.models.auto.tokenization_auto import get_tokenizer_config

        config = get_tokenizer_config(path, **kwargs)
        codes = config.get("extra_special_tokens")
        if (config.get("tokenizer_class") not in {"NllbTokenizer", "NllbTokenizerFast"}
                or not isinstance(codes, list) or not codes
                or not all(isinstance(code, str) for code in codes)):
            raise
        # Transformers 4 uses a mapping for named tokens and a separate
        # list for language codes. Leave the pinned Hub files untouched.
        tokens = list(dict.fromkeys((config.get("additional_special_tokens") or []) + codes))
        print(f"Loading {len(tokens)} NLLB language codes as additional_special_tokens")
        return auto_tokenizer.from_pretrained(
            path, extra_special_tokens={}, additional_special_tokens=tokens, **kwargs
        )
