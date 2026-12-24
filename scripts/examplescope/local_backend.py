import importlib

class LocalHFRunner:
    """Simple HuggingFace causal LM runner."""

    @staticmethod
    def _looks_like_mistral3(model: str) -> bool:
        normalized = str(model).lower()
        return any(name in normalized for name in ("mistral3", "ministral3", "mistral-small-3"))

    @staticmethod
    def _tokenizer_kwargs(model: str, trust_remote_code: bool) -> dict:
        kwargs = {"trust_remote_code": trust_remote_code}
        if LocalHFRunner._looks_like_mistral3(model):
            kwargs["fix_mistral_regex"] = True
        return kwargs

    @staticmethod
    def _model_load_kwargs(
        device: str,
        torch_dtype,
        trust_remote_code: bool,
        prefer_dtype_kwarg: bool = True,
    ) -> dict:
        kwargs = {
            "device_map": device if device == "auto" else None,
            "trust_remote_code": trust_remote_code,
        }
        if prefer_dtype_kwarg:
            kwargs["dtype"] = torch_dtype
        else:
            kwargs["torch_dtype"] = torch_dtype
        return kwargs

    @staticmethod
    def _candidate_model_classes():
        from transformers import AutoModel, AutoModelForCausalLM

        candidates = [("AutoModelForCausalLM", AutoModelForCausalLM)]
        for class_name in (
            "AutoModelForMultimodalLM",
            "AutoModelForImageTextToText",
            "AutoModelForVision2Seq",
            "AutoModelForSeq2SeqLM",
            "AutoModel",
        ):
            try:
                module = __import__("transformers", fromlist=[class_name])
                candidates.append((class_name, getattr(module, class_name)))
            except (ImportError, AttributeError):
                if class_name == "AutoModel":
                    candidates.append((class_name, AutoModel))
        for module_name, class_name in (
            ("transformers.models.mistral3.modeling_mistral3", "Mistral3ForConditionalGeneration"),
            ("transformers.models.mistral3.modeling_mistral3", "Mistral3ForCausalLM"),
            ("transformers.models.ministral3.modeling_ministral3", "Ministral3ForConditionalGeneration"),
            ("transformers.models.ministral3.modeling_ministral3", "Ministral3ForCausalLM"),
        ):
            try:
                module = importlib.import_module(module_name)
                candidates.append((class_name, getattr(module, class_name)))
            except (ImportError, AttributeError):
                continue
        return candidates

    @staticmethod
    def _load_model(model: str, device: str, torch_dtype, trust_remote_code: bool):
        errors = []
        for class_name, model_cls in LocalHFRunner._candidate_model_classes():
            for prefer_dtype_kwarg in (True, False):
                kwargs = LocalHFRunner._model_load_kwargs(
                    device=device,
                    torch_dtype=torch_dtype,
                    trust_remote_code=trust_remote_code,
                    prefer_dtype_kwarg=prefer_dtype_kwarg,
                )
                try:
                    loaded = model_cls.from_pretrained(model, **kwargs)
                    if not hasattr(loaded, "generate"):
                        errors.append(f"{class_name} loaded but does not support generate().")
                        continue
                    print(f"[local] loaded model with {class_name}")
                    return loaded
                except TypeError as exc:
                    errors.append(f"{class_name}({ 'dtype' if prefer_dtype_kwarg else 'torch_dtype' }): {exc}")
                    continue
                except ValueError as exc:
                    errors.append(f"{class_name}: {exc}")
                    break
                except Exception as exc:
                    if isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower():
                        raise
                    errors.append(f"{class_name}: {exc}")
                    break
        details = "\n".join(errors[-8:])
        raise RuntimeError(f"Could not load local model with any supported AutoModel class.\nRecent errors:\n{details}")

    def __init__(
        self,
        model: str,
        device: str,
        dtype: str,
        max_new_tokens: int,
        temperature: float,
        trust_remote_code: bool,
        disable_thinking: bool,
    ) -> None:
        try:
            import torch
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Local backend requires torch and transformers. Install them in your Linux environment.") from exc

        self.torch = torch
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.disable_thinking = disable_thinking
        tokenizer_kwargs = self._tokenizer_kwargs(model, trust_remote_code)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)
        except TypeError:
            tokenizer_kwargs.pop("fix_mistral_regex", None)
            self.tokenizer = AutoTokenizer.from_pretrained(model, **tokenizer_kwargs)
        torch_dtype = {
            "auto": "auto",
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[dtype]
        self.model = self._load_model(
            model,
            device=device,
            torch_dtype=torch_dtype,
            trust_remote_code=trust_remote_code,
        )
        if device != "auto":
            self.model.to(device)
        self.model.eval()

    def generate(self, prompt: str) -> dict:
        messages = [{"role": "user", "content": prompt}]
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            template_kwargs = {"tokenize": False, "add_generation_prompt": True}
            if self.disable_thinking:
                template_kwargs["enable_thinking"] = False
            try:
                text = self.tokenizer.apply_chat_template(messages, **template_kwargs)
            except TypeError:
                template_kwargs.pop("enable_thinking", None)
                text = self.tokenizer.apply_chat_template(messages, **template_kwargs)
        else:
            text = prompt
        uses_template = bool(getattr(self.tokenizer, "chat_template", None))
        inputs = self.tokenizer(text, return_tensors="pt", add_special_tokens=not uses_template)
        inputs = {key: value.to(self.model.device) for key, value in inputs.items()}
        do_sample = self.temperature > 0
        with self.torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=do_sample,
                temperature=self.temperature if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[-1] :]
        eos_ids = self.model.generation_config.eos_token_id
        eos_ids = set(eos_ids if isinstance(eos_ids, list) else [eos_ids])
        ended = bool(len(generated) and int(generated[-1]) in eos_ids)
        return {
            "raw_response": self.tokenizer.decode(generated, skip_special_tokens=True).strip(),
            "truncated": len(generated) >= self.max_new_tokens and not ended,
            "generated_tokens": len(generated),
        }
