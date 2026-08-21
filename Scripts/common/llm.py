""" This Python script file was adapted from https://github.com/F4biian/HalluRAG/
    Original authors Ridder & Schilling (2024)
"""
from typing import Any, Dict, List, Tuple

import torch

from Scripts.common.config import Config
from Scripts.common.utils import get_pe


class LLM:

    def __init__(self, config: Config, only_tokenizer: bool = False):
        self.name = config.model.name
        self.dtype = config.model.dtype
        self.device_map = config.model.device_map
        self.only_tokenizer = only_tokenizer
        self.loaded= False
        self.load_model()
        self.max_new_tokens=config.model.max_new_tokens
        

    def load_model(self)-> None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(self.name, device_map=self.device_map)

        if not self.only_tokenizer:
            model = AutoModelForCausalLM.from_pretrained(
                self.name, torch_dtype=getattr(torch, self.dtype), device_map=self.device_map
            )
            model.eval()

            self.model= model
            self._register_activation_hooks()

        self.tokenizer = tokenizer
        self.loaded=True
        

    def _register_activation_hooks(self) -> None:
        # add hooks to the mlp layers 0.5 and 1.0
        layers = self.model.model.layers
        max_layer_index = len(layers) - 1

        def make_hook(mlp):
            def hook(_module, _args, output):
                mlp.activation_values_from_inserted_code = mlp.act_fn(output).detach()

            return hook

        for percentile in (0.5, 1.0):
            mlp = layers[int(max_layer_index * percentile)].mlp
            # register hook in nn.Linear
            mlp.gate_proj.register_forward_hook(make_hook(mlp))


    def _build_prompt(self, prompt:str) -> str:
        return self.tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def tokenize(self, text:str):
        return self.tokenizer(text,add_special_tokens=False,return_offsets_mapping=True)

    def generate_text(self, prompt) -> str:

        tokenized_prompt= self._build_prompt(prompt)
        model_inputs = self.tokenizer(tokenized_prompt, return_tensors="pt")
        # push all to 1 device
        model_inputs = model_inputs.to(self.model.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=self.max_new_tokens,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                do_sample=False,
            )

        generated_ids = output_ids[0][model_inputs["input_ids"].shape[1] :]
        # skip_special_tokens=True: the chat template re-adds <|im_end|> etc. when
        # get_internal_states wraps the text as assistant content, and the raw
        # markers would otherwise leak into sentence_split and into generated_text.
        return self.tokenizer.decode(generated_ids, skip_special_tokens=True), tokenized_prompt


        
    
    def _tokenize_chat(self, chat, add_generation_prompt: bool) -> torch.Tensor:
        return self.tokenizer.apply_chat_template(
            chat,
            tokenize=True,
            add_generation_prompt=add_generation_prompt,
            enable_thinking=False,
            return_tensors="pt",
        )

    def get_internal_states(self, prompt, llm_output):
        chat = prompt + [{"role": "assistant", "content": llm_output}]

        # Full conversation as tokens
        input_ids = self._tokenize_chat(chat, add_generation_prompt=False)

        # Prompt only, to find the index of the very first token the LLM generated
        prompt_ids = self._tokenize_chat(prompt, add_generation_prompt=True)
        llm_output_starts_at = prompt_ids.shape[1]

        # Retrieve internal states
        input_ids = input_ids.to(self.model.device)
        with torch.no_grad():
            output = self.model(input_ids, output_hidden_states=True)

        # get_pe expects a flat list of token ids, as upstream's
        # `input_ids = model_inputs[0].tolist()`. Passing the [1, T] tensor makes
        # its `id_[1:]` slice the batch dimension, which is empty.
        return self.extract_internal_states_from_output(
            output, input_ids[0].tolist(), llm_output_starts_at
        )



    def extract_internal_states_from_output(self, output, input_ids: List[int], llm_output_starts_at: int) -> Dict[str, Any]:
        layers=output.hidden_states[1:]
        probability, entropy = get_pe(output.logits, input_ids, llm_output_starts_at)

        return {
            "layer_50_last_token": self._percentile_layer_last_token(layers, 0.5),
            "layer_100_last_token":self._percentile_layer_last_token(layers, 1.0),
            "activations_layer_50_last_token": self._mlp_percentile_layer_last_token(0.5),
            "activations_layer_100_last_token": self._mlp_percentile_layer_last_token(1.0),
            "probability": probability,
            "entropy": entropy
        }


    # Index -3, not -1. get_internal_states tokenizes with add_generation_prompt=False,
    # so the sequence always ends "<|im_end|>\n": -1 is the newline, -2 the end marker
    # and -3 the last token of the generated content. Both feature families must read
    # the same position or half the classifier input describes the template.
    def _percentile_layer_last_token(self, layers: Tuple[torch.Tensor], percentile: float) -> List[float]:
        max_layer_index = len(layers)-1
        return layers[int(max_layer_index * percentile)][0][-3].clone().detach().tolist()

    def _mlp_percentile_layer_last_token(self, percentile: float) -> List[float]:
        max_layer_index = len(self.model.model.layers)-1
        return self.model.model.layers[int(max_layer_index * percentile)].mlp.activation_values_from_inserted_code.clone().detach().squeeze()[-3].tolist()
