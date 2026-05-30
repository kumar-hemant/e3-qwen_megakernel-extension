"""Code Predictor for Qwen3-TTS.

The Code Predictor is a lightweight 5-layer non-autoregressive transformer
that takes the talker's last hidden state and predicts the remaining
15 codebook tokens in parallel.

This runs in standard PyTorch (not the megakernel) since:
  1. It's non-autoregressive (single forward pass per frame)
  2. It's only 5 layers — compute is negligible vs talker
  3. It runs concurrently with the next talker step
"""

from typing import Optional
import torch
import torch.nn as nn


class CodePredictor:
    """Wraps the Qwen3-TTS code predictor model.

    Input:  Hidden states from talker (post-final-norm activations)
    Output: 15 additional codebook token predictions (codebooks 1-15)

    The Code Predictor receives the talker's last hidden state vector
    (not raw token IDs) because it needs the full contextual representation
    to predict the remaining codebooks accurately.
    """

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-TTS-12Hz-0.6B-Base",
        device: str = "cuda",
        model: Optional[nn.Module] = None,
        num_codebooks: int = 16,
    ):
        self._device = device
        self._model = model
        self._model_name = model_name
        self._num_codebooks = num_codebooks

    def initialize(self):
        """Load the code predictor weights.

        If a pre-extracted model sub-module was passed at construction
        time (via the `model` parameter), this is a no-op. Otherwise,
        falls back to loading the full checkpoint and extracting the
        code predictor sub-module.
        """
        if self._model is not None:
            # Already initialized (model was injected by pipeline)
            self._model.eval()
            if "cuda" not in self._device:
                self._model = self._model.to(torch.float32)
            return

        from transformers import AutoModelForCausalLM, AutoConfig

        config = AutoConfig.from_pretrained(
            self._model_name, trust_remote_code=True
        )

        # Load full model and extract code predictor
        full_model = AutoModelForCausalLM.from_pretrained(
            self._model_name,
            dtype=torch.bfloat16,
            device_map=self._device,
            trust_remote_code=True,
        )

        # Extract code predictor sub-module
        if hasattr(full_model, "code_predictor"):
            self._model = full_model.code_predictor
        elif hasattr(full_model, "model") and hasattr(full_model.model, "code_predictor"):
            self._model = full_model.model.code_predictor
        else:
            # Fallback: keep reference to full model for forward pass
            self._model = full_model
            print("Warning: Could not isolate code predictor. Using full model.")

        self._model.eval()
        if "cuda" not in self._device:
            self._model = self._model.to(torch.float32)

        # Extract config for number of codebooks
        self._num_codebooks = getattr(config, "num_codebooks", 16)

        # Clean up other parts
        del full_model
        if "cuda" in self._device:
            torch.cuda.empty_cache()

    @torch.inference_mode()
    def predict(
        self,
        hidden_state: torch.Tensor,
    ) -> torch.Tensor:
        """Predict codebooks 1-15 from the talker's hidden state.

        Args:
            hidden_state: Shape [batch, hidden_size] or [batch, seq_len, hidden_size]
                — the post-final-norm activation from the talker decoder.

        Returns:
            Shape [batch, seq_len, 15] or [batch, 15] — predicted tokens
            for codebooks 1-15.
        """
        if self._model is None:
            self.initialize()

        # Ensure hidden_state is on the correct device
        hidden_state = hidden_state.to(self._device)

        # Forward pass through code predictor
        # Output shape: [batch, seq_len, num_codebooks-1]
        try:
            outputs = self._model(hidden_state)
            if hasattr(outputs, "logits"):
                logits = outputs.logits
            else:
                logits = outputs

            # Argmax over vocab dimension for each codebook
            if logits.dim() == 4:
                # [batch, seq_len, num_codebooks-1, vocab]
                predicted = logits.argmax(dim=-1).squeeze(0)
            else:
                # [batch, seq_len, vocab] — single codebook at a time
                predicted = logits.argmax(dim=-1).squeeze(0)

            return predicted

        except Exception as e:
            # Fallback: return zeros (silent codebooks)
            if hidden_state.dim() == 2:
                batch = hidden_state.shape[0]
                return torch.zeros(
                    batch, self._num_codebooks - 1,
                    dtype=torch.long, device=self._device
                )
            else:
                batch, seq_len = hidden_state.shape[:2]
                return torch.zeros(
                    batch, seq_len, self._num_codebooks - 1,
                    dtype=torch.long, device=self._device
                )

    @torch.inference_mode()
    def predict_streaming(
        self,
        hidden_state: torch.Tensor,
        position: int,
    ) -> list[int]:
        """Predict codebooks 1-15 for a single frame (streaming mode).

        Args:
            hidden_state: Shape [1, hidden_size] — the talker's
                post-final-norm hidden state for this decode step.
            position: Current position in the sequence.

        Returns:
            List of 15 predicted tokens (one per codebook 1-15).
        """
        result = self.predict(hidden_state)

        if result.dim() == 2:
            return result[0].cpu().tolist()
        else:
            return result.cpu().tolist()
