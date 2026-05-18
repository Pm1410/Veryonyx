import torch
import torch.nn as nn
from torch.amp import autocast, GradScaler

class AdversarialTrainer:
    """
    Wraps a model for FGSM adversarial training to improve robustness.

    Args:
        model (nn.Module): Base neural network model.
        epsilon (float): FGSM perturbation magnitude.
        alpha (float): Weight for adversarial loss in total loss.
        clip_grad (float): Max norm for gradient clipping.
        input_clamp (tuple): Min/max value to clamp perturbed inputs.
        device (torch.device or None): Device to run model on.
    """
    def __init__(self, model: nn.Module, epsilon=0.01, alpha=1.0, clip_grad=1.0,
                 input_clamp=(-10, 10), device=None):
        self.model = model
        self.epsilon = epsilon
        self.alpha = alpha
        self.clip_grad = clip_grad
        self.input_clamp = input_clamp
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.scaler = GradScaler()

    def _fgsm_attack(self, inputs: torch.Tensor, labels: torch.Tensor, loss_fn) -> torch.Tensor:
        """
        Create adversarial examples using FGSM.

        Returns:
            adv_inputs (torch.Tensor): Adversarially perturbed inputs.
        """
        inputs = inputs.clone().detach().to(self.device)
        inputs.requires_grad = True
        labels = labels.to(self.device)

        with autocast(device_type="cuda"):
            outputs = self.model(inputs)
            loss = loss_fn(outputs, labels)

        self.model.zero_grad()
        self.scaler.scale(loss).backward()
        with torch.no_grad():
            perturbation = self.epsilon * inputs.grad.sign()
            adv_inputs = inputs + perturbation
            adv_inputs = torch.clamp(adv_inputs, *self.input_clamp)

        return adv_inputs.detach()

    def train_step(self, inputs, labels, optimizer, loss_fn,
                   use_clean=True, use_adv=True, use_amp=True):
        """
        Perform one adversarial training step.

        Args:
            inputs (torch.Tensor): Input batch.
            labels (torch.Tensor): Target labels.
            optimizer (torch.optim.Optimizer): Optimizer instance.
            loss_fn (callable): Loss function.
            use_clean (bool): Include clean loss.
            use_adv (bool): Include adversarial loss.
            use_amp (bool): Use automatic mixed precision.

        Returns:
            float: Total loss value as scalar.
        """
        self.model.train()
        inputs, labels = inputs.to(self.device), labels.to(self.device)
        losses = []

        optimizer.zero_grad()

        if use_clean:
            with autocast(device_type="cuda", enabled=use_amp):
                clean_outputs = self.model(inputs)
                clean_loss = loss_fn(clean_outputs, labels)
            losses.append((1 - self.alpha) * clean_loss)

        if use_adv:
            adv_inputs = self._fgsm_attack(inputs, labels, loss_fn)
            with autocast(device_type="cuda", enabled=use_amp):
                adv_outputs = self.model(adv_inputs)
                adv_loss = loss_fn(adv_outputs, labels)
            losses.append(self.alpha * adv_loss)

        total_loss = sum(losses)

        self.scaler.scale(total_loss).backward()
        if self.clip_grad > 0:
            self.scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip_grad)
        self.scaler.step(optimizer)
        self.scaler.update()

        return total_loss.item()  # ✅ Return scalar

    def eval_step(self, inputs, labels, loss_fn, use_amp=True):
        """
        Evaluate clean and adversarial performance.

        Returns:
            dict: Losses and accuracies.
        """
        self.model.eval()
        inputs, labels = inputs.to(self.device), labels.to(self.device)

        with torch.no_grad(), autocast(device_type="cuda", enabled=use_amp):
            outputs = self.model(inputs)
            clean_loss = loss_fn(outputs, labels)
            clean_preds = outputs.argmax(dim=1)
            clean_acc = (clean_preds == labels).float().mean()

            adv_inputs = self._fgsm_attack(inputs, labels, loss_fn)
            adv_outputs = self.model(adv_inputs)
            adv_loss = loss_fn(adv_outputs, labels)
            adv_preds = adv_outputs.argmax(dim=1)
            adv_acc = (adv_preds == labels).float().mean()

        return {
            "clean_loss": clean_loss.item(),
            "clean_acc": clean_acc.item(),
            "adv_loss": adv_loss.item(),
            "adv_acc": adv_acc.item()
        }

    def to(self, device):
        self.device = device
        self.model.to(device)

    def forward(self, *args, **kwargs):
        """
        Proxy forward method to wrapped model.
        """
        return self.model(*args, **kwargs)
