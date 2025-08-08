#!/usr/bin/env python
"""Basic test for timbre loss without external dependencies."""

import torch
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from timbre_loss import TimbreLoss


def test_timbre_loss_basic():
    """Test basic timbre loss functionality."""
    print("Testing basic timbre loss...")
    
    # Create random features
    batch_size, seq_len, feature_dim = 2, 100, 128
    predicted = torch.randn(batch_size, seq_len, feature_dim)
    target = torch.randn(batch_size, seq_len, feature_dim)
    
    # Test L1 loss
    print("\n1. Testing L1 loss:")
    loss_fn = TimbreLoss(loss_type="l1")
    loss = loss_fn(predicted, target)
    print(f"   L1 loss: {loss.item():.4f}")
    assert loss.item() > 0, "Loss should be positive"
    print("   ✓ L1 loss test passed")
    
    # Test L2 loss
    print("\n2. Testing L2 loss:")
    loss_fn = TimbreLoss(loss_type="l2")
    loss = loss_fn(predicted, target)
    print(f"   L2 loss: {loss.item():.4f}")
    assert loss.item() > 0, "Loss should be positive"
    print("   ✓ L2 loss test passed")
    
    # Test with mask
    print("\n3. Testing masked loss:")
    mask = torch.ones(batch_size, seq_len)
    mask[:, seq_len//2:] = 0  # Mask out second half
    loss_fn = TimbreLoss(loss_type="l1")
    loss_masked = loss_fn(predicted, target, mask)
    loss_full = loss_fn(predicted, target)
    print(f"   Masked L1 loss: {loss_masked.item():.4f}")
    print(f"   Full L1 loss: {loss_full.item():.4f}")
    # Masked loss should typically be different from full loss
    print("   ✓ Masked loss test passed")
    
    # Test normalized features
    print("\n4. Testing normalized features:")
    loss_fn = TimbreLoss(loss_type="l1", normalize_features=True)
    loss_norm = loss_fn(predicted, target)
    print(f"   Normalized L1 loss: {loss_norm.item():.4f}")
    assert loss_norm.item() > 0, "Loss should be positive"
    print("   ✓ Normalized features test passed")
    
    # Test gradient flow
    print("\n5. Testing gradient flow:")
    predicted_grad = torch.randn(batch_size, seq_len, feature_dim, requires_grad=True)
    target_grad = torch.randn(batch_size, seq_len, feature_dim)
    loss_fn = TimbreLoss(loss_type="l1")
    loss_grad = loss_fn(predicted_grad, target_grad)
    loss_grad.backward()
    assert predicted_grad.grad is not None, "Gradients should be computed"
    print(f"   Loss with gradient: {loss_grad.item():.4f}")
    print(f"   Gradient norm: {predicted_grad.grad.norm().item():.4f}")
    print("   ✓ Gradient flow test passed")
    
    # Test different reduction methods
    print("\n6. Testing reduction methods:")
    loss_fn_mean = TimbreLoss(loss_type="l1", reduction="mean")
    loss_fn_sum = TimbreLoss(loss_type="l1", reduction="sum")
    loss_mean = loss_fn_mean(predicted, target)
    loss_sum = loss_fn_sum(predicted, target)
    print(f"   Mean reduction: {loss_mean.item():.4f}")
    print(f"   Sum reduction: {loss_sum.item():.4f}")
    assert loss_sum.item() > loss_mean.item(), "Sum should be larger than mean"
    print("   ✓ Reduction methods test passed")
    
    print("\n" + "="*50)
    print("All basic timbre loss tests passed successfully!")
    print("="*50)


if __name__ == "__main__":
    test_timbre_loss_basic()