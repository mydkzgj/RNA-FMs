import rnafm
import torch
import fm_old
from rnafm.models import build_model

if __name__ == "__main__":
    data = [
        ("RNA1", "GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU"),
    ]

    # -----------------------------------------------------------------------
    # Path A: fm_old (baseline)
    # -----------------------------------------------------------------------
    model_a, alphabet_a = fm_old.downstream.build_rnafm_resnet(type="ss")
    batch_converter_a = alphabet_a.get_batch_converter()
    model_a.eval()

    batch_labels, batch_strs, batch_tokens_a = batch_converter_a(data)
    with torch.no_grad():
        results_a = model_a({"description": batch_labels, "token": batch_tokens_a})
    ss_a = results_a["r-ss"]
    print("=== Path A (fm_old) ===")
    print(ss_a)
    print(ss_a.shape)

    # -----------------------------------------------------------------------
    # Path B: model zoo -- build_model(backbone + registered head from the HF repo)
    # -----------------------------------------------------------------------
    model_b, alphabet_b = build_model("rna-fm", heads="RNA-SS-Predictor@PDB-All")
    batch_converter_b = alphabet_b.get_batch_converter()
    model_b.eval()

    _, _, batch_tokens_b = batch_converter_b(data)
    with torch.no_grad():
        results_b = model_b({"description": batch_labels, "token": batch_tokens_b})
    ss_b = results_b["r-ss"]
    print("\n=== Path B (backbone + head builder) ===")
    print(ss_b)
    print(ss_b.shape)

    # -----------------------------------------------------------------------
    # Comparison
    # -----------------------------------------------------------------------
    assert torch.equal(batch_tokens_a, batch_tokens_b), "Tokens differ!"
    match = torch.allclose(ss_a, ss_b, atol=1e-5)
    print(f"\nOutputs match (atol=1e-5): {match}")
    if not match:
        diff = (ss_a - ss_b).abs()
        print(f"Max abs diff: {diff.max().item():.6f}")
        print(f"Mean abs diff: {diff.mean().item():.6f}")
