---
sort: 2
---
# Usages Principles

This section is used to give the principles for using our RNA-FM packages.

## 1. Embedding Extraction. <a name="RNA-FM_Embedding_Generation"></a>
```
python -m rnafm.extract --fasta ./redevelop/data/examples/example.fasta \
--model RNA-FM --out ./results
```
One `.npy` per sequence lands in `--out`, named after its FASTA header: `(L, 640)` for
RNA-FM, with the special tokens already stripped. Pass `--model CDS-FM` for per-codon
`(L, 1280)` embeddings — that model reads codons, so every input length must be divisible
by 3.

## 2. Downstream Prediction - RNA secondary structure. <a name="RNA_Secondary_Structure_Prediction"></a>
A task head is a separate artefact from its backbone, so structure prediction goes
through the library:
```python
import torch
from rnafm.models import build_model

model, alphabet = build_model("rna-fm", heads="RNA-SS-Predictor@PDB-All")
model.eval()

sequence = "GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU"
_, _, tokens = alphabet.get_batch_converter()([("my_rna", sequence)])
with torch.no_grad():
    out = model({"description": ["my_rna"], "token": tokens})
ss = torch.sigmoid(out["r-ss"][0])        # (L, L), ss[i, j] = P(i pairs with j)
```
See the repository README for the `.ct` readout and the other training sets.

## 3. Online Version - RNA-FM server. <a name="Server"></a>
If you have any trouble with the deployment of the local version of RNA-FM, you can access its online version from this link, [RNA-FM server](https://proj.cse.cuhk.edu.hk/rnafm/#/).
You can easily submit jobs on the server and download results from it afterwards, without setting up environment and occupying any computational resources.