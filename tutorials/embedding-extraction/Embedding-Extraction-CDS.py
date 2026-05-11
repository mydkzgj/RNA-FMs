import rnafm
import torch

#from rnafm.models.backbones import rnafm as fm


if __name__=="__main__":
    #path= "/path/to/pretrained/model"
    import torch
    #import fm


    # 1. Load RNA-FM model
    import rnafm #.models as fm
    model, alphabet = rnafm.models.pretrained.esm2_cds_3mer_t33_dist()

    batch_converter = alphabet.get_batch_converter()
    model.eval()  # disables dropout for deterministic results

    # 2. Prepare data
    data = [
        ("CDS1", "AUGGGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCUA"),
        ("CDS2", "AUGGGGUGUCGCUCAGUUGGUAGAGUGCUUGCCUGGCAUGCAAGAAACCUUGGUUCAAUCCCCAGCACUGCA"),
        ("CDS3", "AUGCGAUUCNCGUUCCC--CCGCCUCC"),
    ]
    batch_labels, batch_strs, batch_tokens = batch_converter(data, 3)

    # 3. Extract embeddings (on CPU)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[12])
    token_embeddings = results["representations"][12]
    print(token_embeddings)
    print(1)





