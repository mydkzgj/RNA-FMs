import rnafm
import torch

#from rnafm.models.backbones import rnafm as fm


if __name__=="__main__":
    #path= "/path/to/pretrained/model"
    import torch
    #import fm


    # 1. Load RNA-FM model
    import rnafm #.models as fm
    model, alphabet = rnafm.models.pretrained.esm1b_rna_t12()
    #print(model)
    batch_converter = alphabet.get_batch_converter()
    model.eval()  # disables dropout for deterministic results

    # 2. Prepare data
    data = [
        ("RNA1", "GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU"),
        ("RNA2", "GGGUGUCGCUCAGUUGGUAGAGUGCUUGCCUGGCAUGCAAGAAACCUUGGUUCAAUCCCCAGCACUGCA"),
        ("RNA3", "CGAUUCNCGUUCCC--CCGCCUCCA"),
    ]
    batch_labels, batch_strs, batch_tokens = batch_converter(data)

    # 3. Extract embeddings (on CPU)
    with torch.no_grad():
        results = model(batch_tokens, repr_layers=[12])
    token_embeddings = results["representations"][12]
    print(token_embeddings)

    import fm_old as fm2
    model2, alphabet2 = fm2.pretrained.rna_fm_t12()
    #print(model2)
    batch_converter2 = alphabet2.get_batch_converter()
    model2.eval()  # disables dropout for deterministic results

    # 2. Prepare data
    data = [
        ("RNA1", "GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU"),
        ("RNA2", "GGGUGUCGCUCAGUUGGUAGAGUGCUUGCCUGGCAUGCAAGAAACCUUGGUUCAAUCCCCAGCACUGCA"),
        ("RNA3", "CGAUUCNCGUUCCC--CCGCCUCCA"),
    ]
    batch_labels2, batch_strs2, batch_tokens2 = batch_converter2(data)

    # 3. Extract embeddings (on CPU)
    with torch.no_grad():
        results2 = model2(batch_tokens2, repr_layers=[12])
    token_embeddings2 = results2["representations"][12]
    print(token_embeddings2)
    print(1)





