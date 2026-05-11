# encoding: utf-8
"""
@author:  Jiayang Chen
@contact: yjcmydkzgj@gmail.com
"""

from argparse import Namespace
import my_esm
import redevelop.model.backbone.biolm.esm as new_esm
from omegaconf import OmegaConf
import os
import torch
import numpy as np

new_model_address = "/mnt/nas/chenjiayang/.cache"
os.environ['TORCH_HOME'] = new_model_address   # default: !/.cache
os.environ['ENV_XDG_CACHE_HOME'] = new_model_address
os.environ['XDG_CACHE_HOME'] = new_model_address   # huggingface

def generate_combined_backbone_name(backbone_names, backbone_combination):
    """
    avoid use "_" because it is the connection between different opts
    avoid use "-" because it shows in each backbone name
    avoid use ":" because it is used for separate model and input name
    :param backbone_names:
    :param backbone_combination:
    :return:
    """
    if backbone_combination == "none":
        combined_backbone_name = "&".join(backbone_names)
    elif backbone_combination == "concat":
        combined_backbone_name = "|".join(backbone_names)
    elif backbone_combination == "sum":
        combined_backbone_name = "+".join(backbone_names)
    elif backbone_combination.startswith("mRNA"):
        sub_keys = []
        for forward_key in backbone_names:
            model_key, input_names = forward_key.split(":")
            num_inputs = len(input_names.split(","))
            sub_keys.append(model_key + ":" + str(num_inputs))
        combined_backbone_name = "~".join(sub_keys)
        # combined_backbone_name = "mRNA$" + "&".join(backbone_names)
    else:
        raise Exception("Unknown backbone combination: {}".format(backbone_combination))

    return combined_backbone_name

def choose_backbone(backbone_names, backbone_combination):
    # combined LM
    combined_backbone_model = {}
    combined_backbone_alphabet = {}
    combined_backbone_inputmap = {}
    for backbone_name in backbone_names:
        backbone_base_name = backbone_name.split(":")[0]
        backbone_model, backbone_alphabet, backbone_inputs = choose_backbone_base(backbone_name)
        combined_backbone_model[backbone_base_name] = backbone_model
        combined_backbone_alphabet[backbone_base_name] = backbone_alphabet
        combined_backbone_inputmap[backbone_base_name] = backbone_inputs

    if backbone_combination == "concat" or backbone_combination == "sum":
        import copy
        # select the first alphabet and inputs as the template for combined backbone
        k_mer_list = []
        for key in combined_backbone_alphabet:
            if combined_backbone_alphabet[key].theme == "r-seq":
                k_mer_list.append(combined_backbone_alphabet[key].k_mer)
            elif combined_backbone_alphabet[key].theme == "p-seq":
                k_mer_list.append(combined_backbone_alphabet[key].k_mer * 3)
            else:
                raise NotImplementedError
        min_k_mer = min(k_mer_list)
        for key in combined_backbone_alphabet:
            if combined_backbone_alphabet[key].k_mer != min_k_mer:
                continue
            backbone_alphabet = copy.copy(combined_backbone_alphabet[key])
            backbone_alphabet.prepend_cls = True
            backbone_alphabet.prepend_bos = False
            backbone_alphabet.append_eos = False

            backbone_inputs = combined_backbone_inputmap[key]
            break
        # combined_backbone_name = generate_combined_backbone_name(backbone_names, backbone_combination)
        combined_backbone_alphabet[backbone_combination] = backbone_alphabet
        combined_backbone_inputmap[backbone_combination] = backbone_inputs

    elif backbone_combination.startswith("mRNA"):
        from redevelop.model.backbone.biolm.esm.data import Alphabet
        backbone_alphabet = Alphabet(standard_toks=("A", "U", "G", "C"),
                                     prepend_toks=("<cls>", "<pad>", "<eos>", "<unk>"),
                                     append_toks=(),
                                     prepend_cls=True, prepend_bos=False, append_eos=False)
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        combined_backbone_alphabet[backbone_combination] = backbone_alphabet
        combined_backbone_inputmap[backbone_combination] = ["r-seq#mrna"]

    combined_backbone = Combined_Backbone(
        backbone_names, backbone_combination,
        combined_backbone_model, combined_backbone_alphabet
    )

    return combined_backbone, combined_backbone_alphabet, combined_backbone_inputmap


def choose_backbone_base(backbone_name):
    if ":" in backbone_name:
        backbone_base_name, backbone_inputs = backbone_name.split(":")
        backbone_inputs = backbone_inputs.split(",")
    else:
        backbone_base_name = backbone_name
        backbone_inputs = None

    # 1.Protein LMs
    if backbone_base_name.startswith("ESM-1-"):
        # (0) configurations
        suffix = backbone_base_name.replace("ESM-1-", "")

        # (1) backbone model
        if suffix == "t6":
            backbone, backbone_alphabet = my_esm.pretrained.esm1_t6_43M_UR50S()
        else:
            raise NotImplementedError
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "p-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs
    elif backbone_base_name == "ESM-1b":
        # (1) backbone model
        backbone, backbone_alphabet = my_esm.pretrained.esm1b_t33_650M_UR50S()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "p-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name.startswith("ESM-2-"):
        # (0) configurations
        suffix = backbone_base_name.replace("ESM-2-", "")

        # (1) backbone model
        import redevelop.model.backbone.biolm.esm as new_esm
        if suffix == "t33-650M":
            backbone, backbone_alphabet = new_esm.pretrained.esm2_t33_650M_UR50D()
        elif suffix == "t33-3B":
            backbone, backbone_alphabet = new_esm.pretrained.esm2_t36_3B_UR50D()
        else:
            raise NotImplementedError

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.num_layers
        backbone.args.embed_dim = backbone.embed_dim
        backbone.args.attention_heads = backbone.attention_heads

        # (2) backbone alphabet
        backbone_alphabet.theme = "p-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "ESM-MSA-1b" or backbone_base_name == 'MSA-Transformer':
        # (1) backbone model
        backbone, backbone_alphabet = my_esm.pretrained.esm_msa1_t12_100M_UR50S()

        # (2) backbone alphabet
        backbone_alphabet.theme = "p-msa"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "ESM-MSA-New":
        # (1) backbone model
        import redevelop.model.biolm.esm as new_esm
        backbone, backbone_alphabet = new_esm.pretrained.esm_msa1b_t12_100M_UR50S()

        # (2) backbone alphabet
        backbone_alphabet.theme = "p-msa"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # 2.RNA LMs
    elif backbone_base_name == 'RNA-FM': #  or backbone_base_name == 'esm1b-rna'
        # (1) backbone model
        #backbone, backbone_alphabet = my_esm.pretrained.esm1b_rna_t12()
        import redevelop.model.backbone.biolm.esm as new_esm
        backbone, backbone_alphabet = new_esm.pretrained.esm1b_rna_t12()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == 'RNA-FM-UTR':
        # (1) backbone model
        #backbone, backbone_alphabet = my_esm.pretrained.esm1b_rna_t12_utr()
        import redevelop.model.backbone.biolm.esm as new_esm
        backbone, backbone_alphabet = new_esm.pretrained.rna_fm_utr()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == 'RNA-FM-2':
        # (1) backbone model
        import redevelop.model.backbone.biolm.esm as new_esm
        backbone, backbone_alphabet = new_esm.pretrained.esm2_rna_t24()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == 'RNAGenesis':
        # need request access
        from transformers import AutoModel, AutoTokenizer
        import torch
        # Load model and tokenizer
        tokenizer = AutoTokenizer.from_pretrained("CaesiumAuride/RNAGenesis", trust_remote_code=True)
        model = AutoModel.from_pretrained("CaesiumAuride/RNAGenesis", trust_remote_code=True,
                                          torch_dtype=torch.bfloat16)

        # Prepare your RNA sequence
        rna_sequence = "GCCGGGCAUGGUGGCGCAUGCCUGUAGUCCCAGCUACCCGGGGAGGCUGAGGCAGAAGGAUCACUCGAGCCCAGGAGUUUGAGGUUGCUGUGAGCUAGGCUGACGCCACGGCACUCAGUCUAGCCUGGGCAACAAAGCGAGACUCUGUCUCCA"

        # Tokenize and get embeddings
        input_ids = torch.tensor(tokenizer.convert_tokens_to_ids(rna_sequence)).unsqueeze(0)
        with torch.no_grad():
            outputs = model(input_ids)
            embeddings = outputs.last_hidden_state.mean(dim=1)  # Average pooling

        print(f"Embedding shape: {embeddings.shape}")

    elif backbone_base_name == "BLM":
        # (1) backbone model
        from .biolm.utils.pretrained import load_checkpoint
        dictionary_location = "/mnt/nas/user/chenjiayang/Fairseq/demo/bin/dict.txt"
        # root_dir = "/data/home/chenjiayang/projects/fairseqBioLM/workspace/mRNA_BLM-outA_shoRCV_corAll/"
        # root_dir = "/data/home/chenjiayang/projects/fairseqBioLM/workspace/mRNA_BLM-outF_shoRCV_corAll/"
        # root_dir = "/mnt/nas/user/chenjiayang/Fairseq/kaust/pretrained/RNAcentral_RefSeq-allRNA/transformer_blm_t12_small_f_v100-8gpu/"
        # Kaust RNAcentral + RefSeq
        # root_dir = "/mnt/nas/user/chenjiayang/Fairseq/kaust/pretrained/RNAcentral_RefSeq-allRNA/transformer_blm_t12_small_v100-8gpu/"
        # Kaust RNAcentral
        # root_dir = "/mnt/nas/user/chenjiayang/Fairseq/kaust/RNAcentral-Fairseq-Kaust/d4/RNAcentral_blm-small-a_baseline"
        # checkpoint_location = os.path.join(root_dir, "checkpoints", "checkpoint_best.pt")

        # Xusheng RNAcentral+RefSeq
        # checkpoint_location = "/mnt/nas/user/chenjiayang/Fairseq/Fairseq-Xusheng/d2-xu/checkpoint_last.pt"

        # Xusheng RNAcentral
        # checkpoint_location = "/mnt/nas/user/chenjiayang/Fairseq/Fairseq-Xusheng/RNAcentral/epoch9/checkpoints/checkpoint_best.pt"

        # two hand
        # checkpoint_location = "/mnt/nas/user/chenjiayang/Projects/fairseqBioLM/workspace/PDB-RhoFold_BLM-Debug/two-hand_self//checkpoints/checkpoint_last.pt"

        # RefSeq-NM-CDS
        dictionary_location = "/mnt/nas/user/chenjiayang/RefSeq/preprocess/NM-CDS/fairseq/format_rna/seq/dict.txt"
        checkpoint_location = "/mnt/nas/user/chenjiayang/Models/NM-CDS/RefSeq-CDS-3mer_BLM12/checkpoints/checkpoint_last.pt"
        print(checkpoint_location)

        backbone, backbone_alphabet = load_checkpoint(checkpoint_location, dictionary_location)
        OmegaConf.set_struct(backbone.args, False)  # unfreeze
        backbone.args.layers = backbone.args.decoder_layers
        backbone.args.embed_dim = backbone.args.decoder_embed_dim
        backbone.args.attention_heads = backbone.args.decoder_attention_heads
        if "self" in backbone.args.decoder_output_targets:
            backbone.args.return_hiddens_type = "self"
            backbone.args.embedding_dim_scale = 1 if backbone.args.return_hiddens_type else 3
            backbone.args.attention_dim_scale = 4
        else:
            backbone.args.embedding_dim_scale = len(backbone.args.decoder_output_targets)
            backbone.args.attention_dim_scale = len(backbone.args.decoder_output_targets)
        OmegaConf.set_struct(backbone.args, True)  # freeze again

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name.startswith("AIDO-"):
        # (1) backbone model
        from modelgenerator.tasks import Embed
        backbone = Embed.from_config({"model.backbone": "aido_rna_1b600m"}).eval()
        transformed_batch = backbone.transform({"sequences": ["ACGT", "AGCTUUU"]})
        output = backbone(transformed_batch)
        tokenizer = backbone.backbone.tokenizer
        embedding = output.last_hidden_state
        #print(embedding)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.backbone.encoder.config.num_hidden_layers
        backbone.args.embed_dim = backbone.backbone.encoder.config.hidden_size
        backbone.args.attention_heads = backbone.backbone.encoder.config.num_attention_heads

        from redevelop.model.backbone.biolm.esm.data import Alphabet
        prepend_toks = ("<pad>", "<mask>", "<cls>", "<eos>", "<unk>")  # replace mask actually in RNABERT with cls
        standard_toks = ("A", "G", "C", "T", "U", "N") # src higher performance
        #standard_toks = ("A", "G", "C", "U", "T", "N")
        append_toks = ("<bos>",)
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        # from modelgenerator.tasks import Embed
        # model = Embed.from_config({"model.backbone": "aido_rna_1b600m_cds"}).eval()
        # transformed_batch = model.transform({"sequences": ["ACGT", "AGCT"]})
        # embedding = model(transformed_batch)
        # print(embedding.shape)
        # print(embedding)
        # exit()

    elif backbone_base_name.startswith("BiRNA-BERT"):
        BATCH_SIZE = 16
        LR = 2e-5
        EPOCHS = 50
        WARMUP_RATIO = 0.1
        GRAD_ACCUM_STEPS = 1
        MODEL_NAME = "Lancelot53/birnabert-2ep"
        TOKENIZER = "buetnlpbio/birna-tokenizer"

        # https://huggingface.co/Lancelot53/birnabert-2ep
        import torch
        import transformers
        from transformers import AutoModelForMaskedLM, AutoTokenizer
        from redevelop.model.backbone.biolm.esm.data import Alphabet

        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER)
        config = transformers.BertConfig.from_pretrained(MODEL_NAME)
        backbone = AutoModelForMaskedLM.from_pretrained(MODEL_NAME, config=config, trust_remote_code=True)  # birnabert
        backbone.cls = torch.nn.Identity()

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads

        tokenizer_vocab_list = [c.replace("T", "U") for c in sorted(tokenizer.vocab, key=tokenizer.vocab.get)]
        prepend_toks = ("<pad>", "<unk>", "<cls>", "<eos>", "<mask>")  # replace mask actually in RNABERT with cls
        standard_toks = tokenizer_vocab_list[5:]
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        if "-BPE" in backbone_base_name:
            backbone_alphabet.k_mer = -1
            backbone_alphabet.tokenizer = tokenizer
            # backbone_alphabet.tokenizer.vocab = {key:index for index, key in enumerate(tokenizer_vocab_list)}
        else:
            backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        data1 = backbone_alphabet.encode("AGCTACGTACGT".replace("T", "U"))

        #device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        #birnabert.to(device)

        tokenizer(["AGCTACGTACGT", "AGCTACAAAAAGTTTTCGGACGT"], padding=True, return_tensors="pt")
        data_inputs_bpe = tokenizer("AGCTACGTACGT", return_tensors="pt")

        # To get sequence embeddings
        data_inputs_bpe = tokenizer("AGCTACGTACGT", return_tensors="pt")
        seq_embed = backbone(**data_inputs_bpe)
        print(seq_embed.logits.shape)  # CLS + 4 BPE token embeddings + SEP

        # To get nucleotide embeddings
        data_inputs = tokenizer("A G C T A C G T A C G T", return_tensors="pt")
        char_embed = backbone(**data_inputs)
        print(char_embed.logits.shape)  # CLS + 12 nucleotide token embeddings + SEP
        #"""

    elif backbone_base_name == "RiNALMo":
        # conda install pytorch==2.2.0 pytorch-cuda=12.1 -c pytorch -c nvidia  # torchvision==0.17.0 torchaudio==2.2.0
        # flash-atten need large memory cpu take long time, success in 150
        # pip install triton
        # chenjiayang@proj150:~/.cache/rinalmo_pretrained$
        # mv rinalmo_giga_pretrained.pt giga-v1.pt
        # conda uninstall pytorch
        # pip uninstall pytorch-ignite
        # pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu118
        # pip install typing-extensions --upgrade   https://blog.csdn.net/qq_59256973/article/details/134119379
        import torch
        from rinalmo.pretrained import get_pretrained_model
        from redevelop.model.backbone.biolm.esm.data import Alphabet

        backbone, alphabet = get_pretrained_model(model_name="giga-v1")

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.model.transformer.num_blocks
        backbone.args.embed_dim = backbone.config.model.transformer.embed_dim
        backbone.args.attention_heads = backbone.config.model.transformer.num_heads

        prepend_toks = ("<cls>", "<pad>", "<eos>", "<unk>", "<mask>")  # replace mask actually in RNABERT with cls
        standard_toks = ['A', 'C', 'G', 'U', 'I', 'R', 'Y', 'K', 'M', 'S', 'W', 'B', 'D', 'H', 'V', 'N', '-']
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        data1 = backbone_alphabet.encode("ACUUUGGCCA")
        data2 = backbone_alphabet.encode("CCCGGU")

        DEVICE = "cuda:0"
        backbone = backbone.to(device=DEVICE)
        backbone.eval()
        seqs = ["ACUUUGGCCA", "CCCGGU"]

        tokens = torch.tensor(alphabet.batch_tokenize(seqs), dtype=torch.int64, device=DEVICE)
        with torch.no_grad(), torch.cuda.amp.autocast():   # torch.cuda.amp.autocast() is necessary
            outputs = backbone(tokens)
        print(outputs["representation"])
        #"""

    elif backbone_base_name == "RNAErnie":
        """
        # 原始的：恢复 python -m pip install protobuf==3.17.3
        # python -m pip install paddlepaddle-gpu==2.3
        # python -m pip install paddlenlp==2.4.0
        # https://github.com/PaddlePaddle/Paddle/issues/48428#issuecomment-1328489006
        # export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/workspace/chenjiayang/.conda/envs/BLM/lib/
        # export LD_LIBRARY_PATH=${LD_LIBRARY_PATH}:/workspace/chenjiayang/.conda/envs/RNAErnie/lib/
        # find /workspace/chenjiayang -name "libcudart.so.10.2"
        # libcudart.so.10.2
        # python -m pip install protobuf==3.10
        # https://blog.csdn.net/qq_44980390/article/details/130869430
        # paddlepaddle 2.4.0 version
        # transformer的model需要的inputs不止input ids，还需要attention mask
        # 另外 paddle的embedding layer和pytorch 不同，padding部分会全置0. 当然并不影响计算。
        # https://github.com/PaddlePaddle/Paddle/issues/62301
        need to match with the RNAErnie output of their source model
        Tensor(shape=[2, 20], dtype=float32, place=Place(cpu), stop_gradient=True,
       [[-1.63615143, -0.51674730, -0.34574336,  0.69574213,  0.79915774,
         -1.00182545, -0.78234327,  0.94852734,  1.10221744,  0.80698043,
         -5.04005861, -1.14898038, -0.21276650, -0.23581034, -0.11479639,
         -1.43649137, -1.85588837, -0.10145421, -2.07726645,  0.36551195],
        [ 0.36859703, -0.84255046, -0.62681973, -0.85007787,  1.02508557,
          0.21415280, -0.94563651,  0.49691951,  0.19158235,  1.29975283,
         -3.63042617, -0.38145840, -2.06902266, -0.05593592,  0.19174007,
         -0.02081579,  0.53687847,  0.42439103, -2.73766327, -0.57267284]])
        # """

        from transformers import BertTokenizer, ErnieModel
        import torch
        from redevelop.model.backbone.rnabert.dataload import DATA
        from redevelop.model.backbone.biolm.esm.data import Alphabet
        # from redevelop.model.backbone.rna_ernie.tokenizer_nuc import NUCTokenizer # python -m pip install protobuf==3.1.0

        # model is converted by ERNIE-Pytorch
        model_file = "/mnt/nas/chenjiayang/Projects/Benchmarks/ERNIE-Pytorch/convert/RNAErnie-pytorch/"

        tokenizer = BertTokenizer.from_pretrained(model_file, do_lower_case=False)
        backbone = ErnieModel.from_pretrained(model_file)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads

        prepend_toks = (
        "<pad>", "<unk>", "<cls>", "<eos>", "<mask>", "<del>", "<ind>")  # replace mask actually in RNABERT with cls
        standard_toks = [tokenizer.ids_to_tokens[i] if tokenizer.ids_to_tokens[i] != "T" else "U" for i in range(7, 39)]
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        """
        # data tokenization version 1 tokenizer
        raw_data = [" ".join(list("GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU")).replace("U", "T"),
                       " ".join(list("GGGUGUCGCUCAGUUGGUAGAGUGCUUGCCUGGCAUGCAAGAAACCUUGGUUCAAUCCCCAGCACUGCA")).replace("U", "T")]
        data_inputs = tokenizer(raw_data, padding='max_length', max_length=512, return_tensors="pt")
        #data_inputs = tokenizer(raw_data, padding=True, return_tensors="pt")

        # data tokenization version 2 alphabet
        data1 = backbone_alphabet.encode("GGGUGCGAUCAUACCAGCACUAAUGCCCUCCUGGGAAGUCCUCGUGUUGCACCCCU")
        data2 = backbone_alphabet.encode("GGGUGUCGCUCAGUUGGUAGAGUGCUUGCCUGGCAUGCAAGAAACCUUGGUUCAAUCCCCAGCACUGCA")
        data3 = backbone_alphabet.encode("CGAUUCNCGUUCCC--CCGCCUCCA")
        data1 = torch.tensor([2] + data1 + [3])
        data2 = torch.tensor([2] + data2 + [3])
        data3 = torch.tensor([2] + data3 + [3])
        max_length = 512  # max([data1.size(0), data2.size(0), data3.size(0)])
        data1 = torch.nn.functional.pad(data1, (0, max_length - data1.size(0)), value=0)
        data2 = torch.nn.functional.pad(data2, (0, max_length - data2.size(0)), value=0)
        data3 = torch.nn.functional.pad(data3, (0, max_length - data3.size(0)), value=0)
        data = torch.stack([data1, data2], dim=0)
        mask = data != 0

        backbone.eval()
        results = backbone(input_ids=data, attention_mask=mask)
        #results = backbone(**data_inputs)
        emb = results['last_hidden_state'][:, 0, :20].detach().numpy()
        print(emb)
        # """

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "UTR-LM":
        # (1) backbone model
        from redevelop.model.backbone.esm_utr.model.esm2_secondarystructure import ESM2 as ESM2_SISS
        from redevelop.model.backbone.esm_utr.data import Alphabet
        import torch
        model_filename = "ESM2SISS_FS4.1_fiveSpeciesCao_6layers_16heads_128embedsize_4096batchToks_lr1e-05_supervisedweight1.0_structureweight1.0_MLMLossMin_epoch93.pkl"
        model_file = os.path.join("/mnt/nas/chenjiayang/Projects/Benchmarks/UTR-LM/Model/Pretrained/", model_filename)
        layers = 6
        heads = 16
        embed_dim = 128
        backbone_alphabet = Alphabet(standard_toks='AGCU', prepend_cls=True, prepend_bos=False, append_eos=False)
        backbone = ESM2_SISS(num_layers=layers,
                             embed_dim=embed_dim,
                             attention_heads=heads,
                             alphabet=backbone_alphabet)
        pretrained_weight = torch.load(model_file, map_location="cpu")
        backbone.load_state_dict({k.replace('module.', ''): v for k, v in pretrained_weight.items()})
        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.num_layers
        backbone.args.embed_dim = backbone.embed_dim
        backbone.args.attention_heads = backbone.attention_heads

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "3UTRBERT":
        print("Hard to reproduce, can use it in mRNA-LM, they retrained UTR-LM, CodonBERT and 3UTRBERT")

    elif backbone_base_name == "RNABERT":
        # (1) backbone model
        import torch
        from redevelop.model.backbone.rnabert.bert import get_config, BertModel, BertForMaskedLM
        from redevelop.model.backbone.rnabert.dataload import DATA
        from redevelop.model.backbone.biolm.esm.data import Alphabet

        model_file = "/mnt/nas/chenjiayang/Projects/Benchmarks/RNABERT/weights/bert_mul_2.pth"

        config = get_config(file_path="zoo/backbone/rnabert/RNA_bert_config.json")
        config.hidden_size = config.num_attention_heads * config.multiple
        # train = TRAIN(config)
        backbone = BertModel(config)
        backbone = BertForMaskedLM(config, backbone)
        # model = train.model_device(model)

        param_dict = torch.load(model_file)
        formatted_param_dict = {}
        for key in param_dict.keys():
            dst_key = key.replace("module.", "")
            formatted_param_dict[dst_key] = param_dict[key]
        backbone.load_state_dict(formatted_param_dict)
        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = config.num_hidden_layers
        backbone.args.embed_dim = config.hidden_size
        backbone.args.attention_heads = config.num_attention_heads

        example_file = ["/mnt/nas/chenjiayang/Projects/Benchmarks/RNABERT/sample/aln/sample.raw.fa"]

        # args = Namespace()
        # args.mag = 1
        # args.maskrate = 0.0
        # args.batch = 20
        # data = DATA(args, config)
        # seqs, label, test_dl = data.load_data_EMB(example_file)

        prepend_toks = ("<pad>", "<cls>",)  # replace mask actually in RNABERT with cls
        append_toks = ("<unk>",)  # actually no unk
        backbone_alphabet = Alphabet(standard_toks=("A", "U", "G", "C"), prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=False)

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # CDS
    elif backbone_base_name == 'esm1b-mrna-cds-3mer':   # deprecated
        # (1) backbone model
        backbone, backbone_alphabet = my_esm.pretrained.esm1b_mrna_cds_3mer_t12()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 3

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == 'esm1b-rna-3mer-t12':  # deprecated
        # (1) backbone model
        import redevelop.model.backbone.biolm.esm as new_esm
        backbone, backbone_alphabet = new_esm.pretrained.esm1b_cds_3mer_t12()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 3
        # if the sequence does not start with AUG (start codon and end codon), we shouldn't add bos and eos to it
        # backbone_alphabet.append_eos = False
        # backbone_alphabet.prepend_bos = False

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name.startswith('CDS-FM-'):
        # (0) configurations
        suffix = backbone_base_name.replace("CDS-FM-", "")

        # (1) backbone model
        import redevelop.model.backbone.biolm.esm as new_esm
        if suffix == "t24":
            backbone, backbone_alphabet = new_esm.pretrained.esm2_cds_3mer_t24()
        elif suffix == "t24-dist":
            backbone, backbone_alphabet = new_esm.pretrained.esm2_cds_3mer_t24_dist()
        elif suffix.startswith("t33-dist"):
            if "~" in backbone_base_name:
                _, version = backbone_base_name.split("~", 1)
            else:
                version = 3  # 5
            backbone, backbone_alphabet = new_esm.pretrained.esm2_cds_3mer_t33_dist(None, version=int(version))
        elif suffix.startswith("t33"):
            if "~" in backbone_base_name:
                _, version = backbone_base_name.split("~", 1)
            else:
                version = 0
            backbone, backbone_alphabet = new_esm.pretrained.esm2_cds_3mer_t33(None, version=int(version))

        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 3
        backbone_alphabet.prepend_bos = False
        backbone_alphabet.append_eos = False

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "CodonBERT":
        # (1) backbone model
        #import sys
        #sys.path.append("/mnt/nas/chenjiayang/Projects/Benchmarks/CodonBERT/")
        # import redevelop.model.biolm.esm as new_esm
        # backbone1, backbone_alphabet1 = new_esm.pretrained.esm2_new_mrna_cds_3mer_t24()

        from redevelop.model.backbone.codonbert.utils.tokenizer import get_tokenizer
        from redevelop.model.backbone.codonbert.data import Alphabet
        tokenizer = get_tokenizer()
        vocb = tokenizer.get_vocab()
        all_seq_toks = sorted(list(vocb.keys()), key=lambda x: vocb[x])
        seq_toks = {"toks": all_seq_toks[5:]}
        backbone_alphabet = Alphabet.from_architecture(backbone_base_name, seq_toks)

        from transformers import BertForPreTraining
        model_dir = "/mnt/nas/chenjiayang/Projects/Benchmarks/CodonBERT/weights/codonbert"
        backbone = BertForPreTraining.from_pretrained(model_dir)
        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.bert.config.num_hidden_layers
        backbone.args.embed_dim = backbone.bert.config.hidden_size
        backbone.args.attention_heads = backbone.bert.config.num_attention_heads

        # from .codonbert.load_utils import load_fasta_seqs
        # import torch
        # seqs = load_fasta_seqs("/mnt/nas/chenjiayang/Projects/Benchmarks/CodonBERT/benchmarks/CodonBERT/data/sample.fasta", max_length=2048)
        # for seq in seqs:
        #     input_ids = tokenizer.encode(" ".join(seq)).ids
        #     input_ids = torch.tensor([input_ids], dtype=torch.int64)

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 3

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "cdsBERT":
        # (1) backbone model
        import torch
        from transformers import BertModel, BertTokenizer

        #backbone = BertModel.from_pretrained('lhallee/cdsBERT')  # load model
        backbone = BertModel.from_pretrained("/mnt/nas/chenjiayang/.cache/huggingface/hub/models--lhallee--cdsBERT/snapshots/0680244514d37349a2f4962ff93f6904301b48b5")
        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads

        # (2) backbone alphabet
        #tokenizer = BertTokenizer.from_pretrained('lhallee/cdsBERT')  # load tokenizer
        tokenizer = BertTokenizer.from_pretrained("/mnt/nas/chenjiayang/.cache/huggingface/hub/models--lhallee--cdsBERT/snapshots/0680244514d37349a2f4962ff93f6904301b48b5")  # load tokenizer
        alphbet_mapping = {
            "GCU": "a", "GCC": "A", "GCA": "@", "GCG": "b", "CGU": "B", "CGC": "#", "CGA": "$", "CGG": "%",
            "AGA": "r", "AGG": "R", "AAU": "n", "AAC": "N", "GAU": "d", "GAC": "D", "UGU": "c", "UGC": "C",
            "GAA": "e", "GAG": "E", "CAA": "q", "CAG": "Q", "GGU": "^", "GGC": "G", "GGA": "&", "GGG": "g",
            "CAU": "h", "CAC": "H", "AUU": "i", "AUC": "I", "AUA": "j", "UUA": "+", "UUG": "M", "CUU": "m",
            "CUC": "l", "CUA": "J", "CUG": "L", "AAA": "k", "AAG": "K", "AUG": "(", "UUU": "f", "UUC": "F",
            "CCU": "p", "CCC": "P", "CCA": "o", "CCG": "O", "UCU": "=", "UCC": "s", "UCA": "z", "UCG": "Z",
            "AGU": "w", "AGC": "S", "ACU": "X", "ACC": "T", "ACA": "t", "ACG": "x", "UGG": "W", "UAU": "y",
            "UAC": "Y", "GUU": "u", "GUC": "v", "GUA": "U", "GUG": "V", "UAA": "]", "UAG": "}", "UGA": ")",
        }
        index_mapping = {}
        for key in alphbet_mapping.keys():
            index_mapping[key] = tokenizer.vocab[alphbet_mapping[key]]

        tokenizer_vocab_list = [c for c in sorted(index_mapping, key=index_mapping.get)]

        from redevelop.model.backbone.biolm.esm.data import Alphabet
        prepend_toks = ("<pad>", "<unk>", "<cls>", "<eos>", "<mask>")  # replace mask actually in RNABERT with cls
        standard_toks = tokenizer_vocab_list
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 3

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')  # gather device
        model.to(device)  # move to device
        model.eval()  # put in eval mode

        sequence = '(ZEVLPYGDEKLSPYGDGGDVGQIFsC#LQDTNNFFGAgQNK%OPKLGQIG%SK%uuieddRidDVLkn(TDK@pp^v]'  # CCDS207.1|Hs110|chr1
        sequence = ' '.join(list(sequence))  # need spaces in-between codons

        sequences = (
            sequence, sequence[:7],
        )

        example = tokenizer(sequences, return_tensors='pt', padding=True).to(device)  # tokenize example
        with torch.no_grad():
            matrix_embedding = model(**example).last_hidden_state.cpu()

        vector_embedding = matrix_embedding.mean(dim=0)
        #"""



    # Full mRNA LMs
    elif backbone_base_name.startswith("mRNA-LM-"):
        # (0) configurations
        suffix = backbone_base_name.replace("mRNA-LM-", "")

        from redevelop.model.backbone.biolm.esm.data import Alphabet
        # from tokenizers import Tokenizer
        # from tokenizers.models import WordLevel
        # lst_voc = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
        # lst_ele = list('AUGCN')
        # for a1 in lst_ele:
        #     lst_voc.extend([f'{a1}'])
        # dic_voc = dict(zip(lst_voc, range(len(lst_voc))))
        # tokenizer_5utr = Tokenizer(WordLevel(vocab=dic_voc, unk_token="[UNK]"))
        # tokenizer_5utr.add_special_tokens(['[PAD]', '[CLS]', '[UNK]', '[SEP]', '[MASK]'])
        # {'A': 5, 'C': 8, 'G': 7, 'N': 9, 'U': 6, '[CLS]': 2, '[MASK]': 4, '[PAD]': 0, '[SEP]': 3, '[UNK]': 1}
        # tokenizer_3utr = tokenizer_5utr

        from transformers import BertTokenizer, BertModel, BertConfig
        if suffix == "5UTR":
            prepend_toks = ("<pad>", "<unk>", "<cls>", "<sep>", "<mask>")  # replace mask actually in RNABERT with cls
            append_toks = ()  # actually no unk
            backbone_alphabet = Alphabet(standard_toks=("A", "U", "G", "C", "N"), prepend_toks=prepend_toks,
                                         append_toks=append_toks,
                                         prepend_cls=True, prepend_bos=False, append_eos=False)

            model_file = "/mnt/nas/chenjiayang/Projects/Benchmarks/mRNA-LM/mrna_5utr_model"
            backbone_alphabet.k_mer = 1
        elif suffix == "3UTR":
            prepend_toks = ("<pad>", "<unk>", "<cls>", "<sep>", "<mask>")  # replace mask actually in RNABERT with cls
            append_toks = ()  # actually no unk
            backbone_alphabet = Alphabet(standard_toks=("A", "U", "G", "C", "N"), prepend_toks=prepend_toks,
                                         append_toks=append_toks,
                                         prepend_cls=True, prepend_bos=False, append_eos=False)

            model_file = "/mnt/nas/chenjiayang/Projects/Benchmarks/mRNA-LM/mrna_3utr_model"
            backbone_alphabet.k_mer = 1
        elif suffix == "CDS":
            lst_ele = list('AUGC')  # issue in thier repo.  https://github.com/Sanofi-Public/mRNA-LM/issues/3
            lst_voc = [] #['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]']
            for a1 in lst_ele:
                for a2 in lst_ele:
                    for a3 in lst_ele:
                        lst_voc.extend([f'{a1}{a2}{a3}'])

            prepend_toks = ("<pad>", "<unk>", "<cls>", "<sep>", "<mask>")  # replace mask actually in RNABERT with cls
            append_toks = ()  # actually no unk
            backbone_alphabet = Alphabet(standard_toks=lst_voc, prepend_toks=prepend_toks,
                                         append_toks=append_toks,
                                         prepend_cls=True, prepend_bos=False, append_eos=False)

            model_file = "/mnt/nas/chenjiayang/Projects/Benchmarks/mRNA-LM/codonbert"
            backbone_alphabet.k_mer = 3
        else:
            raise Exception

        # (1) backbone model
        config = BertConfig.from_pretrained(model_file, output_attentions=False, output_hidden_states=False)
        backbone = BertModel.from_pretrained(model_file, config=config)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = config.num_hidden_layers
        backbone.args.embed_dim = config.hidden_size
        backbone.args.attention_heads = config.num_attention_heads

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # RNA MSA LMs
    elif backbone_base_name == "ESM-RNA-MSA":
        # (1) backbone model
        import redevelop.model.backbone.biolm.esm as new_esm
        backbone, backbone_alphabet = new_esm.pretrained.esm_msa_fm_t12()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-msa"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name == "RNA-MSM":
        # (1) backbone model
        # model_path = "/mnt/nas/chenjiayang/Projects/Benchmarks/RNA-MSM/pretrained/RNA_MSM_pretrained.ckpt"
        model_path = "/mnt/nas/chenjiayang/Projects/Benchmarks/RNA-MSM/pretrained/RNA_MSM_pretrained_state_dict_only.pth"
        from redevelop.model.backbone.rna_msm import msm
        from redevelop.model.backbone.rna_msm.utils.tokenization import Vocab
        from redevelop.model.backbone.rna_msm.model import OptimizerConfig
        import torch
        from redevelop.model.backbone.rna_msm.model import MSATransformer
        backbone_alphabet = msm.data.Alphabet.from_architecture("rna language")
        vocab = Vocab.from_esm_alphabet(backbone_alphabet)

        embed_dim = 768
        attention_heads = 12
        num_layers = 10
        embed_positions_msa = True
        dropout = 0.1
        attention_dropout = 0.1
        activation_dropout = 0.1
        max_tokens = 16384
        max_seqlen = 1024

        backbone = MSATransformer(
            vocab,
            #optimizer_config=None, # cfg.optimizer,
            contact_train_data=None,
            embed_dim=embed_dim,  # cfg.model.embed_dim,
            num_attention_heads=attention_heads, # cfg.model.num_attention_heads,
            num_layers=num_layers, # cfg.model.num_layers,
            embed_positions_msa=embed_positions_msa, # cfg.model.embed_positions_msa,
            dropout=dropout,  # cfg.model.dropout,
            attention_dropout=attention_dropout,  # cfg.model.attention_dropout,
            activation_dropout=activation_dropout,  # cfg.model.activation_dropout,
            max_tokens_per_msa=max_tokens,  # cfg.data.max_tokens,
            max_seqlen=max_seqlen, # cfg.data.max_seqlen,
        )
        model_data = torch.load(model_path, map_location="cpu")   #['state_dict']
        # torch.save(model_data["state_dict"], "/mnt/nas/chenjiayang/Projects/Benchmarks/RNA-MSM/pretrained/RNA_MSM_pretrained_state_dict_only.pth")
        # backbone.load_state_dict(model_data['state_dict'], strict=True)
        backbone.load_state_dict(model_data, strict=True)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = num_layers
        backbone.args.embed_dim = embed_dim
        backbone.args.attention_heads = attention_heads

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-msa"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # 3.DNA LMs
    elif backbone_base_name.startswith("NT-Transformer") and backbone_base_name.endswith("-hf"):
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        import torch
        from redevelop.model.backbone.biolm.esm.data import Alphabet

        # Import the tokenizer and the model
        # tokenizer = AutoTokenizer.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        #                                           trust_remote_code=True)
        # model = AutoModelForMaskedLM.from_pretrained("InstaDeepAI/nucleotide-transformer-v2-500m-multi-species",
        #                                              trust_remote_code=True)

        tokenizer = AutoTokenizer.from_pretrained("/mnt/nas/chenjiayang/.cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots/06615c1660c892fc199840c18123f8385b3542a8",trust_remote_code=True)
        backbone = AutoModelForMaskedLM.from_pretrained("/mnt/nas/chenjiayang/.cache/huggingface/hub/models--InstaDeepAI--nucleotide-transformer-v2-500m-multi-species/snapshots/06615c1660c892fc199840c18123f8385b3542a8",trust_remote_code=True)

        """
        max_length = tokenizer.model_max_length

        # Create a dummy dna sequence and tokenize it
        sequences = ["ATTCCGATTCCGATTCCG", "ATTTCTCTCTCTCTCTGAGATCGATCGATCGAT"]
        tokens_ids = \
        tokenizer.batch_encode_plus(sequences, return_tensors="pt", padding=True)["input_ids"] #  max_length=max_length padding="max_length",

        # Compute the embeddings
        attention_mask = tokens_ids != tokenizer.pad_token_id
        torch_outs = model(
            tokens_ids,
            attention_mask=attention_mask,
            encoder_attention_mask=attention_mask,
            output_hidden_states=True
        )

        # Compute sequences embeddings
        embeddings = torch_outs['hidden_states'][-1].detach().numpy()
        print(f"Embeddings shape: {embeddings.shape}")
        print(f"Embeddings per token: {embeddings}")
        #"""

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads
        backbone.args.max_positions = backbone.config.max_position_embeddings

        # (2) backbone alphabet
        prepend_toks = ("<unk>", "<pad>", "<mask>", "<cls>", "<eos>", "<bos>")  # replace mask actually in RNABERT with cls
        standard_toks = tokenizer.unique_no_split_tokens[6:]
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        backbone_alphabet.theme = "d-seq"
        backbone_alphabet.k_mer = -1
        backbone_alphabet.tokenizer = tokenizer

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs
    elif backbone_base_name.startswith("NT-Transformer"):
        import haiku as hk
        import jax
        import jax.numpy as jnp
        from nucleotide_transformer.pretrained import get_pretrained_model
        from nucleotide_transformer.model import NucleotideTransformer
        from redevelop.model.backbone.nucleotide_transformer.model_wrapper import Nucleotide_Transformer
        from redevelop.model.backbone.biolm.esm.data import Alphabet

        HP_MODEL_NAME_MAP = {
            "500M_human_ref": {"num_layers": 24, "max_positions": 1000},
            "500M_multi_species_v2": {"num_layers": 29, "max_positions": 2048}
        }

        model_name = "500M_multi_species_v2"  # "500M_human_ref"

        # Get pretrained model
        parameters, forward_fn, tokenizer, config = get_pretrained_model(
            model_name=model_name,
            embeddings_layers_to_save=(HP_MODEL_NAME_MAP[model_name]["num_layers"],),
            max_positions=HP_MODEL_NAME_MAP[model_name]["max_positions"],
        )
        forward_fn = hk.transform(forward_fn)

        backbone = Nucleotide_Transformer(parameters, forward_fn, tokenizer, config)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = config.num_layers
        backbone.args.embed_dim = config.embed_dim
        backbone.args.attention_heads = config.attention_heads
        backbone.args.max_positions = config.max_positions

        # (2) backbone alphabet
        prepend_toks = ("<unk>", "<pad>", "<mask>", "<cls>")  # replace mask actually in RNABERT with cls
        standard_toks = tokenizer.vocabulary[4:-2]
        append_toks = ("<eos>", "<bos>")
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        backbone_alphabet.theme = "d-seq"
        backbone_alphabet.k_mer = -1
        backbone_alphabet.tokenizer = tokenizer

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        #model_name = "500M_human_ref"
        #full_model_name = "nucleotide_transformer" + model_name
        #encoder = NucleotideTransformer(config=config, name=full_model_name)

        # Get data and tokenize it
        sequences = ["ATTCCGATTCCGATTCCG", "ATTTCTCTCTCTCTCTGAGATCGATCGATCGATAAAA", ""]
        tokens_ids = [b[1] for b in tokenizer.batch_tokenize(sequences)]
        tokens = jnp.asarray(tokens_ids, dtype=jnp.int32)

        # Initialize random key
        random_key = jax.random.PRNGKey(0)

        # Infer
        outs = forward_fn.apply(parameters, random_key, tokens)

        # Get embeddings at layer 20
        print(outs["embeddings_24"].shape)
        #"""

    elif backbone_base_name.startswith("DNABERT-2"):
        # require lower pytorch
        # /home/chenjiayang/.cache/huggingface/modules/transformers_modules/zhihan1996/
        import torch
        from transformers import AutoTokenizer, AutoModel
        from transformers.models.bert.configuration_bert import BertConfig
        from redevelop.model.backbone.biolm.esm.data import Alphabet

        tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
        config = BertConfig.from_pretrained("zhihan1996/DNABERT-2-117M")
        backbone = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True, config=config)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads

        tokenizer_vocab_list = [c for c in sorted(tokenizer.vocab, key=tokenizer.vocab.get)]
        prepend_toks = ("<unk>", "<cls>", "<eos>", "<pad>", "<mask>")  # replace mask actually in RNABERT with cls
        standard_toks = tokenizer_vocab_list[5:]
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        # (2) backbone alphabet
        backbone_alphabet.theme = "d-seq"
        backbone_alphabet.k_mer = -1
        backbone_alphabet.tokenizer = tokenizer

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        backbone = backbone.to(device)
        dna = "ACGTAGCATCGGATCTATCTATCGACACTTGGTTATCGATCTACGAGCATCTCGTTAGC"

        ref_inputs = backbone_alphabet.encode(dna)

        inputs = tokenizer(dna, return_tensors='pt')["input_ids"].to(device)
        hidden_states = backbone(inputs)[0]  # [1, sequence_length, 768]

        # embedding with mean pooling
        embedding_mean = torch.mean(hidden_states[0], dim=0)
        print(embedding_mean.shape)  # expect to be 768

        # embedding with max pooling
        embedding_max = torch.max(hidden_states[0], dim=0)[0]
        print(embedding_max.shape)  # expect to be 768
        #"""

    elif backbone_base_name.startswith("Evo"):
        """
        StripedHyena
        """
        from evo import Evo
        import torch
        from redevelop.model.backbone.biolm.esm.data import Alphabet
        from transformers import AutoTokenizer, AutoModel
        from transformers.models.bert.configuration_bert import BertConfig
        from evo.scoring import prepare_batch

        HF_MODEL_NAME_MAP = {
            'evo-1.5-8k-base': 'evo-design/evo-1.5-8k-base',
            'evo-1-8k-base': 'togethercomputer/evo-1-8k-base',
            'evo-1-131k-base': 'togethercomputer/evo-1-131k-base',
            'evo-1-8k-crispr': 'LongSafari/evo-1-8k-crispr',
            'evo-1-8k-transposon': 'LongSafari/evo-1-8k-transposon',
        }

        model_alias = 'evo-1-131k-base'

        ref_tokenizer = AutoTokenizer.from_pretrained(HF_MODEL_NAME_MAP[model_alias], trust_remote_code=True)
        ref_vocab = ref_tokenizer.get_vocab()  # 512 strings, no special token
        evo_model = Evo(model_alias)
        backbone, tokenizer = evo_model.model, evo_model.tokenizer

        # let model output embedding (4096) rather than logits (512)
        # https://github.com/evo-design/evo/issues/93#issuecomment-2566974194
        from torch import nn
        class CustomEmbedding(nn.Module):
            def unembed(self, u):
                return u

        backbone.unembed = CustomEmbedding()

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config['num_layers']
        backbone.args.embed_dim = backbone.config['hidden_size']
        backbone.args.attention_heads = backbone.config['num_attention_heads']

        # (2) backbone alphabet
        prepend_toks = ("<cls>", "<pad>", "<unk>")  # replace the first 3 tokens in ref_vocab, used in prepare_batch
        standard_toks = list(ref_vocab.keys())[3:]
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        backbone_alphabet.theme = "d-seq"
        backbone_alphabet.k_mer = 1
        backbone_alphabet.tokenizer = tokenizer
        backbone_alphabet.prepare_batch = prepare_batch

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        device = 'cuda:0'
        backbone.to(device)
        backbone.eval()

        sequence = 'ACGT'
        input_ids_ref = ref_tokenizer(sequence)["input_ids"]

        input_mine = backbone_alphabet.encode(sequence)

        input_ids = torch.tensor(
            tokenizer.tokenize(sequence),
            dtype=torch.int,
        ).to(device).unsqueeze(0)

        sequences = [
            #'ACGT',
            #'A',
            #'AAAAACCCCCGGGGGTTTTT',
            'AUGCCUGCGCCUGACUUAUUGACUGCCGAGCUAACGCUGACCGGCCGCAUCACAACCGCCUCAAACGCUACAUUUCUGGGCAGCAUCGGCGACGUACCUGUCGUCUACAAGCCGAUAGCAGGCGAAAGCCCGCUGUGGGAUUUUCCCGACGGCACUCUCGCCCACCGUGAAGUGGCCGCCUAUCUGGUCUCGCAGGUCUUGGGCUGGGACAUCGUGCCACGCACAUGGUUGCGCGACGGGCCCUUGGGCGACGGAAUGGUCCAACUCUGGCGGGAGCACGACCCCGUCCAAGCCGCCGUGGACCUGGUCCCGACGGAGAACCUGCCGGAGACAGGCUGGAAGCAAGUCCUCGAGGGACACGAUGAGAAUGGACAGAGGGUGGCCCUCGUUCACGAAGACUCACCAGCCCUCAGGCGCAUGGCGGUGUUCGACCUGGUGGUCAACAACGCUGAUCGCAAGGGCAACCACAUCCUAGCCAUGACCAACGGACACCGGCAUGGCGUUGACCAUGGGCUCACCUUCCACACUGACCACAAGCUGCGCACGGUGCUAUGGGGAUGGCUCGGAGACGCCCUGACCGCCGAGGAAUGCGACGGAAUUGACCGUGUCAGCGAAGGAUUGCACCACGGACUUGGCCGAGAACUGGCGGACUUGCUGAGCGCCGAAGAAAUCGCAUCGCUCGGCACGCGCUGCGCCCGGUUGCGCUUGGCAGGGCGAUUCCCGGCUCCGAGUGGUGAGAUGUCGGCGGUGCCUUGGCCGCUGUUCCUCGAGCACCACCACCACCACCACUGA'
        ]

        input_ids, seq_lengths = prepare_batch(
            sequences,
            tokenizer,
            prepend_bos=False,
            device=device,
        )
        input_ids, seq_lengths = prepare_batch(sequences, tokenizer, prepend_bos=True, device="cpu")

        input_ids = input_ids.to(device)
        if len(input_ids.shape) == 1:
            input_ids = input_ids.unsqueeze(0)

        with torch.no_grad(), torch.amp.autocast("cuda"):
            logits, _ = backbone(input_ids)  # (batch, length, vocab)

        print('Logits: ', logits)
        print('Shape (batch, length, vocab): ', logits.shape)
        #"""

    # 5.Unified LMs
    elif backbone_base_name.startswith("LucaOne"):
        import torch
        # (1) backbone model
        backbone = torch.nn.Module()
        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = 33
        backbone.args.embed_dim = 0
        backbone.args.attention_heads = 40

        # (2) backbone alphabet
        from redevelop.model.backbone.biolm.esm.data import Alphabet
        prepend_toks = (
        '<pad>', '<cls>', '<eos>', '<unk>', '<mask>', '<null>')  # replace mask actually in RNABERT with cls
        append_toks = ()  # actually no unk
        standard_toks = ['A', 'C', 'G', 'U', 'N', 'R', 'Y', 'S', 'W', 'K', 'M', 'B', 'D', 'H', 'V', '.', '-', '*', 'I']
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # 5.distillation
    elif backbone_base_name.startswith("PA-ECO-RNA"):
        # pengan  https://github.com/TencentARC/InstantMesh/issues/116#issuecomment-2209115553
        # issue: pip install --upgrade transformers
        # pip install --upgrade huggingface_hub
        # (1) backbone model
        from transformers import EsmTokenizer, EsmForMaskedLM
        if backbone_base_name.endswith("small"):
            model_dir = "/mnt/nas/chenjiayang/Models/ECO-Distillation/pengan/checkpoint-small"
        else:
            model_dir = "/mnt/nas/chenjiayang/Models/ECO-Distillation/pengan/checkpoint-1000000"
        tokenizer = EsmTokenizer.from_pretrained(model_dir)
        backbone = EsmForMaskedLM.from_pretrained(model_dir)

        backbone.args = Namespace()
        print(backbone.config)
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads

        # (2) backbone alphabet
        from redevelop.model.backbone.biolm.esm.data import Alphabet
        prepend_toks = ('<pad>', '<cls>', '<eos>', '<unk>', '<mask>', '<null>')  # replace mask actually in RNABERT with cls
        append_toks = ()  # actually no unk
        standard_toks = ['A', 'C', 'G', 'U', 'N', 'R', 'Y', 'S', 'W', 'K', 'M', 'B', 'D', 'H', 'V', '.', '-', '*', 'I']
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=False)

        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

        """
        # data1 = backbone_alphabet.encode("AUCG")
        # data2 = backbone_alphabet.encode("GCG")

        from transformers import EsmTokenizer, EsmForMaskedLM
        model_dir = "/mnt/nas/chenjiayang/Models/ECO-Distillation/pengan/checkpoint-1000000"
        tokenizer = EsmTokenizer.from_pretrained(model_dir)
        #model = EsmForMaskedLM.from_pretrained(model_dir)
        #print(model.config.max_position_embeddings)

        seqs = ["AUCG", "GCG"]
        enc = tokenizer(
            seqs,
            add_special_tokens=True,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2050 - 2, #model.config.max_position_embeddings - 2,  # keep room for CLS/EOS
        )

        device = "cpu"
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)

        # Get hidden states from the LM backbone
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        last_hidden = out.hidden_states[-1]  # [B, L, H]
        print(last_hidden.shape)
        exit()
        #"""

    elif backbone_base_name.startswith("ECO-RNA"):
        # (1) backbone model
        import redevelop.model.backbone.biolm.esm as new_esm
        if backbone_base_name == "ECO-RNA-t2":
            backbone, backbone_alphabet = new_esm.pretrained.rna_fm_distill_t2()
        elif backbone_base_name == "ECO-RNA-t4":
            backbone, backbone_alphabet = new_esm.pretrained.rna_fm_distill_t4()
        elif backbone_base_name == "ECO-RNA-t6":
            backbone, backbone_alphabet = new_esm.pretrained.rna_fm_distill_t6()
        elif backbone_base_name.startswith("ECO-RNA-t12"):
            _, suffix = backbone_base_name.split("_", 1)
            backbone, backbone_alphabet = new_esm.pretrained.rna_fm_distill_t12(model_location=None, suffix=suffix)
        elif backbone_base_name == "ECO-RNA-coreset":
            backbone, backbone_alphabet = new_esm.pretrained.rna_fm_distill_coreset()
        else:
            raise NotImplementedError
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    elif backbone_base_name.startswith("New-ECO-RNA"):
        import torch
        from redevelop.model.backbone.ecorna import EcoRNAConfig, EcoRNATokenizer, EcoRNAForMaskedLM
        from redevelop.model.backbone.ecorna.modeling_ecorna import FLASH_ATTN_AVAILABLE, LIGER_KERNEL_AVAILABLE
        def load_ecorna_model(model_path: str, device: torch.device, use_bf16: bool = True):
            """Load EcoRNA model from checkpoint or directory."""
            print(f"[Model] Loading EcoRNA from: {model_path}")

            # Load config - KEEP ORIGINAL SETTINGS TO MATCH CHECKPOINT
            config_path = os.path.join(model_path, "config.json")
            if os.path.exists(config_path):
                config = EcoRNAConfig.from_pretrained(model_path)
            else:
                raise FileNotFoundError(f"config.json not found in {model_path}")

            # IMPORTANT: Do NOT modify use_liger_kernel here!
            # The checkpoint was saved with Liger kernel enabled, which uses different
            # parameter names (gate_proj, up_proj, down_proj) vs standard (gate, up, down).
            # We must load with the same config to ensure weights are correctly matched.
            # Only disable fused cross entropy as it's not needed for inference.
            config.use_fused_cross_entropy = False

            # Critical validation: ensure kernel availability matches config
            # If the checkpoint was trained with Liger kernel, the MLP weights use different
            # parameter names (gate_proj/up_proj/down_proj vs gate/up/down). Loading without
            # Liger will silently create a model with wrong parameter names, causing all MLP
            # weights to be randomly initialized.
            if config.use_liger_kernel and not LIGER_KERNEL_AVAILABLE:
                raise RuntimeError(
                    "CRITICAL: Model was trained with use_liger_kernel=True, but liger_kernel "
                    "is not installed in this environment. This will cause MLP weights to be "
                    "randomly initialized (parameter name mismatch: gate_proj/up_proj/down_proj "
                    "vs gate/up/down). Install liger_kernel: pip install liger-kernel"
                )

            print(f"[Model] Loading with use_liger_kernel={config.use_liger_kernel}")
            print(f"[Model] Kernel availability: liger={LIGER_KERNEL_AVAILABLE}, flash_attn={FLASH_ATTN_AVAILABLE}")

            # Load model with original config to match checkpoint weight names
            model = EcoRNAForMaskedLM.from_pretrained(
                model_path,
                config=config,
                torch_dtype=torch.bfloat16 if use_bf16 else torch.float32,
            )
            model = model.to(device)
            model.eval()

            # Load tokenizer
            tokenizer = EcoRNATokenizer(replace_u_with_t=False)

            n_params = sum(p.numel() for p in model.parameters())
            print(f"[Model] Loaded {n_params / 1e6:.2f}M parameters")
            print(f"[Model] Config: num_loops={config.num_loops}, hidden_size={config.hidden_size}")
            print(f"[Model] Config: use_liger_kernel={config.use_liger_kernel}, use_liger_rms_norm={config.use_liger_rms_norm}")
            print(f"[Model] Config: loop_modulation={config.loop_modulation}, use_qk_norm={config.use_qk_norm}")
            print(f"[Model] dtype={model.dtype}, device={device}")

            return model, tokenizer, config

        path = "/mnt/nas/chenjiayang/Models/ECO-Distillation/pengan/ECO-RNA/eco-rna-stage-b"
        backbone, tokenizer, config = load_ecorna_model(path, "cpu", use_bf16=False)  #True) #True)

        # from transformers import AutoTokenizer, AutoModel
        # from transformers.models.bert.configuration_bert import BertConfig
        from redevelop.model.backbone.biolm.esm.data import Alphabet
        #
        # tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
        # config = BertConfig.from_pretrained("zhihan1996/DNABERT-2-117M")
        # backbone = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True, config=config)

        backbone.args = Namespace()
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1
        backbone.args.layers = backbone.config.num_hidden_layers
        backbone.args.embed_dim = backbone.config.hidden_size
        backbone.args.attention_heads = backbone.config.num_attention_heads

        tokenizer_vocab_list = [c for c in sorted(tokenizer.token_to_id, key=tokenizer.token_to_id.get)]
        prepend_toks = ("<pad>", "<mask>", "<cls>", "<eos>", "<unk>")  # replace mask actually in RNABERT with cls
        standard_toks = tokenizer_vocab_list[5:]
        append_toks = ()
        backbone_alphabet = Alphabet(standard_toks=standard_toks, prepend_toks=prepend_toks,
                                     append_toks=append_toks,
                                     prepend_cls=True, prepend_bos=False, append_eos=True)

        # data1 = backbone_alphabet.encode("AUCG")
        # data2 = tokenizer("AUCG")

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1
        # backbone_alphabet.tokenizer = tokenizer

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # 4. Void LM for non-backbone model
    elif backbone_base_name == "none":
        # (1) backbone model
        backbone, backbone_alphabet = my_esm.pretrained.esm1b_rna_t12()
        backbone_alphabet.prepend_bos = False
        backbone_alphabet.append_eos = False
        backbone.args.embedding_dim_scale = 1
        backbone.args.attention_dim_scale = 1

        # (2) backbone alphabet
        backbone_alphabet.theme = "r-seq"
        backbone_alphabet.k_mer = 1

        # (3) backbone inputs
        backbone_inputs = [backbone_alphabet.theme] if backbone_inputs is None else backbone_inputs

    # 5.none
    elif backbone_base_name == "none":
        raise Exception("must choose a backbone, but you can set BACKBONE_FROZEN=-1, to skip backbone forward")
    else:
        raise Exception("Wrong Backbone Type! {}".format(backbone_base_name))

    return backbone, backbone_alphabet, backbone_inputs


from torch import nn
class Combined_Backbone(nn.Module):
    def __init__(self, name_list, combination, module_dict, alphabet_dict):
        super().__init__()
        self.name_list = name_list
        self.combination = combination
        self.module_dict = nn.ModuleDict()
        self.alphabet_dict = alphabet_dict
        self.args = {}

        self.embedding_dims = []
        self.attention_heads = []
        for key in module_dict:
            self.module_dict[key] = module_dict[key]
            self.args[key] = module_dict[key].args
            self.embedding_dims.append(self.args[key].embed_dim)
            self.attention_heads.append(self.args[key].attention_heads)

        if combination != "none":
            self.args["combination"] = Namespace()
            self.args["combination"].embedding_dim_scale = 1
            self.args["combination"].attention_dim_scale = 1
            self.args["combination"].layers = 1
            self.args["combination"].embed_dim = 0
            self.args["combination"].attention_heads = 0
            if combination == "concat":
                for name in self.name_list:
                    model_key = name.split(":")[0]
                    num_input = len(name.split(":")[1].split(",")) if ":" in name else 1
                    self.args["combination"].embed_dim += num_input * self.args[model_key].embed_dim
                    self.args["combination"].attention_heads += num_input * self.args[model_key].attention_heads
                self.args["combination"].name = combination
            elif combination == "sum":
                for name in self.name_list:
                    model_key = name.split(":")[0]
                    # num_input = len(name.split(":")[1].split(",")) if ":" in name else 1
                    if self.args["combination"].embed_dim == 0:
                        self.args["combination"].embed_dim = self.args[model_key].embed_dim
                    else:
                        assert self.args["combination"].embed_dim == self.args[model_key].embed_dim
                    if self.args["combination"].attention_heads == 0:
                        self.args["combination"].attention_heads = self.args[model_key].attention_heads
                    else:
                        assert self.args["combination"].attention_heads == self.args[model_key].attention_heads
                self.args["combination"].name = combination
            elif combination.startswith("mRNA"):
                embed_dim_list = []
                attention_heads_list = []
                for name in self.name_list:
                    model_key = name.split(":")[0]
                    if ":" in name:
                        input_names = name.split(":")[1].split(",")
                        num_input = 0
                        for input_name in input_names:
                            if input_name.startswith("r-seq#5utr") or input_name.startswith("r-seq#3utr") or input_name.startswith("r-seq#utr") or input_name.startswith("p-seq"):
                                num_input += 1
                            elif input_name == "r-seq#cds" or input_name == "r-seq#cds-c":
                                num_input += 1
                            else:
                                continue
                    else:
                        num_input = 1
                    self.args["combination"].embed_dim += num_input * self.args[model_key].embed_dim
                    self.args["combination"].attention_heads += num_input * self.args[model_key].attention_heads
                    embed_dim_list.append(self.args[model_key].embed_dim)
                    attention_heads_list.append(self.args[model_key].attention_heads)

                self.vertical_combine_type = "sequential"
                self.align_with_src_mrna = True
                if "_" in combination:
                    opts = combination.split("_")
                    for opt in opts:
                        if opt == "mRNA":
                            continue
                        elif opt.startswith("V>"):
                            print(opt)
                            value = opt[2:]
                            if value == "p":
                                self.vertical_combine_type = "parallel"
                                self.args["combination"].embed_dim = max(embed_dim_list)
                                self.args["combination"].attention_heads = max(attention_heads_list)
                            elif value == "s":
                                self.vertical_combine_type = "sequential"
                                # already set above
                            else:
                                raise NotImplementedError(f"Unknown vertical combine type: {value}")
                        elif opt.startswith("H>"):
                            print(opt)
                            value = opt[2:]
                            if value == "a":
                                self.align_with_src_mrna = True
                            elif value == "u":
                                self.align_with_src_mrna = False
                            else:
                                raise NotImplementedError(f"Unknown horizontal combine type: {value}")
                        else:
                            raise NotImplementedError(f"Unknown vertical combine type: {opt}")
                print("mRNA combination: vertical_combine_type={}, align_with_src_mrna={}".format(self.vertical_combine_type, self.align_with_src_mrna))
                self.args["combination"].name = combination
        else:
            pass

    def core_forward(self, backbone_alias, backbone, input_token, *args, **kwargs):
        backbone_control_args = kwargs["backbone_control_args"]
        if "BLM" in backbone_alias:
            features_only = False
            return_all_hiddens = True if backbone_control_args["need_embedding"] != [] else False
            return_all_attnweights = True if backbone_control_args["need_attention"] != [] else False
            return_hiddens_type = backbone.args.return_hiddens_type
            output, output_extra = backbone(input_token, features_only=features_only,
                                                 return_all_hiddens=return_all_hiddens,
                                                 return_all_attnweights=return_all_attnweights,
                                                 return_hiddens_type=return_hiddens_type)
            attentions = torch.stack(output_extra["inner_attns"], dim=1) if output_extra["inner_attns"] else None  # convert list to tensor
            results = {
                "logits": output_extra["logits"], "representations": output_extra["inner_states"],
                "attentions": attentions
            }
        elif backbone_alias.startswith("ESM") or backbone_alias.startswith("ECO") or "FM" in backbone_alias or "esm1b-mrna-cds-3mer" in backbone_alias:
            repr_layers = backbone_control_args["need_embedding"] if backbone_control_args["need_embedding"] != [] else []
            need_head_weights = True if backbone_control_args["need_attention"] != [] else False
            return_contacts = False  # useless
            results = backbone(input_token, need_head_weights=need_head_weights,
                                    repr_layers=repr_layers, return_contacts=return_contacts, **kwargs)

            # compare the effect of eos
            # results2 = backbone(input_token[:, :-1], need_head_weights=need_head_weights,
            #                    repr_layers=repr_layers, return_contacts=return_contacts, **kwargs)
            # embed_l2 = torch.nn.functional.cosine_similarity(
            #     results['representations'][33][0, :-1], results2['representations'][33][0], dim=-1
            # )

            results["logits"] = {"self": results["logits"]}
        # elif "biofm" in backbone_alias:  # esm
        #     # features_only = False,
        #     # return_all_hiddens = False,
        #     # classification_head_name = None
        #
        #     repr_layers = backbone_control_args["need_embedding"] if backbone_control_args["need_embedding"] != [] else []
        #     need_head_weights = True if backbone_control_args["need_attention"] != [] else False
        #     return_contacts = False  # useless
        #     results = backbone(input_token, need_head_weights=need_head_weights,
        #                             repr_layers=repr_layers, return_contacts=return_contacts)
        #     results["logits"] = {"self": results["logits"]}
        elif backbone_alias == "CodonBERT":
            repr_layers = backbone_control_args["need_embedding"] if backbone_control_args["need_embedding"] != [] else []
            return_all_hiddens = True if backbone_control_args["need_embedding"] != [] else False
            return_all_attnweights = True if backbone_control_args["need_attention"] != [] else False

            # ref: https://github.com/Sanofi-Public/CodonBERT/blob/9c31ecc6631df08794c373c5d715235649e2181a/benchmarks/CodonBERT/extract_embed.py#L39
            # outputs = backbone(input_token, labels=input_token, output_hidden_states=return_all_hiddens, output_attentions=return_all_attnweights)

            # remind us to add attention mask
            # with warning: We strongly recommend passing in an `attention_mask` since your input_ids may be padded.
            # See https://huggingface.co/docs/transformers/troubleshooting#incorrect-output-when-padding-tokens-arent-masked.
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            outputs = backbone(input_token, attention_mask=atten_mask, labels=input_token,
                               output_hidden_states=return_all_hiddens, output_attentions=return_all_attnweights)

            attentions = torch.stack(outputs["attentions"], dim=1) if return_all_attnweights == True else None
            representations = {layer: outputs.hidden_states[layer] for layer in repr_layers}
            results = {
                "logits": outputs.prediction_logits, "representations": representations, "attentions": attentions
            }
        elif backbone_alias == "UTR-LM":
            repr_layers = backbone_control_args["need_embedding"] if backbone_control_args["need_embedding"] != [] else []
            need_head_weights = True if backbone_control_args["need_attention"] != [] else False
            return_contacts = False  # useless
            return_attentions = True if backbone_control_args["need_attention"] != [] else False
            results = backbone(
                input_token,
                repr_layers=repr_layers,
                need_head_weights=need_head_weights, return_contacts=return_contacts,
                return_representation=True,
                return_attentions_symm=False,
                return_attentions=return_attentions
            )
        elif backbone_alias == "RNABERT":
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            scores, scores_ss, encoded_layers = backbone(input_token, attention_mask=atten_mask)
            results = {
                "representations": {6: encoded_layers}
            }
        elif backbone_alias.startswith("mRNA-LM-") or backbone_alias == "RNAErnie" or backbone_alias == "cdsBERT":  # transformers based model
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            output_attentions = True if backbone_control_args["need_attention"] != [] else False
            results = backbone(input_token, attention_mask=atten_mask, output_attentions=output_attentions)
            attentions = torch.stack(results["attentions"], dim=1) if output_attentions == True else None
            results = {
                "representations": {backbone.args.layers: results["last_hidden_state"]},
                "attentions": attentions
            }
        elif backbone_alias == "RiNALMo":
            try:
                autocast_context = torch.amp.autocast('cuda', enabled=True)  # pytorch > 2.4
            except:  # AttributeError
                autocast_context = torch.cuda.amp.autocast(enabled=True)

            with autocast_context:   # must be True
                results = backbone(input_token)
            results = {
                "representations": {backbone.args.layers: results["representation"]},
            }
        elif backbone_alias.startswith("AIDO-"):
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            results = backbone({"input_ids": input_token, "attention_mask": atten_mask})
            results = {
                "representations": {backbone.args.layers: results.last_hidden_state},
            }
        elif backbone_alias.startswith("BiRNA-BERT"):
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            results = backbone(input_token, attention_mask=atten_mask)
            results = {
                "representations": {backbone.args.layers: results["logits"]},
            }
        elif backbone_alias == "DNABERT-2":
            hidden_states = backbone(input_token)[0]
            results = {
                "representations": {backbone.args.layers: hidden_states},
            }
        elif backbone_alias == "NT-Transformer":
            # https://github.com/jax-ml/jax/issues/1865#issue-538155147
            # https://discuss.pytorch.org/t/convert-jax-array-to-torch-tensor/64079
            emb = backbone(input_token)
            emb = torch.tensor(np.asarray(emb), device=input_token.device)
            results = {
                "representations": {backbone.args.layers: emb},
            }
        elif backbone_alias == "NT-Transformer-hf":
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            results = backbone(
                input_token,
                attention_mask=atten_mask,
                encoder_attention_mask=atten_mask,
                output_hidden_states=True
            )

            # Compute sequences embeddings
            emb = results['hidden_states'][-1]
            results = {
                "representations": {backbone.args.layers: emb},
            }
        elif backbone_alias == "Evo":
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            try:
                autocast_context = torch.amp.autocast('cuda', enabled=False)  # pytorch > 2.4
            except:  # AttributeError
                autocast_context = torch.cuda.amp.autocast(enabled=False)
            with autocast_context:
                logits, _ = backbone(input_token, padding_mask=atten_mask)
            results = {
                "representations": {backbone.args.layers: logits.float()},
            }
        elif backbone_alias == "RNA-MSM":
            repr_layers = backbone_control_args["need_embedding"] if backbone_control_args[
                                                                         "need_embedding"] != [] else []
            need_head_weights = True if backbone_control_args["need_attention"] != [] else False
            return_contacts = False  # useless
            results = backbone(input_token, need_head_weights=need_head_weights,
                               repr_layers=repr_layers, return_contacts=return_contacts)
        elif backbone_alias.startswith("PA-ECO-RNA") or backbone_alias.startswith("New-ECO-RNA"):
            atten_mask = input_token != self.alphabet_dict[backbone_alias].padding_idx
            out = backbone(
                input_ids=input_token,
                attention_mask=atten_mask,
                output_hidden_states=True,
                return_dict=True,
            )
            last_hidden = out.hidden_states[-1].float()    # bf16 to float32, otherwise may cause overflow in later combination with other model's embedding
            results = {
                "representations": {backbone.args.layers: last_hidden},
            }
        elif backbone_alias.startswith("LucaOne"):
            results = {}

        return results

    def forward(self, x, inputmap, *args, **kwargs):
        results = {}
        for model_key in inputmap.keys():
            if model_key in self.module_dict:
                backbone = self.module_dict[model_key]
            else:
                continue
            input_names = inputmap[model_key]

            for input_name in input_names:
                forward_key = model_key + ":" + input_name
                if forward_key not in x:
                    continue
                input_token = x[forward_key]

                results[forward_key] = self.core_forward(
                    model_key, backbone, input_token, *args,
                    backbone_control_args=kwargs["backbone_control_args"][model_key],
                    # bos_rep_embedding=kwargs["bos_rep_embedding"]
                    return_cls_names=-1,
                    cls_input_types=backbone.cls_head_inputs if hasattr(backbone, "cls_head_inputs") else {},
                )

            # embed_l2 = torch.nn.functional.cosine_similarity(
            #     results['protein-seq']['representations'][33][0, :-1, :], results['rna-seq-3mer']['representations'][24][0], dim=-1
            # )

        if self.combination == "concat":
            emb_concat = []

            k_mer_list = []
            theme_list = []
            for forward_key in results:
                model_key, input_name = forward_key.split(":")
                if self.alphabet_dict[model_key].theme == "r-seq":
                    k_mer_list.append(self.alphabet_dict[model_key].k_mer)
                    theme_list.append(self.alphabet_dict[model_key].theme)
                elif self.alphabet_dict[model_key].theme == "p-seq":
                    k_mer_list.append(self.alphabet_dict[model_key].k_mer * 3)
                    theme_list.append(self.alphabet_dict[model_key].theme)
                else:
                    raise NotImplementedError
            min_k_mer = min(k_mer_list)
            if "r-seq" in theme_list:
                min_theme = "r-seq"
            elif "p-seq" in theme_list:
                min_theme = "p-seq"
            else:
                raise NotImplementedError
            for index, forward_key in enumerate(results):
                model_key, input_name = forward_key.split(":")
                input_token = x[forward_key]
                last_layer = self.args[model_key].layers
                alphabet = self.alphabet_dict[model_key]
                emb = results[forward_key]["representations"][last_layer]

                # version 1: complex
                # with_cls = alphabet.prepend_bos or alphabet.prepend_cls
                # emb_cls = emb[:, 0:1, :] if with_cls else emb[:, 0:1, :] * 0
                # emb_seq, padding_masks = self.remove_pend_tokens_1d(input_token, emb.permute((0, 2, 1)), alphabet)
                # emb_seq = emb_seq.permute((0, 2, 1))
                # emb_new = torch.cat([emb_cls, emb_seq], dim=1)

                # version 2: simple, default with cls or bos at the beginning.
                emb_new = emb[:, :-1, :] if alphabet.append_eos == True else emb

                if (alphabet.theme == min_theme and k_mer_list[index] > min_k_mer) or \
                    (alphabet.theme == "p-seq" and min_theme == "r-seq" and min_k_mer == 1):
                    assert k_mer_list[index] % min_k_mer == 0
                    repeat_times = k_mer_list[index] // min_k_mer
                    bs, length, emb_dim = emb_new.shape
                    emb_new_cls = emb_new[:, 0:1, :]
                    emb_new_seq = emb_new[:, 1:, :]
                    emb_new_seq = emb_new_seq.repeat((1, 1, repeat_times)).view(bs, -1, emb_dim)
                    emb_new = torch.cat([emb_new_cls, emb_new_seq], dim=1)

                emb_concat.append(emb_new)
            emb_concat = torch.cat(emb_concat, dim=-1)
            save_key = self.combination + ":" + inputmap[self.combination][0]
            results = {save_key: {"representations": {0: emb_concat}}}
        elif self.combination == "sum":
            emb_sum = 0

            k_mer_list = []
            theme_list = []
            for forward_key in results:
                model_key, input_name = forward_key.split(":")
                if self.alphabet_dict[model_key].theme == "r-seq":
                    k_mer_list.append(self.alphabet_dict[model_key].k_mer)
                    theme_list.append(self.alphabet_dict[model_key].theme)
                elif self.alphabet_dict[model_key].theme == "p-seq":
                    k_mer_list.append(self.alphabet_dict[model_key].k_mer * 3)
                    theme_list.append(self.alphabet_dict[model_key].theme)
                else:
                    raise NotImplementedError
            min_k_mer = min(k_mer_list)
            if "r-seq" in theme_list:
                min_theme = "r-seq"
            elif "p-seq" in theme_list:
                min_theme = "p-seq"
            else:
                raise NotImplementedError
            for index, forward_key in enumerate(results):
                model_key, input_name = forward_key.split(":")
                input_token = x[forward_key]
                last_layer = self.args[model_key].layers
                alphabet = self.alphabet_dict[model_key]
                emb = results[forward_key]["representations"][last_layer]

                # version 1: complex
                # with_cls = alphabet.prepend_bos or alphabet.prepend_cls
                # emb_cls = emb[:, 0:1, :] if with_cls else emb[:, 0:1, :] * 0
                # emb_seq, padding_masks = self.remove_pend_tokens_1d(input_token, emb.permute((0, 2, 1)), alphabet)
                # emb_seq = emb_seq.permute((0, 2, 1))
                # emb_new = torch.cat([emb_cls, emb_seq], dim=1)

                # version 2: simple, default with cls or bos at the beginning.
                emb_new = emb[:, :-1, :] if alphabet.append_eos == True else emb

                if (alphabet.theme == min_theme and k_mer_list[index] > min_k_mer) or \
                    (alphabet.theme == "p-seq" and min_theme == "r-seq" and min_k_mer == 1):
                    assert k_mer_list[index] % min_k_mer == 0
                    repeat_times = k_mer_list[index] // min_k_mer
                    bs, length, emb_dim = emb_new.shape
                    emb_new_cls = emb_new[:, 0:1, :]
                    emb_new_seq = emb_new[:, 1:, :]
                    emb_new_seq = emb_new_seq.repeat((1, 1, repeat_times)).view(bs, -1, emb_dim)
                    emb_new = torch.cat([emb_new_cls, emb_new_seq], dim=1)

                emb_sum += emb_new
            save_key = self.combination + ":" + inputmap[self.combination][0]
            results = {save_key: {"representations": {0: emb_sum}}}
        elif self.combination.startswith("mRNA"):
            mRNA_seqments_avail = {"5utr": False, "cds": False, "3utr": False}

            emb_5utr_dict = {"cls": [], "seq": []}
            emb_cds_dict = {"cls": [], "seq": []}
            emb_3utr_dict = {"cls": [], "seq": []}

            for forward_key in results:
                model_key, input_name = forward_key.split(":")
                input_token = x[forward_key]
                last_layer = self.args[model_key].layers
                alphabet = self.alphabet_dict[model_key]
                if input_name.startswith("r-seq#5utr"):
                    emb_5utr = results[forward_key]["representations"][last_layer]
                    emb_5utr_cls, emb_5utr_seqs = self.split_mRNA_embedding(input_token, emb_5utr, alphabet)
                    emb_5utr_dict["cls"].append(emb_5utr_cls)
                    emb_5utr_dict["seq"].append(emb_5utr_seqs)
                    pos_append_5utr = int(input_name.replace("r-seq#5utr-e", "")) if "5utr-e" in input_name else 0
                    mRNA_seqments_avail["5utr"] = True
                    model_key_5utr = model_key
                elif input_name.startswith("r-seq#cds") or input_name.startswith("p-seq"):
                    if input_name == "r-seq#cds" or input_name == "p-seq":
                        emb_cds = results[forward_key]["representations"][last_layer]
                        emb_cds_cls, emb_cds_seqs = self.split_mRNA_embedding(input_token, emb_cds, alphabet, repeat=self.align_with_src_mrna)  # x3     , repeat=True actually no need to repeat here
                    elif input_name == "r-seq#cds-c" or input_name == "p-seq#c":
                        left_shift_forward_name = forward_key.replace("-c", "-l").replace("p-seq#c", "p-seq#l")
                        right_shift_forward_name = forward_key.replace("-c", "-r").replace("p-seq#c", "p-seq#r")
                        if left_shift_forward_name in results and right_shift_forward_name in results:
                            emb_cds_c = results[forward_key]["representations"][last_layer]
                            emb_cds_l = results[left_shift_forward_name]["representations"][last_layer]
                            emb_cds_r = results[right_shift_forward_name]["representations"][last_layer]

                            token_cds_c = input_token
                            token_cds_l = x[left_shift_forward_name]
                            token_cds_r = x[right_shift_forward_name]

                            emb_cds_cls_c, emb_cds_seqs_c = self.split_mRNA_embedding(token_cds_c, emb_cds_c, alphabet)
                            emb_cds_cls_l, emb_cds_seqs_l = self.split_mRNA_embedding(token_cds_l, emb_cds_l, alphabet)
                            emb_cds_cls_r, emb_cds_seqs_r = self.split_mRNA_embedding(token_cds_r, emb_cds_r, alphabet)

                            emb_cds_cls = emb_cds_cls_c + emb_cds_cls_l + emb_cds_cls_r
                            emb_cds_seqs = []
                            for es_l, es_c, es_r in zip(emb_cds_seqs_l, emb_cds_seqs_c, emb_cds_seqs_r):
                                es = torch.stack([es_l, es_c, es_r], dim=1).reshape(-1, es_c.shape[-1])
                                emb_cds_seqs.append(es)
                        else:
                            emb_cds = results[forward_key]["representations"][last_layer]
                            emb_cds_cls, emb_cds_seqs = self.split_mRNA_embedding(input_token, emb_cds, alphabet, repeat=self.align_with_src_mrna) # x3     , repeat=True actually no need to repeat here
                    else:
                        continue

                    emb_cds_dict["cls"].append(emb_cds_cls)
                    emb_cds_dict["seq"].append(emb_cds_seqs)
                    mRNA_seqments_avail["cds"] = True
                elif input_name.startswith("r-seq#3utr"):
                    emb_3utr = results[forward_key]["representations"][last_layer]
                    emb_3utr_cls, emb_3utr_seqs = self.split_mRNA_embedding(input_token, emb_3utr, alphabet)
                    emb_3utr_dict["cls"].append(emb_3utr_cls)
                    emb_3utr_dict["seq"].append(emb_3utr_seqs)
                    pos_prepend_3utr = int(input_name.replace("r-seq#3utr-e", "")) if "3utr-e" in input_name else 0
                    mRNA_seqments_avail["3utr"] = True
                elif input_name.startswith("r-seq#utr"):
                    emb_utr = results[forward_key]["representations"][last_layer]
                    emb_utr_cls, emb_5utr_seqs, emb_3utr_seqs = self.split_mRNA_mixed_utr_embedding(
                        input_token, emb_utr, alphabet
                    )

                    emb_5utr_dict["cls"].append(emb_utr_cls)
                    emb_5utr_dict["seq"].append(emb_5utr_seqs)
                    pos_append_5utr = int(input_name.replace("r-seq#5utr-e", "")) if "5utr-e" in input_name else 0
                    mRNA_seqments_avail["5utr"] = True

                    emb_3utr_dict["cls"].append(None)
                    emb_3utr_dict["seq"].append(emb_3utr_seqs)
                    pos_prepend_3utr = int(input_name.replace("r-seq#3utr-e", "")) if "3utr-e" in input_name else 0
                    mRNA_seqments_avail["3utr"] = True

            if mRNA_seqments_avail["5utr"] & mRNA_seqments_avail["cds"] & mRNA_seqments_avail["3utr"] != True:
                dim_diff = self.args['combination'].embed_dim - emb_5utr.shape[-1]
                if self.alphabet_dict[model_key_5utr].append_eos == True:
                    emb_mrna = torch.nn.functional.pad(emb_5utr[:, :-1, :], (0, dim_diff), value=0)
                else:
                    emb_mrna = torch.nn.functional.pad(emb_5utr, (0, dim_diff), value=0)
                results = {"mRNA:r-seq#mrna": {"representations": {0: emb_mrna}}}
                return results
            else:
                # combine embedding for each segments in separate.
                emb_5utr_cls, emb_5utr_seqs = self.assemble_segment_embeddings(emb_5utr_dict)
                emb_cds_cls, emb_cds_seqs = self.assemble_segment_embeddings(emb_cds_dict)
                emb_3utr_cls, emb_3utr_seqs = self.assemble_segment_embeddings(emb_3utr_dict)

            # combine 5utr cds 3utr in sequence
            if self.vertical_combine_type == "sequential":
                if emb_3utr_cls is not None:
                    emb_mrna_cls = torch.cat([emb_5utr_cls, emb_cds_cls, emb_3utr_cls], dim=-1)
                else:
                    emb_mrna_cls = torch.cat([emb_5utr_cls, emb_cds_cls], dim=-1)
            elif self.vertical_combine_type == "parallel":
                if emb_3utr_cls is not None:
                    max_dim = max([emb_5utr_cls.shape[-1], emb_cds_cls.shape[-1], emb_3utr_cls.shape[-1]])
                else:
                    max_dim = max([emb_5utr_cls.shape[-1], emb_cds_cls.shape[-1]])
                emb_mrna_cls = 0
                emb_mrna_cls += torch.nn.functional.pad(emb_5utr_cls, (0, max_dim - emb_5utr_cls.shape[-1]), value=0)
                emb_mrna_cls += torch.nn.functional.pad(emb_cds_cls, (0, max_dim - emb_cds_cls.shape[-1]), value=0)
                if emb_3utr_cls is not None:
                    emb_mrna_cls += torch.nn.functional.pad(emb_3utr_cls, (0, max_dim - emb_3utr_cls.shape[-1]), value=0)

            batch_size = emb_mrna_cls.shape[0]

            mrna_len_list = []
            mrna_info = []
            for i in range(batch_size):
                emb_5utr_len, emb_5utr_dim = emb_5utr_seqs[i].shape
                emb_cds_len, emb_cds_dim = emb_cds_seqs[i].shape
                emb_3utr_len, emb_3utr_dim = emb_3utr_seqs[i].shape
                emb_mrna_len = emb_5utr_len + emb_cds_len + emb_3utr_len - pos_append_5utr - pos_prepend_3utr
                if self.vertical_combine_type == "sequential":
                    if emb_3utr_cls is not None:
                        emb_mrna_dim = emb_5utr_dim + emb_cds_dim + emb_3utr_dim
                    else:
                        emb_mrna_dim = emb_5utr_dim + emb_cds_dim
                    emb_5utr_dim_start = 0
                    emb_5utr_dim_end = emb_5utr_dim
                    emb_cds_dim_start = emb_5utr_dim_end
                    emb_cds_dim_end = emb_5utr_dim_end + emb_cds_dim
                    if emb_3utr_cls is not None:
                        emb_3utr_dim_start = emb_cds_dim_end
                        emb_3utr_dim_end = emb_cds_dim_end + emb_3utr_dim
                    else:
                        emb_3utr_dim_start = emb_5utr_dim_start
                        emb_3utr_dim_end = emb_5utr_dim_end
                elif self.vertical_combine_type == "parallel":
                    # emb_mrna_dim = emb_5utr_dim + emb_cds_dim + emb_3utr_dim
                    emb_mrna_dim = max(emb_5utr_dim, emb_cds_dim, emb_3utr_dim)
                    emb_5utr_dim_start = 0
                    emb_5utr_dim_end = emb_5utr_dim
                    emb_cds_dim_start = 0
                    emb_cds_dim_end = emb_cds_dim
                    emb_3utr_dim_start = 0
                    emb_3utr_dim_end = emb_3utr_dim

                emb_5utr_start = 0
                emb_5utr_end = emb_5utr_start + emb_5utr_len
                emb_cds_start = emb_5utr_end - pos_append_5utr
                emb_cds_end = emb_cds_start + emb_cds_len
                emb_3utr_start = emb_cds_end - pos_prepend_3utr
                emb_3utr_end = emb_3utr_start + emb_3utr_len

                mrna_len_list.append(emb_mrna_len)
                mrna_info.append(
                    {
                        "5utr": (emb_5utr_start, emb_5utr_end, emb_5utr_dim_start, emb_5utr_dim_end),
                        "cds": (emb_cds_start, emb_cds_end, emb_cds_dim_start, emb_cds_dim_end),
                        "3utr": (emb_3utr_start, emb_3utr_end, emb_3utr_dim_start, emb_3utr_dim_end),
                    }
                )

            max_mrna_length = max(mrna_len_list)
            emb_mrna_seq = torch.zeros((batch_size, max_mrna_length, emb_mrna_dim)).to(emb_mrna_cls)
            for i in range(batch_size):
                info = mrna_info[i]

                #if self.vertical_combine_type == "sequential":
                    #emb_mrna_seq[i, :, info["5utr"][2]:info["5utr"][3]] = emb_5utr_seqs[i].mean(dim=0)
                    #emb_mrna_seq[i, :, info["cds"][2]:info["cds"][3]] = emb_cds_seqs[i].mean(dim=0)
                    #emb_mrna_seq[i, :, info["3utr"][2]:info["3utr"][3]] = emb_3utr_seqs[i].mean(dim=0)
                    #emb_mrna_seq[i, :, :] = emb_mrna_cls[i, 0]

                emb_mrna_seq[i, info["5utr"][0]:info["5utr"][1], info["5utr"][2]:info["5utr"][3]] = emb_5utr_seqs[i]
                emb_mrna_seq[i, info["cds"][0]:info["cds"][1], info["cds"][2]:info["cds"][3]] = emb_cds_seqs[i]
                emb_mrna_seq[i, info["3utr"][0]:info["3utr"][1], info["3utr"][2]:info["3utr"][3]] = emb_3utr_seqs[i]

                # update input token
                x[self.combination + ':r-seq#mrna'][i, info["5utr"][0] + 1:info["5utr"][1] + 1] = 5
                x[self.combination + ':r-seq#mrna'][i, info["cds"][0] + 1:info["cds"][1] + 1] = 6
                x[self.combination + ':r-seq#mrna'][i, info["3utr"][0] + 1:info["3utr"][1] + 1] = 7
                x[self.combination + ':r-seq#mrna'][i, info["3utr"][1] + 1:] = -1

            emb_mrna = torch.cat([emb_mrna_cls, emb_mrna_seq], dim=1)
            if x[self.combination + ':r-seq#mrna'].shape[1] >= emb_mrna.shape[1]:
                x[self.combination + ':r-seq#mrna'] = x[self.combination + ':r-seq#mrna'][:, :emb_mrna.shape[1]]
            else:
                raise Exception

            results = {self.combination + ":r-seq#mrna": {"representations": {0: emb_mrna}}}

        return results

    def cascade_cds_frameshift(self, token_cds_c, token_cds_l, token_cds_r, emb_cds_c, emb_cds_l, emb_cds_r, alphabet):
        with_cls = alphabet.prepend_bos or alphabet.prepend_cls
        emb_cds_cls_c = emb_cds_c[:, 0:1, :] if with_cls else emb_cds_c[:, 0:1, :] * 0
        emb_cds_cls_l = emb_cds_l[:, 0:1, :] if with_cls else emb_cds_l[:, 0:1, :] * 0
        emb_cds_cls_r = emb_cds_r[:, 0:1, :] if with_cls else emb_cds_r[:, 0:1, :] * 0
        emb_cds_cls = emb_cds_cls_l + emb_cds_cls_c + emb_cds_cls_r

        emb_cds = torch.stack([emb_cds_l, emb_cds_c, emb_cds_r], dim=2)


    def split_mRNA_embedding(self, input_token, embedding, alphabet, repeat=False):
        with_cls = alphabet.prepend_bos or alphabet.prepend_cls
        emb_cls = embedding[:, 0:1, :] if with_cls else embedding[:, 0:1, :] * 0

        seq_mask = (input_token != alphabet.cls_idx) & \
                   (input_token != alphabet.bos_idx) & \
                   (input_token != alphabet.padding_idx)

        if alphabet.theme != "p-seq":   # stop codon will not be translated in protein seq
            seq_mask = seq_mask & (input_token != alphabet.eos_idx)

        emb_seqs = []
        for i in range(seq_mask.shape[0]):
            emb_seq = embedding[i][seq_mask[i], :]
            if (alphabet.k_mer == 3 or alphabet.theme == "p-seq") and repeat == True:
                emb_dim = emb_seq.shape[-1]
                emb_seq = emb_seq.repeat((1, 3)).view(-1, emb_dim)
            emb_seqs.append(emb_seq)

        return emb_cls, emb_seqs

    def split_mRNA_mixed_utr_embedding(self, input_token, embedding, alphabet, repeat=False):
        with_cls = alphabet.prepend_bos or alphabet.prepend_cls
        emb_utr_cls = embedding[:, 0:1, :] if with_cls else embedding[:, 0:1, :] * 0

        seq_mask = (input_token != alphabet.cls_idx) & \
                   (input_token != alphabet.bos_idx) & \
                   (input_token != alphabet.padding_idx)

        if alphabet.theme != "p-seq":   # stop codon will not be translated in protein seq
            seq_mask = seq_mask & (input_token != alphabet.eos_idx)

        eos_split_pos = (input_token == alphabet.eos_idx).nonzero()

        emb_5utr_seqs = []
        emb_3utr_seqs = []
        for i in range(seq_mask.shape[0]):
            if eos_split_pos.shape[0] == embedding.shape[0]:
                split_pos = eos_split_pos[i, 1]
            else:
                split_pos = eos_split_pos[i*2, 1]
            emb_utr5_seq = embedding[i, 0: split_pos][seq_mask[i, 0: split_pos], :]
            emb_utr3_seq = embedding[i, split_pos:][seq_mask[i, split_pos:], :]
            emb_5utr_seqs.append(emb_utr5_seq)
            emb_3utr_seqs.append(emb_utr3_seq)

        return emb_utr_cls, emb_5utr_seqs, emb_3utr_seqs

    def assemble_segment_embeddings(self, emb_dict):
        try:
            emb_cls = torch.cat(emb_dict["cls"], dim=-1)
        except:
            emb_cls = None

        num_model = len(emb_dict["seq"])
        num_sample = len(emb_dict["seq"][0])

        if num_model > 0:
            emb_seqs = []
            for i in range(num_sample):
                emb_seq = []
                for j in range(num_model):
                    emb_seq.append(emb_dict["seq"][j][i])
                emb_seq = torch.cat(emb_seq, dim=-1)
                emb_seqs.append(emb_seq)
        else:
            emb_seqs = emb_dict["seq"][0]

        return emb_cls, emb_seqs

    @staticmethod
    def remove_pend_tokens_1d(tokens, seqs, alphabet):
        """
        :param tokens:
        :param seqs: must be shape of [B, ..., L]    # seq: [B, L, E]; msa: [B, D, L, E]
        :return:
        """
        padding_masks = tokens.ne(alphabet.padding_idx)

        # remove eos token  （suffix first）
        if alphabet.append_eos:  # default is right
            eos_masks = tokens.ne(alphabet.eos_idx)
            eos_pad_masks = (eos_masks & padding_masks).to(seqs)
            seqs = seqs * eos_pad_masks.unsqueeze(1)
            if (tokens.ne(alphabet.eos_idx) & tokens.ne(alphabet.padding_idx))[:, -1].sum() == 0:  # eos exists in the end
                seqs = seqs[:, ..., :-1]
                padding_masks = padding_masks[:, ..., :-1]

        # remove cls token
        if alphabet.prepend_cls:  # default is left
            seqs = seqs[:, ..., 1:]
            padding_masks = padding_masks[:, ..., 1:]

        # remove bos token
        if alphabet.prepend_bos:  # default is left
            seqs = seqs[:, ..., 1:]
            padding_masks = padding_masks[:, ..., 1:]

        if not padding_masks.any():
            padding_masks = None

        return seqs, padding_masks

    @staticmethod
    def remove_pend_tokens_2d(tokens, maps, alphabet):
        """
        :param tokens:
        :param maps: shape of [B, ..., L, L]
        :return:
        """
        padding_masks = tokens.ne(alphabet.padding_idx)

        # remove eos token  （suffix first）
        if alphabet.append_eos:  # default is right
            eos_masks = tokens.ne(alphabet.eos_idx)
            eos_pad_masks = (eos_masks & padding_masks).to(maps)
            eos_pad_masks = eos_pad_masks.unsqueeze(-1) * eos_pad_masks.unsqueeze(-2)
            maps = maps * eos_pad_masks.unsqueeze(1)
            maps = maps[:, ..., :-1, :-1]
            padding_masks = padding_masks[:, ..., :-1]

        # remove cls token
        if alphabet.prepend_cls:  # default is left
            maps = maps[:, ..., 1:, 1:]
            padding_masks = padding_masks[:, ..., 1:]

        # remove bos token
        if alphabet.prepend_bos:  # default is left
            maps = maps[:, ..., 1:, 1:]
            padding_masks = padding_masks[:, ..., 1:]

        if not padding_masks.any():
            padding_masks = None

        return maps, padding_masks



