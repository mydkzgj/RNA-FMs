from torch import nn
from rnafm.models.layers import RobertaClassificationHead, LM2ClassificationHead

class BioFM(nn.Module):
    """
    FairseqEncoderModel - Base class for encoder-only models.
    """
    def __init__(self, args, encoder,):
        super().__init__()
        self.encoder = encoder
        self.args = args
        self.num_layers = self.args.num_layers

        # classification heads
        if True: #try:
            if args.cls_head_names is not None and args.cls_head_classes is not None:
                cls_head_names = args.cls_head_names.strip(",").split(",")
                cls_head_classes = [int(num_classes.strip(" ")) for num_classes in
                                    args.cls_head_classes.strip(",").split(",")]
                if args.cls_head_weights is not None:
                    cls_head_weights = [float(head_weight.strip(" ")) for head_weight in
                                        args.cls_head_weights.strip(",").split(",")]
                else:
                    cls_head_weights = [1.0] * len(cls_head_names)

                if args.cls_head_types is not None:
                    cls_head_types = [head_type.strip(" ") for head_type in args.cls_head_types.strip(",").split(",")]
                else:
                    cls_head_types = [None] * len(cls_head_names)

                if args.cls_head_inputs is not None:
                    cls_head_inputs = [head_input.strip(" ") for head_input in
                                       args.cls_head_inputs.strip(",").split(",")]
                else:
                    cls_head_inputs = [None] * len(cls_head_names)

                if args.cls_head_inner_dims is not None:
                    cls_head_inner_dims = [
                        int(head_inner_dim.strip(" ")) if int(head_inner_dim.strip(" ")) > 0 else None
                        for head_inner_dim in args.cls_head_inner_dims.strip(",").split(",")
                    ]
                else:
                    cls_head_inner_dims = [None] * len(cls_head_names)

                assert len(cls_head_names) == len(cls_head_classes) and len(cls_head_names) == len(cls_head_weights) \
                       and len(cls_head_names) == len(cls_head_types) and len(cls_head_names) == len(
                    cls_head_inner_dims)

                head_dict = {
                    cls_head_names[i]: (cls_head_classes[i], cls_head_weights[i], cls_head_types[i], cls_head_inputs[i], cls_head_inner_dims[i])
                    for i in range(len(cls_head_names))
                }
                self.register_classification_heads(head_dict, args.embed_dim)  # encoder.encoder.embed_dim)
            else:
                self.classification_heads = None
        else: #except:
            self.classification_heads = None

    def forward(
        self,
        src_tokens,
        features_only=False,
        return_all_hiddens=False,
        return_cls_names=None,
        cls_input_types={},
        **kwargs,
    ):
        # if return_cls_names is not None:
        #     features_only = True

        # features_only, return_all_hiddens,
        result = self.encoder(src_tokens, **kwargs)

        #if classification_head_name is not None:
        #    x = self.classification_heads[classification_head_name](x)  # specify which cls head output

        # classification heads
        if return_cls_names is not None and self.classification_heads is not None and self.args.num_layers in result["representations"]:
            result["cls"] = {}
            for cls_name in self.classification_heads.keys():
                if return_cls_names == -1 or cls_name in return_cls_names:
                    cls_input_type = cls_input_types[cls_name] if cls_name in cls_input_types else self.cls_head_inputs[cls_name]
                    if isinstance(self.classification_heads[cls_name], RobertaClassificationHead):
                        result["cls"][cls_name] = self.classification_heads[cls_name](
                            result["representations"][self.args.num_layers], cls_input_type, **kwargs
                        )
                    elif isinstance(self.classification_heads[cls_name], LM2ClassificationHead):
                        result["cls"][cls_name] = self.classification_heads[cls_name](result["logits"])



        return result

    def register_classification_heads(
        self, head_dict, embed_dim, **kwargs
    ):
        """Register classification heads based on head dictionary."""

        self.cls_head_inputs = {}
        self.cls_head_weights = {}
        if head_dict is not {}:
            self.classification_heads = nn.ModuleDict()
            for key in head_dict.keys():
                name = key
                num_classes, head_weight, head_type, input_type, inner_dim = head_dict[key]
                self.cls_head_inputs[name] = input_type
                self.cls_head_weights[name] = head_weight
                if head_type == "lm-cds2trans":
                    self.classification_heads[name] = LM2ClassificationHead(head_type)
                else:
                    self.classification_heads[name] = RobertaClassificationHead(
                        input_dim=embed_dim,
                        inner_dim=inner_dim or embed_dim,
                        num_classes=num_classes,
                        # activation_fn=self.args.pooler_activation_fn,
                        pooler_dropout=0,
                        # q_noise=self.args.quant_noise_pq,
                        # qn_block_size=self.args.quant_noise_pq_block_size,
                        # do_spectral_norm=self.args.spectral_norm_classification_head,
                        head_type=head_type,
                    )
        else:
            self.classification_heads = None