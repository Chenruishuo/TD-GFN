from lib.generator.gfn import FMGFlowNetGenerator, TBGFlowNetGenerator,OfflineFMGFlowNetGenerator,OfflineMaskedFMGFlowNetGenerator,OfflineMorecFMGFlowNetGenerator
from lib.generator.offline_rl import CQLGenerator, IQLGenerator

def get_generator(args, tokenizer, gail=None):
    if args.method == 'masked':
        return OfflineMaskedFMGFlowNetGenerator(args, tokenizer)
    elif 'cql' in args.method:
        return CQLGenerator(args, tokenizer)
    elif 'iql' in args.method:
        return IQLGenerator(args, tokenizer)
    elif 'morec' in args.method or 'dac' in args.method:
        assert gail is not None
        return OfflineMorecFMGFlowNetGenerator(args, tokenizer, gail)
    elif 'cfn' in args.method:
        args.use_automatic_entropy_tuning = 1
        return OfflineFMGFlowNetGenerator(args, tokenizer)
    elif 'gfn' in args.method:
        args.use_automatic_entropy_tuning = 0
        args.alpha = 0.0
        return OfflineFMGFlowNetGenerator(args, tokenizer)
    elif 'online' in args.method:    
        if not args.gen_do_explicit_Z:
            return FMGFlowNetGenerator(args, tokenizer)
        else:
            return TBGFlowNetGenerator(args, tokenizer)
    else:
        raise NotImplementedError