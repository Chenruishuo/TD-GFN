

def get_dataset(args, oracle, offline=True):
    if args.task == "amp":
        from lib.dataset.regression import AMPRegressionDataset, OfflineAMPRegressionDataset
        if offline:
            return OfflineAMPRegressionDataset(args.proxy_data_split, args.num_folds, args, oracle)
        else:
            return AMPRegressionDataset(args.proxy_data_split, args.num_folds, args, oracle)
    elif args.task == "tfbind":
        from lib.dataset.regression import TFBind8Dataset
        return TFBind8Dataset(args, oracle)
    elif args.task == "gfp":
        from lib.dataset.regression import GFPDataset
        return GFPDataset(args, oracle)