import os
import argparse
import numpy as np

import sys
sys.path.append(os.path.abspath(__file__ + '/../../..'))

import torch
torch.set_num_threads(3)

from src.models.exognn import ExoGNN
from src.base.engine import BaseEngine
from src.utils.args import get_public_config
from src.utils.dataloader import load_dataset, load_adj_from_numpy, get_dataset_info
from src.utils.metrics import masked_mae
from src.utils.logging import get_logger


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False


def get_config():
    parser = get_public_config()

    # ExoGNN specific arguments
    parser.add_argument('--d_model', type=int, default=64)
    parser.add_argument('--n_heads', type=int, default=8)
    parser.add_argument('--e_layers', type=int, default=3)
    parser.add_argument('--d_ff', type=int, default=256)
    parser.add_argument('--patch_len', type=int, default=2)
    parser.add_argument('--patch_stride', type=int, default=2)
    parser.add_argument('--dropout', type=float, default=0.1)

    # Variable indices (comma-separated string or default)
    parser.add_argument('--target_var_indices', type=str, default='')
    parser.add_argument('--exogenous_var_indices', type=str, default='')

    # Ablation study
    parser.add_argument('--ablation', type=str, default='full',
                        choices=['full', 'no_var', 'no_exo', 'no_cross', 'no_spatial'])

    # Training arguments
    parser.add_argument('--lrate', type=float, default=1e-3)
    parser.add_argument('--wdecay', type=float, default=1e-4)
    parser.add_argument('--clip_grad_value', type=float, default=5)

    parser.add_argument('--exp_id', type=str, default='',
                        help='Experiment identifier appended to the output folder name')

    args = parser.parse_args()

    folder_name = '{}-d{}-h{}-l{}'.format(args.dataset, args.d_model, args.n_heads, args.e_layers)
    if args.exp_id:
        folder_name = '{}-{}'.format(folder_name, args.exp_id)
    log_dir = './experiments/{}/{}/'.format(args.model_name, folder_name)
    logger = get_logger(log_dir, __name__, 'record_s{}.log'.format(args.seed))
    logger.info(args)

    return args, log_dir, logger


def main():
    args, log_dir, logger = get_config()
    set_seed(args.seed)
    device = torch.device(args.device)

    data_path, adj_path, node_num = get_dataset_info(args.dataset)
    logger.info('Adj path: ' + adj_path)

    adj_mx = load_adj_from_numpy(adj_path)

    dataloader, scaler = load_dataset(data_path, args, logger)

    # Parse variable indices
    target_var_indices = args.target_var_indices if args.target_var_indices else None
    exogenous_var_indices = args.exogenous_var_indices if args.exogenous_var_indices else None

    model = ExoGNN(
        node_num=node_num,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        seq_len=args.seq_len,
        horizon=args.horizon,
        adj_mx=adj_mx,
        d_model=args.d_model,
        n_heads=args.n_heads,
        e_layers=args.e_layers,
        d_ff=args.d_ff,
        dropout=args.dropout,
        patch_len=args.patch_len,
        patch_stride=args.patch_stride,
        target_var_indices=target_var_indices,
        exogenous_var_indices=exogenous_var_indices,
        ablation=args.ablation,
    )

    loss_fn = masked_mae
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lrate, weight_decay=args.wdecay)
    scheduler = None

    engine = BaseEngine(
        device=device,
        model=model,
        dataloader=dataloader,
        scaler=scaler,
        sampler=None,
        loss_fn=loss_fn,
        lrate=args.lrate,
        optimizer=optimizer,
        scheduler=scheduler,
        clip_grad_value=args.clip_grad_value,
        max_epochs=args.max_epochs,
        patience=args.patience,
        log_dir=log_dir,
        logger=logger,
        seed=args.seed,
        args=args
    )

    if args.mode == 'train':
        engine.train()
    else:
        engine.evaluate(args.mode)


if __name__ == "__main__":
    main()
