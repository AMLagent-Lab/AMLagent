import torch
import pandas as pd
from train_util import AddEgoIds, extract_param, add_arange_ids, get_loaders, evaluate_homo, evaluate_hetero
from training import get_model
from torch_geometric.nn import to_hetero, summary
import wandb
import logging
import tqdm
import time
import pandas as pd
import torch
from torch.nn import functional as F
script_start = time.time()

def infer_gnn(tr_data, val_data, te_data, tr_inds, val_inds, te_inds, args, data_config):
    #set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    #define a model config dictionary and wandb logging at the same time
    wandb.init(
        mode="disabled" if args.testing else "online",
        project="your_proj_name",

        config={
            "epochs": args.n_epochs,
            "batch_size": args.batch_size,
            "model": args.model,
            "data": args.data,
            "num_neighbors": args.num_neighs,
            "lr": extract_param("lr", args),
            "n_hidden": extract_param("n_hidden", args),
            "n_gnn_layers": extract_param("n_gnn_layers", args),
            "loss": "ce",
            "w_ce1": extract_param("w_ce1", args),
            "w_ce2": extract_param("w_ce2", args),
            "dropout": extract_param("dropout", args),
            "final_dropout": extract_param("final_dropout", args),
            "n_heads": extract_param("n_heads", args) if args.model == 'gat' else None
        }
    )

    config = wandb.config

    #set the transform if ego ids should be used
    if args.ego:
        transform = AddEgoIds()
    else:
        transform = None

    #add the unique ids to later find the seed edges
    add_arange_ids([tr_data, val_data, te_data])

    tr_loader, val_loader, te_loader = get_loaders(tr_data, val_data, te_data, tr_inds, val_inds, te_inds, transform, args)

    #get the model
    sample_batch = next(iter(tr_loader))
    model = get_model(sample_batch, config, args)

    if args.reverse_mp:
        model = to_hetero(model, te_data.metadata(), aggr='mean')

    # 推理必须显式给 --unique_name，不要在这里乱覆盖
    if args.unique_name is None:
        raise ValueError("Missing --unique_name (checkpoint name). Please pass --unique_name <name>.")

    logging.info("=> loading model checkpoint")
    checkpoint = torch.load(f'{data_config["paths"]["model_to_load"]}/checkpoint_{args.unique_name}.tar')
    start_epoch = checkpoint['epoch']
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)

    logging.info("=> loaded checkpoint (epoch {})".format(start_epoch))

    if not args.reverse_mp:
        te_f1 = evaluate_homo(te_loader, te_inds, model, te_data, device, args)
    else:
        te_f1 = evaluate_hetero(te_loader, te_inds, model, te_data, device, args)
    out_path = f"pred_scores_{args.unique_name}.csv"
    df = dump_scores_homo(te_loader, te_inds, model, te_data, device, args, out_path)
    logging.info(f"saved test scores to {out_path}, n={len(df)}")

    # 额外导出 Top-K
    topk = 1000
    df.sort_values(by="score", ascending=False).head(topk).to_csv(
        f"top{topk}_{args.unique_name}.csv", index=False
    )
    logging.info(f"saved top{topk} to top{topk}_{args.unique_name}.csv")

    wandb.finish()

@torch.no_grad()
def dump_scores_homo(loader, inds, model, data, device, args, out_csv):
    model.eval()
    rows = []

    inds_cpu = inds.detach().cpu()

    for batch in tqdm.tqdm(loader, disable=not args.tqdm):
        # 1) 找到这个 batch 对应的 seed edges（和 evaluate_homo 一样）
        batch_edge_inds = inds_cpu[batch.input_id.detach().cpu()]
        batch_edge_ids = loader.data.edge_attr.detach().cpu()[batch_edge_inds, 0]
        mask_cpu = torch.isin(batch.edge_attr[:, 0].detach().cpu(), batch_edge_ids)

        # 2) 取出这些 seed edges 的信息（先在 CPU 上取，避免 device 混乱）
        edge_uid = batch.edge_attr[:, 0].detach().cpu()[mask_cpu].long()

        # edge_index 是局部节点编号，要用 batch.n_id 映射回全局节点 id
        src_local = batch.edge_index[0].detach().cpu()[mask_cpu]
        dst_local = batch.edge_index[1].detach().cpu()[mask_cpu]
        src = batch.n_id.detach().cpu()[src_local]
        dst = batch.n_id.detach().cpu()[dst_local]

        y = batch.y.detach().cpu()[mask_cpu].long()

        # 3) 去掉 edge_attr 的第 0 列（unique edge id），再喂给模型
        batch.edge_attr = batch.edge_attr[:, 1:]

        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.edge_attr)  # ✅ 正确调用
        prob = F.softmax(out, dim=-1)[:, 1]

        mask = mask_cpu.to(device)
        score = prob[mask].detach().cpu().numpy()

        # 4) 收集
        rows.append(pd.DataFrame({
            "edge_id": edge_uid.numpy(),
            "src": src.numpy(),
            "dst": dst.numpy(),
            "label": y.numpy(),
            "score": score,
        }))

    df = pd.concat(rows, ignore_index=True)
    df.to_csv(out_csv, index=False)
    return df