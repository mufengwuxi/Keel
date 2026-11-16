"""Accuracy and cost of fss_nexp on shares (two parties, CrypTen for sharing and reconstruction)."""
import sys, os, torch, crypten, crypten.mpc as mpc, json
sys.path.insert(0, '/root/autodl-tmp/safetune/mpc'); sys.path.insert(0, '/root/autodl-tmp/zo-lora')
sys.path.insert(0, '/root/autodl-tmp/fullfss'); import fssfull
@mpc.run_multiprocess(world_size=2)
def main():
    crypten.init(); r = crypten.communicator.get().get_rank(); dev = 'cuda'
    fssfull.init(r, int(os.environ.get('FSS_PORT', '42701')), 16)
    torch.manual_seed(0)
    res = {}
    for H, W, sd in [(12 * 300, 300, 4.0), (300, 8192, 6.0)]:
        x = (torch.randn(H, W, dtype=torch.float64) * sd)
        x[:, :5] -= 30.0                                            # masked entries as in the trainer
        X = crypten.cryptensor(x.to(dev), src=0)
        X12 = X * (1.0 / 16)                                        # value x/16 at scale 16 = x at scale 12
        sh = X12._tensor.share; raw = getattr(sh, '_tensor', sh)
        b0 = fssfull.stats()['bytes']
        e = fssfull.nexp(raw)
        b1 = fssfull.stats()['bytes']
        E = X.clone(); from crypten.cuda import CUDALongTensor
        E._tensor.share = CUDALongTensor(e) if isinstance(sh, CUDALongTensor) else e
        ep = E.get_plain_text().double().cpu()
        import qwen_crypten as QC
        cs = crypten.communicator.get(); c0 = cs.get_communication_stats()['bytes']; q0 = cs.get_communication_stats()['rounds']
        m = QC.LP.SecureOpsLP.max_tree(X); eo = QC.BP2.SecureOpsBP2.exp_free(X - m)
        c1 = cs.get_communication_stats()['bytes']; q1 = cs.get_communication_stats()['rounds']
        eop = eo.get_plain_text().double().cpu()
        ref = torch.exp(x - x.max(dim=-1, keepdim=True).values)
        err = (ep - ref).abs()
        res[f'{H}x{W}'] = dict(maxabs=float(err.max()), meanabs=float(err.mean()), rel_rowsum=float(((ep.sum(-1) - ref.sum(-1)).abs() / ref.sum(-1)).max()), GB=round((b1 - b0) / 1e9, 4), old_maxabs=float((eop - ref).abs().max()), old_meanabs=float((eop - ref).abs().mean()), old_rel_rowsum=float(((eop.sum(-1) - ref.sum(-1)).abs() / ref.sum(-1)).max()), old_GB=round((c1 - c0) / 1e9, 4), old_rounds=q1 - q0)
    if r == 0: print(json.dumps(res, indent=1))
main()
