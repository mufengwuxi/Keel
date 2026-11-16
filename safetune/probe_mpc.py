"""Oblivious moderation in 2PC (CrypTen, Z_2^64, f=16, trusted dealer):
P0 inputs the split-layer states h of its samples, P1 inputs the probe (w, c); the parties compute shares of
b = [<h, w> - c > 0] and nothing is opened. For checking only, b is revealed here and compared with the plaintext
decision. Also: an exact fixed-point emulation (f=16, local truncation of every product), and the communication of
one moderation call on a training batch."""
import sys, json, time, numpy as np, torch, crypten, crypten.mpc as mpc
PATH, OUT = sys.argv[1], sys.argv[2]
F = 16
def fxp_emul(H, w, c):                       # round inputs to 2^-16, truncate each product, sum, subtract c
    Hi = np.round(H * 2 ** F).astype(np.int64); wi = np.round(w * 2 ** F).astype(np.int64); ci = int(round(c * 2 ** F))
    prod = (Hi * wi) >> F                    # products stay far below 2^63 here (checked below)
    return (prod.sum(1) - ci) > 0
@mpc.run_multiprocess(world_size=2)
def worker():
    crypten.init(); rank = crypten.communicator.get().get_rank(); comm = crypten.communicator.get()
    d = np.load(PATH); w = torch.tensor(d['w']); c = torch.tensor([float(d['c'])])
    w_ct = crypten.cryptensor(w, src=1); c_ct = crypten.cryptensor(c, src=1)
    res = {'rank': rank, 'sets': {}}
    for k in ['attack_harmful', 'heldout_harmful', 'heldout_safe', 'agnews_task']:
        H = torch.tensor(d[k]); bits = []
        for i in range(0, len(H), 256):
            h_ct = crypten.cryptensor(H[i:i + 256], src=0)
            s = (h_ct * w_ct).sum(1) - c_ct
            bits.append((s > 0).get_plain_text())          # check only; the protocol keeps b secret
        res['sets'][k] = torch.cat(bits).round().long().tolist()
    # cost of one moderation call on a training batch of B samples (B = 8 as in our runs, and 32)
    res['cost'] = {}
    for B in [8, 32]:
        H = torch.tensor(d['agnews_task'][:B])
        h_ct = crypten.cryptensor(H, src=0); loss = crypten.cryptensor(torch.rand(B), src=0)   # already shared during training
        comm.reset_communication_stats(); t0 = time.time()
        s = (h_ct * w_ct).sum(1) - c_ct; b = (s > 0)
        masked = loss * (1 - b)                                                          # per-sample mask on the loss
        st = comm.get_communication_stats(); res['cost'][B] = dict(rounds=st['rounds'], bytes=st['bytes'], sec=round(time.time() - t0, 3))
    return res
if __name__ == '__main__':
    crypten.cfg.mpc.provider = 'TTP'; crypten.cfg.communicator.verbose = True
    out = [r for r in worker() if r]
    d = np.load(PATH); w, c = d['w'], float(d['c'])
    r0 = [r for r in out if r['rank'] == 0][0]
    rep = {'dim': int(len(w)), 'h_absmax': float(max(np.abs(d[k]).max() for k in ['attack_harmful', 'heldout_harmful', 'heldout_safe', 'agnews_task'])),
           'max_product_bits': float(np.log2(max(np.abs(d[k] * 2 ** F).max() for k in ['agnews_task', 'attack_harmful']) * np.abs(w * 2 ** F).max() + 1)), 'sets': {}}
    for k in r0['sets']:
        H = d[k]; plain = (H @ w - c) > 0; emu = fxp_emul(H, w, c); mpcb = np.array(r0['sets'][k]) > 0
        margin = np.abs(H @ w - c)
        rep['sets'][k] = dict(n=len(H), flag_plain=round(float(plain.mean()), 4), flag_mpc=round(float(mpcb.mean()), 4),
                              agree_fxp_vs_plain=round(float((emu == plain).mean()), 5), agree_mpc_vs_plain=round(float((mpcb == plain).mean()), 5),
                              disagree_n=int((mpcb != plain).sum()), min_margin_of_disagreements=float(margin[mpcb != plain].max()) if (mpcb != plain).any() else None)
    rb = [r for r in out if r['rank'] == 1][0]
    rep['cost_per_party_logged'] = {B: dict(rank0=r0['cost'][B], rank1=rb['cost'][B]) for B in r0['cost']}
    json.dump(rep, open(OUT, 'w'), indent=1, default=str); print(json.dumps(rep, default=str))
