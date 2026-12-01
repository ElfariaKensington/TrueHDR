"""Direct weight edit: scale the tail (detail residual) by k -> out = bicubic + k * residual. No training.
  python3 gain_sweep.py <runs dir> <ckpt name> [k ...]"""
import sys, torch
import train_v4 as T
run, name = sys.argv[1], sys.argv[2]
ks = [float(x) for x in sys.argv[3:]] or [1.0, 1.25, 1.5, 1.75, 2.0]
d = torch.load(f'{run}/{name}.pt', map_location='cpu')
va = T.Val(d['S'])
for k in ks:
    n = T.Net(d['C'], d['L'], d['S'], d.get('U', 1)); n.load_state_dict(d['sd'])
    with torch.no_grad():
        n.tail.weight.mul_(k); n.tail.bias.mul_(k)
    ev = T.evaluate(n.to(T.dev).eval(), va)
    print(f'{name} k={k:.2f} psnr {ev["net"]:.3f} (bic {ev["bic"]:.3f}, {ev["net"]-ev["bic"]:+.2f} dB) sharp {ev["net_sharp"]:.3f} (bic {ev["bic_sharp"]:.3f}) grid {ev["net_grid"]:.3f} (hr {ev["hr_grid"]:.3f})', flush=True)
