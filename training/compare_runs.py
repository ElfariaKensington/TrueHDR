"""Pick, per checkpoint name, the better of two training runs on the CURRENT validation set (data/crops_s{S}).
  U4K_RUNS=<any> python3 compare_runs.py runs/v4 runs/v4m runs/v4final
Score = score_of(ev, 1.0, 6.0) (PSNR + 6 x edge-energy ratio) with gates PSNR >= bicubic + 0.05, grid <= HR + 0.05."""
import os, sys, shutil, torch
import train_v4 as T
a, b, out = sys.argv[1:4]
MARGIN = float(os.environ.get('U4K_GAIN_MARGIN', '0.15'))  # gain-baked net must beat bicubic PSNR by this
os.makedirs(out, exist_ok=True)
vals = {}
for name in sorted({c[0] for c in T.SUITE}):
    S = next(c[3] for c in T.SUITE if c[0] == name)
    va = vals.setdefault(S, T.Val(S))
    best = None
    for run in (a, b):
        p = os.path.join(run, name + '.pt')
        if not os.path.exists(p):
            continue
        d = torch.load(p, map_location='cpu')
        n = T.Net(d['C'], d['L'], d['S'], d.get('U', 1), d.get('R', False)); n.load_state_dict(d['sd']); n = n.to(T.dev).eval()
        ev = T.evaluate(n, va)
        ok = ev['net'] >= ev['bic'] + 0.05 and ev['net_grid'] <= ev['hr_grid'] + 0.05
        sc = T.score_of(ev, 1.0, 6.0) if ok else -1e9
        print(f'{name:6s} {run:12s} ok={ok} score={sc:.3f} {ev}', flush=True)
        if best is None or sc > best[0]:
            best = (sc, p, ev)
    if best is None:
        print(f'{name}: no checkpoint in either run', flush=True)
        continue
    d = torch.load(best[1], map_location='cpu'); d['eval'] = best[2]
    # Direct weight edit: residual gain k (out = bicubic + k * residual) baked into the tail. Keep the k with the best
    # score among those still >= bicubic + 0.15 dB with grid <= HR grid + 0.05.
    pick = (T.score_of(best[2], 1.0, 6.0), 1.0, best[2])
    for k in (1.125, 1.25, 1.375, 1.5, 1.625, 1.75):
        n = T.Net(d['C'], d['L'], d['S'], d.get('U', 1), d.get('R', False)); n.load_state_dict(d['sd'])
        with torch.no_grad():
            n.tail.weight.mul_(k); n.tail.bias.mul_(k)
        ev = T.evaluate(n.to(T.dev).eval(), va)
        ok = ev['net'] >= ev['bic'] + MARGIN and ev['net_grid'] <= ev['hr_grid'] + 0.05
        sc = T.score_of(ev, 1.0, 6.0)
        print(f'     gain {k}: ok={ok} score={sc:.3f} psnr {ev["net"]:.3f}/{ev["bic"]:.3f} sharp {ev["net_sharp"]:.3f}/{ev["bic_sharp"]:.3f}', flush=True)
        if ok and sc > pick[0]:
            pick = (sc, k, ev)
    k = pick[1]
    d['sd']['tail.weight'] = d['sd']['tail.weight'] * k
    d['sd']['tail.bias'] = d['sd']['tail.bias'] * k
    d['eval'] = pick[2]; d['gain'] = k
    torch.save(d, os.path.join(out, name + '.pt'))
    print(f'  -> {name}: {best[1]} gain={k} {pick[2]}', flush=True)
