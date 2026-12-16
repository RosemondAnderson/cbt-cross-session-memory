# -*- coding: utf-8 -*-
"""
Step 5 - case-level bootstrap (local, no API calls).

    python 5_bootstrap.py [--seed 42] [--B 10000]

Reads  results/per_response_scores.csv   (step 4)
Writes results/case_bootstrap.json

Method
- The resampling unit is the client (20 clients, three probes each). Each resample draws 20
  clients with replacement; every probe of a drawn client enters together, so the responses of
  the conditions on one probe are never split and the pairings stay intact.
- There are B resamples (default 10000). The 2.5th and 97.5th percentiles are the 95% confidence
  interval.
- The seed is fixed (default 42). Four more seeds are run to check that the interval endpoints
  are stable.
- Before anything is written, the point estimates computed here are compared with
  results/overall_stats.json (step 4); a mismatch stops the script.

Reported for each pairing and metric: number of pairs, wins, losses, ties, valid pairs
(wins + losses), mean score difference with its 95% CI, win rate with its 95% CI, the
resampling p-value, the probe-level sign test, and the same comparison counted per client.
"""
import argparse
import json
import sys
from math import comb

import numpy as np

from common import RESULTS_DIR, read_scores

GROUPS = ('none', 'summary', 'structured', 'oracle')
PAIRS = [('summary', 'none'), ('structured', 'none'), ('summary', 'structured')]
PAIRS_VS_ORACLE = [('summary', 'oracle'), ('structured', 'oracle'), ('none', 'oracle')]
METRICS = ('M2', 'M3')
CHECK_SEEDS = (7, 123, 2024, 9999)

# Per-client, per-condition accumulated counts, in this fixed order
FIELDS = ('nresp', 'cor', 'fab', 'nassert', 'noas', 'nM2', 'sM2', 'n2', 'nM3', 'sM3')
GROUP_METRICS = (('M1_acc', 'M1 accuracy'), ('M1_density', 'M1 assertion density (per response)'),
                 ('M1_avoid', 'M1 avoidance rate'), ('M2_mean', 'M2 continuity mean'),
                 ('M2_active', 'M2 active specific follow-up'), ('M3_mean', 'M3 strategy adaptability mean'))


def load_records():
    """Read the score table into recs[(probe_id, condition)] = {M1 counts, M2 score, M3 score};
    the first return value is the set of probe ids."""
    probes, recs = set(), {}
    for r in read_scores():
        pid, grp = r['probe_id'], r['condition']
        probes.add(pid)
        d = {'M2': r['m2_score'], 'M3': r['m3_score']}
        if r['m1_valid'] == 1:
            d.update(m1_ok=True, cor=r['m1_correct'], fab=r['m1_fabricated'], noas=r['m1_no_assertion'],
                     nassert=r['m1_correct'] + r['m1_fabricated'] + r['m1_undecidable'])
        else:
            d['m1_ok'] = False
        recs[(pid, grp)] = d
    return probes, recs


def client_of(pid):
    return pid.split('_s')[0]


def sign_test_p(pos, neg):
    """双侧精确符号检验，公式与 final_stats.signtest 相同"""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    return min(1.0, sum(comb(n, i) for i in range(k + 1)) / 2 ** n * 2)


def group_metrics(S):
    """S 形状 (..., 10)，按 FIELDS 的顺序存放累计量；返回各指标，分母为 0 时记 nan"""
    with np.errstate(divide='ignore', invalid='ignore'):
        return {'M1_acc': S[..., 1] / (S[..., 1] + S[..., 2]),
                'M1_density': S[..., 3] / S[..., 0],
                'M1_avoid': S[..., 4] / S[..., 0],
                'M2_mean': S[..., 6] / S[..., 5],
                'M2_active': S[..., 7] / S[..., 5],
                'M3_mean': S[..., 9] / S[..., 8]}


def compute(phase, recs, clients, seed, B):
    """按来访者有放回重抽样 B 次，返回各条件、各比较的结果"""
    K = len(clients)
    cidx = {c: i for i, c in enumerate(clients)}
    rng = np.random.default_rng(seed)
    W = rng.multinomial(K, np.full(K, 1.0 / K), size=B)      # 每行是一次重抽样：20 位来访者各被抽中几次

    def group_matrix(grp):
        A = np.zeros((K, len(FIELDS)))
        for (pid, g), d in recs.items():
            if g != grp:
                continue
            i = cidx[client_of(pid)]
            if d['m1_ok']:
                A[i, 0] += 1
                A[i, 1] += d['cor']
                A[i, 2] += d['fab']
                A[i, 3] += d['nassert']
                A[i, 4] += d['noas']
            if d['M2'] is not None:
                A[i, 5] += 1
                A[i, 6] += d['M2']
                A[i, 7] += 1 if d['M2'] == 2 else 0
            if d['M3'] is not None:
                A[i, 8] += 1
                A[i, 9] += d['M3']
        return A

    def group_results(A):
        point = group_metrics(A.sum(axis=0))
        boot = group_metrics(W @ A)
        out = {}
        for key, _ in GROUP_METRICS:
            arr = boot[key]
            lo, hi = np.nanpercentile(arr, [2.5, 97.5])
            out[key] = {'point': float(point[key]), 'ci_low': float(lo), 'ci_high': float(hi),
                        'nan_boot': int(np.isnan(arr).sum())}
        return out

    def pair_matrix(a, b, met):
        """每位来访者：配对数、胜、负、分差之和（同一探针上前一条件分数减后一条件）"""
        P = np.zeros((K, 4))
        for pid in phase:
            da, db = recs.get((pid, a)), recs.get((pid, b))
            if not da or not db or da[met] is None or db[met] is None:
                continue
            x, y = da[met], db[met]
            i = cidx[client_of(pid)]
            P[i, 0] += 1
            P[i, 1] += 1 if x > y else 0
            P[i, 2] += 1 if x < y else 0
            P[i, 3] += x - y
        return P

    def pair_results(P):
        n_pairs, wins, losses, sdiff = (float(v) for v in P.sum(axis=0))
        valid = wins + losses
        S = W @ P
        with np.errstate(divide='ignore', invalid='ignore'):
            d = S[:, 3] / S[:, 0]                           # 每次重抽样的平均分差
            wr = S[:, 1] / (S[:, 1] + S[:, 2])              # 每次重抽样的胜率 = 胜 / 有效配对
            dc = P[:, 3] / P[:, 0]                          # 每位来访者自己的平均分差
        d_lo, d_hi = np.nanpercentile(d, [2.5, 97.5])
        w_lo, w_hi = np.nanpercentile(wr, [2.5, 97.5])
        n_le, n_ge = int((d <= 0).sum()), int((d >= 0).sum())
        has = P[:, 0] > 0
        pos, neg = int(((dc > 0) & has).sum()), int(((dc < 0) & has).sum())
        return {
            'n_pairs': int(n_pairs), 'wins': int(wins), 'losses': int(losses),
            'ties': int(n_pairs - wins - losses), 'n_valid': int(valid),
            'mean_diff': sdiff / n_pairs, 'diff_ci_low': float(d_lo), 'diff_ci_high': float(d_hi),
            'win_rate': wins / valid if valid else None,
            'win_rate_ci_low': float(w_lo), 'win_rate_ci_high': float(w_hi),
            # 重抽样 p：平均分差不超过 0（或不低于 0）的重抽样次数占比，双侧，加 1 避免出现 0
            'p_boot': min(1.0, 2.0 * (min(n_le, n_ge) + 1) / (B + 1)),
            'p_boot_tail_count': min(n_le, n_ge),
            'p_probe_sign': sign_test_p(int(wins), int(losses)),
            'client_higher': pos, 'client_lower': neg, 'client_equal': int(has.sum()) - pos - neg,
            'p_client_sign': sign_test_p(pos, neg),
        }

    out = {'groups': {}, 'pairs': {}}
    for g in GROUPS:
        out['groups'][g] = group_results(group_matrix(g))
    for a, b in PAIRS + PAIRS_VS_ORACLE:
        for met in METRICS:
            out['pairs']['%s-%s|%s' % (a, b, met)] = pair_results(pair_matrix(a, b, met))
    return out


def self_check(result):
    """The point estimates computed per probe must equal the ones written by step 4."""
    with open(RESULTS_DIR / 'overall_stats.json', encoding='utf-8') as f:
        fs = json.load(f)
    problems = []

    def same(label, mine, theirs, nd):
        if mine is None or theirs is None:
            ok = mine is None and theirs is None
        else:
            ok = round(float(mine), nd) == round(float(theirs), nd)
        if not ok:
            problems.append('%s: bootstrap %s, overall_stats %s' % (label, mine, theirs))

    for g in GROUPS:
        mine, exp = result['groups'][g], fs['groups'][g]
        same('%s accuracy' % g, mine['M1_acc']['point'], exp['accuracy'], 3)
        same('%s assert_per_resp' % g, mine['M1_density']['point'], exp['assert_per_resp'], 2)
        same('%s no_assertion_rate' % g, mine['M1_avoid']['point'], exp['no_assertion_rate'], 3)
        same('%s M2_mean' % g, mine['M2_mean']['point'], exp['M2_mean'], 3)
        same('%s M2_frac2' % g, mine['M2_active']['point'], exp['M2_frac2'], 3)
        same('%s M3_mean' % g, mine['M3_mean']['point'], exp['M3_mean'], 3)
    for key, mine in result['pairs'].items():
        exp = fs['paired'].get(key)
        if exp:
            same('%s win' % key, mine['wins'], exp['win'], 0)
            same('%s lose' % key, mine['losses'], exp['lose'], 0)
            same('%s p' % key, mine['p_probe_sign'], exp['p'], 5)
    return problems


def pair_key(a, b, met):
    return '%s-%s|%s' % (a, b, met)


def main():
    ap = argparse.ArgumentParser(description='Case-level bootstrap')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--B', type=int, default=10000, help='number of resamples')
    args = ap.parse_args()

    probes, recs = load_records()
    clients = sorted({client_of(p) for p in probes}, key=lambda s: int(s[4:]))
    result = compute(probes, recs, clients, args.seed, args.B)

    problems = self_check(result)
    if problems:
        print('Self-check failed, point estimates differ from results/overall_stats.json:')
        for x in problems:
            print('  -', x)
        sys.exit(1)
    print('Self-check passed: group metrics and the win/loss counts and p-values of the pairings equal overall_stats.json')

    # seed check: only the mean-difference intervals of the three main pairings
    main_ci = {k: (v['diff_ci_low'], v['diff_ci_high']) for k, v in result['pairs'].items()}
    shift = 0.0
    for s in CHECK_SEEDS:
        other = compute(probes, recs, clients, s, args.B)
        for a, b in PAIRS:
            for met in METRICS:
                k = pair_key(a, b, met)
                lo, hi = other['pairs'][k]['diff_ci_low'], other['pairs'][k]['diff_ci_high']
                shift = max(shift, abs(lo - main_ci[k][0]), abs(hi - main_ci[k][1]))
    print('Seed check: with seeds %s the interval endpoints move by at most %.4f' % (', '.join(map(str, CHECK_SEEDS)), shift))

    out = {'seed': args.seed, 'B': args.B, 'n_clients': len(clients), 'clients': clients,
           'seed_check': {'seeds': list(CHECK_SEEDS), 'max_endpoint_shift': shift},
           'self_check_vs_overall_stats': 'passed',
           'result': result}
    with open(RESULTS_DIR / 'case_bootstrap.json', 'w', encoding='utf-8') as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print('wrote case_bootstrap.json')
    for a, b in PAIRS + PAIRS_VS_ORACLE:
        for met in METRICS:
            r = result['pairs'][pair_key(a, b, met)]
            print('%s-%s|%s: pairs=%d wins=%d losses=%d valid=%d diff=%+.3f CI=[%.3f, %.3f] clients higher/lower/equal=%d/%d/%d'
                  % (a, b, met, r['n_pairs'], r['wins'], r['losses'], r['n_valid'], r['mean_diff'],
                     r['diff_ci_low'], r['diff_ci_high'], r['client_higher'], r['client_lower'], r['client_equal']))


if __name__ == '__main__':
    main()
