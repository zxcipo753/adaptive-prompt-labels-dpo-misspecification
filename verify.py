#!/usr/bin/env python3
"""Finite checks for repeated prompt labels under DPO misspecification.

Run with Python 3.8 or later. All comparisons use integers or fractions.
The adaptive decision trees maximize total variation. The paper proves the
minimax regret bounds and limits analytically.
"""
from collections import Counter
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, factorial, prod


def check(test, detail):
    if not test:
        raise AssertionError(detail)


def mean(seq):
    vals = tuple(seq)
    return sum(vals, F(0)) / len(vals)


def variance(vals):
    vals = tuple(vals)
    m = mean(vals)
    return mean((x - m) ** 2 for x in vals)


def likelihood(p, wins, losses):
    return p ** wins * (1 - p) ** losses


def odds(p):
    return p / (1 - p)


def policy_identities():
    # For rational q with denominator dividing 12, exp(12 kl(q || r))
    # is rational. A zero count has factor 1, including at the endpoints.
    def kl_exp(q, ref):
        m = 12 * q
        check(m.denominator == 1, "rational scaling")
        exponent = m.numerator
        return (q/ref)**exponent * ((1-q)/(1-ref))**(12-exponent)

    count = 0
    for beta, s in product((1, 2, 3), (F(1, 3), F(1, 2), F(2), F(3))):
        table_odds = (s**(beta-1), s**(beta+1))
        star = s/(1+s)
        check(prod(table_odds) == odds(star)**(2*beta), "best shared policy")
        for i in range(13):
            q = F(i, 12)
            delta = 12 * (star-q)
            check(delta.denominator == 1, "gap scaling")
            exp_j_gap = ((s**beta)**delta.numerator
                         * (kl_exp(q, F(1, 2))/kl_exp(star, F(1, 2)))**beta)
            check(exp_j_gap == kl_exp(q, star)**beta, "KL reward identity")
            check((exp_j_gap == 1) == (q == star) and exp_j_gap >= 1,
                  "unique optimum")
            count += 1
    print("PASS ", count, "exact policy regret identities, including endpoints")


def family(k, x, width, t):
    ps = [x + width * F(j, k) for j in range(k + 1)]
    weights = [F(comb(k, j), 2 ** k) for j in range(k + 1)]
    signs = [(-1) ** (k - j) for j in range(k + 1)]
    plus, minus = [[w * (1 + s * t * e) for w, e in zip(weights, signs)]
                   for s in (1, -1)]
    return ps, weights, signs, plus, minus


def integrated(ps, weights, s, f):
    return sum(w * likelihood(p, s, f) for p, w in zip(ps, weights))


def five_tables():
    anchor = (F(1, 4), F(3, 4))
    mid = anchor + (F(5, 8),) * 2
    mix = [anchor + tail for tail in product((F(1, 2), F(3, 4)), repeat=2)]
    check(len(set(mix + [mid])) == 5, "number of witness tables")
    check(all(min(row) == F(1, 4) and max(row) == F(3, 4)
              for row in mix + [mid]), "misspecified tables")
    mass0, mass1, common, tv = (F(0),) * 4
    total, identical = 0, 0
    for ids in product(range(4), repeat=2):
        for ys in product(range(2), repeat=2):
            def joint(row):
                return prod(row[i] if y else 1 - row[i]
                            for i, y in zip(ids, ys)) / 16
            p0, p1 = joint(mid), mean(joint(row) for row in mix)
            total += 1
            mass0 += p0
            mass1 += p1
            tv += abs(p0 - p1) / 2
            if ids[0] != ids[1]:
                check(p0 == p1, ("distinct log mismatch", ids, ys))
                common += p0
                identical += 1
    check(total == 64 and identical == 48 and common == F(3, 4), "log coverage")
    check(mass0 == mass1 == 1 and tv == F(1, 256), ("log laws", tv))
    # Exponentiate 16 times the difference of the prior-mean log odds.
    ratio = prod(odds(p) for row in mix for p in row) / prod(odds(p) for p in mid)**4
    check(ratio == F(27, 25)**4, "witness target gap")
    constant = F(3, 32) * common * F(1, 8)**2
    check(constant == F(9, 8192), "KL constant")
    # The proof uses log(x) > (x-1)/x for x > 1. Check the rational factor.
    check(constant * F(2, 27)**2 == F(1, 165888), "rational floor")
    triple = (F(1, 4), F(5, 8), F(5, 8))
    check(mean(triple) == F(1, 2) and prod(map(odds, triple)) == F(25, 27),
          "vanilla DPO discrepancy")
    print("PASS  5 tables, 64 log atoms, 48 distinct-ID atoms, TV =", tv,
          "and rational lower-bound constant 1/165888")


def moments_and_information():
    tested, posterior_checks = 0, 0
    x, h, t = F(5, 8), F(1, 64), F(1, 8)
    for k in range(1, 10):
        ps, weights, es, wp, wm = family(k, x, h, t)
        check(sum(wp) == sum(wm) == 1 and min(wp + wm) > 0, ("weights", k))
        # The exponent is 2**k times the signed logit gap D_k.
        r = prod(odds(p)**(es[j] * comb(k, j)) for j, p in enumerate(ps))
        check(r > 1, ("log-odds sign", k))
        signed = [sum(w * e * (p - x)**j for p, w, e in zip(ps, weights, es))
                  for j in range(k + 4)]
        check(all(z == 0 for z in signed[:k]) and signed[k] > 0,
              ("moment order", k))
        for length in range(k + 4):
            squared_density, chi = F(0), F(0)
            for wins in range(length + 1):
                f = length - wins
                a = integrated(ps, wp, wins, f)
                b = integrated(ps, wm, wins, f)
                base = likelihood(x, wins, f)
                mult = comb(length, wins)
                if length < k:
                    check(a == b, ("short likelihood", k, wins, f))
                    # Revealing this value costs at most 8t^2 in chi-square.
                    post_chi = sum((u - v)**2 * likelihood(p, wins, f) / (v * a)
                                   for p, u, v in zip(ps, wp, wm))
                    check(post_chi <= 8 * t**2, "posterior exposure")
                squared_density += mult * (a - b)**2 / base
                chi += mult * (a - b)**2 / b
                pred_diff = (integrated(ps, wp, wins + 1, f) / a
                             - integrated(ps, wm, wins + 1, f) / b)
                post = [w * likelihood(p, wins, f) for p, w in zip(ps, weights)]
                norm = sum(post)
                post = [z / norm for z in post]
                p0 = sum(v * p for v, p in zip(post, ps))
                e0 = sum(v * e for v, e in zip(post, es))
                cov = sum(v * p * e for v, p, e in zip(post, ps, es)) - p0 * e0
                check(pred_diff == 2 * t * cov / (1 - (t * e0)**2),
                      "posterior identity")
                check(abs(pred_diff) <= 3 * t * h, "one-label information")
                posterior_checks += 1
            exact = sum(comb(length, j) * (2 * t * signed[j])**2
                        / (x * (1 - x))**j for j in range(k, length + 1))
            upper = 2**(k + 3) * t**2 * sum(
                comb(length, j) * (h*h / (x * (1-x)))**j
                for j in range(k, length + 1))
            check(exact == squared_density, ("orthogonality", k, length))
            check(chi <= upper, ("chi-square", k, length))
            tested += 1
    print("PASS  orders 1..9,", tested, "mixture identities and", posterior_checks,
          "posterior histories")


def adaptive_tv(n_ids, n, budget, k, t, cap=None, good_below=None):
    """Optimal TV over all deterministic decision trees on this finite instance.

    A state records (wins, losses, follow-ups) at each ID. For a fixed path its
    integrated likelihood is a product over IDs. Sum child absolute likelihood
    differences before maximizing over the next ID. Stopping is allowed.
    Randomized policies are mixtures of deterministic trees.
    """
    ps, _, _, wp, wm = family(k, F(5, 8), F(1, 8), t)

    @lru_cache(None)
    def pair(w, f):
        return integrated(ps, wp, w, f), integrated(ps, wm, w, f)

    @lru_cache(None)
    def recurse(state, left):
        probs = [pair(w, f) for w, f, _ in state]
        best = abs(prod(a for a, _ in probs) - prod(b for _, b in probs))
        if left:
            for i, (w, f, used) in enumerate(state):
                if cap is not None and used == cap:
                    continue
                value = F(0)
                for bit in (0, 1):
                    new = list(state)
                    new[i] = (w + bit, f + 1 - bit, used + 1)
                    value += recurse(tuple(new), left - 1)
                best = max(best, value)
        return best

    tv_sum, accepted, high = F(0), 0, 0
    for ids in product(range(n_ids), repeat=n):
        counts = Counter(ids)
        if good_below is not None and any(v >= good_below for v in counts.values()):
            continue
        accepted += 1
        high += sum(v >= k for v in counts.values())
        for labels in product(range(2), repeat=n):
            ws = Counter(i for i, y in zip(ids, labels) if y)
            state = tuple((ws[i], counts[i]-ws[i], 0) for i in range(n_ids))
            tv_sum += recurse(state, budget)
    check(accepted > 0, "empty conditional test")
    return tv_sum / (2 * accepted), F(high, accepted), recurse.cache_info().currsize


def decision_trees():
    states = 0
    for k in (2, 3):
        previous = F(0)
        for b in range(5):
            t = F(1, 16)
            tv, high, cnt = adaptive_tv(3, 3, b, k, t)
            check(previous <= tv <= 1 and tv**2 <= 4*t*t*(high + b),
                  ("adaptive TV", k, b, tv))
            previous = tv
            states += cnt
    for cap in range(3):
        tv, _, cnt = adaptive_tv(3, 2, 2*cap + 1, cap + 2, F(1),
                                 cap=cap, good_below=2)
        check(tv == 0, ("capped indistinguishability", cap))
        states += cnt
    tv, _, cnt = adaptive_tv(3, 2, 2, 3, F(1), cap=2, good_below=2)
    check(tv > 0, "positive control for adaptive discrimination")
    print("PASS ", states + cnt, "adaptive testing states across 14 runs,"
          " including depth caps 0, 1, 2")


def selected_revisit():
    """Compare two choices of a single revisit given two distinct logged IDs."""
    m = F(11, 16)
    support = (F(9, 16), F(13, 16))
    fixed = selected = optimal = F(0)
    for log in product((0, 1), repeat=2):
        # Each entry is a joint mass discrepancy, including the log itself.
        values = []
        for revisit in (0, 1):
            def mass(table, new_label):
                return (prod(likelihood(p, y, 1-y) for p, y in zip(table, log))
                        * likelihood(table[revisit], new_label, 1-new_label))

            values.append(sum(abs(mean(mass(row, y) for row in product(support, repeat=2))
                                  - mass((m, m), y)) for y in (0, 1)) / 2)
        fixed += values[0]
        selected += values[0 if log[0] == 0 else 1]
        optimal += max(values)
    check(fixed == F(1, 32) < selected == optimal == F(19, 512),
          "single revisit conditional on distinct IDs")
    print("PASS  one revisit, conditional testing TV:", fixed, "fixed,", selected, "selected")


def balanced_design(n_ids, budget, lam):
    """Return rows (length, total blocks, blocks per slot) and slot loads."""
    rows, loads = [], [0] * n_ids
    k, allocation = 1, budget * (1 - lam)
    while allocation >= k:
        count = allocation // k
        cycles, extra = divmod(count, n_ids)
        slots = [cycles] * n_ids
        for slot in sorted(range(n_ids), key=loads.__getitem__)[:extra]:
            slots[slot] += 1
        loads = [old + k * num for old, num in zip(loads, slots)]
        check(max(loads) - min(loads) <= k, "load spread")
        check(sum(slots) == count, "total assigned blocks")
        rows.append((k, count, slots))
        allocation *= lam
        k += 1
    return rows, loads


def logit_interval(p, terms=12):
    # logit(p) = 2 atanh(2p-1). Bound the remaining odd powers geometrically.
    t = 2*p - 1
    s = 2*sum(t**(2*j+1) / (2*j+1) for j in range(terms))
    e = 2*abs(t)**(2*terms+1) / ((2*terms+1) * (1-t*t))
    return s-e, s+e


def schedules():
    tests = 0
    frames = (1, 2, 3, 7, 23)
    lambdas = (F(3, 4), F(4, 5), F(9, 10))
    budgets = tuple(range(121)) + (211, 4095, 10**6, 10**12)
    for n_ids, lam in product(frames, lambdas):
        check(0 < 1-lam**2 < F(1, 2), "design interval")
        for budget in budgets:
            rows, loads = balanced_design(n_ids, budget, lam)
            cost = sum(k * num for k, num, _ in rows)
            check(sum(loads) == cost <= budget, ("hard cap", n_ids, budget))
            check(max(loads) <= F(budget, n_ids) + len(rows), "depth")
            tests += 1
    # Exact pre-clipping conditional means and variances for all permutations.
    root = F(19, 20)
    lam = root**2
    ps = (F(1, 4), F(3, 5), F(3, 4))
    check(min(ps) >= 1-lam**2 and max(ps) <= lam**2, "test table in I")
    low = mean(logit_interval(p)[0] for p in ps)
    high = mean(logit_interval(p)[1] for p in ps)
    for budget in (1, 12, 80, 400, 2500):
        rows, _ = balanced_design(len(ps), budget, lam)
        mus, risks = [], []
        for perm in permutations(ps):
            mu, var = F(0), F(0)
            for k, b, slots in rows:
                for p, mult in zip(perm, slots):
                    a, f = p**k, (1-p)**k
                    mu += mult * (a-f) / (k*b)
                    var += mult * (a+f-(a-f)**2) / (k*b)**2
            mus.append(mu)
            risks.append(var + max((low-mu)**2, (high-mu)**2))
        expected = sum((mean(p**k - (1-p)**k for p in ps)/k
                        for k, _, _ in rows), F(0))
        check(mean(mus) == expected, "balanced expectation")
        check(budget * mean(risks) <= 4 * lam**2 / ((1-lam)*(1-root)**2),
              "design risk certificate")
    check(tests == 1875 and len(set(budgets)) == 125, "schedule coverage")
    print(f"PASS  {tests:,} schedules over {len(budgets)} budgets "
          f"through B = {max(budgets):,}, {len(lambdas)} probability bounds, "
          f"frame sizes {', '.join(map(str, frames))}")
    print("PASS  5 risk upper bounds over all permutations of three slots")


def occupancy_and_reach():
    cases = 0
    for n_ids in range(1, 6):
        for n in range(6):
            logs = list(product(range(n_ids), repeat=n))
            hist = [Counter(ids) for ids in logs]
            for k in range(1, 5):
                mass = sum(sum(comb(t, k) for t in counts.values()) for counts in hist)
                check(F(mass, len(logs)) == F(comb(n, k), n_ids**(k-1)),
                      ("occupancy", n_ids, n, k))
            if n:
                check(mean(F(1, len(row)) for row in hist)
                      <= F(1, n) + F(n - 1, n*n_ids), "inverse number of IDs")
            for fresh in range(n_ids + 1):
                ms = [min(n_ids, len(row) + fresh) for row in hist]
                v = mean(F(n_ids - m, n_ids*(m+1)) for m in ms)
                bayes = mean(F((n_ids-m)*(n_ids+2), 6*n_ids**2*(m+2)) for m in ms)
                check(bayes >= v / 12, "reach lower bound")
                cases += 1

    # Under a uniform mixing probability each particular N-bit configuration
    # with s ones has mass 1 / ((N+1)*binom(N,s)).
    for n_ids in range(1, 8):
        for m in range(n_ids + 1):
            total = F(0)
            for seen in product(range(2), repeat=m):
                weights = []
                for unseen in product(range(2), repeat=n_ids-m):
                    s = sum(seen) + sum(unseen)
                    weights.append((F(s, n_ids), F(1, (n_ids+1)*comb(n_ids, s))))
                mass = sum(w for _, w in weights)
                mu = sum(w*x for x, w in weights)/mass
                total += sum(w*(x-mu)**2 for x, w in weights)
            check(total == F((n_ids-m)*(n_ids+2), 6*n_ids**2*(m+2)),
                  ("posterior variance", n_ids, m))
            if m > 0 and n_ids > 1:
                us = [F(i*i, n_ids*n_ids) for i in range(n_ids)]
                submeans = [mean(sub) for sub in combinations(us, m)]
                check(variance(submeans) == F(n_ids-m, m*(n_ids-1))*variance(us),
                      "finite population variance")
    print("PASS  log occupancy and", cases, "access settings,"
          " 35 posterior-variance identities")


def local_phase():
    ps, z = (F(1, 4), F(5, 8), F(3, 4)), F(2, 3)
    n, n_ids = 4, len(ps)
    # Check each U-statistic on every labeled ordered log.
    kernels = {k: list(combinations(range(n), k)) for k in (1, 2, 3)}
    estimates = {k: F(0) for k in kernels}
    for pairs in product(tuple(product(range(n_ids), range(2))), repeat=n):
        ids, ys = zip(*pairs)
        mass = prod(ps[i] if y else 1-ps[i] for i, y in pairs) / n_ids**n
        for k, subs in kernels.items():
            value = sum((prod(ys[t]-z for t in a) for a in subs
                         if len({ids[t] for t in a}) == 1), F(0))
            estimates[k] += mass * value * n_ids**(k-1) / len(subs)
    for k in kernels:
        check(estimates[k] == mean((p-z)**k for p in ps), ("U-statistic", k))

    cases = 0
    for r, scale, h, budget in product(range(2, 7), (2, 11, 1000, 10**6),
                                       (F(1, 64), F(1, 125)), (0, 1, 5000, 10**5, 10**9)):
        n_ids, n = scale**r, scale**(r-1)
        q = {k: F(n**k, n_ids**(k-1)) for k in range(2, r+1)}
        w = {k: h**(2*k)/(1+q[k]*h**(2*k)+budget*h*h) for k in q}
        j = next((k for k in q if q[k]*h**(2*k) <= 1+budget*h*h), r)
        for k in range(2, j):
            check(1/q[k] <= 2*w[k], "low order cutoff")
        check(h**(2*j)/(1+budget*h*h) <= 3*w[j], "remainder cutoff")
        batch = -(-1 // (h*h))
        limit = budget // batch
        cost, k = 0, j
        while True:
            wk = F(1, k*2**(k-j+1))
            blocks = (limit*wk) // 1
            check(max(1, blocks) >= (1+limit)*wk/4, "level floor")
            if not blocks:
                break
            cost += batch*k*blocks
            k += 1
        check(cost <= budget and 1+budget*h*h <= 3*(1+limit), "batch cost")
        cases += 1
    print("PASS  1296 ordered labeled logs for U_1, U_2, U_3 and", cases,
          "width-dependent allocations")


def fixed_budget_experiment():
    def falling(x, j):
        return comb(x, j) * factorial(j)

    count = 0
    for n_ids in range(1, 6):
        for n in range(6):
            assignments = [Counter(ids) for ids in product(range(n_ids), repeat=n)]
            for length in range(4):
                dist = Counter(sum(ids[i] == length for i in range(n_ids))
                               for ids in assignments)
                moments = []
                for j in range(n_ids + 1):
                    if length * j > n:
                        expected = F(0)
                    else:
                        expected = F(falling(n_ids, j) * falling(n, length*j),
                                     factorial(length)**j * n_ids**(length*j))
                        expected *= F(n_ids-j, n_ids)**(n-length*j)
                    true = F(sum(falling(b, j)*mass for b, mass in dist.items()),
                             n_ids**n)
                    check(expected == true, "factorial moment identity")
                    moments.append(expected)
                for z in range(n_ids + 1):
                    restored = sum(F((-1)**j, factorial(z)*factorial(j))
                                   * moments[z+j] for j in range(n_ids-z+1))
                    check(restored == F(dist[z], n_ids**n), "factorial inversion")
                    count += 1
    # Drawing a hidden singleton prefix with the true win frequency
    # must reproduce the empty-prefix continuation for every word.
    ps = (F(1, 4), F(2, 5), F(3, 4))
    law = (F(1, 2), F(1, 3), F(1, 6))
    m1 = integrated(ps, law, 1, 0)
    for length in range(7):
        for wins in range(length + 1):
            losses = length - wins
            from_win = integrated(ps, law, wins+1, losses) / m1
            from_loss = integrated(ps, law, wins, losses+1) / (1-m1)
            check(m1*from_win + (1-m1)*from_loss
                  == integrated(ps, law, wins, losses), "hidden singleton")
    print("PASS ", count, "factorial-moment inversions and 28 continuation laws")


def main():
    policy_identities()
    five_tables()
    moments_and_information()
    decision_trees()
    selected_revisit()
    schedules()
    occupancy_and_reach()
    local_phase()
    fixed_budget_experiment()
    print("All finite checks passed. Universal rates and limits are analytic.")


if __name__ == "__main__":
    main()
