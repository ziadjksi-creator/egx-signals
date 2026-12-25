/* Level 2: the rules behind the screens, with no page code, so tests/test_l2_core.py can run them in node. */
const GATE = 35;                       // engine GATE_BREADTH: below it, in a falling market, nothing new is bought
const SLIP = 0.10;                     // % per side, same as engine/costs.py

/* One order on Thndr, in EGP (engine/costs.py order_cost). */
function orderCost(v) { return v > 0 ? 2 + v * 0.175 / 100 + Math.min(Math.max(v * 0.005 / 100, 1), 250) : 0; }
/* Buying and selling back `v` EGP, in % of it, with the assumed slippage. */
function roundTrip(v) { return v > 0 ? 2 * orderCost(v) / v * 100 + 2 * SLIP : null; }

/* The two doors the engine checks before any new buy (engine/agents.py): both must be open. */
function doors(m) {
  return [{ t: 'أسهم ماشية فوق متوسط 50 يوم', now: m.breadth50, need: GATE, open: !(m.regime === 'bear' && m.breadth50 < GATE) },
    { t: 'السوق كله فوق متوسط 200 يوم', open: m.ew_above200 !== false }];
}
/* The one answer of the day. Everything on the page follows it. */
function decide(sig) {
  const m = sig.market || {}, ex = (sig.agents || {}).executive || {}, D = doors(m);
  const buy = (ex.decisions || []).filter(d => d.action === 'ادخل');
  if (ex.gate_closed) return { k: 'wait', t: 'استنى', D, picks: [], why: !D[0].open ? `السوق نازل، و${Math.round(m.breadth50)}% بس من الأسهم ماشية فوق متوسطها. مفيش شرا جديد النهارده.` : 'السوق لسه تحت متوسطه الطويل. مفيش شرا جديد النهارده.' };
  if (buy.length) return { k: 'go', t: buy.length === 1 ? 'فيه فرصة' : `فيه ${buy.length} فرص`, D, picks: buy, why: 'السوق مفتوح للدخول، والفرصة عدّت كل الشروط.' };
  return { k: 'none', t: 'مفيش فرصة', D, picks: [], why: 'السوق مفتوح للدخول، بس مفيش سهم عدّى كل الشروط النهارده.' };
}

/* What a stock is likely to leave after costs in 5 sessions. The middle case (half above, half below), not the
   average: a few big winners pull the average up, so it reads better than what usually happens. */
function net5(p, pos) {
  if (!p || !p.h5) return null; const c = roundTrip(pos), h = p.h5;
  return { mid: h.mid - c, lo: h.lo - c, hi: h.hi - c, cost: c, up: h.up };
}

/* A stock's one label. The market's answer comes first: no stock is a buy on a day the answer is "wait". */
function labelOf(p, day, pos) {
  const n = net5(p, pos); if (!n) return { k: 'na', t: 'سيولته قليلة' };
  if (day.k === 'go' && day.picks.some(x => x.symbol === p.s)) return { k: 'go', t: 'فرصة النهارده' };
  if (n.mid > 0 && p.rank <= 10) return { k: 'watch', t: 'تحت المتابعة' };
  return n.mid > 0 ? { k: 'mild', t: 'عادي' } : { k: 'weak', t: 'ما يغطيش العمولة' };
}

/* Report card: each engine is judged on what it said against what happened. An engine whose hits are this far
   under what it promised would happen by luck less than 1 time in 20 is stopped, by the rule and not by taste. */
function card(o) {
  const { said, real, n, min, days, minDays, lowP } = o;
  if (real == null || !n) return 'new';
  if (lowP != null && n >= 60 && real < said && lowP < 5) return 'stop';
  if (n < min || days < minDays) return 'early';
  return real >= said - 5 ? 'ok' : 'watch';
}

/* A trade's plan: how many shares, what a stop costs and what the target brings, after costs. */
function plan(px, stop, target, budget, capital, riskPct) {
  if (!(px > 0 && stop > 0 && stop < px && budget > 0)) return null;
  const cost = q => orderCost(q * px) + orderCost(q * stop);
  const maxLoss = capital * riskPct / 100; let q = Math.floor(budget / px);
  const byMoney = q; while (q > 0 && q * (px - stop) + cost(q) > maxLoss) q--;
  if (q < 1) return { q: 0, byMoney, maxLoss };
  return { q, byMoney, maxLoss, value: q * px, loss: q * (px - stop) + cost(q),
    gain: target > px ? q * (target - px) - orderCost(q * px) - orderCost(q * target) : null, fee: orderCost(q * px) * 2 };
}

/* Your trades (same store as the current app): open value, open gain, and closed gain after costs. */
function money(fills, cap, px) {
  let real = 0, open = 0, val = 0; const o = [], d = [];
  for (const f of fills) {
    if (!(f.buy > 0 && f.q > 0)) continue; const b = f.buy * f.q;
    if (f.sell > 0) { const g = (f.sell - f.buy) * f.q - orderCost(b) - orderCost(f.sell * f.q); real += g; d.push({ ...f, g, pct: g / b * 100 }); }
    else { const p = px(f.sym) || f.buy, g = (p - f.buy) * f.q - orderCost(b) - orderCost(p * f.q); open += g; val += p * f.q; o.push({ ...f, px: p, g, pct: g / b * 100 }); }
  }
  return { cap: cap + real, real, open, val, total: cap + real + open, o, d, wins: d.filter(x => x.g > 0).length };
}
if (typeof module !== 'undefined') module.exports = { doors, orderCost, roundTrip, decide, net5, labelOf, card, plan, money, GATE };
