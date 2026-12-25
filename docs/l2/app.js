/* Level 2 screens. Reads the same data files and the same saved trades as the current app; writes nothing. */
{
const $ = id => document.getElementById(id), esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const N = v => `<span class="n">${v}</span>`, num = (v, d = 0) => (+v).toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d });
const pc = (v, d = 1) => v == null || !isFinite(v) ? '—' : `<span class="n ${v > 0.04 ? 'up' : v < -0.04 ? 'dn' : ''}">${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v).toFixed(d)}%</span>`;
const egp = v => `<span class="n">${v < 0 ? '−' : ''}${num(Math.abs(v))}</span> ج`, price = v => num(v, v < 10 ? 3 : 2), tk = s => s.replace('.CA', '');
const day = d => { try { return new Date(d + 'T12:00').toLocaleDateString('ar-EG-u-nu-latn', { weekday: 'long', day: 'numeric', month: 'long' }) } catch (e) { return d } };
const IC = { today: '<path d="M4 13a8 8 0 0116 0M2 17h20M12 2v2M4.5 5.5L6 7M19.5 5.5L18 7"/>', list: '<path d="M4 19V11M10 19V5M16 19v-9M22 19H2"/>', money: '<path d="M3 7h16a2 2 0 012 2v9a2 2 0 01-2 2H5a2 2 0 01-2-2zM3 7l12-3v3M16 13.5h1"/>', trust: '<path d="M12 3l8 3v6c0 4.5-3.2 7.8-8 9-4.800-1.200-8-4.500-8-9V6zM8.500 12l2.500 2.500 4.500-5"/>', find: '<circle cx="11" cy="11" r="7"/><path d="M20 20l-4-4"/>', x: '<path d="M6 6l12 12M18 6L6 18"/>' };
const ic = k => `<svg class="i" viewBox="0 0 24 24" aria-hidden="true">${IC[k]}</svg>`;
const get = f => fetch('../' + f, { cache: 'no-cache' }).then(r => r.ok ? r.json() : null).catch(() => null);
const store = (k, d) => { try { return localStorage.getItem(k) ?? d } catch (e) { return d } };
let S, T, F, NM, H, JC, ND, BT, P = {}, DAY, POS, MY, view = 'today', sort = 'rank', q = '';
const nm = s => (NM[s] || [])[0] || tk(s), last = s => { const k = s.includes('.') ? s : s + '.CA', x = (S.quotes || {})[k]; return (x && x.price) || (T.stocks[k] || {}).c };

const spark = s => { const h = H && H.stocks[s]; if (!h) return '<svg></svg>'; const c = h.c.slice(-40), lo = Math.min(...c), hi = Math.max(...c), w = hi - lo || 1;
  return `<svg viewBox="0 0 72 30" aria-hidden="true"><path fill="none" stroke="var(--mu)" stroke-width="1.6" stroke-linejoin="round" d="${c.map((v, i) => `${i ? 'L' : 'M'}${(i * 72 / (c.length - 1)).toFixed(1)} ${(27 - (v - lo) / w * 24).toFixed(1)}`).join('')}"/></svg>` };
const row = s => { const x = T.stocks[s] || {}, L = labelOf(P[s], DAY, POS); return `<button class="row" data-s="${esc(s)}"><span><b>${esc(nm(s))}</b><small><span class="n">${esc(tk(s))}</span>، ${L.t}</small></span>${spark(s)}<span>${N(price(last(s) || 0))}<br>${pc(x.ch1)}</span></button>` };

const V = {
  today() {
    const b = S.market.breadth50, ranked = F.tonight.preds.filter(p => labelOf(p, DAY, POS).k === 'watch').slice(0, 5).map(p => p.s), past = F.days.filter(d => d.date < F.tonight.date).pop();
    const top = o => Object.entries(o).filter(([, v]) => v[5] <= 10).map(([s]) => s), now = F.tonight.preds.filter(p => p.rank <= 10).map(p => p.s), was = past ? top(past.p) : [];
    const inn = now.filter(s => !was.includes(s)), out = was.filter(s => !now.includes(s)), list = a => a.length ? a.map(s => esc(nm(s))).join('، ') : 'محدش';
    return `<section class="ans ${DAY.k}"><h1>${DAY.t}</h1><p>${DAY.why}</p></section>
    ${DAY.picks.map(d => row(d.symbol)).join('')}
    <h2>${DAY.k === 'wait' ? 'إمتى يفتح الشرا؟ لما الاتنين دول يتحققوا' : 'حالة السوق'}</h2>
    ${DAY.D.map(d => `<div class="door"><div><span>${d.t}</span><b class="${d.open ? 'up' : ''}">${d.open ? 'اتحقق' : 'لسه'}</b></div>${d.need ? `<div class="gb"><i style="width:${Math.min(100, b)}%"></i><u style="left:${d.need}%"></u><em style="left:${Math.min(88, Math.max(12, d.need))}%">دلوقتي ${N(Math.round(b) + '%')} والمطلوب ${N(d.need + '%')}</em></div>` : ''}</div>`).join('')}
    <h2>فلوسك</h2><button class="mon" data-go="money"><span><span class="mu">${MY.o.length ? `${MY.o.length} صفقات مفتوحة` : 'كله كاش، مفيش صفقات مفتوحة'}</span><br>${N(num(MY.total))} ج</span><span>${MY.o.length ? pc(MY.open / MY.cap * 100) : ''}</span></button>
    <h2>للمتابعة بس</h2><p class="mu" style="margin-bottom:6px">${ranked.length ? 'أعلى أسهم في الترتيب، والمتوقع ليها يغطي عمولتك. مش قرار شرا.' : 'مفيش سهم من أول 10 المتوقع ليه يغطي عمولتك النهارده.'}</p>${ranked.map(row).join('')}
    ${past ? `<h2>اللي اتغير عن الجلسة اللي قبلها</h2><p><b>دخل أول 10:</b> ${list(inn)}</p><p style="margin-top:8px"><b>خرج منهم:</b> ${list(out)}</p>` : ''}
    <a class="btn q" style="margin-top:32px" href="../index.html">ارجع للشكل القديم</a>`;
  },
  list() {
    return `<input class="search" id="q" type="search" enterkeyhint="search" placeholder="اسم السهم أو رمزه" value="${esc(q)}" aria-label="دوّر على سهم">
    <div class="seg">${[['rank', 'الترتيب'], ['up', 'الأكتر طلوعًا'], ['dn', 'الأكتر نزولًا'], ['tv', 'التداول']].map(([k, t]) => `<button data-sort="${k}" class="${sort === k ? 'on' : ''}">${t}</button>`).join('')}</div><div id="rows">${V.rows()}</div>`;
  },
  rows() {
    const fold = t => String(t).toLowerCase().replace(/[أإآ]/g, 'ا').replace(/ة/g, 'ه').replace(/ى/g, 'ي'), k = fold(q.trim());
    const val = { rank: s => -(P[s] ? P[s].rank : 999), up: s => T.stocks[s].ch1 ?? -99, dn: s => -(T.stocks[s].ch1 ?? 99), tv: s => T.stocks[s].tv || 0 }[sort];
    const a = Object.keys(T.stocks).filter(s => !k || fold(tk(s) + ' ' + (NM[s] || []).join(' ')).includes(k)).sort((x, y) => val(y) - val(x));
    return a.length ? a.map(row).join('') : '<div class="empty">مفيش سهم بالاسم ده. جرّب الرمز بالإنجليزي، زي COMI.</div>';
  },
  money() {
    const since = [...MY.o, ...MY.d].map(f => f.start || f.date).filter(Boolean).sort()[0];
    let mk = null; if (H && since) { const g = []; for (const s in H.stocks) { const h = H.stocks[s], o = (Date.parse(since) - Date.parse(h.d0)) / 864e5, i = h.o.findIndex(x => x >= o); if (i >= 0 && h.c[i] > 0) g.push(h.c[h.c.length - 1] / h.c[i] - 1) } if (g.length > 50) mk = g.reduce((a, b) => a + b, 0) / g.length * 100 }
    const start = MY.cap - MY.real, me = (MY.total / start - 1) * 100;
    return `<section class="ans"><h1><span class="n" style="font-size:52px">${num(MY.total)}</span> <span style="font-size:24px">ج</span></h1><p>${MY.o.length || MY.d.length ? `بدأت بـ ${egp(start)}، والفرق ${pc(me)} بعد العمولات.` : 'كله كاش. لسه ما سجّلتش أي صفقة.'}</p></section>
    ${mk != null ? `<h2>إنت والسوق من ${day(since)}</h2><div class="three" style="grid-template-columns:1fr 1fr"><div><b>${pc(me)}</b><small>فلوسك</small></div><div><b>${pc(mk)}</b><small>لو كنت اشتريت كل السوق بالتساوي</small></div></div>` : ''}
    <h2>الصفقات المفتوحة</h2>${MY.o.length ? MY.o.map(f => { const w = f.stop > 0 && f.target > f.stop ? Math.max(2, Math.min(98, (f.px - f.stop) / (f.target - f.stop) * 100)) : null;
      return `<button class="mon" style="display:block;margin-bottom:10px" data-s="${esc(f.sym.replace('.CA', ''))}.CA"><span style="display:flex;justify-content:space-between;gap:12px"><b>${esc(nm(f.sym.replace('.CA', '') + '.CA'))}</b><span>${pc(f.pct)}</span></span>${w != null ? `<span class="track" style="display:block"><i style="left:${w}%"></i></span><span class="sm mu" style="display:flex;justify-content:space-between;direction:ltr"><span dir="rtl">الوقف ${price(f.stop)}</span><span dir="rtl">الهدف ${price(f.target)}</span></span>` : ''}</button>` }).join('') : '<div class="empty">مفيش صفقة مفتوحة. لما تشتري سهم من ثاندر، سجّله وهتلاقيه هنا بين وقفه وهدفه.</div>'}
    <a class="btn q" href="../index.html#mine">سجّل صفقة أو عدّلها</a>
    ${MY.d.length ? `<h2>اللي اتقفل</h2>${MY.d.slice().reverse().map(f => `<div class="kv"><span>${esc(nm(f.sym.replace('.CA', '') + '.CA'))}</span><b>${pc(f.pct)}</b></div>`).join('')}<p class="mu" style="margin-top:10px">كسبت ${MY.wins} من ${MY.d.length}.</p>` : ''}`;
  },
  trust() {
    const f = F.live || {}, days = F.days.filter(d => d.h1_done || d.done || d.date < F.tonight.date).length, nd = (ND || {}).live || {}, jc = (JC || {}).live || {}, jr = ((S.journal || {}).summary) || {};
    const E = [
      { t: 'مدى السعر في 5 جلسات', x: `وعد إن 80% من الأسهم تفضل جوه المدى، وفضل ${N(Math.round(f.h5_cover80_pct) + '%')}. ${f.h5_cover80_pct > 88 ? 'المدى أوسع من اللازم، فبيبالغ في الخطر.' : ''}`, k: card({ said: 80, real: f.h5_cover80_pct, n: f.h5_n, min: 60, days, minDays: 20 }), n: f.h5_n },
      { t: 'مين هيغلب السوق بكرة', x: `قال ${N(Math.round(nd.said_pct) + '%')}، وحصل ${N(Math.round(nd.top_hit_pct) + '%')}.`, k: card({ said: nd.said_pct, real: nd.top_hit_pct, n: nd.top_picks, min: 60, days: nd.days, minDays: 20 }), n: nd.top_picks },
      { t: 'قفزات 5% في يوم', x: `قال ${N(Math.round(jc.expected_pct) + '%')}، وحصل ${N(Math.round(jc.hit_pct) + '%')}.${jc.p_low_pct < 5 ? ' فرق زي ده نادرًا يبقى صدفة.' : ''}`, k: card({ said: jc.expected_pct, real: jc.hit_pct, n: jc.picks, min: 60, days: jc.days, minDays: 20, lowP: jc.p_low_pct }), n: jc.picks },
      { t: 'صفقات النظام', x: `كسب ${jr.wins} من ${jr.closed} من ${jr.since ? day(jr.since) : ''}. محتاجين 20 صفقة قبل أي حكم.`, k: card({ said: 50, real: jr.win_rate_pct, n: jr.closed, min: 20, days: 99, minDays: 0 }), n: jr.closed }];
    const TG = { ok: 'ماشي', watch: 'تحت المراقبة', early: 'لسه بدري', new: 'لسه بدأ', stop: 'واقف' }, st = E.filter(e => e.k === 'stop').length;
    const R = BT && BT.passive ? BT.passive.rows : [], g = k => (R.find(r => r.key === k) || {}).cagr_pct, B = [['صفقات النظام', g('system'), 1], ['كل الأسهم بالتساوي', g('ew')], ['مؤشر EGX30', g('egx30')], ['صندوق نقدي', g('cash')]].filter(b => b[1] != null).sort((a, b) => b[1] - a[1]), mx = Math.max(...B.map(b => b[1]));
    return `<section class="ans"><h1 style="font-size:36px">ينظّم قرارك، ولسه ما أثبتش إنه يغلب السوق</h1></section>
    ${B.length ? `<h2>العائد في السنة، من ${BT.passive.from} لـ ${BT.passive.to}</h2><div class="bars">${B.map(b => `<div class="${b[2] ? 'me' : ''}"><p><span>${b[0]}</span><b>${N(b[1].toFixed(0) + '%')}</b></p><i style="width:${b[1] / mx * 100}%"></i></div>`).join('')}</div><p class="mu sm">اختبار على الماضي، من غير توزيعات. صفقات النظام محسوبة على 10,000 ج بعد العمولات.</p>` : ''}
    <h2>كل جزء قال إيه وحصل إيه</h2>${E.map(e => `<div class="eng"><div><b>${e.t}</b><span class="tag ${e.k}">${TG[e.k]}</span></div><p class="mu">${e.x} <span class="sm">(${N(num(e.n || 0))} مرة)</span></p></div>`).join('')}
    ${st ? '<p style="margin-top:14px">الجزء اللي عليه «واقف» مش بيظهر في أي شاشة تانية لحد ما يرجع يصدق.</p>' : ''}
    <a class="btn q" href="../index.html#trust">كل تفاصيل الاختبارات</a>`;
  }
};

/* One picture instead of three separate forecasts: the last months, then where 8 of 10 (and half) similar cases went. */
function fan(s) {
  const h = H && H.stocks[s], p = P[s]; if (!h) return '<div class="fan"></div>';
  const W = 360, HH = 230, c = h.c.slice(-60), n = c.length, px = c[n - 1], R = p && p.h20 ? 20 : 0, x = i => i * (W - 6) / (n - 1 + R) + 3;
  const pts = R ? [[0, 0, 0, 0, 0, 0], ...[[1, p.h1], [5, p.h5], [20, p.h20]].map(([d, f]) => [d, f.lo, f.lo50, f.mid, f.hi50, f.hi])] : [], at = v => px * (1 + v / 100);
  const all = [...c, ...pts.flatMap(r => [at(r[1]), at(r[5])])], lo = Math.min(...all), hi = Math.max(...all), y = v => HH - 26 - (v - lo) / (hi - lo || 1) * (HH - 46), X = r => x(n - 1 + r[0]).toFixed(1);
  const band = (a, b) => 'M' + pts.map(r => `${X(r)} ${y(at(r[a])).toFixed(1)}`).join('L') + 'L' + pts.slice().reverse().map(r => `${X(r)} ${y(at(r[b])).toFixed(1)}`).join('L') + 'Z';
  return `<svg class="fan" viewBox="0 0 ${W} ${HH}" direction="ltr" role="img" aria-label="سعر السهم في آخر 60 جلسة والمدى المتوقع في 20 جلسة">
  ${R ? `<path d="${band(1, 5)}" fill="var(--act)" opacity=".16"/><path d="${band(2, 4)}" fill="var(--act)" opacity=".28"/><path d="M${pts.map(r => `${X(r)} ${y(at(r[3])).toFixed(1)}`).join('L')}" fill="none" stroke="var(--act)" stroke-width="2" stroke-dasharray="4 4"/>` : ''}
  <path d="M${c.map((v, i) => `${x(i).toFixed(1)} ${y(v).toFixed(1)}`).join('L')}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linejoin="round"/><circle cx="${x(n - 1)}" cy="${y(px)}" r="4" fill="var(--ink)"/>
  <text x="4" y="${HH - 4}">آخر ${n} جلسة</text>${R ? `<text x="${W - 4}" y="${HH - 4}" text-anchor="end" style="text-anchor:end">بعد 20 جلسة</text>` : ''}</svg>`;
}
let bud = null;
function sheet(s) {
  const x = T.stocks[s]; if (!x) { location.href = '../index.html?s=' + tk(s); return }
  const p = P[s], n = net5(p, POS), L = labelOf(p, DAY, POS), px = last(s), d = (S.agents.executive.decisions || []).find(a => a.symbol === s), stop = d ? d.stop : x.stop, tgt = d ? d.target : x.target, b = bud ?? Math.round(POS), pl = plan(px, stop, tgt, b, MY.cap, 2), fu = x.fund || {};
  const score = [['value', 'سعره رخيص'], ['growth', 'بيكبر'], ['profit', 'بيكسب'], ['health', 'ديونه مريحة']].filter(([k]) => fu[k] && fu[k][1] > 0).map(([k, t]) => `<div class="kv"><span>${t}</span><b>${N(`${fu[k][0]} / ${fu[k][1]}`)}</b></div>`).join('');
  const say = DAY.k === 'wait' ? 'النهارده استنى: السوق مقفول للشرا، فالكلام ده للمتابعة.' : L.k === 'go' ? 'عدّى كل الشروط النهارده.' : 'ما عدّاش كل شروط الدخول النهارده.';
  $('sheet').innerHTML = `<div class="sh"><div><h3>${esc(nm(s))}</h3><small class="mu"><span class="n">${esc(tk(s))}</span>، ${L.t}</small></div><button class="ib" id="cl" aria-label="اقفل">${ic('x')}</button></div>
  <div class="px">${N(price(px))}<span>${pc(x.ch1)} <small class="mu">آخر جلسة</small></span></div><p style="margin-top:8px">${say}</p>${fan(s)}
  ${n ? `<h2>بعد 5 جلسات، والعمولة مخصومة</h2><div class="three"><div><b>${pc(n.lo)}</b><small>لو وحش</small></div><div><b>${pc(n.mid)}</b><small>النص بالنص</small></div><div><b>${pc(n.hi)}</b><small>لو حلو</small></div></div><p class="mu sm" style="margin-top:10px">8 من كل 10 حالات شبهه وقعت بين الرقمين اللي على الأطراف. العمولة وفرق السعر على ${egp(POS)}: ${N(n.cost.toFixed(2) + '%')}.</p>` : '<div class="empty" style="margin-top:20px">مفيش توقع للسهم ده لأن تداوله قليل.</div>'}
  <h2>لو هتدخله</h2><label class="mu" for="bd">هتحط كام جنيه؟</label><input class="search" id="bd" type="number" inputmode="decimal" value="${b}" style="margin-top:6px"><div id="pl">${planHtml(pl)}</div>
  <div class="kv"><span>وقف الخسارة</span><b>${N(price(stop))} ${pc((stop / px - 1) * 100)}</b></div><div class="kv"><span>الهدف</span><b>${N(price(tgt))} ${pc((tgt / px - 1) * 100)}</b></div>
  ${score ? `<h2>الشركة نفسها</h2>${score}` : ''}<a class="btn q" href="../index.html?s=${encodeURIComponent(tk(s))}">الأخبار وباقي التفاصيل</a>`;
  $('sheet').hidden = $('veil').hidden = false; $('sheet').scrollTop = 0; document.body.style.overflow = 'hidden'; $('cl').onclick = () => history.back(); $('cl').focus({ preventScroll: true });
  $('bd').oninput = e => { bud = +e.target.value; $('pl').innerHTML = planHtml(plan(px, stop, tgt, bud, MY.cap, 2)) };
}
const planHtml = p => !p ? '' : p.q < 1 ? '<p class="mu" style="padding:12px 0">المبلغ ده ما يكفيش سهم واحد في حدود خسارة 2% من فلوسك.</p>' : `<div class="kv"><span>الكمية</span><b>${N(num(p.q))} سهم بـ ${egp(p.value)}</b></div>${p.q < p.byMoney ? `<p class="mu sm" style="padding-top:8px">قلّلنا الكمية عشان الخسارة ما تعدّيش 2% من فلوسك (${egp(p.maxLoss)}).</p>` : ''}<div class="kv"><span>لو ضرب الوقف تخسر</span><b class="dn">${egp(p.loss)}</b></div>${p.gain != null ? `<div class="kv"><span>لو وصل الهدف تكسب</span><b class="${p.gain > 0 ? 'up' : 'dn'}">${egp(p.gain)}</b></div>` : ''}`;
const close = () => { $('sheet').hidden = $('veil').hidden = true; document.body.style.overflow = '' };

const TABS = [['today', 'النهارده'], ['list', 'الأسهم'], ['money', 'فلوسي'], ['trust', 'الثقة']];
function draw() { $('app').innerHTML = V[view](); $('nav').innerHTML = TABS.map(([k, t]) => `<button data-go="${k}" class="${view === k ? 'on' : ''}" ${view === k ? 'aria-current="page"' : ''}>${ic(k)}${t}</button>`).join('') }
function route() { const [v, s] = location.hash.slice(1).split('-'); const nv = V[v] && v !== 'rows' ? v : 'today', ch = nv !== view; view = nv; if (ch || !$('nav').innerHTML) { draw(); scrollTo(0, 0) } if (s) sheet(s + '.CA'); else close() }
document.addEventListener('click', e => { const b = e.target.closest('[data-s],[data-go],[data-sort]'); if (!b || !S) return;
  if (b.dataset.sort) { sort = b.dataset.sort; draw() } else if (b.dataset.go) location.hash = b.dataset.go; else { bud = null; location.hash = view + '-' + tk(b.dataset.s) } });
document.addEventListener('input', e => { if (e.target.id === 'q') { q = e.target.value; $('rows').innerHTML = V.rows() } });
document.addEventListener('keydown', e => { if (e.key === 'Escape' && !$('sheet').hidden) history.back() });
$('veil').onclick = () => history.back(); $('find').innerHTML = ic('find'); $('find').onclick = () => { location.hash = 'list'; setTimeout(() => $('q') && $('q').focus(), 60) };
addEventListener('hashchange', route);

let stamp = '';
async function load() {
  const [a, b, c, d] = await Promise.all(['signals.json', 'stocks.json', 'forecast.json', 'names.json'].map(get));
  if (!a || !b || !c) { if (!S) $('app').innerHTML = '<div class="empty" style="margin-top:20px"><b>البيانات ما وصلتش</b><p>اتأكد من النت وجرّب تاني.</p><button class="btn" onclick="location.reload()">جرّب تاني</button></div>'; return }
  const st = a.generated_at + c.tonight.date; if (st === stamp) return; stamp = st;
  S = a; T = b; F = c; NM = d || {}; P = Object.fromEntries(F.tonight.preds.map(p => [p.s, p])); DAY = decide(S);
  let fl = []; try { fl = JSON.parse(store('fills', '[]')) } catch (e) { } MY = money(fl, +store('cap', 5000) || 5000, last); POS = MY.cap / ((S.money || {}).slots || 2);
  $('fresh').textContent = 'أسعار ' + day(S.bar_date); $('nav').innerHTML = ''; route();
  [H, JC, ND, BT] = await Promise.all(['hist.json', 'jumpcast.json', 'nextday.json', 'backtest.json'].map(get));
  if ($('sheet').hidden && document.activeElement.id !== 'q') draw(); else if (!$('sheet').hidden) route();
}
load(); document.addEventListener('visibilitychange', () => { if (!document.hidden) load() }); setInterval(() => { if (!document.hidden) load() }, 3e5);
}
