// 1.0: the app shell loads from the network when it can (so a pushed update always wins), but it never waits more
// than 3 s on a slow network when this phone already has a copy. Data files (.json) are not touched here: the page
// asks the server for them with revalidation (an unchanged file costs a few hundred bytes) and keeps its own copy.
// 2.5.3: the shell is copied on install too, so even a first-time visitor who loses the network can reopen the page
// with the last data it saved (before this, only the second visit had a copy and an offline reload failed).
const C = 'egx-v5';
const SHELL = ['./', 'index.html', 'manifest.json', 'icon-192.png', 'icon-512.png'];
self.addEventListener('install', e => {
  self.skipWaiting();
  e.waitUntil((async () => {
    const c = await caches.open(C);
    await Promise.all(SHELL.map(async p => {
      try {
        const u = new URL(p, self.registration.scope);
        const r = await fetch(u.href, { cache: 'no-cache' });
        if (r.ok) await c.put(u.origin + u.pathname, r);
      } catch (err) { /* a missed file is fetched again on the next visit */ }
    }));
  })());
});
self.addEventListener('activate', e => e.waitUntil((async () => {
  for (const k of await caches.keys()) if (/^egx-v\d+$/.test(k) && k !== C) await caches.delete(k);
  await self.clients.claim();
})()));
self.addEventListener('fetch', e => {
  const u = new URL(e.request.url);
  if (e.request.method !== 'GET' || u.origin !== location.origin || u.pathname.endsWith('.apk') || u.pathname.endsWith('.json')) return;
  const key = u.origin + u.pathname;
  e.respondWith((async () => {
    const net = fetch(e.request.url, { cache: 'no-cache' }).then(r => {
      if (r.ok) { const copy = r.clone(); caches.open(C).then(x => x.put(key, copy)); }
      return r;
    });
    const old = await caches.match(key);
    if (!old) return net;
    return Promise.race([net.catch(() => old), new Promise(res => setTimeout(() => res(old), 3000))]);
  })());
});
