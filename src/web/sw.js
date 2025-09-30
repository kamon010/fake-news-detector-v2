const CACHE_NAME = "news-verifier-v1";
const APP_SHELL = [
  "/app/",
  "/app/index.html",
  // ไฟล์อื่นๆ ในโฟลเดอร์เดียวกันจะถูกโหลดตามปกติ (Tailwind ใช้ CDN ไม่ cache ตรงนี้)
];

// ติดตั้ง: แคช shell หลัก
self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME).then((cache) => cache.addAll(APP_SHELL))
  );
  self.skipWaiting();
});

// เปิดใช้งาน: ลบแคชเก่า
self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((keys) =>
        Promise.all(
          keys.map((k) => (k !== CACHE_NAME ? caches.delete(k) : null))
        )
      )
  );
  self.clients.claim();
});

// กลยุทธ์:
// - /api/* => network-first (ถ้าออฟไลน์ค่อย fallback เป็นแคชถ้ามี)
// - อื่นๆ => cache-first (ถ้าไม่มีค่อยไป network)
self.addEventListener("fetch", (event) => {
  const url = new URL(event.request.url);

  // จำกัดสโคปให้ทำงานเฉพาะใต้ /app/
  if (!url.pathname.startsWith("/app/") && !url.pathname.startsWith("/api/"))
    return;

  if (url.pathname.startsWith("/api/")) {
    // network-first for API
    event.respondWith(
      fetch(event.request)
        .then((res) => {
          const resClone = res.clone();
          caches
            .open(CACHE_NAME)
            .then((cache) => cache.put(event.request, resClone));
          return res;
        })
        .catch(async () => {
          const cached = await caches.match(event.request);
          return (
            cached ||
            new Response(JSON.stringify({ ok: false, error: "offline" }), {
              headers: { "Content-Type": "application/json" },
              status: 503,
            })
          );
        })
    );
  } else {
    // cache-first for app shell
    event.respondWith(
      caches.match(event.request).then((cached) => {
        return (
          cached ||
          fetch(event.request).then((res) => {
            const resClone = res.clone();
            caches
              .open(CACHE_NAME)
              .then((cache) => cache.put(event.request, resClone));
            return res;
          })
        );
      })
    );
  }
});
