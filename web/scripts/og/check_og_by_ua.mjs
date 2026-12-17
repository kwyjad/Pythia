// Pythia / Copyright (c) 2025 Kevin Wyjad
//
// Requests pages as WhatsApp and as LinkedInBot and checks each gets exactly
// one og:image, the right one (WhatsApp: the 600x600 square; LinkedInBot: the
// 1200x627 card), as an absolute https URL with width, height and type, and
// that the image itself answers 200 image/png.
//
//   node web/scripts/og/check_og_by_ua.mjs https://forecaster-fred.onrender.com
//   node web/scripts/og/check_og_by_ua.mjs http://localhost:3200 --images-from-base
//
// --images-from-base fetches each image's path from the base URL instead of the
// absolute URL in the tag: a local build names the production host, which may
// not serve the new files yet. Exit 1 on any failure. web-ci runs it against
// the built server.

const AGENTS = {
  WhatsApp: {
    ua: "WhatsApp/2.23.20.0 A",
    path: "/static/og-whatsapp-v7.png",
    width: "600",
    height: "600",
  },
  LinkedInBot: {
    ua: "LinkedInBot/1.0 (compatible; Mozilla/5.0; Apache-HttpClient +http://www.linkedin.com)",
    path: "/static/og-linkedin-v7.png",
    width: "1200",
    height: "627",
  },
};
const PAGES = ["/", "/how-it-works", "/track-record"];

const args = process.argv.slice(2);
const base = (args.find((a) => !a.startsWith("--")) ?? "https://forecaster-fred.onrender.com").replace(/\/$/, "");
const imagesFromBase = args.includes("--images-from-base");

function metaAll(html, prop) {
  const re = new RegExp(`<meta[^>]+property="${prop.replace(/:/g, "\\:")}"[^>]*content="([^"]*)"`, "g");
  return [...html.matchAll(re)].map((m) => m[1]);
}
function metaName(html, name) {
  const m = html.match(new RegExp(`<meta[^>]+name="${name}"[^>]*content="([^"]*)"`));
  return m ? m[1] : null;
}

async function fetchRetry(url, init, tries = 3) {
  let last;
  for (let i = 0; i < tries; i++) {
    try {
      return await fetch(url, { ...init, signal: AbortSignal.timeout(90_000) });
    } catch (e) {
      last = e;
      await new Promise((r) => setTimeout(r, 3000));
    }
  }
  throw last;
}

let failures = 0;
const tagged = {};
const fail = (msg) => {
  failures++;
  console.log(`  FAIL ${msg}`);
};

for (const page of PAGES) {
  for (const [name, want] of Object.entries(AGENTS)) {
    const res = await fetchRetry(base + page, { headers: { "user-agent": want.ua } });
    const html = await res.text();
    const head = html.slice(0, html.indexOf("</head>") > 0 ? html.indexOf("</head>") : html.length);
    const images = metaAll(html, "og:image");
    console.log(`${page} as ${name} (${res.status}): og:image ${images.join(" ") || "(none)"}`);
    if (res.status !== 200) fail(`${page} as ${name}: HTTP ${res.status}`);
    if (images.length !== 1) fail(`${page} as ${name}: ${images.length} og:image tags`);
    const url = images[0] ?? "";
    tagged[name] = url;
    if (!/^https:\/\//.test(url)) fail(`${page} as ${name}: og:image is not absolute https: ${url}`);
    if (!url.endsWith(want.path)) fail(`${page} as ${name}: expected ${want.path}, got ${url}`);
    if (!metaAll(head, "og:image").length) fail(`${page} as ${name}: og:image not in <head>`);
    const got = {
      width: metaAll(html, "og:image:width")[0],
      height: metaAll(html, "og:image:height")[0],
      type: metaAll(html, "og:image:type")[0],
    };
    console.log(`  og:image:width=${got.width} og:image:height=${got.height} og:image:type=${got.type} twitter:image=${metaName(html, "twitter:image")}`);
    if (got.width !== want.width || got.height !== want.height) fail(`${page} as ${name}: size ${got.width}x${got.height}`);
    if (got.type !== "image/png") fail(`${page} as ${name}: type ${got.type}`);
  }
}

for (const [name, want] of Object.entries(AGENTS)) {
  const url = imagesFromBase ? base + want.path : tagged[name] || base + want.path;
  const res = await fetchRetry(url, { headers: { "user-agent": want.ua } });
  const type = res.headers.get("content-type");
  const bytes = (await res.arrayBuffer()).byteLength;
  console.log(`${name} image ${url}: HTTP ${res.status}, ${type}, ${bytes} bytes`);
  if (res.status !== 200) fail(`${url}: HTTP ${res.status}`);
  if (!type?.startsWith("image/png")) fail(`${url}: content-type ${type}`);
  if (bytes >= 300 * 1024) fail(`${url}: ${bytes} bytes`);
}

console.log(failures ? `${failures} failure(s)` : "all checks passed");
process.exit(failures ? 1 : 0);
